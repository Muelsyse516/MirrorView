"""从归一化关键点计算体态、脸部接触与自然手势指标。"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from math import atan2, degrees, dist, isfinite
from statistics import fmean, pstdev
from time import monotonic
from typing import Literal

from .body_hand_engine import BodyHandFrame, LandmarkLike, _visible_xy

Point = tuple[float, float]
FaceTouchType = Literal["face_touch", "chin_rest", "hair_touch"]
_PALM_INDICES = (0, 5, 9, 13, 17)
_TIP_INDICES = (4, 8, 12, 16, 20)


@dataclass(frozen=True, slots=True)
class FaceAnchor:
    """成员 1 可按需提供下列图像锚点，缺项由 Pose 面部点估算。"""

    nose: Point | None = None
    mouth: Point | None = None
    chin: Point | None = None
    left_temple: Point | None = None
    right_temple: Point | None = None
    crown: Point | None = None
    width: float | None = None


@dataclass(frozen=True, slots=True)
class GesturePostureMetrics:
    """单帧指标。肩部缺测时相关连续指标为 None。"""

    posture_tilt_deg: float | None = None
    body_sway_score: float | None = None
    shoulder_slouch_delta: float | None = None
    face_touch_detected: bool = False
    face_touch_type: FaceTouchType | None = None
    hand_gesture_active: bool = False
    hand_gesture_energy: float = 0.0
    shoulder_y: float | None = None


@dataclass(frozen=True, slots=True)
class _FaceGeometry:
    center: Point
    width: float
    regions: tuple[tuple[FaceTouchType, tuple[Point, ...]], ...]


@dataclass(frozen=True, slots=True)
class _HandSample:
    palm: Point
    contact: bool


def _center(points: Sequence[Point]) -> Point:
    return fmean(point[0] for point in points), fmean(point[1] for point in points)


def _depth(landmark: LandmarkLike) -> float | None:
    value = getattr(landmark, "z", None)
    return value if value is not None and isfinite(value) else None


def _face_geometry(
    pose: dict[int, Point], anchor: FaceAnchor, aspect_ratio: float, shoulder_width: float | None,
) -> _FaceGeometry | None:
    observed = [pose[i] for i in range(11) if i in pose]
    nose = pose.get(0, _center(observed) if observed else None)
    if anchor.nose is not None:
        center = anchor.nose[0], anchor.nose[1] / aspect_ratio
    else:
        center = nose
    if center is None:
        return None

    if anchor.width is not None:
        width = anchor.width
    elif 7 in pose and 8 in pose:
        width = dist(pose[7], pose[8])
    elif 2 in pose and 5 in pose:
        width = 2.1 * dist(pose[2], pose[5])
    else:
        width = 0.14 if shoulder_width is None else shoulder_width * 0.42
    width = max(0.02, width)
    shift_x, shift_y = (0.0, 0.0) if nose is None else (center[0] - nose[0], center[1] - nose[1])
    x, y = center

    def region(explicit: Point | None, indices: tuple[int, ...], offset: Point, y_adjustment: float = 0.0) -> Point:
        if explicit is not None:
            return explicit[0], explicit[1] / aspect_ratio
        landmarks = [pose[i] for i in indices if i in pose]
        if landmarks:
            px, py = _center(landmarks)
            return px + shift_x, py + shift_y + y_adjustment * width
        return x + offset[0] * width, y + offset[1] * width

    mouth = region(anchor.mouth, (9, 10), (0.0, 0.28))
    chin = (mouth[0], mouth[1] + 0.23 * width) if anchor.chin is None else (
        anchor.chin[0], anchor.chin[1] / aspect_ratio,
    )
    left_temple = region(anchor.left_temple, (7,), (0.50, -0.25), -0.25)
    right_temple = region(anchor.right_temple, (8,), (-0.50, -0.25), -0.25)
    crown = region(anchor.crown, (), (0.0, -0.70))
    cheeks = ((x - 0.30 * width, y + 0.14 * width), (x + 0.30 * width, y + 0.14 * width))
    return _FaceGeometry(center, width, (
        ("chin_rest", (chin,)),
        ("hair_touch", (left_temple, right_temple, crown)),
        ("face_touch", (center, mouth, *cheeks)),
    ))


def _touch_candidate(
    hand: Sequence[LandmarkLike], points: dict[int, Point], face: _FaceGeometry,
    pose_landmarks: Sequence[LandmarkLike], pose: dict[int, Point],
) -> tuple[float, FaceTouchType] | None:
    # 以 Pose 手腕为深度桥梁，Hand 的相对 z 与 Pose 的 z 原点不同。
    face_z = _depth(pose_landmarks[0]) if 0 in pose else None
    wrist_z = None
    if 0 in points and face_z is not None:
        wrists = [(dist(points[0], pose[i]), i) for i in (15, 16) if i in pose]
        if wrists:
            distance, index = min(wrists)
            if distance <= face.width * 0.75:
                wrist_z = _depth(pose_landmarks[index])
    hand_wrist_z = _depth(hand[0]) if hand else None
    best: tuple[float, FaceTouchType] | None = None
    for kind, targets in face.regions:
        indices = _PALM_INDICES if kind == "chin_rest" else _TIP_INDICES
        if kind == "face_touch":
            indices += _PALM_INDICES
        for index in indices:
            if index not in points:
                continue
            distance = min(dist(points[index], target) for target in targets) / face.width
            if wrist_z is not None and face_z is not None:
                finger_z = _depth(hand[index])
                offset = finger_z - hand_wrist_z if finger_z is not None and hand_wrist_z is not None else 0.0
                if abs(wrist_z + offset - face_z) > 0.95 * face.width:
                    continue
            if distance <= 0.35 and (best is None or distance < best[0]):
                best = distance, kind
    return best


class GesturePostureAnalyzer:
    """持续分析同一人的关键点，历史按真实帧时间更新。"""

    def __init__(
        self, *, sway_window_sec: float = 1.5, max_gap_sec: float = 0.5,
        min_confidence: float = 0.5, gesture_threshold: float = 0.2,
    ) -> None:
        if not all(isfinite(value) and value > 0 for value in (sway_window_sec, max_gap_sec)):
            raise ValueError("窗口和最大跟踪间隔须为有限正数")
        if not 0 <= min_confidence <= 1 or not 0 < gesture_threshold <= 1:
            raise ValueError("置信度须在 [0, 1] 内，手势阈值须在 (0, 1] 内")
        self.sway_window_sec = sway_window_sec
        self.max_gap_sec = max_gap_sec
        self.min_confidence = min_confidence
        self.gesture_threshold = gesture_threshold
        self._shoulder_history: deque[tuple[float, float]] = deque()
        self.reset()

    def reset(self) -> None:
        self._shoulder_history.clear()
        self._hands: list[_HandSample] = []
        self._reference: Point = (0.0, 0.0)
        self._reference_type = "frame"
        self._aspect_ratio: float | None = None
        self._last_timestamp: float | None = None

    def _points(self, landmarks: Sequence[LandmarkLike], aspect_ratio: float) -> dict[int, Point]:
        points: dict[int, Point] = {}
        for index, landmark in enumerate(landmarks):
            xy = _visible_xy(landmark, self.min_confidence)
            if xy is not None and 0 <= xy[0] <= 1 and 0 <= xy[1] <= 1:
                points[index] = xy[0], xy[1] / aspect_ratio
        return points

    def update(
        self, frame: BodyHandFrame, *, aspect_ratio: float = 1.0,
        face_anchor: FaceAnchor | Point | None = None, baseline_shoulder_y: float | None = None,
    ) -> GesturePostureMetrics:
        """直接消费检测引擎结果，aspect_ratio 为图像宽除以高。"""
        return self.analyze(
            frame.pose_landmarks, frame.hand_landmarks, timestamp_s=frame.timestamp_ms / 1000,
            aspect_ratio=aspect_ratio, face_anchor=face_anchor, baseline_shoulder_y=baseline_shoulder_y,
        )

    def analyze(
        self, pose_landmarks: Sequence[LandmarkLike] = (), hand_landmarks: Sequence[Sequence[LandmarkLike]] = (),
        *, timestamp_s: float | None = None, aspect_ratio: float = 1.0,
        face_anchor: FaceAnchor | Point | None = None, baseline_shoulder_y: float | None = None,
    ) -> GesturePostureMetrics:
        """处理合成点或 Tasks 关键点，外部锚点与肩高基线均可省略。"""
        now = monotonic() if timestamp_s is None else timestamp_s
        previous = self._last_timestamp
        if not isfinite(now) or (previous is not None and now <= previous):
            raise ValueError("时间戳须为严格递增的有限秒数")
        if not isfinite(aspect_ratio) or aspect_ratio <= 0:
            raise ValueError("图像宽高比须为有限正数")
        if baseline_shoulder_y is not None and not 0 <= baseline_shoulder_y <= 1:
            raise ValueError("肩高基线须在 [0, 1] 内")
        anchor = face_anchor if isinstance(face_anchor, FaceAnchor) else FaceAnchor(nose=face_anchor)
        for point in (anchor.nose, anchor.mouth, anchor.chin, anchor.left_temple, anchor.right_temple, anchor.crown):
            if point is not None and not all(0 <= coordinate <= 1 for coordinate in point):
                raise ValueError("面部锚点的坐标须在 [0, 1] 内")
        if anchor.width is not None and not 0 < anchor.width <= 1:
            raise ValueError("面部锚点宽度须在 (0, 1] 内")

        dt = 0.0 if previous is None else now - previous
        if dt > self.max_gap_sec or aspect_ratio != self._aspect_ratio:
            self.reset()
        pose = self._points(pose_landmarks, aspect_ratio)
        shoulder_center, shoulder_width, tilt, sway = self._shoulders(pose, now)
        shoulder_y = shoulder_center[1] * aspect_ratio if shoulder_center is not None else None
        slouch = shoulder_y - baseline_shoulder_y if shoulder_y is not None and baseline_shoulder_y is not None else None
        face = _face_geometry(pose, anchor, aspect_ratio, shoulder_width)

        best_touch: tuple[float, FaceTouchType] | None = None
        hands: list[_HandSample] = []
        for hand in hand_landmarks:
            points = self._points(hand, aspect_ratio)
            candidate = _touch_candidate(hand, points, face, pose_landmarks, pose) if face is not None else None
            if candidate is not None and (best_touch is None or candidate[0] < best_touch[0]):
                best_touch = candidate
            palm = [points[index] for index in _PALM_INDICES if index in points]
            if palm:
                hands.append(_HandSample(_center(palm), candidate is not None))

        reference, reference_type, scale = (0.0, 0.0), "frame", 0.25
        if shoulder_center is not None and shoulder_width is not None:
            reference, reference_type, scale = shoulder_center, "shoulders", shoulder_width
        elif face is not None:
            reference, reference_type, scale = face.center, "face", face.width * 2.2
        energy = self._gesture_energy(hands, reference, scale, dt) if reference_type == self._reference_type else 0.0
        self._hands, self._reference, self._reference_type = hands, reference, reference_type
        self._last_timestamp, self._aspect_ratio = now, aspect_ratio
        return GesturePostureMetrics(
            posture_tilt_deg=tilt, body_sway_score=sway, shoulder_slouch_delta=slouch,
            face_touch_detected=best_touch is not None, face_touch_type=best_touch[1] if best_touch else None,
            hand_gesture_active=energy >= self.gesture_threshold, hand_gesture_energy=energy, shoulder_y=shoulder_y,
        )

    def _shoulders(
        self, pose: dict[int, Point], now: float,
    ) -> tuple[Point | None, float | None, float | None, float | None]:
        if 11 not in pose or 12 not in pose or dist(pose[11], pose[12]) < 0.015:
            self._shoulder_history.clear()
            return None, None, None, None
        left, right = sorted((pose[11], pose[12]))
        center = _center((left, right))
        width = dist(left, right)
        tilt = degrees(atan2(right[1] - left[1], right[0] - left[0]))
        self._shoulder_history.append((now, center[0]))
        while self._shoulder_history[0][0] < now - self.sway_window_sec:
            self._shoulder_history.popleft()
        sway = min(1.0, pstdev(x for _, x in self._shoulder_history) / width)
        return center, width, tilt, sway

    def _gesture_energy(self, hands: Sequence[_HandSample], reference: Point, scale: float, dt: float) -> float:
        if not self._hands or not hands or dt <= 0:
            return 0.0
        pairs = sorted((dist(old.palm, new.palm), i, j) for i, old in enumerate(self._hands)
                       for j, new in enumerate(hands))
        used_old: set[int] = set()
        used_new: set[int] = set()
        energy = 0.0
        dx, dy = reference[0] - self._reference[0], reference[1] - self._reference[1]
        for distance, i, j in pairs:
            if distance > scale * 1.25 or i in used_old or j in used_new:
                continue
            used_old.add(i)
            used_new.add(j)
            old, new = self._hands[i], hands[j]
            if not old.contact and not new.contact:
                movement = dist((old.palm[0] + dx, old.palm[1] + dy), new.palm)
                energy = max(energy, min(1.0, movement / (2 * scale * dt)))
        return energy
