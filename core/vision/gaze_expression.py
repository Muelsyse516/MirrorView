"""头部三维姿态角解算、视线飘忽/低头念稿检测、微笑与皱眉紧张度指标及共用防抖配置。"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from math import atan2, degrees, hypot, isfinite
from statistics import pstdev
from time import monotonic
from typing import TYPE_CHECKING

import numpy as np

from .body_hand_engine import LandmarkLike, _visible_xy
from .face_engine import FaceFrame, Matrix4x4, extract_face_anchor
from .gesture_posture import FaceAnchor, Point
from .smoother import EMAFilter, HysteresisStateMachine, MultimodalMetricSmoother, OneEuroFilter

if TYPE_CHECKING:
    from .calibrator import FaceBaseline

# 关键点几何兜底索引
_IDX_NOSE_TIP = 1
_IDX_FOREHEAD = 10
_IDX_UPPER_LIP = 13
_IDX_LOWER_LIP = 14
_IDX_CHIN = 152
_IDX_RIGHT_EYE_OUTER = 33
_IDX_RIGHT_EYE_INNER = 133
_IDX_RIGHT_EYE_TOP = 159
_IDX_RIGHT_EYE_BOTTOM = 145
_IDX_LEFT_EYE_OUTER = 263
_IDX_LEFT_EYE_INNER = 362
_IDX_LEFT_EYE_TOP = 386
_IDX_LEFT_EYE_BOTTOM = 374
_IDX_RIGHT_MOUTH_CORNER = 61
_IDX_LEFT_MOUTH_CORNER = 291
_IDX_RIGHT_TEMPLE = 234
_IDX_LEFT_TEMPLE = 454
_IDX_RIGHT_IRIS = 468
_IDX_LEFT_IRIS = 473

_EDGE_MARGIN = 0.015


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def _bs(blendshapes: Mapping[str, float], name: str) -> float:
    raw = blendshapes.get(name, 0.0)
    return _clamp(float(raw)) if isfinite(raw) else 0.0


@dataclass(frozen=True, slots=True)
class HeadPose:
    """头部姿态角（度）：pitch 抬头为正/低头为负，yaw 向画面右转为正，roll 右侧下倾为正。"""

    pitch_deg: float
    yaw_deg: float
    roll_deg: float


@dataclass(frozen=True, slots=True)
class FaceMetrics:
    """成员 1 单帧输出指标。无人或遮挡缺测时连续数值字段为 None（序列化为 null）。"""

    face_detected: bool = False
    occluded: bool = False
    calibrated: bool = False
    head_pitch_deg: float | None = None
    head_yaw_deg: float | None = None
    head_roll_deg: float | None = None
    pitch_delta_deg: float | None = None
    yaw_delta_deg: float | None = None
    gaze_horizontal: float | None = None
    gaze_vertical: float | None = None
    eye_contact_score: float | None = None
    looking_down_score: float | None = None
    gaze_away_score: float | None = None
    looking_down: bool = False
    gaze_away: bool = False
    smile_score: float | None = None
    frown_tension_score: float | None = None
    blink_score: float | None = None
    face_scale: float | None = None
    face_anchor: FaceAnchor | None = None

    def to_payload(self) -> dict[str, float | bool | dict[str, object] | None]:
        """转为成员 3 WebSocket 推送与成员 4 按题聚合直接可用的 JSON 字典。"""
        data = asdict(self)
        return data


def solve_head_pose_from_matrix(matrix: Matrix4x4 | Sequence[Sequence[float]] | None) -> HeadPose | None:
    """从 MediaPipe 4x4 面部变换矩阵解算尺度无关的 Pitch / Yaw / Roll（度）。"""
    if matrix is None:
        return None
    arr = np.asarray(matrix, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None

    rot = arr[:3, :3].copy()
    norms = np.linalg.norm(rot, axis=0)
    if np.any(norms < 1e-6):
        return None
    rot /= norms

    forward = rot[:, 2]
    if forward[2] < 0:
        forward = -forward

    pitch = degrees(atan2(float(forward[1]), hypot(float(forward[0]), float(forward[2]))))
    yaw = degrees(atan2(float(forward[0]), float(forward[2])))
    roll = degrees(atan2(float(-rot[1, 0]), float(rot[1, 1])))
    return HeadPose(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)


def _solve_head_pose_from_landmarks(
    points: Mapping[int, Point],
) -> HeadPose | None:
    """当未提供 4x4 变换矩阵时，由关键面部几何比例估算 Pitch / Yaw / Roll。"""
    required = (_IDX_NOSE_TIP, _IDX_FOREHEAD, _IDX_CHIN, _IDX_RIGHT_TEMPLE, _IDX_LEFT_TEMPLE)
    if not all(idx in points for idx in required):
        return None

    nose = points[_IDX_NOSE_TIP]
    forehead = points[_IDX_FOREHEAD]
    chin = points[_IDX_CHIN]
    right_t = points[_IDX_RIGHT_TEMPLE]
    left_t = points[_IDX_LEFT_TEMPLE]

    face_h = hypot(chin[0] - forehead[0], chin[1] - forehead[1])
    face_w = hypot(left_t[0] - right_t[0], left_t[1] - right_t[1])
    if face_h < 0.02 or face_w < 0.02:
        return None

    mid_y = (forehead[1] + chin[1]) * 0.5
    # 图像坐标系 y 向下：低头时鼻尖相对额-颏中点下移，对应负 pitch
    pitch = _clamp((mid_y - nose[1]) / (face_h * 0.35), -1.5, 1.5) * 45.0

    mid_x = (right_t[0] + left_t[0]) * 0.5
    yaw = _clamp((nose[0] - mid_x) / (face_w * 0.42), -1.5, 1.5) * 55.0

    if _IDX_RIGHT_EYE_OUTER in points and _IDX_LEFT_EYE_OUTER in points:
        left_img, right_img = sorted(
            (points[_IDX_RIGHT_EYE_OUTER], points[_IDX_LEFT_EYE_OUTER]),
            key=lambda p: p[0],
        )
    else:
        left_img, right_img = sorted((right_t, left_t), key=lambda p: p[0])
    roll = degrees(atan2(right_img[1] - left_img[1], max(1e-6, right_img[0] - left_img[0])))
    return HeadPose(pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll)


def _estimate_gaze_from_iris(points: Mapping[int, Point]) -> tuple[float, float] | None:
    """当 Blendshapes 不可用时，由虹膜中心在眼眶内的归一化偏移估算视线方向。"""
    h_offsets: list[float] = []
    v_offsets: list[float] = []
    eye_specs = (
        (_IDX_RIGHT_IRIS, _IDX_RIGHT_EYE_OUTER, _IDX_RIGHT_EYE_INNER, _IDX_RIGHT_EYE_TOP, _IDX_RIGHT_EYE_BOTTOM),
        (_IDX_LEFT_IRIS, _IDX_LEFT_EYE_INNER, _IDX_LEFT_EYE_OUTER, _IDX_LEFT_EYE_TOP, _IDX_LEFT_EYE_BOTTOM),
    )
    for iris_idx, left_idx, right_idx, top_idx, bottom_idx in eye_specs:
        if iris_idx in points and left_idx in points and right_idx in points:
            iris = points[iris_idx]
            p_left, p_right = sorted((points[left_idx], points[right_idx]), key=lambda p: p[0])
            span_x = p_right[0] - p_left[0]
            if span_x > 1e-4:
                ratio_x = (iris[0] - (p_left[0] + p_right[0]) * 0.5) / (span_x * 0.5)
                h_offsets.append(_clamp(ratio_x, -1.0, 1.0))
        if iris_idx in points and top_idx in points and bottom_idx in points:
            iris = points[iris_idx]
            p_top, p_bottom = sorted((points[top_idx], points[bottom_idx]), key=lambda p: p[1])
            span_y = p_bottom[1] - p_top[1]
            if span_y > 1e-4:
                # y 向下增大，故中心偏下代表视线向下（负值）
                ratio_y = ((p_top[1] + p_bottom[1]) * 0.5 - iris[1]) / (span_y * 0.5)
                v_offsets.append(_clamp(ratio_y, -1.0, 1.0))
    if not h_offsets and not v_offsets:
        return None
    gh = sum(h_offsets) / len(h_offsets) if h_offsets else 0.0
    gv = sum(v_offsets) / len(v_offsets) if v_offsets else 0.0
    return gh, gv


def create_face_smoother(
    *,
    looking_down_enter_sec: float = 0.35,
    looking_down_exit_sec: float = 0.25,
    gaze_away_enter_sec: float = 0.45,
    gaze_away_exit_sec: float = 0.25,
    cooldown_sec: float = 0.20,
) -> MultimodalMetricSmoother:
    """创建复用成员 2 滤波与迟滞防抖基础设施的面部指标平滑器。"""
    return MultimodalMetricSmoother(
        filters={
            "head_pitch_deg": OneEuroFilter(min_cutoff=1.2, beta=0.15),
            "head_yaw_deg": OneEuroFilter(min_cutoff=1.2, beta=0.15),
            "head_roll_deg": OneEuroFilter(min_cutoff=1.2, beta=0.10),
            "pitch_delta_deg": OneEuroFilter(min_cutoff=1.2, beta=0.15),
            "yaw_delta_deg": OneEuroFilter(min_cutoff=1.2, beta=0.15),
            "gaze_horizontal": EMAFilter(alpha=0.35),
            "gaze_vertical": EMAFilter(alpha=0.35),
            "eye_contact_score": EMAFilter(alpha=0.30),
            "smile_score": EMAFilter(alpha=0.30),
            "frown_tension_score": EMAFilter(alpha=0.30),
            "looking_down": EMAFilter(alpha=0.40),
            "gaze_away": EMAFilter(alpha=0.35),
        },
        states={
            "looking_down": HysteresisStateMachine(
                enter_threshold=0.60,
                exit_threshold=0.38,
                enter_duration_sec=looking_down_enter_sec,
                exit_duration_sec=looking_down_exit_sec,
                cooldown_sec=cooldown_sec,
            ),
            "gaze_away": HysteresisStateMachine(
                enter_threshold=0.60,
                exit_threshold=0.38,
                enter_duration_sec=gaze_away_enter_sec,
                exit_duration_sec=gaze_away_exit_sec,
                cooldown_sec=cooldown_sec,
            ),
        },
    )


class GazeExpressionAnalyzer:
    """解算头部姿态、低头念稿、视线飘忽与微表情指标，内置无人/遮挡兜底。"""

    def __init__(
        self,
        *,
        down_pitch_threshold_deg: float = 12.0,
        down_gaze_threshold: float = 0.32,
        away_yaw_threshold_deg: float = 16.0,
        away_gaze_threshold: float = 0.36,
        wander_window_sec: float = 1.5,
        max_gap_sec: float = 0.5,
        min_confidence: float = 0.5,
        min_face_scale: float = 0.04,
    ) -> None:
        if any(
            not isfinite(v) or v <= 0
            for v in (
                down_pitch_threshold_deg,
                down_gaze_threshold,
                away_yaw_threshold_deg,
                away_gaze_threshold,
                wander_window_sec,
                max_gap_sec,
                min_face_scale,
            )
        ):
            raise ValueError("角度、视线阈值和窗口参数须为有限正数")
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("置信度须在 [0, 1] 内")

        self.down_pitch_threshold_deg = down_pitch_threshold_deg
        self.down_gaze_threshold = down_gaze_threshold
        self.away_yaw_threshold_deg = away_yaw_threshold_deg
        self.away_gaze_threshold = away_gaze_threshold
        self.wander_window_sec = wander_window_sec
        self.max_gap_sec = max_gap_sec
        self.min_confidence = min_confidence
        self.min_face_scale = min_face_scale
        self._gaze_history: deque[tuple[float, float, float]] = deque()
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        self._gaze_history.clear()
        self._last_timestamp = None

    def update(
        self,
        frame: FaceFrame,
        *,
        aspect_ratio: float = 1.0,
        baseline: FaceBaseline | None = None,
        smoother: MultimodalMetricSmoother | None = None,
    ) -> FaceMetrics:
        """消费 FaceEngine.detect 输出的 FaceFrame，可选接入个人基线与防抖器。"""
        return self.analyze(
            frame.face_landmarks,
            blendshapes=frame.blendshape_map(),
            transformation_matrix=frame.transformation_matrix,
            timestamp_s=frame.timestamp_ms / 1000.0,
            aspect_ratio=aspect_ratio,
            baseline=baseline,
            smoother=smoother,
        )

    def analyze(
        self,
        face_landmarks: Sequence[LandmarkLike] = (),
        *,
        blendshapes: Mapping[str, float] | None = None,
        transformation_matrix: Matrix4x4 | Sequence[Sequence[float]] | None = None,
        timestamp_s: float | None = None,
        aspect_ratio: float = 1.0,
        baseline: FaceBaseline | None = None,
        smoother: MultimodalMetricSmoother | None = None,
    ) -> FaceMetrics:
        """支持合成输入与真实检测结果的统一指标计算入口。"""
        now = monotonic() if timestamp_s is None else timestamp_s
        previous = self._last_timestamp
        if not isfinite(now) or (previous is not None and now <= previous):
            raise ValueError("时间戳须为严格递增的有限秒数")
        if not isfinite(aspect_ratio) or aspect_ratio <= 0:
            raise ValueError("图像宽高比须为有限正数")

        if previous is not None and now - previous > self.max_gap_sec:
            self._gaze_history.clear()
        self._last_timestamp = now

        calibrated = baseline is not None
        if not face_landmarks:
            self._gaze_history.clear()
            self._flush_missing_smoother(smoother, now)
            return FaceMetrics(face_detected=False, occluded=False, calibrated=calibrated)

        raw_points, aspect_points, border_clipped = self._collect_points(face_landmarks, aspect_ratio)
        core_indices = (_IDX_NOSE_TIP, _IDX_FOREHEAD, _IDX_CHIN, _IDX_RIGHT_TEMPLE, _IDX_LEFT_TEMPLE)
        if not all(idx in aspect_points for idx in core_indices) or border_clipped:
            self._gaze_history.clear()
            self._flush_missing_smoother(smoother, now)
            return FaceMetrics(face_detected=True, occluded=True, calibrated=calibrated)

        right_raw, left_raw = raw_points[_IDX_RIGHT_TEMPLE], raw_points[_IDX_LEFT_TEMPLE]
        face_scale = hypot(left_raw[0] - right_raw[0], left_raw[1] - right_raw[1])
        if not (self.min_face_scale <= face_scale <= 1.0):
            self._gaze_history.clear()
            self._flush_missing_smoother(smoother, now)
            return FaceMetrics(face_detected=True, occluded=True, calibrated=calibrated)

        pose = solve_head_pose_from_matrix(transformation_matrix) or _solve_head_pose_from_landmarks(aspect_points)
        if pose is None:
            self._gaze_history.clear()
            self._flush_missing_smoother(smoother, now)
            return FaceMetrics(face_detected=True, occluded=True, calibrated=calibrated)

        bs = blendshapes or {}
        gaze_h, gaze_v = self._compute_gaze(bs, aspect_points)
        smile = self._compute_smile(bs, aspect_points, face_scale)
        frown = self._compute_frown_tension(bs)
        blink = self._compute_blink(bs, aspect_points)

        base_pitch = baseline.pitch_deg if baseline is not None else 0.0
        base_yaw = baseline.yaw_deg if baseline is not None else 0.0
        base_gh = baseline.gaze_horizontal if baseline is not None else 0.0
        base_gv = baseline.gaze_vertical if baseline is not None else 0.0

        pitch_delta = pose.pitch_deg - base_pitch
        yaw_delta = pose.yaw_deg - base_yaw
        gh_delta = gaze_h - base_gh
        gv_delta = gaze_v - base_gv

        # 记录滑动窗口内的水平/垂直复合视线轨迹，衡量眼神游离抖动
        combined_h = yaw_delta / self.away_yaw_threshold_deg + gh_delta / self.away_gaze_threshold
        combined_v = pitch_delta / self.down_pitch_threshold_deg + gv_delta / self.down_gaze_threshold
        self._gaze_history.append((now, combined_h, combined_v))
        while self._gaze_history and self._gaze_history[0][0] < now - self.wander_window_sec:
            self._gaze_history.popleft()
        wander_bonus = 0.0
        if len(self._gaze_history) >= 4:
            std_h = pstdev(item[1] for item in self._gaze_history)
            wander_bonus = _clamp((std_h - 0.35) * 0.6, 0.0, 0.35)

        # 1) 低头念稿分数 [0, 1]：头部下俯（pitch_delta < 0）或眼球下视（gv_delta < 0）
        down_head_ratio = max(0.0, -pitch_delta) / self.down_pitch_threshold_deg
        down_eye_ratio = max(0.0, -gv_delta) / self.down_gaze_threshold
        looking_down_score = _clamp(0.62 * down_head_ratio + 0.48 * down_eye_ratio)

        # 2) 视线飘忽分数 [0, 1]：左右偏转、向上看天花板或短期高频左右游离（眨眼瞬间抑制眼球假偏移）
        eye_weight = 0.15 if blink >= 0.60 else 0.55
        horiz_ratio = 0.55 * (abs(yaw_delta) / self.away_yaw_threshold_deg) + eye_weight * (
            abs(gh_delta) / self.away_gaze_threshold
        )
        up_ratio = 0.45 * (max(0.0, pitch_delta) / (self.down_pitch_threshold_deg * 1.25)) + eye_weight * (
            max(0.0, gv_delta) / self.away_gaze_threshold
        )
        gaze_away_score = _clamp(max(horiz_ratio, up_ratio) + wander_bonus)

        # 3) 综合眼神接触得分 [0, 1]
        deflection = max(looking_down_score, gaze_away_score)
        eye_contact_score = _clamp(1.0 - 0.85 * deflection)

        looking_down_flag = looking_down_score >= 0.60
        gaze_away_flag = gaze_away_score >= 0.60

        head_pitch = pose.pitch_deg
        head_yaw = pose.yaw_deg
        head_roll = pose.roll_deg

        if smoother is not None:
            smoothed = smoother.update(
                {
                    "head_pitch_deg": head_pitch,
                    "head_yaw_deg": head_yaw,
                    "head_roll_deg": head_roll,
                    "pitch_delta_deg": pitch_delta,
                    "yaw_delta_deg": yaw_delta,
                    "gaze_horizontal": gaze_h,
                    "gaze_vertical": gaze_v,
                    "eye_contact_score": eye_contact_score,
                    "smile_score": smile,
                    "frown_tension_score": frown,
                    "looking_down": looking_down_score,
                    "gaze_away": gaze_away_score,
                },
                now,
            )
            head_pitch = float(smoothed["head_pitch_deg"])  # type: ignore[arg-type]
            head_yaw = float(smoothed["head_yaw_deg"])  # type: ignore[arg-type]
            head_roll = float(smoothed["head_roll_deg"])  # type: ignore[arg-type]
            pitch_delta = float(smoothed["pitch_delta_deg"])  # type: ignore[arg-type]
            yaw_delta = float(smoothed["yaw_delta_deg"])  # type: ignore[arg-type]
            gaze_h = float(smoothed["gaze_horizontal"])  # type: ignore[arg-type]
            gaze_v = float(smoothed["gaze_vertical"])  # type: ignore[arg-type]
            eye_contact_score = _clamp(float(smoothed["eye_contact_score"]))  # type: ignore[arg-type]
            smile = _clamp(float(smoothed["smile_score"]))  # type: ignore[arg-type]
            frown = _clamp(float(smoothed["frown_tension_score"]))  # type: ignore[arg-type]
            looking_down_flag = bool(smoothed["looking_down"])
            gaze_away_flag = bool(smoothed["gaze_away"])

        anchor = extract_face_anchor(face_landmarks, min_confidence=self.min_confidence)
        return FaceMetrics(
            face_detected=True,
            occluded=False,
            calibrated=calibrated,
            head_pitch_deg=head_pitch,
            head_yaw_deg=head_yaw,
            head_roll_deg=head_roll,
            pitch_delta_deg=pitch_delta,
            yaw_delta_deg=yaw_delta,
            gaze_horizontal=gaze_h,
            gaze_vertical=gaze_v,
            eye_contact_score=eye_contact_score,
            looking_down_score=looking_down_score,
            gaze_away_score=gaze_away_score,
            looking_down=looking_down_flag,
            gaze_away=gaze_away_flag,
            smile_score=smile,
            frown_tension_score=frown,
            blink_score=blink,
            face_scale=face_scale,
            face_anchor=anchor,
        )

    @staticmethod
    def _flush_missing_smoother(smoother: MultimodalMetricSmoother | None, now: float) -> None:
        if smoother is None:
            return
        smoother.update(
            {
                "head_pitch_deg": None,
                "head_yaw_deg": None,
                "head_roll_deg": None,
                "pitch_delta_deg": None,
                "yaw_delta_deg": None,
                "gaze_horizontal": None,
                "gaze_vertical": None,
                "eye_contact_score": None,
                "smile_score": None,
                "frown_tension_score": None,
                "looking_down": None,
                "gaze_away": None,
            },
            now,
        )

    def _collect_points(
        self,
        landmarks: Sequence[LandmarkLike],
        aspect_ratio: float,
    ) -> tuple[dict[int, Point], dict[int, Point], bool]:
        raw_points: dict[int, Point] = {}
        aspect_points: dict[int, Point] = {}
        core_check = (_IDX_NOSE_TIP, _IDX_FOREHEAD, _IDX_CHIN, _IDX_RIGHT_TEMPLE, _IDX_LEFT_TEMPLE)
        border_clipped = False
        for index, lm in enumerate(landmarks):
            xy = _visible_xy(lm, self.min_confidence)
            if xy is None:
                continue
            x, y = xy
            if index in core_check and (
                x < _EDGE_MARGIN or x > 1.0 - _EDGE_MARGIN or y < _EDGE_MARGIN or y > 1.0 - _EDGE_MARGIN
            ):
                border_clipped = True
            if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
                raw_points[index] = (x, y)
                aspect_points[index] = (x, y / aspect_ratio)
        return raw_points, aspect_points, border_clipped

    @staticmethod
    def _compute_gaze(bs: Mapping[str, float], points: Mapping[int, Point]) -> tuple[float, float]:
        gaze_keys = (
            "eyeLookOutLeft", "eyeLookInLeft", "eyeLookOutRight", "eyeLookInRight",
            "eyeLookUpLeft", "eyeLookUpRight", "eyeLookDownLeft", "eyeLookDownRight",
        )
        if any(k in bs for k in gaze_keys):
            look_pos_x = 0.5 * (_bs(bs, "eyeLookOutLeft") + _bs(bs, "eyeLookInRight"))
            look_neg_x = 0.5 * (_bs(bs, "eyeLookOutRight") + _bs(bs, "eyeLookInLeft"))
            look_up = 0.5 * (_bs(bs, "eyeLookUpLeft") + _bs(bs, "eyeLookUpRight"))
            look_down = 0.5 * (_bs(bs, "eyeLookDownLeft") + _bs(bs, "eyeLookDownRight"))
            return _clamp(look_pos_x - look_neg_x, -1.0, 1.0), _clamp(look_up - look_down, -1.0, 1.0)
        iris_gaze = _estimate_gaze_from_iris(points)
        return iris_gaze if iris_gaze is not None else (0.0, 0.0)

    @staticmethod
    def _compute_smile(bs: Mapping[str, float], points: Mapping[int, Point], face_scale: float) -> float:
        if "mouthSmileLeft" in bs or "mouthSmileRight" in bs:
            mouth_smile = 0.5 * (_bs(bs, "mouthSmileLeft") + _bs(bs, "mouthSmileRight"))
            cheek = 0.5 * (_bs(bs, "cheekSquintLeft") + _bs(bs, "cheekSquintRight"))
            return _clamp(0.85 * mouth_smile + 0.15 * cheek)
        if all(i in points for i in (_IDX_RIGHT_MOUTH_CORNER, _IDX_LEFT_MOUTH_CORNER, _IDX_UPPER_LIP, _IDX_LOWER_LIP)):
            c_left = points[_IDX_LEFT_MOUTH_CORNER]
            c_right = points[_IDX_RIGHT_MOUTH_CORNER]
            lip_mid_y = 0.5 * (points[_IDX_UPPER_LIP][1] + points[_IDX_LOWER_LIP][1])
            corner_y = 0.5 * (c_left[1] + c_right[1])
            mouth_w = hypot(c_left[0] - c_right[0], c_left[1] - c_right[1])
            lift = (lip_mid_y - corner_y) / max(1e-4, face_scale)
            width_ratio = mouth_w / max(1e-4, face_scale)
            return _clamp(lift * 4.0 + max(0.0, width_ratio - 0.34) * 2.5)
        return 0.0

    @staticmethod
    def _compute_frown_tension(bs: Mapping[str, float]) -> float:
        brow_down = 0.5 * (_bs(bs, "browDownLeft") + _bs(bs, "browDownRight"))
        brow_inner = _bs(bs, "browInnerUp")
        mouth_press = 0.5 * (_bs(bs, "mouthPressLeft") + _bs(bs, "mouthPressRight"))
        mouth_stretch = 0.5 * (_bs(bs, "mouthStretchLeft") + _bs(bs, "mouthStretchRight"))
        return _clamp(0.55 * brow_down + 0.20 * brow_inner + 0.15 * mouth_press + 0.10 * mouth_stretch)

    @staticmethod
    def _compute_blink(bs: Mapping[str, float], points: Mapping[int, Point]) -> float:
        if "eyeBlinkLeft" in bs or "eyeBlinkRight" in bs:
            return _clamp(0.5 * (_bs(bs, "eyeBlinkLeft") + _bs(bs, "eyeBlinkRight")))
        ratios: list[float] = []
        for outer_i, inner_i, top_i, bot_i in (
            (_IDX_RIGHT_EYE_OUTER, _IDX_RIGHT_EYE_INNER, _IDX_RIGHT_EYE_TOP, _IDX_RIGHT_EYE_BOTTOM),
            (_IDX_LEFT_EYE_OUTER, _IDX_LEFT_EYE_INNER, _IDX_LEFT_EYE_TOP, _IDX_LEFT_EYE_BOTTOM),
        ):
            if all(i in points for i in (outer_i, inner_i, top_i, bot_i)):
                w = hypot(points[outer_i][0] - points[inner_i][0], points[outer_i][1] - points[inner_i][1])
                h = hypot(points[top_i][0] - points[bot_i][0], points[top_i][1] - points[bot_i][1])
                if w > 1e-4:
                    ear = h / w
                    ratios.append(_clamp((0.26 - ear) / 0.18))
        return sum(ratios) / len(ratios) if ratios else 0.0
