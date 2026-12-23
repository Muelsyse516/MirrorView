"""MediaPipe Tasks 视频检测及 OpenCV 骨架绘制。"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from time import monotonic_ns
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "assets" / "models"
_MODEL_FILES = {
    "pose_landmarker_lite.task": (
        "https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite"
        "/resolve/main/pose_landmarker_lite.task"
    ),
    "hand_landmarker.task": (
        "https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full"
        "/resolve/main/hand_landmarker.task"
    ),
}

_POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)
_HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

BgrFrame = NDArray[np.uint8]


class LandmarkLike(Protocol):
    """接收本模块和 MediaPipe Tasks 的归一化图像点。"""

    @property
    def x(self) -> float | None: ...

    @property
    def y(self) -> float | None: ...


@dataclass(frozen=True, slots=True)
class Landmark:
    """x、y 分别按图像宽、高归一化，z 保留模型原有深度坐标。"""

    x: float | None
    y: float | None
    z: float | None = None
    visibility: float | None = None
    presence: float | None = None


@dataclass(frozen=True, slots=True)
class BodyHandFrame:
    """单帧检测结果，未检出时相应关键点序列为空。"""

    timestamp_ms: int
    pose_landmarks: tuple[Landmark, ...] = ()
    hand_landmarks: tuple[tuple[Landmark, ...], ...] = ()
    handedness: tuple[str | None, ...] = ()


class MissingModelError(FileNotFoundError):
    """模型文件缺失，异常消息含下载链接与本地路径。"""


def _copy_landmark(point: LandmarkLike) -> Landmark:
    return Landmark(
        point.x, point.y, getattr(point, "z", None),
        getattr(point, "visibility", None), getattr(point, "presence", None),
    )


def _visible_xy(point: LandmarkLike, min_confidence: float) -> tuple[float, float] | None:
    x, y = point.x, point.y
    if x is None or y is None or not (isfinite(x) and isfinite(y)):
        return None
    for attribute in ("visibility", "presence"):
        confidence = getattr(point, attribute, None)
        if confidence is not None and (not isfinite(confidence) or confidence < min_confidence):
            return None
    return x, y


def _validate_bgr(frame: BgrFrame) -> None:
    if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise ValueError("图像须为非空的 uint8 BGR 数组，形状为 (高, 宽, 3)")


class BodyHandEngine:
    """同步运行两个 VIDEO 任务，每个连续视频流使用一个实例。"""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        model_dir = Path(model_dir).resolve()
        missing = [f"  {model_dir / name}\n  下载：{url}" for name, url in _MODEL_FILES.items()
                   if not (model_dir / name).is_file()]
        if missing:
            raise MissingModelError("缺少 MediaPipe 模型，请下载并放到以下位置：\n" + "\n".join(missing))

        import mediapipe as mp

        vision = mp.tasks.vision
        self._mp = mp
        self._last_timestamp_ms: int | None = None
        self._closed = False
        with ExitStack() as stack:
            self._pose = stack.enter_context(vision.PoseLandmarker.create_from_options(
                vision.PoseLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(model_dir / "pose_landmarker_lite.task"),
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                ),
            ))
            self._hands = stack.enter_context(vision.HandLandmarker.create_from_options(
                vision.HandLandmarkerOptions(
                    base_options=mp.tasks.BaseOptions(
                        model_asset_path=str(model_dir / "hand_landmarker.task"),
                    ),
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=2,
                ),
            ))
            self._resources = stack.pop_all()

    def detect(self, frame: BgrFrame, timestamp_ms: int | None = None) -> BodyHandFrame:
        """分析一帧 BGR 图像。显式时间戳须严格递增，单位为毫秒。"""
        import cv2

        if self._closed:
            raise RuntimeError("检测引擎已关闭")
        _validate_bgr(frame)
        last = self._last_timestamp_ms
        if timestamp_ms is None:
            timestamp_ms = monotonic_ns() // 1_000_000
            if last is not None:
                timestamp_ms = max(timestamp_ms, last + 1)
        if not isinstance(timestamp_ms, int) or timestamp_ms < 0 or (last is not None and timestamp_ms <= last):
            raise ValueError("视频时间戳须为严格递增的非负毫秒整数")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._last_timestamp_ms = timestamp_ms
        pose = self._pose.detect_for_video(image, timestamp_ms)
        hands = self._hands.detect_for_video(image, timestamp_ms)
        return BodyHandFrame(
            timestamp_ms=timestamp_ms,
            pose_landmarks=tuple(map(_copy_landmark, pose.pose_landmarks[0])) if pose.pose_landmarks else (),
            hand_landmarks=tuple(tuple(map(_copy_landmark, hand)) for hand in hands.hand_landmarks),
            handedness=tuple(
                hands.handedness[i][0].category_name
                if i < len(hands.handedness) and hands.handedness[i] else None
                for i in range(len(hands.hand_landmarks))
            ),
        )

    def close(self) -> None:
        """释放两个 MediaPipe 任务。"""
        if not self._closed:
            self._closed = True
            self._resources.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _draw_skeleton(
    frame: BgrFrame,
    landmarks: Sequence[LandmarkLike],
    connections: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    min_confidence: float,
) -> None:
    import cv2

    height, width = frame.shape[:2]
    pixels: dict[int, tuple[int, int]] = {}
    for index, landmark in enumerate(landmarks):
        xy = _visible_xy(landmark, min_confidence)
        if xy is not None and 0 <= xy[0] <= 1 and 0 <= xy[1] <= 1:
            pixels[index] = round(xy[0] * (width - 1)), round(xy[1] * (height - 1))
    for start, end in connections:
        if start in pixels and end in pixels:
            cv2.line(frame, pixels[start], pixels[end], color, 2, cv2.LINE_AA)
    for pixel in pixels.values():
        cv2.circle(frame, pixel, 3, color, -1, cv2.LINE_AA)


def draw_overlay(frame: BgrFrame, result: BodyHandFrame, *, min_confidence: float = 0.5) -> BgrFrame:
    """返回带骨架的图像副本，跳过低置信度及画面外的点。"""
    _validate_bgr(frame)
    overlay = frame.copy()
    _draw_skeleton(overlay, result.pose_landmarks, _POSE_CONNECTIONS, (90, 210, 90), min_confidence)
    for hand in result.hand_landmarks:
        _draw_skeleton(overlay, hand, _HAND_CONNECTIONS, (0, 190, 255), min_confidence)
    return overlay
