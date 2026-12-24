"""MediaPipe Face Landmarker 视频检测、面部锚点提取与轻量轮廓绘制。"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite
from pathlib import Path
from time import monotonic_ns
from typing import Self

import numpy as np

from .body_hand_engine import (
    BgrFrame,
    DEFAULT_MODEL_DIR,
    Landmark,
    LandmarkLike,
    MissingModelError,
    _copy_landmark,
    _validate_bgr,
    _visible_xy,
)
from .gesture_posture import FaceAnchor, Point

FACE_MODEL_NAME = "face_landmarker.task"
FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# MediaPipe Face Mesh 关键几何索引（兼容 468 点与含虹膜的 478 点输出）
_IDX_NOSE_TIP = 1
_IDX_NOSE_FALLBACK = 4
_IDX_FOREHEAD = 10
_IDX_UPPER_LIP = 13
_IDX_LOWER_LIP = 14
_IDX_CHIN = 152
_IDX_RIGHT_TEMPLE = 234
_IDX_LEFT_TEMPLE = 454
_IDX_LEFT_IRIS_CENTER = 473
_IDX_RIGHT_IRIS_CENTER = 468

# 轻量面部轮廓连线（脸型外轮廓 + 双眼 + 双唇），避免 468 点全量网格遮挡表情
_FACE_OVAL_CONNECTIONS = (
    (10, 338), (338, 297), (297, 332), (332, 284), (284, 251), (251, 389),
    (389, 356), (356, 454), (454, 323), (323, 361), (361, 288), (288, 397),
    (397, 365), (365, 379), (379, 378), (378, 400), (400, 377), (377, 152),
    (152, 148), (148, 176), (176, 149), (149, 150), (150, 136), (136, 172),
    (172, 58), (58, 132), (132, 93), (93, 234), (234, 127), (127, 162),
    (162, 21), (21, 54), (54, 103), (103, 67), (67, 109), (109, 10),
)
_EYE_CONNECTIONS = (
    (33, 160), (160, 158), (158, 133), (133, 153), (153, 144), (144, 33),
    (263, 387), (387, 385), (385, 362), (362, 380), (380, 373), (373, 263),
)
_LIP_CONNECTIONS = (
    (61, 185), (185, 40), (40, 39), (39, 37), (37, 0), (0, 267),
    (267, 269), (269, 270), (270, 409), (409, 291),
    (61, 146), (146, 91), (91, 181), (181, 84), (84, 17), (17, 314),
    (314, 405), (405, 321), (321, 375), (375, 291),
)

Matrix4x4 = tuple[
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
    tuple[float, float, float, float],
]


@dataclass(frozen=True, slots=True)
class FaceFrame:
    """单帧面部检测结果，未检出人脸时关键点序列与系数为空。"""

    timestamp_ms: int
    face_landmarks: tuple[Landmark, ...] = ()
    blendshapes: tuple[tuple[str, float], ...] = ()
    transformation_matrix: Matrix4x4 | None = None

    @property
    def face_detected(self) -> bool:
        return len(self.face_landmarks) > 0

    def blendshape_map(self) -> dict[str, float]:
        """返回 Blendshape 名称到 [0, 1] 分数的字典副本。"""
        return dict(self.blendshapes)


def _copy_matrix(raw_matrix: object) -> Matrix4x4 | None:
    if raw_matrix is None:
        return None
    arr = np.asarray(raw_matrix, dtype=float)
    if arr.shape != (4, 4) or not np.all(np.isfinite(arr)):
        return None
    rows = tuple(tuple(float(arr[r, c]) for c in range(4)) for r in range(4))
    return rows  # type: ignore[return-value]


def _in_unit_box(point: Point | None) -> Point | None:
    if point is None:
        return None
    x, y = point
    if 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0:
        return x, y
    return None


def _landmark_point(
    landmarks: Sequence[LandmarkLike],
    index: int,
    min_confidence: float,
) -> Point | None:
    if index >= len(landmarks):
        return None
    return _in_unit_box(_visible_xy(landmarks[index], min_confidence))


def extract_face_anchor(
    face_landmarks: Sequence[LandmarkLike],
    *,
    min_confidence: float = 0.5,
) -> FaceAnchor | None:
    """从面部关键点构建成员 2 可直接消费的 FaceAnchor，画面外坐标自动置 None。"""
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("置信度须在 [0, 1] 内")
    if not face_landmarks:
        return None

    nose = _landmark_point(face_landmarks, _IDX_NOSE_TIP, min_confidence)
    if nose is None:
        nose = _landmark_point(face_landmarks, _IDX_NOSE_FALLBACK, min_confidence)

    upper_lip = _landmark_point(face_landmarks, _IDX_UPPER_LIP, min_confidence)
    lower_lip = _landmark_point(face_landmarks, _IDX_LOWER_LIP, min_confidence)
    if upper_lip is not None and lower_lip is not None:
        mouth: Point | None = ((upper_lip[0] + lower_lip[0]) / 2.0, (upper_lip[1] + lower_lip[1]) / 2.0)
    else:
        mouth = upper_lip or lower_lip

    chin = _landmark_point(face_landmarks, _IDX_CHIN, min_confidence)
    left_temple = _landmark_point(face_landmarks, _IDX_LEFT_TEMPLE, min_confidence)
    right_temple = _landmark_point(face_landmarks, _IDX_RIGHT_TEMPLE, min_confidence)
    crown = _landmark_point(face_landmarks, _IDX_FOREHEAD, min_confidence)

    width: float | None = None
    if left_temple is not None and right_temple is not None:
        span = hypot(left_temple[0] - right_temple[0], left_temple[1] - right_temple[1])
        if 0.01 < span <= 1.0:
            width = span

    if all(item is None for item in (nose, mouth, chin, left_temple, right_temple, crown, width)):
        return None

    return FaceAnchor(
        nose=nose,
        mouth=mouth,
        chin=chin,
        left_temple=left_temple,
        right_temple=right_temple,
        crown=crown,
        width=width,
    )


class FaceEngine:
    """运行 MediaPipe FaceLandmarker VIDEO 任务（468/478 点 + 52 维 Blendshapes + 旋转矩阵）。"""

    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR) -> None:
        model_dir = Path(model_dir).resolve()
        model_path = model_dir / FACE_MODEL_NAME
        if not model_path.is_file():
            raise MissingModelError(
                f"缺少 MediaPipe 面部模型，请下载并放到以下位置：\n  {model_path}\n  下载：{FACE_MODEL_URL}"
            )

        import mediapipe as mp

        vision = mp.tasks.vision
        self._mp = mp
        self._last_timestamp_ms: int | None = None
        self._closed = False
        self._landmarker = vision.FaceLandmarker.create_from_options(
            vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_faces=1,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
        )

    def detect(self, frame: BgrFrame, timestamp_ms: int | None = None) -> FaceFrame:
        """分析一帧 uint8 BGR 图像。显式传入的 timestamp_ms 须严格递增。"""
        import cv2

        if self._closed:
            raise RuntimeError("面部检测引擎已关闭")
        _validate_bgr(frame)
        last = self._last_timestamp_ms
        if timestamp_ms is None:
            timestamp_ms = monotonic_ns() // 1_000_000
            if last is not None:
                timestamp_ms = max(timestamp_ms, last + 1)
        if not isinstance(timestamp_ms, int) or isinstance(timestamp_ms, bool) or timestamp_ms < 0 or (
            last is not None and timestamp_ms <= last
        ):
            raise ValueError("视频时间戳须为严格递增的非负毫秒整数")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        self._last_timestamp_ms = timestamp_ms
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        landmarks = (
            tuple(map(_copy_landmark, result.face_landmarks[0]))
            if getattr(result, "face_landmarks", None)
            else ()
        )
        blendshapes = (
            tuple(
                ( str(cat.category_name), float(cat.score) )
                for cat in result.face_blendshapes[0]
                if getattr(cat, "category_name", None) and isfinite(float(cat.score))
            )
            if getattr(result, "face_blendshapes", None)
            else ()
        )
        matrices = getattr(result, "facial_transformation_matrixes", None)
        matrix = _copy_matrix(matrices[0]) if matrices else None

        return FaceFrame(
            timestamp_ms=timestamp_ms,
            face_landmarks=landmarks,
            blendshapes=blendshapes,
            transformation_matrix=matrix,
        )

    def close(self) -> None:
        """释放底层 MediaPipe FaceLandmarker 资源。"""
        if not self._closed:
            self._closed = True
            close_fn = getattr(self._landmarker, "close", None)
            if callable(close_fn):
                close_fn()
            else:
                exit_fn = getattr(self._landmarker, "__exit__", None)
                if callable(exit_fn):
                    exit_fn(None, None, None)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _draw_contour(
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
        if xy is not None and 0.0 <= xy[0] <= 1.0 and 0.0 <= xy[1] <= 1.0:
            pixels[index] = round(xy[0] * (width - 1)), round(xy[1] * (height - 1))
    for start, end in connections:
        if start in pixels and end in pixels:
            cv2.line(frame, pixels[start], pixels[end], color, 1, cv2.LINE_AA)


def draw_face_overlay(
    frame: BgrFrame,
    result: FaceFrame,
    *,
    min_confidence: float = 0.5,
) -> BgrFrame:
    """返回叠加轻量面部轮廓与虹膜中心的图像副本，不修改原输入数组。"""
    import cv2

    _validate_bgr(frame)
    overlay = frame.copy()
    landmarks = result.face_landmarks
    if not landmarks:
        return overlay

    _draw_contour(overlay, landmarks, _FACE_OVAL_CONNECTIONS, (220, 210, 120), min_confidence)
    _draw_contour(overlay, landmarks, _EYE_CONNECTIONS, (120, 240, 180), min_confidence)
    _draw_contour(overlay, landmarks, _LIP_CONNECTIONS, (150, 180, 255), min_confidence)

    height, width = overlay.shape[:2]
    for iris_index in (_IDX_RIGHT_IRIS_CENTER, _IDX_LEFT_IRIS_CENTER):
        point = _landmark_point(landmarks, iris_index, min_confidence)
        if point is not None:
            px = round(point[0] * (width - 1))
            py = round(point[1] * (height - 1))
            cv2.circle(overlay, (px, py), 2, (0, 255, 255), -1, cv2.LINE_AA)
    return overlay
