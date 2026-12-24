"""3 秒个人基线校准器：标定中性坐姿下的头部姿态角、视线偏移、面部尺度与可选肩高基线。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from math import isfinite
from statistics import median
from time import monotonic
from typing import Literal

from .gaze_expression import FaceMetrics

CalibrationStatus = Literal["idle", "collecting", "completed", "failed"]
CalibrationHint = Literal[
    "ready",
    "look_at_camera",
    "no_face",
    "face_occluded",
    "blinking",
    "hold_still",
    "completed",
    "insufficient_samples",
]

_HINT_MESSAGES: dict[CalibrationHint, str] = {
    "ready": "点击开始校准，平视摄像头保持自然坐姿 3 秒",
    "look_at_camera": "请平视摄像头，保持自然坐姿…",
    "no_face": "未检测到人脸，请正对摄像头并检查光线",
    "face_occluded": "面部靠边或被遮挡，请调整至画面中央",
    "blinking": "请自然睁眼平视摄像头…",
    "hold_still": "头部晃动较大，请保持稳定平视",
    "completed": "个人基线校准完成！",
    "insufficient_samples": "有效稳定画面不足，请调整坐姿后重新校准",
}


@dataclass(frozen=True, slots=True)
class FaceBaseline:
    """个人中性姿态基线（采用有效采样帧中位数，抗单帧离群干扰）。"""

    pitch_deg: float = 0.0
    yaw_deg: float = 0.0
    roll_deg: float = 0.0
    gaze_horizontal: float = 0.0
    gaze_vertical: float = 0.0
    face_scale: float = 0.16
    shoulder_y: float | None = None
    sample_count: int = 0

    def to_dict(self) -> dict[str, float | int | None]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> FaceBaseline:
        shoulder_raw = payload.get("shoulder_y")
        shoulder_y = float(shoulder_raw) if isinstance(shoulder_raw, (int, float)) else None
        return cls(
            pitch_deg=float(payload.get("pitch_deg", 0.0)),  # type: ignore[arg-type]
            yaw_deg=float(payload.get("yaw_deg", 0.0)),  # type: ignore[arg-type]
            roll_deg=float(payload.get("roll_deg", 0.0)),  # type: ignore[arg-type]
            gaze_horizontal=float(payload.get("gaze_horizontal", 0.0)),  # type: ignore[arg-type]
            gaze_vertical=float(payload.get("gaze_vertical", 0.0)),  # type: ignore[arg-type]
            face_scale=max(0.02, float(payload.get("face_scale", 0.16))),  # type: ignore[arg-type]
            shoulder_y=shoulder_y,
            sample_count=int(payload.get("sample_count", 0)),  # type: ignore[arg-type]
        )


@dataclass(frozen=True, slots=True)
class CalibrationProgress:
    """实时校准状态快照，可直接序列化给前端 3 秒校准动态引导层。"""

    status: CalibrationStatus
    progress: float
    elapsed_sec: float
    remaining_sec: float
    valid_samples: int
    hint: CalibrationHint
    message: str
    baseline: FaceBaseline | None = None

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        return data


@dataclass(frozen=True, slots=True)
class _CalibrationSample:
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    gaze_horizontal: float
    gaze_vertical: float
    face_scale: float


class PersonalBaselineCalibrator:
    """3 秒个人基线校准状态机，支持同步聚合成员 2 的肩高基线 shoulder_y。"""

    def __init__(
        self,
        *,
        duration_sec: float = 3.0,
        max_duration_sec: float = 6.0,
        min_valid_samples: int = 12,
        max_step_deg: float = 6.0,
        max_abs_angle_deg: float = 35.0,
    ) -> None:
        if not (isfinite(duration_sec) and isfinite(max_duration_sec)) or duration_sec <= 0 or max_duration_sec < duration_sec:
            raise ValueError("校准时长须为正数，且最大超时不小于目标时长")
        if min_valid_samples < 1:
            raise ValueError("最少有效采样帧须为正整数")
        if not (isfinite(max_step_deg) and isfinite(max_abs_angle_deg)) or max_step_deg <= 0 or max_abs_angle_deg <= 0:
            raise ValueError("角度稳定阈值须为有限正数")

        self.duration_sec = duration_sec
        self.max_duration_sec = max_duration_sec
        self.min_valid_samples = min_valid_samples
        self.max_step_deg = max_step_deg
        self.max_abs_angle_deg = max_abs_angle_deg

        self._status: CalibrationStatus = "idle"
        self._start_time: float | None = None
        self._last_time: float | None = None
        self._prev_pose: tuple[float, float] | None = None
        self._samples: list[_CalibrationSample] = []
        self._shoulders: list[float] = []
        self._baseline: FaceBaseline | None = None
        self._last_hint: CalibrationHint = "ready"

    @property
    def status(self) -> CalibrationStatus:
        return self._status

    @property
    def baseline(self) -> FaceBaseline | None:
        return self._baseline

    def reset(self) -> None:
        """清空当前校准历史与已生成基线，回到 idle 状态。"""
        self._status = "idle"
        self._start_time = None
        self._last_time = None
        self._prev_pose = None
        self._samples.clear()
        self._shoulders.clear()
        self._baseline = None
        self._last_hint = "ready"

    def start(self, timestamp_s: float | None = None) -> CalibrationProgress:
        """开启一轮新的 3 秒基线采集。若省略 timestamp_s，则在首帧 update 时对齐起点。"""
        if timestamp_s is not None and not isfinite(timestamp_s):
            raise ValueError("时间戳须为有限秒数")
        self._status = "collecting"
        self._start_time = timestamp_s
        self._last_time = timestamp_s
        self._prev_pose = None
        self._samples.clear()
        self._shoulders.clear()
        self._baseline = None
        self._last_hint = "look_at_camera"
        return self.snapshot()

    def snapshot(self) -> CalibrationProgress:
        elapsed = 0.0
        if self._start_time is not None and self._last_time is not None:
            elapsed = max(0.0, self._last_time - self._start_time)
        if self._status == "completed":
            progress = 1.0
            remaining = 0.0
        elif self._status == "collecting":
            sample_ratio = len(self._samples) / self.min_valid_samples
            time_ratio = elapsed / self.duration_sec
            progress = min(0.99, min(time_ratio, max(time_ratio * 0.5, sample_ratio))) if elapsed < self.duration_sec or len(self._samples) < self.min_valid_samples else 1.0
            remaining = max(0.0, self.duration_sec - elapsed)
        else:
            progress = 0.0
            remaining = self.duration_sec
        return CalibrationProgress(
            status=self._status,
            progress=round(progress, 4),
            elapsed_sec=round(elapsed, 3),
            remaining_sec=round(remaining, 3),
            valid_samples=len(self._samples),
            hint=self._last_hint,
            message=_HINT_MESSAGES[self._last_hint],
            baseline=self._baseline,
        )

    def update(
        self,
        metrics: FaceMetrics,
        *,
        timestamp_s: float | None = None,
        shoulder_y: float | None = None,
    ) -> CalibrationProgress:
        """喂入单帧面部指标（及可选肩高），返回实时进度；满 3 秒且有效帧达标时自动完成。"""
        now = monotonic() if timestamp_s is None else timestamp_s
        if not isfinite(now) or (self._last_time is not None and now < self._last_time):
            raise ValueError("校准时间戳须为单调不减的有限秒数")
        if shoulder_y is not None and (not isfinite(shoulder_y) or not 0.0 <= shoulder_y <= 1.0):
            raise ValueError("肩高坐标须在 [0, 1] 内")

        if self._status == "idle":
            self.start(now)
        elif self._status in ("completed", "failed"):
            return self.snapshot()

        if self._start_time is None:
            self._start_time = now
        self._last_time = now
        elapsed = now - self._start_time

        hint = self._try_accept_sample(metrics, shoulder_y)
        self._last_hint = hint

        if elapsed >= self.duration_sec - 1e-9 and len(self._samples) >= self.min_valid_samples:
            self._baseline = self._build_median_baseline()
            self._status = "completed"
            self._last_hint = "completed"
        elif elapsed >= self.max_duration_sec - 1e-9 and len(self._samples) < self.min_valid_samples:
            self._status = "failed"
            self._last_hint = "insufficient_samples"

        return self.snapshot()

    def _try_accept_sample(self, metrics: FaceMetrics, shoulder_y: float | None) -> CalibrationHint:
        if not metrics.face_detected:
            self._prev_pose = None
            return "no_face"
        if metrics.occluded:
            self._prev_pose = None
            return "face_occluded"

        pitch = metrics.head_pitch_deg
        yaw = metrics.head_yaw_deg
        roll = metrics.head_roll_deg
        gh = metrics.gaze_horizontal
        gv = metrics.gaze_vertical
        scale = metrics.face_scale
        if any(v is None for v in (pitch, yaw, roll, gh, gv, scale)):
            self._prev_pose = None
            return "face_occluded"

        assert pitch is not None and yaw is not None and roll is not None
        assert gh is not None and gv is not None and scale is not None

        if abs(pitch) > self.max_abs_angle_deg or abs(yaw) > self.max_abs_angle_deg:
            self._prev_pose = (pitch, yaw)
            return "hold_still"

        if metrics.blink_score is not None and metrics.blink_score >= 0.55:
            return "blinking"

        prev = self._prev_pose
        self._prev_pose = (pitch, yaw)
        if prev is not None and (
            abs(pitch - prev[0]) > self.max_step_deg or abs(yaw - prev[1]) > self.max_step_deg
        ):
            return "hold_still"

        self._samples.append(
            _CalibrationSample(
                pitch_deg=pitch,
                yaw_deg=yaw,
                roll_deg=roll,
                gaze_horizontal=gh,
                gaze_vertical=gv,
                face_scale=scale,
            )
        )
        if shoulder_y is not None:
            self._shoulders.append(shoulder_y)
        return "look_at_camera"

    def _build_median_baseline(self) -> FaceBaseline:
        return FaceBaseline(
            pitch_deg=float(median(s.pitch_deg for s in self._samples)),
            yaw_deg=float(median(s.yaw_deg for s in self._samples)),
            roll_deg=float(median(s.roll_deg for s in self._samples)),
            gaze_horizontal=float(median(s.gaze_horizontal for s in self._samples)),
            gaze_vertical=float(median(s.gaze_vertical for s in self._samples)),
            face_scale=float(median(s.face_scale for s in self._samples)),
            shoulder_y=float(median(self._shoulders)) if self._shoulders else None,
            sample_count=len(self._samples),
        )
