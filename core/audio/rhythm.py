"""用短时 RMS 估算发声占比、停顿与音量稳定度。"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite, sqrt
from threading import Lock
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import ArrayLike, NDArray

if TYPE_CHECKING:
    import sounddevice as sd


@dataclass(frozen=True, slots=True)
class RhythmMetrics:
    """从本轮首个音频样本起累计的统计快照。"""

    duration_sec: float = 0.0
    rms: float = 0.0
    speaking: bool = False
    speech_ratio: float = 0.0
    long_pause_count: int = 0
    longest_pause_sec: float = 0.0
    current_pause_sec: float = 0.0
    volume_stability: float = 0.0


class RhythmAnalyzer:
    """接收任意分块大小，按固定短时窗分析单声道或多声道音频。"""

    def __init__(
        self, sample_rate: int = 16_000, *, frame_ms: float = 20.0,
        rms_threshold: float = 0.02, long_pause_sec: float = 1.25,
    ) -> None:
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            raise ValueError("采样率须为正整数")
        if not all(isfinite(value) and value > 0 for value in (frame_ms, rms_threshold, long_pause_sec)):
            raise ValueError("RMS 帧长、发声阈值、长停顿时长须为有限正数")
        self._sample_rate = sample_rate
        self._frame_samples = max(1, round(sample_rate * frame_ms / 1000))
        self._rms_threshold = rms_threshold
        self._pause_threshold_samples = max(1, ceil(long_pause_sec * sample_rate - 1e-9))
        self._lock = Lock()
        self.reset()

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def frame_samples(self) -> int:
        return self._frame_samples

    def reset(self) -> None:
        """清空本轮统计。"""
        with self._lock:
            self._pending = np.empty(0, dtype=np.float64)
            self._finished = False
            self._total_samples = self._voiced_samples = self._quiet_samples = 0
            self._longest_pause_samples = self._pause_count = 0
            self._rms = self._rms_mean = self._rms_m2 = 0.0
            self._speaking = False

    def process(self, audio: ArrayLike) -> RhythmMetrics:
        """输入 (样本数,) 或 (样本数, 声道数)，缓冲不足一帧的尾段。"""
        samples = np.asarray(audio)
        if samples.ndim not in (1, 2) or (samples.ndim == 2 and samples.shape[1] == 0):
            raise ValueError("音频形状须为 (样本数,) 或 (样本数, 声道数)")
        if samples.dtype.kind not in "iuf":
            raise ValueError("音频须为浮点数或整数 PCM")
        values = samples.astype(np.float64)
        if samples.dtype.kind in "iu":
            limits = np.iinfo(samples.dtype)
            if samples.dtype.kind == "u":
                midpoint = (int(limits.max) + 1) / 2
                values = (values - midpoint) / midpoint
            else:
                values /= -int(limits.min)
        if not np.all(np.isfinite(values)):
            raise ValueError("音频样本须为有限数")
        power = np.square(values)
        if power.ndim == 2:
            power = power.mean(axis=1)

        with self._lock:
            if self._finished:
                raise RuntimeError("本轮分析已结束，请先 reset()")
            if self._pending.size:
                power = np.concatenate((self._pending, power))
            complete_samples = power.size // self.frame_samples * self.frame_samples
            frames = power[:complete_samples].reshape(-1, self.frame_samples)
            for rms in np.sqrt(frames.mean(axis=1)):
                self._record(float(rms), self.frame_samples)
            self._pending = power[complete_samples:].copy()
            return self._snapshot()

    def finish(self) -> RhythmMetrics:
        """计入最后的短帧并返回终值，可重复调用。"""
        with self._lock:
            if self._pending.size:
                self._record(float(np.sqrt(self._pending.mean())), self._pending.size)
                self._pending = np.empty(0, dtype=np.float64)
            self._finished = True
            return self._snapshot()

    def snapshot(self) -> RhythmMetrics:
        """返回已处理短时窗的统计，可与麦克风回调并行调用。"""
        with self._lock:
            return self._snapshot()

    def _snapshot(self) -> RhythmMetrics:
        stability = 0.0
        if self._voiced_samples:
            rms_std = sqrt(max(0.0, self._rms_m2 / self._voiced_samples))
            stability = 1 / (1 + rms_std / self._rms_mean)
        return RhythmMetrics(
            duration_sec=self._total_samples / self.sample_rate,
            rms=self._rms,
            speaking=self._speaking,
            speech_ratio=self._voiced_samples / self._total_samples if self._total_samples else 0.0,
            long_pause_count=self._pause_count,
            longest_pause_sec=self._longest_pause_samples / self.sample_rate,
            current_pause_sec=self._quiet_samples / self.sample_rate,
            volume_stability=stability,
        )

    def _record(self, rms: float, samples: int) -> None:
        self._rms = rms
        self._speaking = rms >= self._rms_threshold
        self._total_samples += samples
        if self._speaking:
            self._quiet_samples = 0
            self._voiced_samples += samples
            delta = rms - self._rms_mean
            self._rms_mean += delta * samples / self._voiced_samples
            self._rms_m2 += samples * delta * (rms - self._rms_mean)
        elif self._voiced_samples:
            previous_quiet = self._quiet_samples
            self._quiet_samples += samples
            self._longest_pause_samples = max(self._longest_pause_samples, self._quiet_samples)
            if previous_quiet < self._pause_threshold_samples <= self._quiet_samples:
                self._pause_count += 1


def analyze_audio(
    audio: ArrayLike, sample_rate: int = 16_000, *, frame_ms: float = 20.0,
    rms_threshold: float = 0.02, long_pause_sec: float = 1.25,
) -> RhythmMetrics:
    """一次性离线分析 NumPy 音频，计入不足一帧的尾段。"""
    analyzer = RhythmAnalyzer(sample_rate, frame_ms=frame_ms, rms_threshold=rms_threshold, long_pause_sec=long_pause_sec)
    analyzer.process(audio)
    return analyzer.finish()


class MicrophoneRhythmMonitor:
    """将 sounddevice 的麦克风回调接到同一个离线分析器。"""

    def __init__(self, analyzer: RhythmAnalyzer | None = None, *, device: int | str | None = None) -> None:
        self.analyzer = analyzer if analyzer is not None else RhythmAnalyzer()
        self._device = device
        self._stream: sd.InputStream | None = None

    def _callback(self, data: NDArray[np.float32], _frames: int, _time: object, _status: object) -> None:
        self.analyzer.process(data)

    def start(self) -> None:
        """以分析器采样率开启默认或指定的单声道输入。"""
        import sounddevice as sd

        if self._stream is not None:
            return
        try:
            stream = sd.InputStream(
                samplerate=self.analyzer.sample_rate, blocksize=self.analyzer.frame_samples,
                device=self._device, channels=1, dtype="float32", callback=self._callback,
            )
            try:
                stream.start()
            except BaseException:
                stream.close()
                raise
        except sd.PortAudioError as exc:
            raise RuntimeError(f"无法打开麦克风：{exc}") from exc
        self._stream = stream

    def snapshot(self) -> RhythmMetrics:
        return self.analyzer.snapshot()

    def close(self) -> None:
        if self._stream is not None:
            stream, self._stream = self._stream, None
            try:
                stream.stop()
            finally:
                stream.close()

    def __enter__(self) -> Self:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
