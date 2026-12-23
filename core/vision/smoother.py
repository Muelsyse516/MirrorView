"""成员可共享的标量滤波与告警状态防抖。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from math import isfinite, tau
from time import monotonic

MetricValue = float | bool | None


def _timestamp(timestamp_s: float | None, previous: float | None) -> float:
    now = monotonic() if timestamp_s is None else timestamp_s
    if not isfinite(now) or (previous is not None and now <= previous):
        raise ValueError("时间戳须为严格递增的有限秒数")
    return now


@dataclass(slots=True)
class EMAFilter:
    """指数移动平均，alpha 越大，新采样权重越大。"""

    alpha: float = 0.25
    _value: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha 须在 (0, 1] 内")

    def update(self, value: float, timestamp_s: float | None = None) -> float:
        """接收采样值。EMA 的权重固定，时间戳可由组合器统一传入。"""
        if not isfinite(value):
            raise ValueError("采样值须为有限数")
        self._value = value if self._value is None else self._value + self.alpha * (value - self._value)
        return self._value

    def reset(self) -> None:
        self._value = None


@dataclass(slots=True)
class OneEuroFilter:
    """One Euro 低通滤波，按时间步长与信号变化速度调整权重。"""

    min_cutoff: float = 1.0
    beta: float = 0.2
    derivative_cutoff: float = 1.0
    _raw: float = field(default=0.0, init=False, repr=False)
    _filtered: float = field(default=0.0, init=False, repr=False)
    _derivative: float = field(default=0.0, init=False, repr=False)
    _last_timestamp: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        parameters = (self.min_cutoff, self.beta, self.derivative_cutoff)
        if not all(map(isfinite, parameters)) or self.min_cutoff <= 0 or self.beta < 0 or self.derivative_cutoff <= 0:
            raise ValueError("截止频率须为正数，beta 须为非负数")

    def update(self, value: float, timestamp_s: float | None = None) -> float:
        if not isfinite(value):
            raise ValueError("采样值须为有限数")
        previous = self._last_timestamp
        now = _timestamp(timestamp_s, previous)
        if previous is None:
            self._filtered = value
        else:
            dt = now - previous
            derivative_alpha = 1 / (1 + 1 / (tau * self.derivative_cutoff) / dt)
            raw_derivative = (value - self._raw) / dt
            self._derivative += derivative_alpha * (raw_derivative - self._derivative)
            cutoff = self.min_cutoff + self.beta * abs(self._derivative)
            alpha = 1 / (1 + 1 / (tau * cutoff) / dt)
            self._filtered += alpha * (value - self._filtered)
        self._raw = value
        self._last_timestamp = now
        return self._filtered

    def reset(self) -> None:
        self._last_timestamp = None
        self._derivative = 0.0


@dataclass(slots=True)
class HysteresisStateMachine:
    """高阈值进入、低阈值退出，支持独立持续时间和翻转后的冷却时间。"""

    enter_threshold: float = 0.65
    exit_threshold: float = 0.35
    enter_duration_sec: float = 0.15
    exit_duration_sec: float = 0.20
    cooldown_sec: float = 0.15
    initial_state: bool = False
    _state: bool = field(init=False, repr=False)
    _pending_since: float | None = field(default=None, init=False, repr=False)
    _last_change: float | None = field(default=None, init=False, repr=False)
    _last_timestamp: float | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        durations = (self.enter_duration_sec, self.exit_duration_sec, self.cooldown_sec)
        if not all(map(isfinite, (self.enter_threshold, self.exit_threshold, *durations))):
            raise ValueError("阈值与时长须为有限数")
        if self.exit_threshold >= self.enter_threshold or min(durations) < 0:
            raise ValueError("退出阈值须低于进入阈值，时长须非负")
        self._state = self.initial_state

    @property
    def state(self) -> bool:
        return self._state

    def update(self, value: float | bool | None, timestamp_s: float | None = None) -> bool:
        """缺测会中断持续计时。冷却结束后才可累计新的持续时间。"""
        if value is not None and not isfinite(value):
            raise ValueError("采样值须为有限数或 None")
        now = _timestamp(timestamp_s, self._last_timestamp)
        self._last_timestamp = now
        cooling = self._last_change is not None and now - self._last_change < self.cooldown_sec - 1e-9
        if value is None or cooling:
            self._pending_since = None
            return self._state

        qualifies = value <= self.exit_threshold if self._state else value >= self.enter_threshold
        if not qualifies:
            self._pending_since = None
            return self._state
        if self._pending_since is None:
            self._pending_since = now
        duration = self.exit_duration_sec if self._state else self.enter_duration_sec
        if now - self._pending_since >= duration - 1e-9:
            self._state = not self._state
            self._last_change = now
            self._pending_since = None
        return self._state

    def reset(self) -> None:
        self._state = self.initial_state
        self._last_timestamp = self._last_change = self._pending_since = None


class MultimodalMetricSmoother:
    """按指标名配置滤波器和状态机。每个会话应创建自己的实例。"""

    def __init__(
        self,
        *,
        filters: Mapping[str, EMAFilter | OneEuroFilter] | None = None,
        states: Mapping[str, HysteresisStateMachine] | None = None,
    ) -> None:
        self._filters = dict(filters or {})
        self._states = dict(states or {})
        self._last_timestamp: float | None = None

    def update(self, metrics: Mapping[str, MetricValue], timestamp_s: float | None = None) -> dict[str, MetricValue]:
        """同名指标先滤波再防抖，输出状态。未配置指标原样返回。"""
        now = _timestamp(timestamp_s, self._last_timestamp)
        if any(value is not None and not isfinite(value) for value in metrics.values()):
            raise ValueError("采样值须为有限数或 None")
        result = dict(metrics)
        for name, signal_filter in self._filters.items():
            value = result.get(name)
            if value is None:
                signal_filter.reset()
            else:
                result[name] = signal_filter.update(float(value), now)
        for name, state in self._states.items():
            value = result.get(name)
            active = state.update(value, now)
            if value is not None:
                result[name] = active
        self._last_timestamp = now
        return result

    def reset(self) -> None:
        self._last_timestamp = None
        for signal_filter in self._filters.values():
            signal_filter.reset()
        for state in self._states.values():
            state.reset()
