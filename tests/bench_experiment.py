"""运行两组可复现实验，生成统计 JSON 和课程报告用 PNG。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from math import radians, tan
from pathlib import Path
import sys

import matplotlib
import numpy as np
from numpy.typing import NDArray

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(_ROOT))

from core.vision.body_hand_engine import Landmark
from core.vision.gesture_posture import GesturePostureAnalyzer
from core.vision.smoother import EMAFilter, HysteresisStateMachine, OneEuroFilter

_OUTPUT = _ROOT / "outputs" / "experiments"
_SEED = 20261207
_HEIGHT_OFFSETS = (-0.08, -0.035, 0.0, 0.055, 0.10)
_TILT_OFFSETS = (-10.0, -5.0, 0.0, 6.0, 11.0)
_CALIBRATION_FRAMES = 30
_EVALUATION_FRAMES = 160
_SHOULDER_REFERENCE = 0.52
_DROP_THRESHOLD = 0.045
_TILT_THRESHOLD = 8.0
_FPS = 30
_EVENTS = ((5.0, 8.0), (12.5, 16.2), (23.0, 27.0))
_SIGNAL_THRESHOLD = 0.55
_EMA_ALPHA = 0.25
_ONE_EURO = {"min_cutoff": 1.3, "beta": 0.35, "derivative_cutoff": 1.0}
_HYSTERESIS = {
    "enter_threshold": 0.60, "exit_threshold": 0.47,
    "enter_duration_sec": 0.13, "exit_duration_sec": 0.18, "cooldown_sec": 0.15,
}
_COLORS = ("#a04e43", "#3a6ead", "#22755d")


@dataclass(frozen=True, slots=True)
class ClassificationStats:
    normal_frames: int
    alert_frames: int
    false_positives: int
    false_negatives: int
    false_positive_rate: float
    accuracy: float


@dataclass(frozen=True, slots=True)
class CalibrationProfile:
    shoulder_y_offset: float
    tilt_offset_deg: float
    baseline_shoulder_y: float
    baseline_tilt_deg: float
    uncalibrated: ClassificationStats
    calibrated: ClassificationStats


@dataclass(frozen=True, slots=True)
class SignalStats:
    false_alert_count: int
    state_flip_count: int
    mean_onset_delay_ms: float | None
    mean_release_delay_ms: float | None
    onset_delays_ms: list[float | None]
    release_delays_ms: list[float | None]


@dataclass(frozen=True, slots=True)
class SignalRun:
    values: NDArray[np.float64]
    states: NDArray[np.bool_]
    stats: SignalStats


def _measure_shoulders(
    analyzer: GesturePostureAnalyzer, height: float, tilt: float, frame_index: int,
    baseline_shoulder_y: float | None = None,
) -> tuple[float, float, float | None]:
    dy = 0.15 * tan(radians(tilt))
    pose = [Landmark(None, None)] * 11 + [Landmark(0.65, height + dy), Landmark(0.35, height - dy)]
    metrics = analyzer.analyze(pose, timestamp_s=frame_index / _FPS, baseline_shoulder_y=baseline_shoulder_y)
    if metrics.shoulder_y is None or metrics.posture_tilt_deg is None:
        raise RuntimeError("仿真肩部关键点无效")
    return metrics.shoulder_y, metrics.posture_tilt_deg, metrics.shoulder_slouch_delta


def _classify(expected: NDArray[np.bool_], predicted: NDArray[np.bool_]) -> ClassificationStats:
    normal_frames = int(np.count_nonzero(~expected))
    false_positives = int(np.count_nonzero(predicted & ~expected))
    false_negatives = int(np.count_nonzero(~predicted & expected))
    return ClassificationStats(
        normal_frames, expected.size - normal_frames, false_positives, false_negatives,
        false_positives / normal_frames, float(np.mean(predicted == expected)),
    )


def calibration_experiment(rng: np.random.Generator) -> tuple[dict[str, ClassificationStats], list[CalibrationProfile]]:
    """用每种坐姿的独立中性样本标定肩高和倾角，再比较同一批评估帧。"""
    profiles: list[CalibrationProfile] = []
    all_expected: list[NDArray[np.bool_]] = []
    all_uncalibrated: list[NDArray[np.bool_]] = []
    all_calibrated: list[NDArray[np.bool_]] = []
    for height_offset in _HEIGHT_OFFSETS:
        for tilt_offset in _TILT_OFFSETS:
            analyzer = GesturePostureAnalyzer()
            neutral_height = _SHOULDER_REFERENCE + height_offset
            calibration = [
                _measure_shoulders(analyzer, neutral_height + rng.normal(0, 0.008), tilt_offset + rng.normal(0, 1.2), i)
                for i in range(_CALIBRATION_FRAMES)
            ]
            baseline_y = float(np.median([frame[0] for frame in calibration]))
            baseline_tilt = float(np.median([frame[1] for frame in calibration]))
            scenarios = rng.permutation(np.repeat(np.arange(4), _EVALUATION_FRAMES // 4))
            expected = scenarios != 0
            uncalibrated = np.zeros(scenarios.size, dtype=bool)
            calibrated = np.zeros_like(uncalibrated)
            for index, scenario in enumerate(scenarios):
                drop = (0.063 if scenario in (1, 3) else 0.0) + rng.normal(0, 0.012)
                tilt_change = (rng.choice((-1, 1)) * 11.4 if scenario in (2, 3) else 0.0) + rng.normal(0, 2.0)
                height, tilt, slouch = _measure_shoulders(
                    analyzer, neutral_height + drop, tilt_offset + tilt_change, index + _CALIBRATION_FRAMES, baseline_y,
                )
                if slouch is None:
                    raise RuntimeError("缺少仿真基线数据")
                uncalibrated[index] = height - _SHOULDER_REFERENCE >= _DROP_THRESHOLD or abs(tilt) >= _TILT_THRESHOLD
                calibrated[index] = slouch >= _DROP_THRESHOLD or abs(tilt - baseline_tilt) >= _TILT_THRESHOLD
            profiles.append(CalibrationProfile(
                height_offset, tilt_offset, baseline_y, baseline_tilt,
                _classify(expected, uncalibrated), _classify(expected, calibrated),
            ))
            all_expected.append(expected)
            all_uncalibrated.append(uncalibrated)
            all_calibrated.append(calibrated)
    truth = np.concatenate(all_expected)
    return {
        "uncalibrated": _classify(truth, np.concatenate(all_uncalibrated)),
        "calibrated": _classify(truth, np.concatenate(all_calibrated)),
    }, profiles


def _signal_stats(states: NDArray[np.bool_], truth: NDArray[np.bool_], time: NDArray[np.float64]) -> SignalStats:
    previous = np.concatenate(([False], states[:-1]))
    starts = np.flatnonzero(truth & ~np.concatenate(([False], truth[:-1])))
    stops = np.flatnonzero(~truth & np.concatenate(([False], truth[:-1])))

    def delays(begin: NDArray[np.intp], end: NDArray[np.intp], expected: bool) -> list[float | None]:
        result: list[float | None] = []
        for first, last in zip(begin, end, strict=True):
            matching = np.flatnonzero(states[first:last] == expected)
            delta = (time[first + matching[0]] - time[first]) * 1000 if matching.size else None
            result.append(None if delta is None else round(float(delta), 3))
        return result

    def mean_delay(values: list[float | None]) -> float | None:
        present = [value for value in values if value is not None]
        return round(float(np.mean(present)), 3) if present else None

    onset = delays(starts, stops, True)
    release = delays(stops, np.append(starts[1:], len(truth)), False)
    return SignalStats(
        int(np.count_nonzero(states & ~previous & ~truth)), int(np.count_nonzero(states != previous)),
        mean_delay(onset), mean_delay(release), onset, release,
    )


def debounce_experiment(
    rng: np.random.Generator,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], dict[str, SignalRun]]:
    """让三种方法处理同一段含随机扰动和尖峰的 30 秒信号。"""
    time = np.arange(30 * _FPS) / _FPS
    truth = np.zeros(time.size, dtype=bool)
    for start, stop in _EVENTS:
        truth |= (time >= start) & (time < stop)
    raw = np.where(truth, 0.78, 0.415) + 0.085 * np.sin(2 * np.pi * 0.38 * time)
    raw += rng.normal(0, 0.12, time.size)
    spikes = rng.choice(time.size - 2, 32, replace=False) + 1
    raw[spikes] += rng.choice((-0.36, 0.36), size=spikes.size)
    raw = np.clip(raw, 0.0, 1.0)

    ema, one_euro = EMAFilter(alpha=_EMA_ALPHA), OneEuroFilter(**_ONE_EURO)
    machine = HysteresisStateMachine(**_HYSTERESIS)
    ema_values = np.array([ema.update(value) for value in raw])
    euro_values = np.array([one_euro.update(value, t) for value, t in zip(raw, time, strict=True)])
    euro_states = np.array([machine.update(value, t) for value, t in zip(euro_values, time, strict=True)])
    runs = {
        name: SignalRun(values, states, _signal_stats(states, truth, time))
        for name, values, states in (
            ("raw", raw, raw >= _SIGNAL_THRESHOLD),
            ("ema", ema_values, ema_values >= _SIGNAL_THRESHOLD),
            ("one_euro_hysteresis", euro_values, euro_states),
        )
    }
    return time, truth, runs


def _setup_plots() -> bool:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    chinese_font = next((name for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "SimSun")
                         if name in available_fonts), None)
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [chinese_font or "DejaVu Sans"],
        "axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "#344254", "axes.titleweight": "bold", "text.color": "#172b44",
    })
    return chinese_font is not None


def _save(fig: plt.Figure, filename: str) -> None:
    fig.savefig(_OUTPUT / filename, dpi=220, facecolor="white")
    plt.close(fig)


def _plot_calibration(
    stats: dict[str, ClassificationStats], profiles: list[CalibrationProfile], chinese: bool,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.9), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("个人肩高与倾角基线校准" if chinese else "Personal posture baseline calibration", fontsize=17)
    labels = ("误报率", "准确率") if chinese else ("False-positive rate", "Accuracy")
    methods = ("统一基线", "个人基线") if chinese else ("Global baseline", "Personal baseline")
    for column, (method, overall) in enumerate(zip(methods, stats.values(), strict=True)):
        rows = [profile.uncalibrated if column == 0 else profile.calibrated for profile in profiles]
        fields = ([item.false_positive_rate for item in rows], [item.accuracy for item in rows])
        totals = (overall.false_positive_rate, overall.accuracy)
        for row, (label, values, total) in enumerate(zip(labels, fields, totals, strict=True)):
            ax = axes[row, column]
            grid = 100 * np.asarray(values).reshape(len(_HEIGHT_OFFSETS), len(_TILT_OFFSETS))
            heatmap = ax.imshow(grid, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
            ax.set_title(f"{method} · {label} {total:.2%}")
            ax.set_xticks(range(len(_TILT_OFFSETS)), [f"{offset:g}°" for offset in _TILT_OFFSETS])
            ax.set_yticks(range(len(_HEIGHT_OFFSETS)), [f"{offset:g}" for offset in _HEIGHT_OFFSETS])
            ax.tick_params(length=0)
            for (i, j), value in np.ndenumerate(grid):
                color = "white" if value >= 66 else "#172b44"
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color=color, fontsize=9)
    fig.supxlabel("中性倾角偏移" if chinese else "Neutral tilt offset")
    fig.supylabel("中性肩高偏移" if chinese else "Neutral shoulder height offset")
    fig.colorbar(heatmap, ax=axes, shrink=0.75, label="%")
    _save(fig, "baseline_comparison.png")


def _series_labels(chinese: bool) -> tuple[str, str, str]:
    return ("原始", "EMA", "One Euro + 迟滞") if chinese else ("Raw", "EMA", "One Euro + hysteresis")


def _plot_timeline(
    time: NDArray[np.float64], truth: NDArray[np.bool_], runs: dict[str, SignalRun], chinese: bool,
) -> None:
    fig, (signals, states) = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, layout="constrained",
                                          gridspec_kw={"height_ratios": [2, 1]})
    labels = _series_labels(chinese)
    for (i, run), label, color in zip(enumerate(runs.values(), start=1), labels, _COLORS, strict=True):
        signals.plot(time, run.values, label=label, color=color, linewidth=0.8 if i == 1 else 1.45,
                     alpha=0.48 if i == 1 else 1.0)
        states.step(time, i + 0.65 * run.states, where="post", color=color, linewidth=1.25)
    states.step(time, 0.65 * truth, where="post", color="#172b44", linewidth=1.4)
    for ax in (signals, states):
        for start, stop in _EVENTS:
            ax.axvspan(start, stop, color="#b7ddcc", alpha=0.30, zorder=0)
    signals.axhline(_SIGNAL_THRESHOLD, color="#8995a5", linestyle="--", linewidth=1)
    signals.set(ylabel="信号强度" if chinese else "Signal value", ylim=(-0.04, 1.06))
    signals.legend(loc="upper left", frameon=False, ncols=3)
    truth_label = "真实状态" if chinese else "Ground truth"
    states.set(yticks=np.arange(4) + 0.325, yticklabels=(truth_label, *labels), ylim=(-0.18, 3.8),
               xlabel="时间（秒）" if chinese else "Time (s)", xlim=(0, 30))
    states.grid(axis="x", alpha=0.23)
    fig.suptitle("含噪信号与告警状态" if chinese else "Noisy signal and alert states", fontsize=17)
    _save(fig, "debounce_timeline.png")


def _plot_debounce_stats(runs: dict[str, SignalRun], chinese: bool) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), layout="constrained")
    fig.suptitle("防抖效果与响应延迟" if chinese else "Debouncing and response delay", fontsize=17)
    titles = ("误报次数", "状态翻转次数", "平均进入延迟（ms）", "平均退出延迟（ms）") if chinese else (
        "False alerts", "State flips", "Mean onset delay (ms)", "Mean release delay (ms)",
    )
    stats = [run.stats for run in runs.values()]
    series = ([row.false_alert_count for row in stats], [row.state_flip_count for row in stats],
              [row.mean_onset_delay_ms for row in stats], [row.mean_release_delay_ms for row in stats])
    labels = ("原始", "EMA", "组合") if chinese else ("Raw", "EMA", "Combined")
    for ax, title, values in zip(axes.flat, titles, series, strict=True):
        bars = ax.bar(labels, [value if value is not None else 0 for value in values], color=_COLORS, zorder=3)
        ax.bar_label(bars, labels=["—" if value is None else f"{value:.1f}".removesuffix(".0") for value in values],
                     padding=3)
        ax.set(title=title, ylim=(0, max(1, *(value or 0 for value in values)) * 1.18))
        ax.grid(axis="y", alpha=0.23)
    _save(fig, "debounce_metrics.png")


def main() -> None:
    _OUTPUT.mkdir(parents=True, exist_ok=True)
    baseline_seed, debounce_seed = np.random.SeedSequence(_SEED).spawn(2)
    calibration, profiles = calibration_experiment(np.random.default_rng(baseline_seed))
    time, truth, runs = debounce_experiment(np.random.default_rng(debounce_seed))
    chinese = _setup_plots()
    _plot_calibration(calibration, profiles, chinese)
    _plot_timeline(time, truth, runs, chinese)
    _plot_debounce_stats(runs, chinese)
    report = {
        "seed": _SEED,
        "baseline_calibration": {
            "calibration_frames_per_profile": _CALIBRATION_FRAMES,
            "evaluation_frames_per_profile": _EVALUATION_FRAMES,
            "thresholds": {"shoulder_drop": _DROP_THRESHOLD, "posture_tilt_deg": _TILT_THRESHOLD},
            "overall": {name: asdict(stats) for name, stats in calibration.items()},
            "profiles": [asdict(profile) for profile in profiles],
        },
        "signal_debounce": {
            "sample_rate_hz": _FPS, "truth_intervals_sec": _EVENTS,
            "threshold": _SIGNAL_THRESHOLD,
            "parameters": {"ema_alpha": _EMA_ALPHA, "one_euro": _ONE_EURO, "hysteresis": _HYSTERESIS},
            "methods": {name: asdict(run.stats) for name, run in runs.items()},
        },
        "chart_font": plt.rcParams["font.sans-serif"][0],
    }
    with (_OUTPUT / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")
    for name, stats in calibration.items():
        print(f"{name}: false_positive_rate={stats.false_positive_rate:.2%}, accuracy={stats.accuracy:.2%}")
    for name, run in runs.items():
        stats = run.stats
        print(f"{name}: false_alerts={stats.false_alert_count}, flips={stats.state_flip_count}, "
              f"onset_delay_ms={stats.mean_onset_delay_ms}, release_delay_ms={stats.mean_release_delay_ms}")
    print(f"Experiment outputs: {_OUTPUT}")


if __name__ == "__main__":
    main()
