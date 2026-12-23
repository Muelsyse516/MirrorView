"""StageLens 成员 2 的摄像头与麦克风演示。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import sys

_DEFAULT_MODELS = Path(__file__).resolve().parent / "assets" / "models"
_WINDOW = "StageLens - Member 2"


def _metric(value: float | None, format_spec: str = ".2f") -> str:
    return "--" if value is None else format(value, format_spec)


def run_demo(camera_index: int, model_dir: Path, audio: bool) -> int:
    import cv2

    from core.audio.rhythm import MicrophoneRhythmMonitor
    from core.vision.body_hand_engine import BodyHandEngine, MissingModelError, draw_overlay
    from core.vision.gesture_posture import FaceTouchType, GesturePostureAnalyzer
    from core.vision.smoother import EMAFilter, HysteresisStateMachine, MultimodalMetricSmoother, OneEuroFilter

    analyzer = GesturePostureAnalyzer()
    smoother = MultimodalMetricSmoother(
        filters={
            "tilt": OneEuroFilter(), "sway": EMAFilter(), "slouch": OneEuroFilter(), "energy": EMAFilter(),
        },
        states={"touch": HysteresisStateMachine(), "gesture": HysteresisStateMachine()},
    )
    baseline: float | None = None
    touch_type: FaceTouchType | None = None
    with ExitStack() as stack:
        try:
            engine = stack.enter_context(BodyHandEngine(model_dir))
        except MissingModelError as exc:
            print(exc, file=sys.stderr)
            return 2
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"无法加载模型，请检查 {model_dir.resolve()} 中的 .task 文件：{exc}", file=sys.stderr)
            return 2
        camera = cv2.VideoCapture(camera_index)
        stack.callback(camera.release)
        if not camera.isOpened():
            print(f"无法打开摄像头 {camera_index}，请检查设备编号和系统权限。", file=sys.stderr)
            return 2

        microphone: MicrophoneRhythmMonitor | None = None
        if audio:
            try:
                microphone = stack.enter_context(MicrophoneRhythmMonitor())
            except (ImportError, OSError, RuntimeError) as exc:
                print(f"{exc}。继续演示视频分析。", file=sys.stderr)

        cv2.namedWindow(_WINDOW)
        stack.callback(cv2.destroyAllWindows)
        while True:
            ok, frame = camera.read()
            if not ok:
                print("摄像头读取中断。", file=sys.stderr)
                return 2
            result = engine.detect(frame)
            height, width = frame.shape[:2]
            metrics = analyzer.update(result, aspect_ratio=width / height, baseline_shoulder_y=baseline)
            filtered = smoother.update({
                "tilt": metrics.posture_tilt_deg, "sway": metrics.body_sway_score,
                "slouch": metrics.shoulder_slouch_delta, "energy": metrics.hand_gesture_energy,
                "touch": metrics.face_touch_detected, "gesture": metrics.hand_gesture_active,
            }, result.timestamp_ms / 1000)
            if metrics.face_touch_type is not None:
                touch_type = metrics.face_touch_type
            elif not filtered["touch"]:
                touch_type = None

            overlay = draw_overlay(frame, result)
            lines = [
                "Q / Esc quit    B calibrate shoulders",
                f"Tilt {_metric(filtered['tilt'], '+.1f')} deg   Sway {_metric(filtered['sway'])}",
                f"Shoulder drop {_metric(filtered['slouch'], '+.3f')}   "
                f"Touch {touch_type if filtered['touch'] else '--'}",
                f"Gesture {'active' if filtered['gesture'] else 'quiet'}   Energy {_metric(filtered['energy'])}",
            ]
            if microphone is not None:
                rhythm = microphone.snapshot()
                lines.extend((
                    f"RMS {rhythm.rms:.3f}   Voice {rhythm.speech_ratio:.0%}   Stable {rhythm.volume_stability:.2f}",
                    f"Long pauses {rhythm.long_pause_count}   Longest {rhythm.longest_pause_sec:.1f}s",
                ))
            for index, line in enumerate(lines, start=1):
                position = (10, 22 * index)
                cv2.putText(overlay, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(overlay, line, position, cv2.FONT_HERSHEY_SIMPLEX, 0.53, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.imshow(_WINDOW, overlay)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in (ord("b"), ord("B")) and metrics.shoulder_y is not None:
                baseline = metrics.shoulder_y
                print(f"已记录肩高基线 {baseline:.3f}。")


def main() -> int:
    parser = argparse.ArgumentParser(description="StageLens（演练智镜）成员 2 摄像头与语音节奏演示")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--audio", action="store_true", help="使用默认麦克风显示语音节奏")
    parser.add_argument("--model-dir", type=Path, default=_DEFAULT_MODELS, help=".task 模型目录，默认 assets/models")
    args = parser.parse_args()
    try:
        return run_demo(args.camera, args.model_dir, args.audio)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
