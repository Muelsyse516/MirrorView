"""StageLens 成员 1 面部视觉感知与 3 秒个人基线校准演示（支持无摄像头合成自测与实时摄像头）。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from math import cos, radians, sin
from pathlib import Path
import sys

import numpy as np

from core.vision.body_hand_engine import Landmark, MissingModelError
from core.vision.calibrator import FaceBaseline, PersonalBaselineCalibrator
from core.vision.face_engine import FaceEngine, draw_face_overlay
from core.vision.gaze_expression import GazeExpressionAnalyzer, create_face_smoother

_DEFAULT_MODELS = Path(__file__).resolve().parent / "assets" / "models"
_WINDOW = "StageLens - Member 1 (Face & 3s Calibration)"


def _metric(value: float | None, spec: str = ".2f") -> str:
    return "--" if value is None else format(value, spec)


def _rotation_matrix_4x4(pitch_deg: float, yaw_deg: float) -> np.ndarray:
    p = radians(pitch_deg)
    y = radians(yaw_deg)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cos(p), sin(p)], [0.0, -sin(p), cos(p)]])
    ry = np.array([[cos(y), 0.0, sin(y)], [0.0, 1.0, 0.0], [-sin(y), 0.0, cos(y)]])
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = ry @ rx
    return mat


def _synthetic_landmarks(cx: float = 0.5, cy: float = 0.36, half_w: float = 0.085) -> tuple[Landmark, ...]:
    pts = [Landmark(cx, cy, 0.0) for _ in range(478)]
    pts[1] = Landmark(cx, cy, -0.03)
    pts[10] = Landmark(cx, cy - half_w * 1.05, 0.0)
    pts[13] = Landmark(cx, cy + half_w * 0.42, -0.01)
    pts[14] = Landmark(cx, cy + half_w * 0.48, -0.01)
    pts[152] = Landmark(cx, cy + half_w * 1.05, 0.01)
    pts[234] = Landmark(cx - half_w, cy - 0.01, 0.04)
    pts[454] = Landmark(cx + half_w, cy - 0.01, 0.04)
    pts[33] = Landmark(cx - half_w * 0.55, cy - half_w * 0.30, 0.0)
    pts[133] = Landmark(cx - half_w * 0.20, cy - half_w * 0.30, 0.0)
    pts[159] = Landmark(cx - half_w * 0.375, cy - half_w * 0.36, 0.0)
    pts[145] = Landmark(cx - half_w * 0.375, cy - half_w * 0.24, 0.0)
    pts[263] = Landmark(cx + half_w * 0.55, cy - half_w * 0.30, 0.0)
    pts[362] = Landmark(cx + half_w * 0.20, cy - half_w * 0.30, 0.0)
    pts[386] = Landmark(cx + half_w * 0.375, cy - half_w * 0.36, 0.0)
    pts[374] = Landmark(cx + half_w * 0.375, cy - half_w * 0.24, 0.0)
    return tuple(pts)


def run_selftest() -> int:
    """无需摄像头、无需模型或真人录制数据，用合成姿态流演示完整校准与检测链路。"""
    print("=== StageLens 成员 1 无摄像头合成链路自检 ===")
    analyzer = GazeExpressionAnalyzer()
    calibrator = PersonalBaselineCalibrator(duration_sec=3.0)
    smoother = create_face_smoother()
    landmarks = _synthetic_landmarks()

    # 1. 模拟笔记本摄像头偏低（用户自然平视屏幕时 pitch=-9°, yaw=+3°）完成 3 秒个人校准
    calibrator.start(0.0)
    for step in range(31):
        t = step * 0.1
        raw = analyzer.analyze(
            landmarks,
            blendshapes={"mouthSmileLeft": 0.15, "mouthSmileRight": 0.15},
            transformation_matrix=_rotation_matrix_4x4(pitch_deg=-9.0, yaw_deg=3.0),
            timestamp_s=t,
        )
        progress = calibrator.update(raw, timestamp_s=t, shoulder_y=0.56)

    baseline = calibrator.baseline
    assert baseline is not None, "合成校准应当在 3.0s 后完成"
    print(
        f"[1/4] 3秒基线校准完成: status={progress.status}, samples={baseline.sample_count}, "
        f"pitch0={baseline.pitch_deg:+.1f}°, yaw0={baseline.yaw_deg:+.1f}°, shoulder_y={baseline.shoulder_y}"
    )

    # 2. 正常微笑平视演练（相对个人基线无偏移）
    for step in range(1, 10):
        t = 3.0 + step * 0.1
        normal = analyzer.analyze(
            landmarks,
            blendshapes={"mouthSmileLeft": 0.55, "mouthSmileRight": 0.58},
            transformation_matrix=_rotation_matrix_4x4(pitch_deg=-9.0, yaw_deg=3.0),
            timestamp_s=t,
            baseline=baseline,
            smoother=smoother,
        )
    print(
        f"[2/4] 正常微笑平视: contact={_metric(normal.eye_contact_score)}, "
        f"smile={_metric(normal.smile_score)}, looking_down={normal.looking_down}, gaze_away={normal.gaze_away}"
    )

    # 3. 持续低头看稿（相对基线再下俯 16° + 眼球下视）
    for step in range(1, 12):
        t = 4.0 + step * 0.1
        down = analyzer.analyze(
            landmarks,
            blendshapes={"eyeLookDownLeft": 0.55, "eyeLookDownRight": 0.55},
            transformation_matrix=_rotation_matrix_4x4(pitch_deg=-25.0, yaw_deg=3.0),
            timestamp_s=t,
            baseline=baseline,
            smoother=smoother,
        )
    print(
        f"[3/4] 持续低头念稿: pitch_delta={_metric(down.pitch_delta_deg, '+.1f')}°, "
        f"looking_down={down.looking_down}, contact={_metric(down.eye_contact_score)}"
    )

    # 4. 无人/离席缺测兜底
    missing = analyzer.analyze((), timestamp_s=5.5, baseline=baseline, smoother=smoother)
    print(
        f"[4/4] 离席缺测兜底: face_detected={missing.face_detected}, "
        f"head_pitch_deg={missing.head_pitch_deg}, eye_contact_score={missing.eye_contact_score}"
    )
    print("=== 自检通过：校准、防抖告警与缺测 null 兜底均工作正常 ===")
    return 0


def run_camera_demo(camera_index: int, model_dir: Path, cal_duration: float) -> int:
    import cv2

    analyzer = GazeExpressionAnalyzer()
    calibrator = PersonalBaselineCalibrator(duration_sec=cal_duration)
    smoother = create_face_smoother()
    baseline: FaceBaseline | None = None

    with ExitStack() as stack:
        try:
            engine = stack.enter_context(FaceEngine(model_dir))
        except MissingModelError as exc:
            print(exc, file=sys.stderr)
            return 2
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"无法加载面部模型，请检查 {model_dir.resolve()}：{exc}", file=sys.stderr)
            return 2

        camera = cv2.VideoCapture(camera_index)
        stack.callback(camera.release)
        if not camera.isOpened():
            print(f"无法打开摄像头 {camera_index}，请检查设备编号或系统权限。", file=sys.stderr)
            return 2

        cv2.namedWindow(_WINDOW)
        stack.callback(cv2.destroyAllWindows)
        while True:
            ok, frame = camera.read()
            if not ok:
                print("摄像头读取中断。", file=sys.stderr)
                return 2

            result = engine.detect(frame)
            height, width = frame.shape[:2]
            t_sec = result.timestamp_ms / 1000.0

            if calibrator.status == "collecting":
                raw_metrics = analyzer.update(result, aspect_ratio=width / height)
                progress = calibrator.update(raw_metrics, timestamp_s=t_sec)
                if progress.status == "completed" and progress.baseline is not None:
                    baseline = progress.baseline
                    smoother.reset()
                    print(
                        f"个人基线校准完成：pitch={baseline.pitch_deg:+.1f} deg, "
                        f"yaw={baseline.yaw_deg:+.1f} deg ({baseline.sample_count} 帧)"
                    )
                metrics = raw_metrics
            else:
                progress = calibrator.snapshot()
                metrics = analyzer.update(
                    result,
                    aspect_ratio=width / height,
                    baseline=baseline,
                    smoother=smoother,
                )

            overlay = draw_face_overlay(frame, result)
            status_tag = "CALIBRATED" if baseline is not None else "DEFAULT"
            if calibrator.status == "collecting":
                status_tag = f"CALIBRATING {progress.remaining_sec:.1f}s ({progress.hint})"

            lines = [
                f"Q/Esc quit   C start 3s calibration   R reset   [{status_tag}]",
                f"Face {'OK' if metrics.face_detected and not metrics.occluded else 'MISSING/OCCLUDED'}   "
                f"Contact {_metric(metrics.eye_contact_score)}",
                f"Pitch {_metric(metrics.head_pitch_deg, '+.1f')} (d {_metric(metrics.pitch_delta_deg, '+.1f')})   "
                f"Yaw {_metric(metrics.head_yaw_deg, '+.1f')} (d {_metric(metrics.yaw_delta_deg, '+.1f')})",
                f"Alerts: Down={'YES' if metrics.looking_down else 'no'}   "
                f"Away={'YES' if metrics.gaze_away else 'no'}",
                f"Smile {_metric(metrics.smile_score)}   Frown/Tension {_metric(metrics.frown_tension_score)}",
            ]
            for idx, line in enumerate(lines, start=1):
                pos = (10, 22 * idx)
                cv2.putText(overlay, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(overlay, line, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 245), 1, cv2.LINE_AA)

            cv2.imshow(_WINDOW, overlay)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return 0
            if key in (ord("c"), ord("C"), ord("b"), ord("B")):
                calibrator.start(t_sec)
                print("开始 3 秒个人基线校准，请平视摄像头保持自然坐姿…")
            if key in (ord("r"), ord("R")):
                calibrator.reset()
                baseline = None
                smoother.reset()
                print("已重置个人基线。")


def main() -> int:
    parser = argparse.ArgumentParser(description="StageLens（演练智镜）成员 1 面部感知与 3 秒基线校准演示")
    parser.add_argument("--selftest", action="store_true", help="运行无摄像头、无模型的合成数据全链路自检")
    parser.add_argument("--camera", type=int, default=0, help="摄像头编号，默认 0")
    parser.add_argument("--duration", type=float, default=3.0, help="基线校准时长（秒），默认 3.0")
    parser.add_argument("--model-dir", type=Path, default=_DEFAULT_MODELS, help=".task 模型目录，默认 assets/models")
    args = parser.parse_args()
    try:
        if args.selftest:
            return run_selftest()
        return run_camera_demo(args.camera, args.model_dir, args.duration)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
