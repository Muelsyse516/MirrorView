"""成员 1 面部引擎、3 秒个人基线校准、视线表情解算与前端 HUD 逻辑单元测试（无摄像头、无模型即可运行）。"""

from __future__ import annotations

import json
from math import cos, radians, sin
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import mediapipe as mp
import numpy as np

from core.vision.body_hand_engine import Landmark, MissingModelError
from core.vision.calibrator import FaceBaseline, PersonalBaselineCalibrator
from core.vision.face_engine import (
    FACE_MODEL_NAME,
    FaceEngine,
    FaceFrame,
    draw_face_overlay,
    extract_face_anchor,
)
from core.vision.gaze_expression import (
    GazeExpressionAnalyzer,
    create_face_smoother,
    solve_head_pose_from_matrix,
)
from core.vision.gesture_posture import GesturePostureAnalyzer

_ROOT = Path(__file__).resolve().parents[1]


def _rotation_matrix_4x4(
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    roll_deg: float = 0.0,
    scale: float = 1.0,
) -> np.ndarray:
    p, y, r = radians(pitch_deg), radians(yaw_deg), radians(roll_deg)
    # 相机右手系 (+X右, +Y上, +Z朝向镜头)：抬头 (pitch>0) 使 +Z 前向轴向 +Y 仰起，对应绕 +X 旋转 -p
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cos(p), sin(p)], [0.0, -sin(p), cos(p)]])
    ry = np.array([[cos(y), 0.0, sin(y)], [0.0, 1.0, 0.0], [-sin(y), 0.0, cos(y)]])
    # roll > 0 表示图像右端更低（+X 轴向 -Y 旋转）
    rz = np.array([[cos(-r), -sin(-r), 0.0], [sin(-r), cos(-r), 0.0], [0.0, 0.0, 1.0]])
    mat = np.eye(4, dtype=float)
    mat[:3, :3] = (ry @ rx @ rz) * scale
    return mat


def _synthetic_face_landmarks(
    cx: float = 0.5,
    cy: float = 0.35,
    half_width: float = 0.08,
    nose_dx: float = 0.0,
    nose_dy: float = 0.0,
    with_iris: bool = True,
) -> tuple[Landmark, ...]:
    count = 478 if with_iris else 468
    points = [Landmark(cx, cy, 0.0) for _ in range(count)]
    points[1] = Landmark(cx + nose_dx, cy + nose_dy, -0.03)
    points[10] = Landmark(cx, cy - half_width * 1.05, 0.0)
    points[13] = Landmark(cx, cy + half_width * 0.42, -0.01)
    points[14] = Landmark(cx, cy + half_width * 0.48, -0.01)
    points[152] = Landmark(cx, cy + half_width * 1.05, 0.01)
    points[234] = Landmark(cx - half_width, cy - 0.01, 0.04)
    points[454] = Landmark(cx + half_width, cy - 0.01, 0.04)
    points[61] = Landmark(cx - half_width * 0.36, cy + half_width * 0.45, 0.0)
    points[291] = Landmark(cx + half_width * 0.36, cy + half_width * 0.45, 0.0)
    points[33] = Landmark(cx - half_width * 0.55, cy - half_width * 0.30, 0.0)
    points[133] = Landmark(cx - half_width * 0.20, cy - half_width * 0.30, 0.0)
    points[159] = Landmark(cx - half_width * 0.375, cy - half_width * 0.36, 0.0)
    points[145] = Landmark(cx - half_width * 0.375, cy - half_width * 0.24, 0.0)
    points[263] = Landmark(cx + half_width * 0.55, cy - half_width * 0.30, 0.0)
    points[362] = Landmark(cx + half_width * 0.20, cy - half_width * 0.30, 0.0)
    points[386] = Landmark(cx + half_width * 0.375, cy - half_width * 0.36, 0.0)
    points[374] = Landmark(cx + half_width * 0.375, cy - half_width * 0.24, 0.0)
    if with_iris:
        points[468] = Landmark(cx - half_width * 0.375, cy - half_width * 0.30, 0.0)
        points[473] = Landmark(cx + half_width * 0.375, cy - half_width * 0.30, 0.0)
    return tuple(points)


class FaceEngineTests(unittest.TestCase):
    def test_missing_face_model_reports_path_and_download_url(self) -> None:
        with TemporaryDirectory(dir=_ROOT) as directory:
            with self.assertRaises(MissingModelError) as caught:
                FaceEngine(directory)
            message = str(caught.exception)
            self.assertIn(str(Path(directory) / FACE_MODEL_NAME), message)
            self.assertIn("face_landmarker.task", message)
            self.assertIn("https://", message)

    def test_detect_parses_landmarks_blendshapes_and_matrix_with_mock_landmarker(self) -> None:
        vision = mp.tasks.vision
        landmarks = _synthetic_face_landmarks()
        matrix = np.eye(4, dtype=np.float32)
        matrix[0, 3] = 0.25
        with (
            TemporaryDirectory(dir=_ROOT) as directory,
            patch.object(vision.FaceLandmarker, "create_from_options", autospec=True) as make_face,
        ):
            (Path(directory) / FACE_MODEL_NAME).touch()
            detector = MagicMock()
            detector.detect_for_video.return_value = SimpleNamespace(
                face_landmarks=[list(landmarks)],
                face_blendshapes=[[
                    SimpleNamespace(category_name="mouthSmileLeft", score=0.62),
                    SimpleNamespace(category_name="eyeLookDownLeft", score=0.15),
                ]],
                facial_transformation_matrixes=[matrix],
            )
            make_face.return_value = detector
            frame = np.full((6, 8, 3), [5, 15, 200], dtype=np.uint8)

            with FaceEngine(directory) as engine:
                result = engine.detect(frame, 120)
                self.assertTrue(result.face_detected)
                self.assertEqual(result.timestamp_ms, 120)
                self.assertEqual(len(result.face_landmarks), 478)
                self.assertAlmostEqual(result.blendshape_map()["mouthSmileLeft"], 0.62, places=5)
                self.assertIsNotNone(result.transformation_matrix)
                assert result.transformation_matrix is not None
                self.assertAlmostEqual(result.transformation_matrix[0][3], 0.25, places=5)

                image, ts = detector.detect_for_video.call_args.args
                self.assertIsInstance(image, mp.Image)
                np.testing.assert_array_equal(image.numpy_view()[0, 0], [200, 15, 5])
                self.assertEqual(ts, 120)

                with self.assertRaises(ValueError):
                    engine.detect(frame, 120)

            options = make_face.call_args.args[0]
            self.assertIs(options.running_mode, vision.RunningMode.VIDEO)
            self.assertTrue(options.output_face_blendshapes)
            self.assertTrue(options.output_facial_transformation_matrixes)
            detector.close.assert_called_once()

            with self.assertRaises(RuntimeError):
                engine.detect(frame, 150)

    def test_extract_face_anchor_integrates_with_member2_gesture_posture(self) -> None:
        landmarks = _synthetic_face_landmarks(cx=0.48, cy=0.32, half_width=0.09)
        anchor = extract_face_anchor(landmarks)
        self.assertIsNotNone(anchor)
        assert anchor is not None
        self.assertEqual(anchor.nose, (0.48, 0.32))
        self.assertAlmostEqual(anchor.width or 0.0, 0.18, places=6)

        chin_x, chin_y = anchor.chin or (0.48, 0.41)
        hand_on_chin = (Landmark(chin_x, chin_y, 0.0),) * 21
        analyzer = GesturePostureAnalyzer()
        posture = analyzer.analyze(hand_landmarks=[hand_on_chin], timestamp_s=0.0, face_anchor=anchor)
        self.assertTrue(posture.face_touch_detected)
        self.assertEqual(posture.face_touch_type, "chin_rest")

    def test_overlay_preserves_input_and_handles_empty_frame(self) -> None:
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        empty_overlay = draw_face_overlay(frame, FaceFrame(timestamp_ms=0))
        self.assertFalse(empty_overlay.any())

        populated = FaceFrame(timestamp_ms=33, face_landmarks=_synthetic_face_landmarks())
        overlay = draw_face_overlay(frame, populated)
        self.assertTrue(overlay.any())
        self.assertFalse(frame.any())


class HeadPoseAndGazeTests(unittest.TestCase):
    def test_matrix_head_pose_is_scale_invariant_and_matches_signs(self) -> None:
        pose_down = solve_head_pose_from_matrix(_rotation_matrix_4x4(pitch_deg=-18.0, scale=2.5))
        assert pose_down is not None
        self.assertAlmostEqual(pose_down.pitch_deg, -18.0, places=3)
        self.assertAlmostEqual(pose_down.yaw_deg, 0.0, places=3)

        pose_right = solve_head_pose_from_matrix(_rotation_matrix_4x4(yaw_deg=22.0, roll_deg=7.5))
        assert pose_right is not None
        self.assertAlmostEqual(pose_right.yaw_deg, 22.0, places=3)
        self.assertAlmostEqual(pose_right.roll_deg, 7.5, places=3)

    def test_landmark_fallback_estimates_pitch_and_yaw_without_matrix(self) -> None:
        analyzer = GazeExpressionAnalyzer()
        down_face = _synthetic_face_landmarks(nose_dy=0.025)
        right_face = _synthetic_face_landmarks(nose_dx=0.028)

        m_down = analyzer.analyze(down_face, timestamp_s=0.0)
        m_right = analyzer.analyze(right_face, timestamp_s=0.1)
        assert m_down.head_pitch_deg is not None and m_right.head_yaw_deg is not None
        self.assertLess(m_down.head_pitch_deg, -10.0)
        self.assertGreater(m_right.head_yaw_deg, 12.0)

    def test_personal_baseline_eliminates_low_camera_false_looking_down(self) -> None:
        landmarks = _synthetic_face_landmarks()
        # 模拟笔记本摄像头位置偏低：用户正常平视屏幕时头部 pitch 为 -13°
        low_cam_matrix = _rotation_matrix_4x4(pitch_deg=-13.0, yaw_deg=2.0)

        uncalibrated = GazeExpressionAnalyzer().analyze(
            landmarks,
            transformation_matrix=low_cam_matrix,
            timestamp_s=0.0,
        )
        self.assertTrue(uncalibrated.looking_down)

        # 执行 3 秒个人基线校准
        analyzer = GazeExpressionAnalyzer()
        calibrator = PersonalBaselineCalibrator(duration_sec=3.0, min_valid_samples=10)
        calibrator.start(0.0)
        for step in range(20):
            t = step * 0.16
            # 插入一帧偶然低头异常值，验证中位数抗离群干扰
            pitch = -28.0 if step == 7 else -13.0
            m = analyzer.analyze(
                landmarks,
                transformation_matrix=_rotation_matrix_4x4(pitch_deg=pitch, yaw_deg=2.0),
                timestamp_s=t,
            )
            prog = calibrator.update(m, timestamp_s=t, shoulder_y=0.58)

        self.assertEqual(prog.status, "completed")
        baseline = prog.baseline
        assert baseline is not None
        self.assertAlmostEqual(baseline.pitch_deg, -13.0, places=2)
        self.assertAlmostEqual(baseline.shoulder_y or 0.0, 0.58, places=3)
        self.assertEqual(FaceBaseline.from_dict(baseline.to_dict()), baseline)

        # 校准后：同样 -13° 平视不再误报低头；真正低头看稿（-26°）仍准确告警
        calibrated_normal = analyzer.analyze(
            landmarks,
            transformation_matrix=low_cam_matrix,
            timestamp_s=4.0,
            baseline=baseline,
        )
        self.assertFalse(calibrated_normal.looking_down)
        self.assertGreater(calibrated_normal.eye_contact_score or 0.0, 0.90)

        real_reading = analyzer.analyze(
            landmarks,
            blendshapes={"eyeLookDownLeft": 0.45, "eyeLookDownRight": 0.45},
            transformation_matrix=_rotation_matrix_4x4(pitch_deg=-26.0, yaw_deg=2.0),
            timestamp_s=4.2,
            baseline=baseline,
        )
        self.assertTrue(real_reading.looking_down)

    def test_calibrator_rejects_missing_blinking_and_shaking_frames_and_times_out(self) -> None:
        analyzer = GazeExpressionAnalyzer()
        calibrator = PersonalBaselineCalibrator(duration_sec=2.0, max_duration_sec=3.0, min_valid_samples=8)
        landmarks = _synthetic_face_landmarks()

        calibrator.start(0.0)
        p1 = calibrator.update(analyzer.analyze((), timestamp_s=0.2), timestamp_s=0.2)
        self.assertEqual(p1.hint, "no_face")
        self.assertEqual(p1.valid_samples, 0)

        blink_m = analyzer.analyze(
            landmarks,
            blendshapes={"eyeBlinkLeft": 0.85, "eyeBlinkRight": 0.85},
            transformation_matrix=_rotation_matrix_4x4(),
            timestamp_s=0.5,
        )
        p2 = calibrator.update(blink_m, timestamp_s=0.5)
        self.assertEqual(p2.hint, "blinking")
        self.assertEqual(p2.valid_samples, 0)

        # 剧烈摇头帧被拒收，超时后进入 failed
        calibrator.update(
            analyzer.analyze(landmarks, transformation_matrix=_rotation_matrix_4x4(yaw_deg=0.0), timestamp_s=1.0),
            timestamp_s=1.0,
        )
        p_shake = calibrator.update(
            analyzer.analyze(landmarks, transformation_matrix=_rotation_matrix_4x4(yaw_deg=18.0), timestamp_s=1.2),
            timestamp_s=1.2,
        )
        self.assertEqual(p_shake.hint, "hold_still")

        p_fail = calibrator.update(analyzer.analyze((), timestamp_s=3.2), timestamp_s=3.2)
        self.assertEqual(p_fail.status, "failed")
        self.assertEqual(p_fail.hint, "insufficient_samples")

    def test_gaze_away_micro_expressions_and_missing_or_occluded_null_fallback(self) -> None:
        analyzer = GazeExpressionAnalyzer()
        landmarks = _synthetic_face_landmarks()

        away_and_tense = analyzer.analyze(
            landmarks,
            blendshapes={
                "eyeLookOutLeft": 0.72,
                "eyeLookInRight": 0.68,
                "browDownLeft": 0.75,
                "browDownRight": 0.75,
                "browInnerUp": 0.45,
            },
            transformation_matrix=_rotation_matrix_4x4(yaw_deg=14.0),
            timestamp_s=0.0,
        )
        self.assertTrue(away_and_tense.gaze_away)
        self.assertGreater(away_and_tense.frown_tension_score or 0.0, 0.45)

        smiling = analyzer.analyze(
            landmarks,
            blendshapes={"mouthSmileLeft": 0.70, "mouthSmileRight": 0.74, "cheekSquintLeft": 0.40},
            transformation_matrix=_rotation_matrix_4x4(),
            timestamp_s=0.1,
        )
        self.assertFalse(smiling.gaze_away)
        self.assertGreater(smiling.smile_score or 0.0, 0.60)

        # 画面边缘裁切视为遮挡，连续指标须全部为 None（JSON null）
        clipped = _synthetic_face_landmarks(cx=0.03, cy=0.35, half_width=0.08)
        occluded_res = analyzer.analyze(clipped, timestamp_s=0.2)
        self.assertTrue(occluded_res.face_detected)
        self.assertTrue(occluded_res.occluded)
        self.assertIsNone(occluded_res.head_pitch_deg)
        self.assertIsNone(occluded_res.eye_contact_score)
        self.assertIsNone(occluded_res.smile_score)

        empty_res = analyzer.analyze((), timestamp_s=0.3)
        self.assertFalse(empty_res.face_detected)
        self.assertIsNone(empty_res.head_yaw_deg)

    def test_smoother_debounces_brief_glance_and_triggers_on_sustained_reading(self) -> None:
        analyzer = GazeExpressionAnalyzer()
        smoother = create_face_smoother(looking_down_enter_sec=0.30, looking_down_exit_sec=0.20, cooldown_sec=0.10)
        landmarks = _synthetic_face_landmarks()
        neutral_mat = _rotation_matrix_4x4(pitch_deg=0.0)
        down_mat = _rotation_matrix_4x4(pitch_deg=-22.0)

        # 先稳定正视
        for i in range(4):
            m = analyzer.analyze(landmarks, transformation_matrix=neutral_mat, timestamp_s=i * 0.1, smoother=smoother)
            self.assertFalse(m.looking_down)

        # 仅 0.1s 短暂低头看一眼：防抖不应误告警
        glance = analyzer.analyze(landmarks, transformation_matrix=down_mat, timestamp_s=0.4, smoother=smoother)
        self.assertFalse(glance.looking_down)
        recover = analyzer.analyze(landmarks, transformation_matrix=neutral_mat, timestamp_s=0.5, smoother=smoother)
        self.assertFalse(recover.looking_down)

        # 连续低头超过持续时间阈值：稳定触发告警
        triggered = False
        for step in range(1, 8):
            m = analyzer.analyze(
                landmarks,
                blendshapes={"eyeLookDownLeft": 0.5, "eyeLookDownRight": 0.5},
                transformation_matrix=down_mat,
                timestamp_s=0.5 + step * 0.1,
                smoother=smoother,
            )
            triggered = m.looking_down
        self.assertTrue(triggered)


class FrontendHudLogicTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("node"), "未安装 Node.js，跳过前端 JS 纯函数校验")
    def test_calibration_hud_js_pure_state_derivation(self) -> None:
        js_path = (_ROOT / "frontend" / "js" / "calibration_hud.js").as_posix()
        script = (
            f"const hud = require('{js_path}');"
            "const s1 = hud.deriveHudState({face_detected:true, occluded:false, looking_down:true, calibrated:true});"
            "const s2 = hud.deriveHudState({face_detected:true, occluded:false, eye_contact_score:0.92, smile_score:0.5});"
            "const c1 = hud.deriveCalibrationView({status:'collecting', progress:0.5, remaining_sec:1.5, valid_samples:14, hint:'no_face'});"
            "console.log(JSON.stringify({s1, s2, c1}));"
        )
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True, encoding="utf-8")
        out = json.loads(proc.stdout.strip())
        self.assertEqual(out["s1"]["gaze"]["tone"], "danger")
        self.assertTrue(out["s1"]["calibrated"])
        self.assertEqual(out["s2"]["gaze"]["tone"], "good")
        self.assertEqual(out["s2"]["expression"]["tone"], "good")
        self.assertEqual(out["c1"]["hintTone"], "warn")
        self.assertEqual(out["c1"]["remainingText"], "1.5s")


if __name__ == "__main__":
    unittest.main()
