"""成员 2 的单元测试，可在无摄像头、无模型的机器上运行。"""

from __future__ import annotations

from math import radians, tan
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import mediapipe as mp
import numpy as np
import sounddevice as sd

from core.audio.rhythm import MicrophoneRhythmMonitor, RhythmAnalyzer, analyze_audio
from core.vision.body_hand_engine import BodyHandEngine, BodyHandFrame, Landmark, MissingModelError, draw_overlay
from core.vision.gesture_posture import FaceAnchor, GesturePostureAnalyzer
from core.vision.smoother import EMAFilter, HysteresisStateMachine, MultimodalMetricSmoother, OneEuroFilter

_ROOT = Path(__file__).resolve().parents[1]


def _pose(x: float = 0.5, y: float = 0.55, tilt: float = 0.0) -> list[Landmark]:
    points = [Landmark(None, None)] * 33
    for index, dx, py in ((0, 0.0, 0.30), (2, -0.05, 0.27), (5, 0.05, 0.27),
                          (7, 0.10, 0.30), (8, -0.10, 0.30), (9, -0.03, 0.365), (10, 0.03, 0.365)):
        points[index] = Landmark(x + dx, py, 0.0)
    offset = 0.15 * tan(radians(tilt))
    points[11] = Landmark(x + 0.15, y + offset)
    points[12] = Landmark(x - 0.15, y - offset)
    return points


def _hand(x: float, y: float) -> tuple[Landmark, ...]:
    return (Landmark(x, y, 0.0),) * 21


class FilterTests(unittest.TestCase):
    def test_ema_weight_and_reset(self) -> None:
        filter_ = EMAFilter(alpha=0.25)
        self.assertEqual(filter_.update(0.0), 0.0)
        self.assertEqual(filter_.update(4.0), 1.0)
        self.assertEqual(filter_.update(4.0), 1.75)
        filter_.reset()
        self.assertEqual(filter_.update(7.0), 7.0)

    def test_ema_reduces_jitter(self) -> None:
        values = np.array([0.0, 1.0] * 50)
        filter_ = EMAFilter()
        self.assertLess(np.std([filter_.update(value) for value in values]), np.std(values) / 3)

    def test_one_euro_uses_elapsed_time(self) -> None:
        slow_clock, fast_clock = OneEuroFilter(beta=0), OneEuroFilter(beta=0)
        for filter_ in (slow_clock, fast_clock):
            self.assertEqual(filter_.update(0.0, 0.0), 0.0)
        self.assertGreater(slow_clock.update(1.0, 0.25), fast_clock.update(1.0, 0.025))

    def test_one_euro_reacts_to_motion(self) -> None:
        base = OneEuroFilter(beta=0)
        adaptive = OneEuroFilter(beta=1)
        for filter_ in (base, adaptive):
            for i in range(15):
                self.assertEqual(filter_.update(0, i / 30), 0)
        basic_step = base.update(1, 0.5)
        adaptive_step = adaptive.update(1, 0.5)
        self.assertLess(basic_step, adaptive_step)
        self.assertLess(adaptive_step, 1)
        self.assertAlmostEqual(adaptive.update(1, 2), 1, delta=0.05)

    def test_invalid_filter_input_leaves_history_intact(self) -> None:
        with self.assertRaises(ValueError):
            EMAFilter(alpha=0)
        with self.assertRaises(ValueError):
            OneEuroFilter(min_cutoff=float("nan"))
        filter_ = OneEuroFilter()
        filter_.update(0, 1)
        for value, timestamp in ((1, 1), (1, 0), (float("inf"), 2)):
            with self.subTest(value=value, timestamp=timestamp), self.assertRaises(ValueError):
                filter_.update(value, timestamp)
        self.assertGreater(filter_.update(1, 2), 0)
        filter_.reset()
        self.assertEqual(filter_.update(8, 0), 8)


class HysteresisTests(unittest.TestCase):
    def test_dead_band_and_exact_thresholds(self) -> None:
        state = HysteresisStateMachine(0.7, 0.3, 0, 0, 0)
        for i, (value, expected) in enumerate(((0.5, False), (0.7, True), (0.5, True), (0.3, False))):
            self.assertIs(state.update(value, float(i)), expected)

    def test_dwell_cancellation_and_cooldown(self) -> None:
        state = HysteresisStateMachine(0.7, 0.3, 0.2, 0.3, 0.4)
        samples = ((0.8, 0.0, False), (0.6, 0.15, False), (0.8, 0.2, False), (0.8, 0.4, True),
                   (0.1, 0.5, True), (0.1, 0.8, True), (0.4, 1.0, True), (0.1, 1.1, True), (0.1, 1.4, False))
        for value, time, expected in samples:
            with self.subTest(time=time):
                self.assertIs(state.update(value, time), expected)

    def test_missing_value_clears_pending_and_reset_restores_initial_state(self) -> None:
        state = HysteresisStateMachine(exit_duration_sec=0.2, cooldown_sec=0, initial_state=True)
        self.assertTrue(state.update(0, 0))
        self.assertTrue(state.update(None, 0.15))
        self.assertTrue(state.update(0, 0.30))
        self.assertFalse(state.update(0, 0.50))
        self.assertFalse(state.state)
        state.reset()
        self.assertTrue(state.state)
        self.assertTrue(state.update(0.5, 0))

    def test_rejects_invalid_parameters_and_reverse_time(self) -> None:
        with self.assertRaises(ValueError):
            HysteresisStateMachine(enter_threshold=0.3, exit_threshold=0.5)
        with self.assertRaises(ValueError):
            HysteresisStateMachine(cooldown_sec=-0.1)
        state = HysteresisStateMachine()
        state.update(0.8, 1.0)
        with self.assertRaises(ValueError):
            state.update(0, 0.9)
        self.assertTrue(state.update(0.8, 1.2))

    def test_multimodal_filter_precedes_state_and_missing_resets_filter(self) -> None:
        smoother = MultimodalMetricSmoother(
            filters={"alert": EMAFilter(0.5), "tilt": OneEuroFilter()},
            states={"alert": HysteresisStateMachine(0.7, 0.3, 0, 0, 0)},
        )
        self.assertEqual(smoother.update({"alert": 0, "tilt": 10, "other": True}, 0),
                         {"alert": False, "tilt": 10, "other": True})
        self.assertFalse(smoother.update({"alert": 1}, 1)["alert"])
        self.assertIsNone(smoother.update({"alert": None}, 2)["alert"])
        self.assertEqual(smoother.update({"alert": 1, "tilt": 20}, 3), {"alert": True, "tilt": 20})
        smoother.reset()
        self.assertFalse(smoother.update({"alert": 0}, 0)["alert"])


class GesturePostureTests(unittest.TestCase):
    def test_tilt_sign_aspect_ratio_and_shoulder_baseline(self) -> None:
        analyzer = GesturePostureAnalyzer()
        slanted = analyzer.analyze(_pose(y=0.63, tilt=20), timestamp_s=0, aspect_ratio=2, baseline_shoulder_y=0.55)
        self.assertAlmostEqual(slanted.posture_tilt_deg, 10.3141048156)
        self.assertAlmostEqual(slanted.shoulder_slouch_delta, 0.08)
        self.assertAlmostEqual(slanted.shoulder_y, 0.63)
        reverse = analyzer.analyze(_pose(tilt=-20), timestamp_s=0.1)
        self.assertAlmostEqual(reverse.posture_tilt_deg, -20)
        self.assertIsNone(reverse.shoulder_slouch_delta)

    def test_sway_accumulates_and_old_samples_expire(self) -> None:
        analyzer = GesturePostureAnalyzer(sway_window_sec=0.25, max_gap_sec=0.5)
        self.assertEqual(analyzer.analyze(_pose(), timestamp_s=0).body_sway_score, 0)
        self.assertGreater(analyzer.analyze(_pose(x=0.62), timestamp_s=0.10).body_sway_score, 0.15)
        self.assertEqual(analyzer.analyze(_pose(x=0.62), timestamp_s=0.40).body_sway_score, 0)

    def test_low_confidence_and_degenerate_shoulders_are_missing(self) -> None:
        pose = _pose()
        analyzer = GesturePostureAnalyzer()
        pose[12] = Landmark(0.35, 0.55, visibility=0.1)
        results = analyzer.analyze(pose, timestamp_s=0, baseline_shoulder_y=0.55)
        self.assertIsNone(results.posture_tilt_deg)
        self.assertIsNone(results.body_sway_score)
        self.assertIsNone(results.shoulder_slouch_delta)
        pose[12] = pose[11]
        self.assertIsNone(analyzer.analyze(pose, timestamp_s=0.1).shoulder_y)

    def test_pose_face_points_alone_support_three_touch_categories(self) -> None:
        face = _pose()[:11]
        cases = ((0.50, 0.30, "face_touch"), (0.50, 0.411, "chin_rest"), (0.50, 0.16, "hair_touch"),
                 (0.10, 0.62, None))
        analyzer = GesturePostureAnalyzer()
        for i, (x, y, expected) in enumerate(cases):
            with self.subTest(kind=expected):
                result = analyzer.analyze(face, [_hand(x, y)], timestamp_s=i / 10)
                self.assertEqual(result.face_touch_type, expected)
                self.assertEqual(result.face_touch_detected, expected is not None)

    def test_optional_face_anchor_overrides_pose_and_can_work_alone(self) -> None:
        analyzer = GesturePostureAnalyzer()
        result = analyzer.analyze(_pose(), [_hand(0.75, 0.30)], timestamp_s=0, face_anchor=(0.75, 0.30))
        self.assertEqual(result.face_touch_type, "face_touch")
        result = analyzer.analyze(hand_landmarks=[_hand(0.42, 0.44)], timestamp_s=0.1,
                                  face_anchor=FaceAnchor(nose=(0.42, 0.30), chin=(0.42, 0.44), width=0.16))
        self.assertEqual(result.face_touch_type, "chin_rest")

    def test_pose_wrist_depth_rejects_hand_in_front_of_face(self) -> None:
        pose = _pose()
        pose[15] = Landmark(0.50, 0.30, -0.50)
        analyzer = GesturePostureAnalyzer()
        self.assertFalse(analyzer.analyze(pose, [_hand(0.50, 0.30)], timestamp_s=0).face_touch_detected)
        pose[15] = Landmark(0.50, 0.30, -0.02)
        self.assertTrue(analyzer.analyze(pose, [_hand(0.50, 0.30)], timestamp_s=0.1).face_touch_detected)

    def test_gesture_motion_is_relative_to_shoulders(self) -> None:
        analyzer = GesturePostureAnalyzer()
        self.assertEqual(analyzer.analyze(_pose(), [_hand(0.26, 0.66)], timestamp_s=0).hand_gesture_energy, 0)
        translation = analyzer.analyze(_pose(x=0.55), [_hand(0.31, 0.66)], timestamp_s=0.1)
        self.assertAlmostEqual(translation.hand_gesture_energy, 0)
        gesture = analyzer.analyze(_pose(x=0.55), [_hand(0.36, 0.66)], timestamp_s=0.2)
        self.assertTrue(gesture.hand_gesture_active)
        self.assertAlmostEqual(gesture.hand_gesture_energy, 5 / 6)

    def test_hand_order_and_face_touch_do_not_create_motion_alerts(self) -> None:
        analyzer = GesturePostureAnalyzer()
        first, second = _hand(0.50, 0.30), _hand(0.78, 0.65)
        analyzer.analyze(_pose(), [first, second], timestamp_s=0)
        self.assertFalse(analyzer.analyze(_pose(), [second, first], timestamp_s=0.1).hand_gesture_active)
        result = analyzer.analyze(_pose(), [second, _hand(0.58, 0.329)], timestamp_s=0.2)
        self.assertTrue(result.face_touch_detected)
        self.assertFalse(result.hand_gesture_active)

    def test_gap_or_missing_hands_restarts_motion_tracking(self) -> None:
        analyzer = GesturePostureAnalyzer()
        analyzer.analyze(_pose(), [_hand(0.25, 0.65)], timestamp_s=0)
        self.assertEqual(analyzer.analyze(_pose(), [_hand(0.55, 0.65)], timestamp_s=1).hand_gesture_energy, 0)
        analyzer.analyze(_pose(), timestamp_s=1.1)
        frame = BodyHandFrame(1200, tuple(_pose()), (_hand(0.25, 0.65),))
        self.assertEqual(analyzer.update(frame).hand_gesture_energy, 0)


class RhythmTests(unittest.TestCase):
    def test_initial_silence_and_empty_audio(self) -> None:
        self.assertEqual(analyze_audio([]).duration_sec, 0)
        silence = analyze_audio(np.zeros(16000))
        self.assertEqual(silence.speech_ratio, 0)
        self.assertEqual(silence.long_pause_count, 0)
        self.assertEqual(silence.longest_pause_sec, 0)
        self.assertEqual(silence.volume_stability, 0)

    def test_long_pause_count_includes_trailing_pause_once(self) -> None:
        audio = np.repeat([0, 0.1, 0, 0.1, 0, 0.1, 0], [800, 300, 100, 200, 700, 100, 500])
        result = analyze_audio(audio, sample_rate=1000, long_pause_sec=0.5)
        self.assertAlmostEqual(result.duration_sec, 2.7)
        self.assertAlmostEqual(result.speech_ratio, 0.6 / 2.7)
        self.assertEqual(result.long_pause_count, 2)
        self.assertEqual(result.longest_pause_sec, 0.7)
        self.assertEqual(result.current_pause_sec, 0.5)
        self.assertAlmostEqual(result.volume_stability, 1)

    def test_chunking_and_partial_frame_match_offline(self) -> None:
        audio = np.repeat([0.1, 0.0, 0.2], [101, 202, 104])
        analyzer = RhythmAnalyzer(1000, long_pause_sec=0.15)
        for start in range(0, len(audio), 13):
            analyzer.process(audio[start:start + 13])
        self.assertEqual(analyzer.snapshot().duration_sec, 0.4)
        expected = analyze_audio(audio, sample_rate=1000, long_pause_sec=0.15)
        self.assertEqual(analyzer.finish(), expected)
        self.assertEqual(analyzer.finish(), expected)
        with self.assertRaises(RuntimeError):
            analyzer.process(audio)
        analyzer.reset()
        self.assertEqual(analyzer.snapshot().duration_sec, 0)

    def test_pcm_and_multichannel_rms_preserves_out_of_phase_audio(self) -> None:
        mono = np.full(320, 16384, dtype=np.int16)
        result = analyze_audio(np.column_stack((mono, -mono)))
        self.assertEqual(result.rms, 0.5)
        self.assertEqual(result.speech_ratio, 1)
        self.assertEqual(analyze_audio(np.full(320, 128, dtype=np.uint8)).rms, 0)

    def test_volume_stability_and_invalid_samples(self) -> None:
        constant = analyze_audio(np.full(1000, 0.1), sample_rate=1000)
        variable = analyze_audio(np.repeat([0.05, 0.15], 500), sample_rate=1000)
        self.assertAlmostEqual(constant.volume_stability, 1)
        self.assertAlmostEqual(variable.volume_stability, 2 / 3)
        for bad in (np.array([np.nan]), np.zeros((2, 2, 2)), np.zeros((2, 0)), np.array([1j])):
            with self.subTest(shape=bad.shape, dtype=bad.dtype), self.assertRaises(ValueError):
                analyze_audio(bad)

    def test_microphone_callback_uses_same_analyzer(self) -> None:
        analyzer = RhythmAnalyzer(1000)
        with patch.object(sd, "InputStream", autospec=True) as stream_factory:
            with MicrophoneRhythmMonitor(analyzer) as microphone:
                options = stream_factory.call_args.kwargs
                self.assertEqual(options["samplerate"], 1000)
                callback = options["callback"]
                callback(np.full((20, 1), 0.1, dtype=np.float32), 20, None, None)
                self.assertEqual(microphone.snapshot().speech_ratio, 1)
                stream_factory.return_value.start.assert_called_once()
            stream_factory.return_value.stop.assert_called_once()
            stream_factory.return_value.close.assert_called_once()


class EngineTests(unittest.TestCase):
    def test_missing_models_reports_paths_and_download_links(self) -> None:
        with TemporaryDirectory(dir=_ROOT) as directory:
            with self.assertRaises(MissingModelError) as caught:
                BodyHandEngine(directory)
            message = str(caught.exception)
            for name in ("pose_landmarker_lite.task", "hand_landmarker.task"):
                self.assertIn(str(Path(directory) / name), message)
                self.assertIn(f"/resolve/main/{name}", message)

    def test_overlay_does_not_mutate_input_and_handles_missing_points(self) -> None:
        frame = np.zeros((80, 100, 3), np.uint8)
        invalid = (Landmark(float("nan"), 0.8), Landmark(-0.1, 0.8), Landmark(0.1, 0.8, presence=0.1))
        self.assertFalse(draw_overlay(frame, BodyHandFrame(0, invalid)).any())
        self.assertFalse(draw_overlay(frame, BodyHandFrame(0)).any())
        pose = [Landmark(None, None)] * 13
        pose[11], pose[12] = Landmark(0.2, 0.5), Landmark(0.8, 0.5)
        hand = (Landmark(0.8, 0.75), Landmark(1.0, 1.0))
        overlay = draw_overlay(frame, BodyHandFrame(0, tuple(pose), (hand,)))
        self.assertEqual(overlay.shape, frame.shape)
        self.assertGreater(overlay[40, 50, 1], 0)
        self.assertGreater(overlay[-1, -1, 2], 0)
        self.assertFalse(frame.any())
        with self.assertRaises(ValueError):
            draw_overlay(np.zeros((0, 20, 3), np.uint8), BodyHandFrame(0))

    def test_real_task_options_image_and_timestamp_with_mock_detectors(self) -> None:
        vision = mp.tasks.vision
        with (
            TemporaryDirectory(dir=_ROOT) as directory,
            patch.object(vision.PoseLandmarker, "create_from_options", autospec=True) as make_pose,
            patch.object(vision.HandLandmarker, "create_from_options", autospec=True) as make_hands,
        ):
            for name in ("pose_landmarker_lite.task", "hand_landmarker.task"):
                (Path(directory) / name).touch()
            pose, hand = MagicMock(), MagicMock()
            pose.detect_for_video.return_value = SimpleNamespace(pose_landmarks=[[Landmark(0.5, 0.3)]])
            hand.detect_for_video.return_value = SimpleNamespace(
                hand_landmarks=[[_hand(0.7, 0.4)[0]]], handedness=[[SimpleNamespace(category_name="Right")]],
            )
            make_pose.return_value.__enter__.return_value = pose
            make_hands.return_value.__enter__.return_value = hand
            frame = np.full((4, 5, 3), [1, 10, 100], dtype=np.uint8)
            with BodyHandEngine(directory) as engine:
                result = engine.detect(frame, 100)
                self.assertEqual(result.pose_landmarks, (Landmark(0.5, 0.3),))
                self.assertEqual(result.handedness, ("Right",))
                self.assertEqual(result.timestamp_ms, 100)
                image, timestamp = pose.detect_for_video.call_args.args
                self.assertIsInstance(image, mp.Image)
                np.testing.assert_array_equal(image.numpy_view()[0, 0], [100, 10, 1])
                hand.detect_for_video.assert_called_once_with(image, timestamp)
                with self.assertRaises(ValueError):
                    engine.detect(frame, 100)
                pose.detect_for_video.assert_called_once()
            self.assertIs(make_pose.call_args.args[0].running_mode, vision.RunningMode.VIDEO)
            self.assertEqual(make_hands.call_args.args[0].num_hands, 2)
            make_pose.return_value.__exit__.assert_called_once()
            make_hands.return_value.__exit__.assert_called_once()
            with self.assertRaises(RuntimeError):
                engine.detect(frame, 101)

    def test_partial_engine_start_releases_first_detector(self) -> None:
        vision = mp.tasks.vision
        with (
            TemporaryDirectory(dir=_ROOT) as directory,
            patch.object(vision.PoseLandmarker, "create_from_options", autospec=True) as make_pose,
            patch.object(vision.HandLandmarker, "create_from_options", side_effect=RuntimeError("invalid model")),
        ):
            for name in ("pose_landmarker_lite.task", "hand_landmarker.task"):
                (Path(directory) / name).touch()
            with self.assertRaisesRegex(RuntimeError, "invalid model"):
                BodyHandEngine(directory)
            make_pose.return_value.__exit__.assert_called_once()


if __name__ == "__main__":
    unittest.main()
