# StageLens（演练智镜）成员 2

肢体与手势指标、语音节奏统计及跨成员可复用的信号防抖。运行环境为 Windows 11、Python 3.14.6 和 MediaPipe Tasks 1.0.1。

## 运行

在项目根目录打开 PowerShell。实验和单元测试使用合成输入，摄像头演示所需文件见 [模型说明](assets/models/README.md)。

```powershell
python -m pip install -r requirements_member2.txt
python -m unittest discover -s tests -v
python tests/bench_experiment.py
python demo_member2.py --help
python demo_member2.py --camera 0
python demo_member2.py --camera 0 --audio --model-dir .\assets\models
```

摄像头窗口中，坐正并按 `B` 即可记录当前肩高。按 `Q`、`Esc` 或关闭窗口退出。`--audio` 使用默认麦克风。OpenCV 使用英文叠加文字，项目报告图表优先查找 Windows 中文字体。

## 模块

| 模块 | 入口与用途 |
| --- | --- |
| `core/vision/body_hand_engine.py` | `BodyHandEngine.detect` 处理 `uint8` BGR 图像，`draw_overlay` 返回绘制骨架的图像副本。 |
| `core/vision/gesture_posture.py` | `GesturePostureAnalyzer.update` 消费 `BodyHandFrame`，`analyze` 接受单独的 Pose 和 Hand 点序列。 |
| `core/vision/smoother.py` | `EMAFilter` 和 `OneEuroFilter` 平滑连续指标，`HysteresisStateMachine` 防抖，`MultimodalMetricSmoother` 按字段组合处理。 |
| `core/audio/rhythm.py` | `analyze_audio` 分析完整音频，`RhythmAnalyzer` 支持分块输入，`MicrophoneRhythmMonitor` 接入 sounddevice。 |

## 成员 1、3、4 联调契约

**时间与坐标**。建议每个视频会话在单一处理线程中使用一套检测引擎、分析器和滤波器。引擎时间用严格递增的非负整数毫秒，省略时用单调时钟。关键点分析和滤波时间用严格递增的秒。回放视频时可显式传入视频时间戳。点的 `x` 向右、`y` 向下，分别按图像宽高归一化。传入 `aspect_ratio=width / height` 做距离与角度的宽高比校正。

**成员 1 的可选输入**。`face_anchor=(nose_x, nose_y)` 可提供鼻尖。`FaceAnchor` 还可提供 `mouth`、`chin`、`left_temple`、`right_temple`、`crown` 及按图像宽度归一化的 `width`。可用的 Pose 0–10 点会补足几何参考。`baseline_shoulder_y` 使用同一机位下中性姿态的 `shoulder_y`，正式校准建议取多个有效帧的中位数。`posture_tilt_deg` 给出当前角度，可由调用方减去中性倾角后再判定告警。

**成员 3 的处理入口**。

```python
from dataclasses import asdict

from core.vision.body_hand_engine import BodyHandEngine
from core.vision.gesture_posture import GesturePostureAnalyzer

analyzer = GesturePostureAnalyzer()
with BodyHandEngine() as engine:
    # frame 为当前摄像头 BGR 图像
    detection = engine.detect(frame)
    metrics = analyzer.update(detection, aspect_ratio=frame.shape[1] / frame.shape[0])
    payload = asdict(metrics)
```

`BodyHandFrame.pose_landmarks` 是单人的点序列，`hand_landmarks` 是逐手的点序列，`handedness` 与手索引对齐。未检出时对应序列为空。`Landmark` 保留可选的 `z`、`visibility` 和 `presence`。可用 `dataclasses.asdict()` 将指标数据类转换成 JSON 兼容字段。传给 `MultimodalMetricSmoother` 的映射只含数字、布尔值或 `None`，分类字符串由调用方随最终布尔状态一起发布。

**成员 4 的视觉字段**。

| 字段 | 含义 |
| --- | --- |
| `posture_tilt_deg` | 画面右端肩点比左端低时为正，单位为度。肩点缺测时为 `null`。 |
| `shoulder_y` | 肩部中点的归一化纵坐标，供校准使用。肩点缺测时为 `null`。 |
| `body_sway_score` | 最近 1.5 秒的肩部中点水平位移标准差除以当前肩宽，范围 `[0, 1]`。肩点缺测时为 `null`。 |
| `shoulder_slouch_delta` | 当前肩高坐标减去基线，正值表示肩部下移。未提供基线或肩点缺测时为 `null`。 |
| `face_touch_detected`、`face_touch_type` | 接触状态和 `face_touch`、`chin_rest`、`hair_touch` 或 `null`。以手掌或指尖到面部区域的距离估算。有足够 Pose 深度时会排除悬在脸前的手。 |
| `hand_gesture_active`、`hand_gesture_energy` | 手掌相对躯干参考点的移动是否达到阈值，以及 `[0, 1]` 活跃度。与脸部发生接触的手不计入。 |

**共用防抖**。使用 `EMAFilter.update(value)` 或 `OneEuroFilter.update(value, timestamp_s)`。`HysteresisStateMachine` 在信号达到高阈值并持续足够时间时进入，在达到低阈值并持续足够时间时退出。状态翻转后进入冷却。组合器同名字段先滤波，再输出防抖布尔值。缺测或省略字段会清理滤波历史并中断状态机的持续计时。状态机保留当前状态，显式传入的 `None` 仍输出 `None`。换人、跳转或新会话时可调用 `reset()`。

**音频字段**。输入可为 `(样本数,)` 或 `(样本数, 声道数)` 的 NumPy 数组，浮点幅度推荐在 `[-1, 1]` 内，整数 PCM 自动归一化。默认采用 16 kHz、20 ms RMS 窗、`0.02` 发声阈值和 `1.25 s` 长停顿阈值。`RhythmAnalyzer.process` 接收任意长度分块，`snapshot` 读取已处理窗口，`finish` 计入末尾短窗。

| 字段 | 含义 |
| --- | --- |
| `duration_sec`、`rms`、`speaking` | 已统计的时长、最近一帧 RMS、最近一帧发声判定。 |
| `speech_ratio` | 达到 RMS 阈值的样本时长占比。 |
| `long_pause_count` | 首次发声之后，达到阈值的每段连续静音各计一次，包含末尾静音。 |
| `longest_pause_sec`、`current_pause_sec` | 首次发声以来的最长静音和当前连续静音时长，单位为秒。 |
| `volume_stability` | 发声帧 RMS 的 `1 / (1 + 变异系数)`，以时长加权。无发声时为 `0`。 |

## 对比实验

- 基线实验按 5 个坐姿高度和 5 个中性倾角组合得到 25 组仿真条件。每组先使用 30 帧中性姿态标定，再在同一批 160 帧上比较统一基线和个人基线。正常帧误报率的分母为该组正常帧数，总体准确率按全部评估帧计算。
- 防抖实验以 30 Hz 生成 30 秒信号，包含三个真实事件、低频漂移、随机噪声和尖峰。误报次数按真实非活动区间内开始的告警计数。进入或退出延迟从真实状态变更时刻算到本区间首次匹配的采样点。漏掉的响应在 JSON 中记为 `null`，延迟均值使用已响应的事件。
- 结果保存在 `outputs/experiments/`，包含 `summary.json`、`baseline_comparison.png`、`debounce_timeline.png` 和 `debounce_metrics.png`。结果对应固定随机种子的仿真输入。
