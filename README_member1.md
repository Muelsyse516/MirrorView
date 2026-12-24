# StageLens（演练智镜）成员 1

面部视觉感知、3 秒个人基线校准、视线/微表情指标解算及前端校准引导与实时 HUD 组件。运行环境对齐仓库主线（Windows 11、Python 3.14、MediaPipe Tasks 1.0.1），**无需录制任何个人脸部训练数据**。

## 运行与测试

在项目根目录打开 PowerShell。单元测试与 `--selftest` 全部使用合成关键点与旋转矩阵，**无需摄像头、无需下载模型文件**即可直接验证：

```powershell
python -m pip install -r requirements_member1.txt
python -m unittest discover -s tests -v
python demo_member1.py --selftest
```

若后续需要连接真机摄像头实时体验，请先下载面部预训练模型文件到 `assets/models/`（见下方模型下载方式），再执行：

```powershell
python demo_member1.py --camera 0
```

窗口中平视镜头按 `C`（或 `B`）开启 **3 秒动态个人基线校准**，按 `R` 重置基线，按 `Q` 或 `Esc` 退出。

## 模型下载方式

将文件命名为 `face_landmarker.task` 并放入 `assets/models/`（已在 `.gitignore` 排除，切勿提交入库）：

| 文件 | 用途 | 下载地址 |
| --- | --- | --- |
| `face_landmarker.task` | 468/478 面部关键点 + 52 维 Blendshapes + 4×4 变换矩阵 | [Google 官方直链](https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task) · [Google AI Edge 文档](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |

PowerShell 一键下载命令：

```powershell
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task" -OutFile ".\assets\models\face_landmarker.task"
```

## 模块清单

| 文件 | 核心入口与职责 |
| --- | --- |
| `core/vision/face_engine.py` | `FaceEngine.detect` 处理 `uint8` BGR 帧，输出不可变 `FaceFrame`；`extract_face_anchor` 生成成员 2 的 `FaceAnchor`；`draw_face_overlay` 绘制轻量面部轮廓副本。 |
| `core/vision/calibrator.py` | `PersonalBaselineCalibrator` 实现 **3 秒个人基线校准**（剔除眨眼/遮挡/剧烈晃动帧，取中位数抗离群干扰，并支持同步聚合成员 2 的 `shoulder_y`）。 |
| `core/vision/gaze_expression.py` | `GazeExpressionAnalyzer` 解算头部 Pitch/Yaw/Roll（矩阵主解算 + 关键点几何兜底）、低头念稿 `looking_down`、视线飘忽 `gaze_away`、微笑亲和度、皱眉紧张度及缺测 `None` 兜底；`create_face_smoother` 复用成员 2 的 `MultimodalMetricSmoother`。 |
| `frontend/js/calibration_hud.js` | 零依赖前端组件 `CalibrationHUD`：3 秒环形倒计时校准动态引导层 + 实时视线/表情/校准 HUD 状态灯，兼容 `<script>` 全局引入与模块化导入。 |
| `tests/test_face_calibration.py` | 面部引擎、3 秒校准、低机位误报消除、视线/微表情、防抖联动、成员 2 锚点对接及前端状态纯函数的完整单元测试。 |

## 与成员 2、3、4 的联调接口契约

### 1. 成员 3 后端串联示例（同时驱动成员 1 与成员 2）

```python
from core.vision.body_hand_engine import BodyHandEngine
from core.vision.calibrator import PersonalBaselineCalibrator
from core.vision.face_engine import FaceEngine
from core.vision.gaze_expression import GazeExpressionAnalyzer, create_face_smoother
from core.vision.gesture_posture import GesturePostureAnalyzer

face_analyzer = GazeExpressionAnalyzer()
face_smoother = create_face_smoother()
calibrator = PersonalBaselineCalibrator(duration_sec=3.0)
body_analyzer = GesturePostureAnalyzer()

with FaceEngine() as face_engine, BodyHandEngine() as body_engine:
    # frame 为当前 BGR 帧，timestamp_ms 严格递增
    face_frame = face_engine.detect(frame, timestamp_ms)
    body_frame = body_engine.detect(frame, timestamp_ms)
    aspect = frame.shape[1] / frame.shape[0]

    face_metrics = face_analyzer.update(
        face_frame,
        aspect_ratio=aspect,
        baseline=calibrator.baseline,
        smoother=None if calibrator.status == "collecting" else face_smoother,
    )
    body_metrics = body_analyzer.update(
        body_frame,
        aspect_ratio=aspect,
        face_anchor=face_metrics.face_anchor,
        baseline_shoulder_y=calibrator.baseline.shoulder_y if calibrator.baseline else None,
    )

    if calibrator.status == "collecting":
        cal_progress = calibrator.update(
            face_metrics,
            timestamp_s=timestamp_ms / 1000.0,
            shoulder_y=body_metrics.shoulder_y,
        )
```

### 2. WebSocket `face` 字段约定（供成员 3 推送、成员 4 按题/按页聚合）

无人入镜或面部严重遮挡/出界时，连续数值字段统一为 `null`（Python `None`），符合 `docs/interfaces.md`“缺测数值用 `null` 表示，不计入平均值”的约定：

| 字段 | 类型 | 含义 |
| --- | --- | --- |
| `face_detected` | `bool` | 当前帧是否检出人脸。 |
| `occluded` | `bool` | 人脸核心锚点是否出界、过小或受遮挡（为 `true` 时连续指标输出 `null`）。 |
| `calibrated` | `bool` | 当前指标是否已应用 3 秒个人基线补偿。 |
| `head_pitch_deg`、`head_yaw_deg`、`head_roll_deg` | `float \| null` | 头部俯仰（抬头正/低头负）、偏航（向画面右正）、横滚（右侧下倾正），单位度。 |
| `pitch_delta_deg`、`yaw_delta_deg` | `float \| null` | 相对个人中性基线的俯仰与偏航偏移角（度）。 |
| `gaze_horizontal`、`gaze_vertical` | `float \| null` | 归一化眼球水平与垂直视线偏移，范围 `[-1, 1]`（向下为负）。 |
| `eye_contact_score` | `float \| null` | `[0, 1]` 眼神聚焦得分，越高表示直视镜头越稳定。 |
| `looking_down_score`、`gaze_away_score` | `float \| null` | `[0, 1]` 瞬时低头度与视线偏离度原始分。 |
| `looking_down` | `bool` | **低头念稿告警**（接 `create_face_smoother()` 后为迟滞防抖布尔状态）。 |
| `gaze_away` | `bool` | **视线飘忽告警**（接 `create_face_smoother()` 后为迟滞防抖布尔状态）。 |
| `smile_score` | `float \| null` | `[0, 1]` 微笑亲和度。 |
| `frown_tension_score` | `float \| null` | `[0, 1]` 皱眉与唇部紧绷度。 |
| `blink_score` | `float \| null` | `[0, 1]` 闭眼/眨眼程度。 |
| `face_scale` | `float \| null` | 按图像宽度归一化的双侧太阳穴间距 `(0, 1]`。 |

### 3. 前端校准与 HUD 组件挂载方式（供成员 3 排练台页面调用）

```html
<script src="js/calibration_hud.js"></script>
<script>
  const hud = new CalibrationHUD({
    container: document.getElementById("video-preview-container"),
    onRequestStart: () => fetch("/api/session/calibrate", { method: "POST" }),
    onComplete: (baseline) => console.log("个人基线已生效:", baseline),
  });

  // 在 10Hz WebSocket onmessage 中直接喂入数据包 { face, calibration }
  ws.addEventListener("message", (event) => {
    hud.handleSocketMessage(JSON.parse(event.data));
  });
</script>
```
