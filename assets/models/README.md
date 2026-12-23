# 成员 2 的 MediaPipe 模型

下载下列文件并将文件名保持为表中的名称。默认目录为项目根目录下的 `assets/models/`。可以通过演示的 `--model-dir` 参数或 `BodyHandEngine(model_dir=...)` 指定其他目录。

| 文件 | 用途 | 下载 |
| --- | --- | --- |
| `pose_landmarker_lite.task` | 单人姿态与 Pose 面部关键点 | [Pose Landmarker Lite 下载](https://huggingface.co/litert-community/MediaPipe-PoseLandmarker-Lite/resolve/main/pose_landmarker_lite.task) |
| `hand_landmarker.task` | 双手关键点与左右手分类 | [Hand Landmarker 下载](https://huggingface.co/litert-community/MediaPipe-HandLandmarker-Full/resolve/main/hand_landmarker.task) |

模型信息及来源见 Google AI Edge 文档。[Pose Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker) · [Hand Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker)

运行 `python demo_member2.py --camera 0` 即可加载模型。缺少模型时，演示会列出缺失文件的绝对路径和下载地址。
