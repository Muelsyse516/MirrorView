# StageLens（演练智镜）模拟面试

目前可独立测试成员 2 的体态、手势、语音节奏和防抖模块。其他成员的代码合入后，再通过统一网页查看逐题反馈。当前没有 Web 启动入口。

## 在 Windows 上运行

在仓库根目录打开 PowerShell。现有模块的开发环境为 Python 3.14.6。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe tests/bench_experiment.py
Invoke-Item .\outputs\experiments
```

以上测试和图表使用合成数据，无需摄像头。若要体验实时检测，按[模型说明](assets/models/README.md)准备两个模型，再执行

```powershell
.\.venv\Scripts\python.exe demo_member2.py --camera 0 --audio
```

坐正后按 B 记录肩高，按 Q 退出。只测视频可去掉 `--audio`。

## 加入开发

请先看[组员操作指南](CONTRIBUTING.md)和[接口约定草案](docs/interfaces.md)。成员 2 的完整字段及实验设计见[模块说明](README_member2.md)。
