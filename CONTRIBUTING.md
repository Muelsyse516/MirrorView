# 四人协作指南

StageLens（演练智镜）已公开，直接推送到个人分支需要协作者权限。首次下载时，在原项目之外的新目录打开 PowerShell，执行以下命令。

```powershell
git clone https://github.com/Muelsyse516/StageLens.git
cd StageLens
git branch -a
```

已克隆旧仓库的组员无需重新下载。在原仓库根目录执行以下命令即可更新地址，本地文件夹可以保留原名。

```powershell
git remote set-url origin https://github.com/Muelsyse516/StageLens.git
git fetch origin
```

## 选择自己的分支

| 成员 | 分支 | 主要文件 |
| --- | --- | --- |
| 1 | feat/face-vision | core/vision 下的面部、校准模块和 frontend/js/calibration_hud.js |
| 2 | feat/body-audio-smoother | 肢体、手势、防抖和 core/audio |
| 3 | feat/stream-stage | run.py、后端服务、首页和排练台 |
| 4 | feat/scoring-ai-report | core/documents、core/scoring、backend/routes/settings.py 和复盘页面 |

把下方分支名换成自己的。已有远程分支时 Git 会自动跟踪，尚未创建时从 main 新建。

```powershell
$branch = "feat/face-vision"
if (git branch -r --list "origin/$branch") {
    git switch $branch
} else {
    git switch -c $branch main
}
git branch --show-current
```

确认当前分支正确，再把自己原项目的源码和测试复制到对应目录。保留原项目备份，跳过 .git、虚拟环境、模型、个人简历和录音录像。同名文件先比较差异。新增依赖写入自己的 requirements_memberN.txt，并在 requirements.txt 追加对应的 -r 引用。

## 提交与合并

按 README 安装依赖并运行测试。检查暂存文件，发现误加的文件可用 git restore --staged 文件路径取消暂存。

```powershell
git status --short
git add -p
git status --short
```

新文件要单独执行 `git add 文件路径`。确认所有需要提交的文件已暂存后执行

```powershell
git diff --cached --stat
git diff --cached --check
git commit -m "接入面部校准并补充测试"
git push -u origin HEAD
```

提交说明换成自己的改动。打开 GitHub → Pull requests → New pull request，base 选 main，compare 选个人分支。写明启动方式、测试结果和影响的字段。合并人检查 Files changed 和测试结果，建议使用 Create a merge commit 保留个人提交。

## 合并后查看效果

确认 git status 工作区干净后执行

```powershell
git switch main
git pull --ff-only origin main
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

按 README 运行当前演示。成员 3 合入 run.py 后，按其说明启动并访问日志中显示的地址。下次开发先切回个人分支，执行 `git merge main` 同步主分支。若有冲突，和文件负责人核对，再提交解决结果。可用 `git merge --abort` 退出尚未完成的合并。
