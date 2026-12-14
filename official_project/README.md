# AIC 智能驾驶仿真赛代码仓库

本仓库用于团队同步最新算法控制代码、场景数据提取工具与 VLA 离线采图/训练脚本。

## 目录结构

```text
.
├── main.py                      # 主控脚本（纵向起步/换挡/平顺制动、弯道曲率前瞻、坡道/跟车/超车等）
├── run_official.bat             # Windows 一键启动主控（自动清环回代理并调用本地 .venv）
├── dump_scene.py                # 场景静态/动态数据一键提取工具（采集后自动关闭 SmartCar.exe）
├── run_dump_scene.bat           # Windows 一键启动场景数据提取
├── requirements.txt             # 基础依赖
├── HANDOFF_CARD.md              # 实车物理规律总结与研发约定
└── vla_train/
    ├── capture_vla.py           # VLA 四路相机手动漫游采图与自动打包工具
    ├── run_capture_vla.bat      # Windows 一键启动采图
    └── colab_train_vla_det.ipynb # VLA 目标检测 Colab 训练 Notebook
```

## 快速运行（Windows）

1. 在仓库根目录创建 Python 3.10+ 虚拟环境并安装依赖：

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -U pip
.\.venv\Scripts\pip install metacar==0.4.0 numpy opencv-python pydantic -r requirements.txt
```

2. 启动主控程序（自动监听 `127.0.0.1:5061 / 5063`，随后在元动力客户端中启动任意训练场景即可）：

```bat
run_official.bat
```

> 说明：`main.py`、`dump_scene.py`、`vla_train/capture_vla.py` 及对应 `.bat` 均已内置清理 `HTTP_PROXY / HTTPS_PROXY / ALL_PROXY` 与设置 `NO_PROXY=127.0.0.1,localhost,::1`，防止本机代理软件劫持本地仿真环回端口。

## 协作说明

- 仓库为 **Private** 私有仓库，队友拉取最新代码直接执行 `git pull` 即可。
- 本地运行产生的 `.venv/`、`autodrive.log`、`logs/` 以及 `vla_train/raw_images/`、`vla_train/vla_images.zip` 等大文件均已在 `.gitignore` 中排除，不会污染提交记录。
