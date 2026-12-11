# dan

AIC·智能驾驶感知与决策仿真专项赛 工作仓库。

## 目录约定

```
├─ src/            参赛算法（入口 main.py）
│  ├─ config.py      参数集中处，改参数只开这一个文件
│  ├─ main.py        PlatformAdapter / Policy / Runner 三层
│  ├─ geometry.py    坐标变换、折线投影、曲率
│  ├─ control.py     纵向 PID、加速度限幅、限速、转向
│  ├─ planning.py    Pure Pursuit、速度剖面
│  └─ parking.py     停稳判定、停车精度、车位几何
├─ docs/           赛前沉淀（见 docs/README.md）
└─ requirements.txt
```

## 快速开始

```bash
# 不需要装任何依赖，标准库就能跑
python src/main.py --selftest
```

预期输出 `结果 : PASS`——一辆车在合成场景里直行 40 米、按终点减速停车，
用来验证控制链路没断。拿到 SDK 之前，这就是唯一的可执行验证。

## 架构

三层，换赛题只动中间一层：

| 层 | 职责 | 改动频率 |
|---|---|---|
| `PlatformAdapter` | 和仿真平台交互，**SDK 代码只允许出现在这里** | 一次（SDK 到手时） |
| `Policy` | 决策：目标速度、目标曲率、是否停车 | 按赛题细分时继承重写 |
| `Runner` | 主循环、控周期、记录 | 基本不动 |

## 环境

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

当前 `requirements.txt` 全部注释掉，因为骨架只用标准库。拿到赛题包后再按需放开。

## 说明

- 提交到比赛平台（www.aicomp.cn）的材料需按赛规匿名化，禁止出现姓名、学校等身份标识。
- 大文件（素材包、PPT、权重、数据集）已通过 `.gitignore` 排除，不要强行 `git add -f`。
- 参数别散落在各模块里，统一放 `src/config.py`。赛场上改参数的时间越短越好。
