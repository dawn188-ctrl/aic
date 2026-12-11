# dan

AIC·智能驾驶感知与决策仿真专项赛 工作仓库。

## 目录约定

- `src/` — 参赛算法代码（感知 / 决策 / 控制），入口 `src/main.py`
- `docs/` — 赛题拆解、评分规则笔记
- `tools/` — 本地调试脚本

## 环境

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
```

## 说明

- 提交到比赛平台（www.aicomp.cn）的材料需按赛规匿名化，禁止出现姓名、学校等身份标识。
- 大文件（素材包、PPT、权重、数据集）已通过 `.gitignore` 排除，不要强行 `git add -f`。
