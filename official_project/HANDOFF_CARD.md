# AIC 仿真赛研发交接卡（可原样发给新会话）

> **更新时间**：2026-12-12 17:05  
> **赛事目标**：AIC·智能驾驶感知与决策仿真专项赛（本科组，全程算法自动控制）  
> **最新里程碑**：**`连续场景5` 全部 14/14 子关一次性完赛并拿下 2140 分**（`16:45~17:00` 局：`frames=26623`、`max_v=12.48 m/s`、**全流程 `peak_|raw_a|=4.61 m/s²`**，零碰撞、零卡死、零压线、零加速度超限）。  
> **当前阶段**：**基础驾驶 + 超车 + 路口 + 泊车 + 连续场景主线已基本定型封版**；下一步正式进入 **模块三 VLA 3 类视觉语言任务** 编码（方案与离线检测模型已在会话 `1a133c02-8949-4b89-b84f-ca407a4c10d5` 完成验收）。

---

## 一、工作铁律与“两套代码隔离”架构约定（新会话必须严格遵守）

1. **两套代码隔离原则（用户已明确拍板）**：
   - **套一（基础单场景 + 泊车 + 连续场景，已验证 2140 分，保持冻结稳态）**：
     - 文件：`E:\AIC\official_project\main.py`、`parking.py`、`blackbox.py`、`run_official.bat`。
     - **严禁在开发 VLA 时顺手改坏套一**（仅留一个收尾待办：最终提交前删掉 `main.py` 顶部处于关闭状态的 `DEBUG_SKIP_TO = ""` 临时调试段）。
   - **套二（VLA 3 类任务独立代码库，本次新开）**：
     - 同样放在 `E:\AIC\official_project\` 下，使用**独立入口与独立模块**（建议 `vla_main.py` + `run_vla.bat` + 按需拆分的精简模块，完全不侵入 `main.py`）；
     - 底层运动控制直接借鉴/复用已实车验证的 Unity 物理规律（平顺破冰、防震荡驻停、`<= 5 m/s²` 踏板限幅、航向与转向极性等），视觉端接入已训练验收的离线 `models/vla_det.onnx` 与本地 `RapidOCR`。
     - （若最终正式提交需要统一入口，收尾阶段再在顶层做 3 行 `if static_data.vla_extension is not None:` 薄分发即可，研发期两套严格解耦。）
2. **唯一修改目录与环境**：
   - 唯一修改目录：`E:\AIC\official_project\`；官方原件备份 `E:\AIC\official_project\official_orig\` **严禁修改**。
   - **严禁复用历史废弃代码**：`E:\AIC\code\`、`E:\AIC\patches\`、`E:\ds AIC\` 为旧废弃工程，**不要直接沿用**；赛规与 API 文档见 `E:\AIC\比赛指南\`。
   - Python 环境：`E:\AIC\official_project\.venv\Scripts\python.exe`（及 `E:\AIC\.venv310\python.exe`，装有 `metacar==0.4.0`、`onnxruntime`、`rapidocr`、`opencv-python`、`numpy`、`scipy` 等；启动前须确认目标解释器已装 `onnxruntime` 与 `rapidocr`）。
   - 代理防护：连接 `127.0.0.1:5061/5063` 的入口脚本均须置 `NO_PROXY=127.0.0.1,localhost,::1` 并清除 `HTTP_PROXY/HTTPS_PROXY/ALL_PROXY`。
3. **实测协作方式**：
   - 默认由用户本人手工拉跑实测，**除非用户明确授权**，否则不主动拉起 `SmartCar.exe` / `metapower_desktop.exe`；
   - 每次改完代码先过 `py_compile` 与离线验证门禁（含实图推理/逻辑断言），再交由用户实测并结合日志复盘。
4. **代码风格与附件六匿名红线**：
   - 简洁、强泛化、最小改动（遵循 `/ponytail` 原则，禁止按场景名或世界坐标硬编码，核心参数集中顶部）；
   - 工程内所有代码、脚本、文档（含本交接卡）须为 **UTF-8 无 BOM**，**严禁**出现个人姓名、学校名或本机系统目录/用户名。

---

## 二、当前工程资产与核心文件清单

| 文件 / 目录 | 规模 | 职责与现状 |
|---|---|---|
| `E:\AIC\official_project\main.py` | 2168 行 | **套一主控（2140 分冻结基线）**：覆盖直行/弯道/环岛/坡道/跟车/急停/变道/双侧死堵超车/5 类路口，遇 `PARKING_SLOT(30)` 自动委托 `ParkingController`；内含已置空 `DEBUG_SKIP_TO = ""`（终版提交前删除） |
| `E:\AIC\official_project\parking.py` | 1163 行 | **套一泊车模块**：统一后轴几何 + 全车身 SAT 泊车（垂直/平行/异形/斜坡 4 类通用，零硬编码） |
| `E:\AIC\official_project\blackbox.py` | 731 行 | **异常黑匣子探针**：`PEAK_ACC` / `EDGE_CLOSE` / `LARGE_CTE` / `OVERTAKE_BLOCKED` / `WAIT_BLK` / `TELEPORT_RETRY` 自动落盘 JSON+相机图至 `logs\blackbox\`，本轮 2140 分定位立大功 |
| `E:\AIC\official_project\models\vla_det.onnx` | 10.17 MB | **已训练并本机 CPU 验收通过的 VLA 离线检测模型**（来自会话 `1a133c02-8949-4b89-b84f-ca407a4c10d5`）：`yolo11n`, `imgsz=640`, `output=(1,8,8400)`, 4 类 `vehicle / tricycle / sticker_plate / sign_board`；**`mAP50 ≈ 0.92`、`mAP50-95 ≈ 0.79`**，纯 CPU `onnxruntime` 实测 **`28.7 ~ 45.7 ms/帧`** |
| `E:\AIC\official_project\models\vla_det_meta.json` | 0.2 KB | 检测模型类别与输入输出元数据（同目录含 `results.png`、`preview_labels.jpg`） |
| `E:\AIC\official_project\logs\scene_dumps\` | 52 文件 | 含全部 3 个 VLA 任务实采首帧与静态结构快照：`文本导航与规范停车`、`停车区违规检测任务`、`功能区合规检测任务`（JSON + `_summary.txt`） |
| `E:\AIC\official_project\dump_scene.py` + `run_dump_scene.bat` | 371 行 | 零动车场景信息采集工具 |
| `E:\AIC\official_project\autodrive.log` | 58738 行 | 完整实测逐帧诊断日志（末尾 `L55430~L58738` 即 2140 分 `连续场景5` 完整记录） |
| `control.py`、`planner.py`、`vla_train\`、`tests\`、`tools\` | 遗留/训练目录 | `vla_train\colab_train_vla_det.ipynb` 为模型训练脚本；`control.py`/`planner.py` 未被 `main.py` 导入，最终收尾时可清理 |

---

## 三、已完成里程碑汇总

- **基础单场景 27/27 元素**：基础驾驶与合流环岛（16/16）、超车（2/2）、路口与信号灯（5/5）、泊车（4/4）均已打通。
- **连续场景 5（14/14 子关一次性完赛，2140 分）**：
  - `连续转弯` → `车辆直行` → `环岛驶入、驶出` → `车辆变道` → `环形转弯` → `绿灯禁行` → `上下坡驻车` → `丁字路口通行` → `十字路口通行` → `复杂路况超车` → `匝道行驶` → `辅路驶入、驶出` → `车辆切出` → `垂直车道泊车`。
  - 关键数据：`frames=26623`（约 15 分 25 秒）、`max_v=12.48 m/s`、**全流程最大绝对加速度仅 `4.61 m/s²`**（仅 1 帧 `>= 4.5`，其余 26,622 帧全部 `< 4.5 m/s²`）。

---

## 四、已实车验证的 Unity (`SmartCar.exe`) 物理规律（VLA 控车直接沿用）

1. **坐标、转向与倒车约定**：
   - 世界航向：`yaw = -math.radians(pose_gnss.ori_z)`；方向盘 `[-1.0, 1.0]` 左负右正。
   - 车身俯仰角 `ori_y` 实时反映坡度；**倒车时 `speed` 带负号**，纵向闭环须用带符号速度。
   - 障碍物 `obs.id` 可能跨车复用，跨帧测速必须按世界坐标近邻匹配。
2. **双动力标定组、1 挡滞后与 2 挡保持铁律**：
   - 首次破冰 `AUTO_CALIB` 自动识别 A 组（`break_thr ≈ 0.0101~0.0108`, `scale ≈ 0.90~0.94`）与 B 组（`break_thr ≈ 0.0052`, `scale ≈ 0.48`）；**平地破冰后必须清零 `slope_boost/stall_sec`**，避免低速二次突冲 `+5.10 m/s²`。
   - **1 挡极速锁死在 `4.78 m/s`** 且 `v < 1.8 m/s` 有 `~0.35~0.40 s` 扭矩滞后；1→2 黄金脉冲为 `0.805` 保持 `0.02 s` → 收回 `0.018` 等结合 `~0.40 s`。
   - **2 挡保持铁律（重大实证）**：只要不切出 `GearMode.DRIVE`，Unity 即使在红灯停 14 s 或 `+10.4°` 陡坡停 4.8 s 也会 **100% 保持 2 挡**；只有切入 `PARKING`/`REVERSE` 才会退回 1 挡。
3. **静止轮速震荡与满舵搓胎双红线（VLA 必防 `|a| > 5 m/s²` 扣 50 分！）**：
   - 平地 `DRIVE` 静止驻停用 **`brk = 0.022`**（`>= 0.075` 必引发 `±6~7.7 m/s²` 轮速震荡）；只有收到 `gear == PARKING` 真实回显后才下发 `brk = 1.0`。
   - **满舵搓胎红线**：即便 `brk = 0`，满舵（`|str| > 0.85`）只要 `v > 3.0 m/s` 就会搓出 `-5.5 ~ -6.4 m/s²`；90° 急折角/大舵角（`|str| > 0.55`）或大航向偏差（`> 0.35 rad`）须提前压速至 **`<= 2.45 m/s`**。
4. **斜坡驻停、过顶与下坡已验证参数（供参考）**：
   - `+10.4°` 上坡入停 `v > 0.70` 纯重力滑行 `brk = 0`（防 0.25 s 滞后叠刹 `-5.96`）；2 挡 D 挡驻停 `brk = 0.080` + 停点前移 `+0.12 m`（零位置误差且抖动 `<= ±2.8`）；放行即预载 `uphill_sin * 0.65`；陡上坡限速 `7.5 m/s` 消坡顶失载；陡下坡限速 `6.0 m/s` + 刹车上限 `<= 0.067` + 目标减速度 `-1.70`。
5. **VLA 专属生命周期与协议红线（详见 `aic-scene-submission-and-lifecycle` 与 `aic-vla-parking-violation-playbook`）**：
   - **离线零外网推理**：只用本地 `vla_det.onnx`（`onnxruntime`）+ 本地异步 `RapidOCR`（禁止在 30 Hz 控制循环同步跑 OCR，预热未就绪前强制 `DRIVE + brk=0.022 + vla_extension=None`）。
   - **“提交即结算”铁律**：`停车区违规检测任务`（`ParkingResult`）与 `功能区合规检测任务`（`FunctionZoneResult`）一旦发出非空结果会在 `~0.1 s` 内立即结算锁屏，巡检完成前必须严格发 `vla_extension=None`，绝不可提前发空列表 `[]`！
   - **`文本导航与规范停车`**：400 分语义四字段（`TimeText / LocationText / ActionText / OcrText`）按 Levenshtein 逐字切片评分；提交 `text_info` 不会提前结束，需开进真实目标区并停稳；注意 100 s 限时与车牌文案随机化。
   - **停放车辆不在 `msg.obstacles` 中**：`停车区违规检测` 的违停车辆只能靠四路相机（`ego_rgb_cams`）+ `vla_det.onnx` 检车与车顶黄牌 `sticker_plate` + OCR 读号 + 世界坐标投影去重建图。

---

## 五、下一阶段研发路线图（套二 · VLA 独立开发）

1. **先读参考资料（不盲写）**：
   - 读取三份实采快照：`E:\AIC\official_project\logs\scene_dumps\` 下 `文本导航与规范停车`、`停车区违规检测任务`、`功能区合规检测任务` 的 `_summary.txt` 与 JSON；
   - 读取本地经验手册：`aic-vla-parking-violation-playbook` 与 `aic-scene-submission-and-lifecycle`；
   - 如需核对 VLA 方案细节，可参考规划会话 `1a133c02-8949-4b89-b84f-ca407a4c10d5`。
2. **搭建套二独立 VLA 最小骨架（`E:\AIC\official_project\vla_main.py` + `run_vla.bat`）**：
   - 轻量化底盘控制底座（低速平顺起步/巡航/精准停车/满舵限速，全程死守 `|a| <= 5.0 m/s²`）；
   - 离线视觉感知模块：加载 `models/vla_det.onnx`（`vehicle / tricycle / sticker_plate / sign_board`）+ 后台异步 `RapidOCR` 工作线程（绝不阻塞 30 Hz 主循环）。
3. **分任务逐一攻克与实测验收（建议按由简到繁推进）**：
   - **任务 1 · `文本导航与规范停车`**：入口读大黄牌（`sign_board` → `RapidOCR` → 四字段逐字切片）→ 限速约束 + 导航开到目标建筑/车位/入口区 → 停稳提交 `text_info`；
   - **任务 2 · `停车区违规检测任务`**：四路相机 + `vla_det.onnx` 检测 `vehicle` / `sticker_plate` → 相机外参/内参测距建图 + 判定是否落入 `RESTRICTED_PARKING` → 环场巡检覆盖全部区域后一次性提交 `ParkingResult`；
   - **任务 3 · `功能区合规检测任务`**：读入口/区域规则牌（`sign_board`）+ 区分 `vehicle` 与 `tricycle`（模型实测 0.98 精准区分蓝轿车与三轮车）+ 读贴纸号（`sticker_plate`）→ 汇总全部违规项后一次性提交 `FunctionZoneResult`。
4. **后续收尾阶段（VLA 全通后）**：
   - 推进 **模块四 · 多车协同**（`metacar-multiagent`，端口 `9100`）；
   - 回归验证 `连续场景1~4`；
   - 清理套一 `main.py` 临时 `DEBUG_SKIP_TO` 开关及未使用的历史残留文件（`control.py`、`planner.py`），按附件六要求打包交付。

---

## 六、新会话开场建议指令（可直接复制）

> 请先阅读 `E:\AIC\official_project\HANDOFF_CARD.md`，了解我们 AIC 仿真赛当前进度（基础+连续场景套一已跑出 `连续场景5` 2140 分并封版）和工作铁律。  
> 接下来我们开始开发**独立的一套 VLA 代码**（不修改已封版的 `main.py` / `parking.py`），VLA 方案与离线模型 `models/vla_det.onnx` 已在会话 `1a133c02-8949-4b89-b84f-ca407a4c10d5` 中敲定验收。请先阅读 `logs/scene_dumps/` 里 3 个 VLA 场景的快照摘要和本地 VLA skill，给出套二 VLA 代码的最小模块拆分方案，然后我们从【`文本导航与规范停车` / `停车区违规检测任务` / `功能区合规检测任务`】开始写代码。
