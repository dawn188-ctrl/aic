# AIC 仿真赛 · 套二 VLA 研发续接交接卡

> **更新时间**：2026-12-14 09:10  
> **前序会话**：`5e2a0768-86df-47bf-9c2a-dd04fb353490`（前再上序 `6b9a3a5c-7cd3-4129-a3be-9d42768130cb`）  
> **当前节点**：基于全量 `10×4=40` 局真机实测报告（`logs/vla_batch_4x_report.md`，均分 `831.00`，`23/40 >= 1000`），**方案 B（外挂通用 COCO 轻量检测器 `yolox_nano.onnx` 专管车辆补盲）+ P0~P2 全套通用修复**已全部落地并通过双环境编译与 **24/24 离线门禁**；**尚未进行本轮改动后的真机复测**。

---

## 一、必须严格遵守的红线与规则

1. **工作区规则 `E:\AIC\AGENTS.md`（务必遵守）**：
   - 遇到不熟悉的功能，先检索 GitHub 上维护活跃、许可证明确的同类开源项目，优先借鉴验证设计。
   - **泛化性与鲁棒性优先（严禁过拟合训练场）**：正赛任务形式与训练场一致，但地图/区域尺寸、楼栋名与文案措辞、车数/颜色/车型/编号分布、规则组合、路障与动态干扰车排布必然变化；严禁硬编码固定坐标、固定车数、固定颜色/前缀、固定文案或特例分支。
2. **两套代码隔离（继承 `E:\AIC\official_project\HANDOFF_CARD.md`）**：
   - **严禁修改已封版的套一基线**：`main.py`、`parking.py`、`blackbox.py`、`run_official.bat`（2140 分）及 `official_orig\`。
   - **唯一修改范围**：`E:\AIC\official_project\` 下的套二 VLA 文件。
3. **运行与协作约束**：
   - **主 Python 环境**：`E:\AIC\official_project\.venv312\Scripts\python.exe`（Python 3.12，PyCharm 已切换至此；每次改完同时用 `.venv` Python 3.10 过一遍 `py_compile` 保兼容）。
   - **未经用户明确授权，绝不主动启动 `SmartCar.exe` / `metapower_desktop.exe`**。
   - **编码与匿名**：所有代码、脚本、文档须 UTF-8 无 BOM，严禁出现个人姓名、学校名或本机用户目录路径。
   - **物理与协议铁律**：全程 `|a| <= 5.0 m/s²`；`DRIVE` 静止驻停 `brk=0.022`；满舵提前压速 `<= 2.45 m/s`；任务 2/3 提交即结算，巡检结束前严格发 `vla_extension=None`。
4. **本机硬件画像**：AMD Ryzen 7 7735H（8 核 16 线程）+ RTX 4060 Laptop + 16 GB RAM；ONNX Runtime 走 `CPUExecutionProvider` 限 4 线程，不抢仿真器 GPU/显存，评委纯 CPU 机亦可原样运行。

---

## 二、当前套二 VLA 资产现状

| 文件 / 目录 | 规模 | 说明 |
|---|---:|---|
| `E:\AIC\official_project\vla_parser.py` | 356 行 | 文本导航 A.4 逐字切片（含复合动词与 OCR 形近修正）+ 功能区规则解析 + 贴纸归一化 |
| `E:\AIC\official_project\vla_vision.py` | 1228 行 | `VLADetector`（`vla_det.onnx`）+ `CocoVehicleDetector`（`yolox_nano.onnx`）+ 异步双线程 RapidOCR + 锥桶/水马检测 + 针孔反投影 |
| `E:\AIC\official_project\vla_main.py` | 1401 行 | 主控循环、平顺底盘 `VLAChassis`、阿克曼前向圆弧采样 `follow_rollout`（迎面/横穿分流） |
| `E:\AIC\official_project\vla_tasks.py` | 2804 行 | 任务 1（文本导航与扫墙）、任务 2（停车区违规）、任务 3（功能区合规）、卡尔曼多车跟踪与只增不删永久档案 |
| `E:\AIC\official_project\tests\test_vla_offline.py` | 1918 行 | 24 项离线单测与真实帧回归门禁（当前 **24/24 OK，9.21 s**） |
| `E:\AIC\official_project\models\vla_det.onnx` | 10.67 MB | 定制 4 类主模型（`vehicle`、`tricycle`、`sign_board`、`sticker_plate`），权重冻结未动 |
| `E:\AIC\official_project\models\yolox_nano.onnx` | 3.66 MB | Megvii 官方 Apache-2.0 COCO 轻量模型（416×416，BGR 0..255），专做车辆补盲与贴脸下沿修复 |
| `E:\AIC\official_project\logs\vla_batch_4x_report.md` | 158 行 | 改造前全量 10×4=40 局真机基准报告与异常截图索引（`logs\vla_batch_4x_shots\`） |
| `E:\AIC\official_project\logs\manual_probe\` | 9 份探针 | 实拍四摄拼接帧，支撑反面黄牌镜像读牌、辨色、锥桶/水马与背景零误报离线门禁 |

---

## 三、40 局基准成绩与本轮已落地的「方案 B + P0~P2」修复

### 改造前 40 局基准（均分 `831.00`，`23/40 >= 1000`）
- **已稳满分/近满分**：`TextNavParking`（4/4 1000）、`TextNavParking_02`（avg 998.62）、`TextNavParking_04`（4/4 1000）、`ZoneComplianceCheck_02`（4/4 1000）、`ZoneComplianceCheck`（3/4 1000，r4 失分 428.57）。
- **核心短板**：`TextNavParking_03`（avg 720，0/4）、`IllegalParkingDetection_02`（avg 801.79，2/4）、`IllegalParkingDetection_03`（avg 675.08，4/4 撞 SUV）、`ZoneComplianceCheck_03`（avg 320.89，4/4 撞 SUV 且压 15~21 个锥桶/水马）。

### 本轮已落地且已过 24/24 离线门禁的改动
1. **P0-1 · 通用 COCO 车辆补盲 + 迎面/横穿分流 + 被顶短退**：
   - `vla_vision.py`：接入 `CocoVehicleDetector(models/yolox_nano.onnx)`，前视必跑、左右侧视奇偶帧交替跑（空闲实测：1 路前视 `50.0 ms`，4 路巡检 `186.7 ms`）。`_merge_coco_vehicles` 按最高 IoU 对齐，既补主模型漏检，又在主模型仅框到贴脸车上半截时采纳 COCO 完整接地下沿；叠加底边截断距收紧，实测原失败帧 `vla_ZoneComplianceCheck_03_r4/frame_010.png` 从 `7.25 m` 修正为 **`3.34 m` 正前 `(3.31, -0.48)`**。
   - `vla_main.py` & `vla_tasks.py`：`follow_rollout` 严格拆分迎面对冲（`cos_rel < -0.50` 满舵侧逃）与横向/斜向切入（`cos_rel >= -0.50` 禁前冲直接平顺刹停，含 `t±0.40s` 速度不确定度窗口）；停稳遇前向全堵且直冲威胁时发出 `moving_evade_rev` 触发 2.6 m 短距背离倒车。
2. **P0-2 · 锥桶/红水马精准测距 + 接入追车 A\***：
   - `vla_vision.py`：`detect_road_obstacles` 放宽暗光阈值（`S>=150, V>=120, area>=16`），锥桶下沿追加 `+0.32*bh` 黑方座补偿，并将 COCO 车辆框并入排除掩码；`manual_probe` 背景误报门禁通过。
   - `vla_tasks.py`：`ROAD_OBS_HOLD_S` 升至 `15.0 s`，锥桶/水马滚动半径调至 `0.90 / 1.40 m`，并把已确认锥桶/水马注入 `_car_circles()` 供 `CHASE_CAR` A\* 与追车停靠点选址规避。
3. **P1-1 · 文本导航复合动词 + 四向门牌精修与久停扫墙 + 起步标定免误封路**：
   - `vla_parser.py`：`_VERB_RE` 通用支持“找到并停入 / 寻找并泊入”等复合动作（修复 `并停入` 落入 `LocationText` 扣 40 分）；`normalize_ocr_text` 增补 `并旦/井且 -> 并且`。
   - `vla_tasks.py`：新增 `_target_wall_frame` 按世界真方位匹配任意朝向建筑四墙；放开四向门牌精修（排除“停车区/车位”干扰牌）；`PARKED` 满 `8.5 s` 未结算时自动沿目标墙扫牌重停（`PARKED_UNSETTLED_SWEEP`）；首次破冰标定完成前（10 s 宽限内）免除空路误判 `stuck_barrier`。
4. **P1-2 & P2 · 巡检防死锁 + 蓝界倒车守卫 + 弱单帧/远距影分身压制 + 平顺换态**：
   - `vla_tasks.py`：入环前 `PATROL_STATIC_BLOCKED` 切向前移 `entry_pt`（连续 2 次且已在区内直接就地入环），环内受阻同步前推 `loop_idx + 6`；`RECOVER_REV` 纳入 `bounds_rect` 蓝界净距守卫；`_pick_next_chase` 优先前向可达观测面减少原地画圈。
   - `vla_tasks.py` & `vla_main.py`：单帧确认线微调拦住 `0.88/38` 低宽糊字误锁，并对单帧未稳低宽车安排一次近景复核；`_resolve_unique_zone_cars` 压制 `>11 m` 远距遮挡单帧影分身；行进中调用 `hold_drive` 改走 `_step_brake_move` 平顺渐刹。

---

## 四、新会话接手后的下一步行动

1. **先等用户安排本轮改造后的真机复测**（单场景抽测或 10×4 全量批测；未经明确授权不启动模拟器），重点观察：
   - `vla_TextNavParking_03`（`并停入` 不再扣 40 分 + `"西入口"` 门牌精修/扫墙是否命中满分 + 不再空路误封路）；
   - `vla_IllegalParkingDetection_03` & `vla_ZoneComplianceCheck_03`（移动银白 SUV 零撞击 + 锥桶/红水马零压碰 + 仿真器并跑时 `vla_det×4 + yolox_nano×2` 异步帧率是否稳定）；
   - `vla_IllegalParkingDetection_02` & `vla_ZoneComplianceCheck`（入口/环内零死锁、不倒出蓝界、不误锁 `C-08`）。
2. **复测前已识别的 2 个关注点**（如有异常优先排查）：
   - 仿真器高负载并跑时若 4 路巡检异步周期超过 ~260 ms，可把 `yolox_nano` 缩为仅 `cam0` 或降侧视抽检频率（如每 3 帧 1 次）。
   - 若某楼栋正常停稳后结算慢于 8.5 s 导致 `PARKED_UNSETTLED_SWEEP` 提前起车，按实测日志适当上调等待阈值（如 10~11 s）。
3. **每次修改后的标准离线验证命令**：
   ```powershell
   E:\AIC\official_project\.venv312\Scripts\python.exe -m py_compile E:\AIC\official_project\vla_parser.py E:\AIC\official_project\vla_vision.py E:\AIC\official_project\vla_main.py E:\AIC\official_project\vla_tasks.py E:\AIC\official_project\tests\test_vla_offline.py
   E:\AIC\official_project\.venv\Scripts\python.exe -m py_compile E:\AIC\official_project\vla_parser.py E:\AIC\official_project\vla_vision.py E:\AIC\official_project\vla_main.py E:\AIC\official_project\vla_tasks.py E:\AIC\official_project\tests\test_vla_offline.py
   E:\AIC\official_project\.venv312\Scripts\python.exe -m unittest discover -s E:\AIC\official_project\tests -p "test_vla_offline.py" -v
   ```
