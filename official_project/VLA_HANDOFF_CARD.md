# AIC 仿真赛 · 套二 VLA 研发续接交接卡

> **更新时间**：2026-12-15 11:12  
> **前序会话**：`98cf092f-18cd-4705-bf78-6a95d8926ec5`（更早：`3f2f8f4d-735b-4f4d-9595-73f463acb6ee`）  
> **外部批量实测会话**：`cf6185e6-7b0d-4039-a273-f909cb4a2697`（已干净收尾，无残留 `SmartCar.exe` / `vla_main.py`；**未经用户明确指令绝不发消息或启动仿真器**）  
> **团队 GitHub 仓库**：`https://github.com/dawn188-ctrl/aic`（远端 `main` 停在第八轮 `7867b45`；第九~十轮 3 入口彻底独立瘦身与修复**待真机验证后再推送**）  
> **最新赛制确认（用户 12/14 23:27 同步）**：不再限制单脚本打通全部场景，**允许不同场景使用独立入口脚本运行**（但各场景内部仍严禁针对训练场硬编码坐标/车数/编号，必须保持正赛泛化性）。  
> **当前节点**：已完成 **3 个 VLA 独立目录彻底物理隔离 + 瘦身**（`vla_dynamic_frozen/`、`vla_static/`、`vla_textnav/`，仅共享只读 `models/` 权重）、34/34 离线单测全绿、双环境 17 文件 `py_compile` (`0/0`)、`HYGIENE_OK`；另已为队友实测包 `厂仓V1V2_VLA_实测包_20261215_R2` 配好独立 `.venv312` 并通过 `00_check.bat` 自检。套一基线零改动。

---

## 一、必须严格遵守的红线与规则

1. **工作区规则 `E:\AIC\AGENTS.md`（务必遵守）**：
   - 遇到不熟悉的功能，先检索 GitHub 上维护活跃、许可证明确的同类开源项目，优先借鉴验证设计。
   - **泛化性与鲁棒性优先（严禁过拟合训练场）**：正赛的地图/区域尺寸、楼栋名与文案措辞、车数/颜色/车型/编号分布、规则组合、路障与动态干扰车排布必然变化；严禁硬编码固定坐标、固定车数、固定颜色/前缀、固定文案或特例分支。
   - **拒绝迎合，遇疑直问（严禁凭空猜测）**：对需求或假设存疑、或缺少日志/截图无法定位出错点时，严禁臆测根因或盲目修改，直接向用户提问并说明所需信息。
2. **两套代码隔离 + 场景范围**：
   - **严禁修改已封版的套一基线**：`main.py`、`parking.py`、`blackbox.py`、`run_official.bat`（2140 分）及 `official_orig\`。
   - **唯一修改范围**：`E:\AIC\official_project\` 下的套二 VLA 文件（`vla_*.py`、`tests\test_vla_offline.py`）。
   - **已暂缓场景**：`文本导航泊车任务（三）`（147 培训基地西入口）已按用户要求暂时搁置，先聚焦巡检类场景。
   - **命名约定**：对话与文档一律使用中文全称（如 `功能区合规检测任务（三）`、`停车区违规检测任务（三）`），不使用英文缩写代号。
3. **运行、协议与物理铁律**：
   - **主 Python 环境**：`E:\AIC\official_project\.venv312\Scripts\python.exe`（Python 3.12）；每次改完同时用 `.venv`（Python 3.10）跑一遍 `py_compile` 保兼容。
   - **未经用户明确授权，绝不启动 `SmartCar.exe` / `metapower_desktop.exe` 或向外部实测会话发指令**。
   - **编码与匿名**：所有代码/文档须 UTF-8 无 BOM，严禁出现个人姓名、学校名、本机用户目录路径或会话 ID（除本交接卡头部外）。
   - **已确认官方底层机制（12/14 群聊确认）**：
     - `pose_gnss.vel_x / vel_y` 是**车体系瞬时纵/横向速度**（可直接用于零延迟侧推与过弯侧滑监控）。
     - `main_vehicle.brake` 回显仅代表控制器收到指令，车轮实际制动力还有动力学平滑滞后（约 `0.25~0.35 s`）；油门/刹车/转向均采用**最新值覆盖（不排队）**。
     - 平台仅在整局初始化时屏蔽起步抖动；**局中停车再起步仍严格计入 `|a| <= 5.0 m/s²`（超限扣 50 分）**。
     - 全部 6 个巡检场景（`停车区违规检测任务（一/二/三）`、`功能区合规检测任务（一/二/三）`）协议 `obstacles` 均为空 `{}`，停放车、移动车、锥桶与红水马只能靠四路相机纯视觉建图与定位。

---

## 二、当前套二 VLA 资产现状

| 文件 / 目录 | 规模 | 说明 |
|---|---:|---|
| `E:\AIC\official_project\run_vla_dynamic.bat` + `vla_dynamic_frozen\` | 6,932 行（4 文件封存） | **入口 1（带移动 SUV 动态巡检封存版）**：100% 锁死 `1148.83` 分 / `58 s` 零碰撞高分代码，共享 `models\` 权重，**严禁在静态/文本导航会话修改此目录** |
| `E:\AIC\official_project\run_vla_static.bat` + `vla_static\` | 4,355 行（**-38.4%**） | **入口 2（纯静态巡检瘦身独立版）**：`main=1196 / tasks=1978 / vision=1051 / parser=130`，彻底删除文本导航、2 档高速、COCO 补盲与移动车卡尔曼/侧逃/流向翻转代码 |
| `E:\AIC\official_project\run_vla_textnav.bat` + `vla_textnav\` | 3,446 行（**-51.3%**） | **入口 3（文本导航 2 档高速瘦身独立版）**：`main=1174 / tasks=1192 / vision=854 / parser=226`，彻底删除巡检底座、圆角跑道、阿克曼 rollout 与贴纸/颜色/三轮车识别代码 |
| `E:\AIC\official_project\vla_*.py` + `run_vla.bat` | 7,070 行（统一兼容参考） | 根目录原三合一基线代码，留作历史对照与旧单测兼容，3 个专责会话调优改各自独立目录即可 |
| `E:\AIC\official_project\tests\test_vla_offline.py` | 3,413 行 | 34 项离线单测与三独立包回归门禁（当前 **34/34 OK，16.06 s**） |
| `E:\AIC\official_project\models\vla_det.onnx` / `yolox_nano.onnx` | 10.7 / 3.7 MB | 定制 4 类主模型 + Megvii Apache-2.0 COCO 车辆补盲模型（仅只读共享，CPU 4 线程） |
| `E:\AIC\official_project\厂仓V1V2_VLA_实测包_20261215_R2\厂仓V1V2_VLA_实测包_20261215_R2\` | 独立 `.venv312` | **队友厂仓 v1/v2 + VLA 实测包**：已配好同目录 `.venv312`（`metacar 0.4.0` + `metacar-multiagent 0.1.4` + `rapidocr 3.10.1` 含 3 模型），`00_check.bat` 返回 `0`、`py_compile` 全过，未动源码与主 `.venv312`（注意 `logistics\main.py` 未清代理，开系统代理时需留意） |
| `E:\AIC\official_project\logs\vla_retest3_report.md` | — | 复测三 15 局基线报告（随后已完成第四~十轮迭代） |

---

## 三、已落地的第四~十轮关键迭代（全部通过 34/34 离线门禁）

1. **第四轮（对准复测三 15 局报告与 `停车区违规检测任务（三）` 1100+ 历史对标）**：
   - **移动车持续闩锁 `moving_latched`**（`vla_tasks.py`）：确认移动车后多相机切换/过弯期间不熄火（直到卡尔曼观测连续停稳 `>= 1.4 s` 才解闩），期间禁吸邻车贴纸/禁冻锚点。
   - **转角速度 `yaw_rate` 噪声补偿**：替换原 `17.5 m` 硬截断，恢复开局静止 4 帧捕获 `20.4 m` 顺流车提前翻环（`停车区违规检测任务（三）`），同时转弯期抬高门槛压掉静态场假移动。
   - **后追 TTC 判据 + 开放区 `zone_out_pen`**：`follow_rollout` 按纵向接近速 `closing_v` 与 `TTC <= 4.2 s` 判定后追威胁，修复 `in_core_or_evading` 对同车道同速跟车误拉警报；无围墙停车区目标在区内时叠加向内柔引导防左冲出界。
   - **单帧 OCR 提阈与镜像复核**：`_is_sticker_confirmed` 提至 `0.84 / 48 px`，单帧 `<0.92` 入 `verify=True` 补查；黄顶牌镜像对决门槛提至 `<0.95`。
2. **第五轮（对准 15:27 `功能区合规检测任务（三）` 录屏：6/6 已认全却拖到 108 s + 巡检车速偏慢）**：
   - **红水马物理顶高 + 外观纠偏 `is_road_barrier_box`**（`vla_vision.py`）：基于针孔几何 $H_{\text{top}} = z_{\text{cam}} \cdot \frac{y_2 - y_1}{y_2 - c_y} \le 1.32\text{ m}$ + 纯红/橙无车窗轮胎暗区（`ro_r >= 0.14, dk_r <= 0.08`），在非 COCO/非带牌框上将误检 `vehicle/tricycle` 纠偏为 `barrier`（实测全量探针真实车 **0 误伤**，红水马 **12/12 命中**），根治完圈追水马不交卷。
   - **3 圆盘倒车远离放行**（`vla_tasks.py`）：`_reverse_arc_clearance` 扩展至全车身 3 圆盘，贴侧停放车倒车远离时不再 `2~8 cm` 秒退死磨。
   - **巡检提速 + 12 m 前瞻**：16:17 实测 EP 1 已实现 **`60.7 s` 完圈交卷、`max_v = 3.63 m/s`、`peak_|raw_a| = 3.87 m/s²`（零加速度扣分、零倒车、零追水马、6/6 全对）**。
3. **第六轮（对准 16:18~16:24 EP 2~EP 4 实测与 `pose_gnss.vel_y` 优化，最新待实测）**：
   - **堵死水马闪烁气泡**：`is_road_barrier_box` 覆盖 `tricycle`；`_ingest_snapshot` 入轨前拦截落在已确认水马 `2.3 m` 内的无牌框，不再闪出 `2.05 m` 假车挡住内侧逃生口。
   - **后追侧逃优先向内 + 限舵防失速**：有围墙区遇后方快车叠加 `rear_out_pen` 向内场引导，预测步速 `v_pred` 对齐 `>= 2.65 m/s`，后追侧逃舵角上限由 `0.95` 收至 `0.74`（杜绝 EP 2/EP 3 满舵掉速至 `1.2 m/s` 被追尾）。
   - **严控区内追车 + 巡检直道定在 `3.70 m/s`（`13.3 km/h`）甜点**：`_in_chase_zone` 拒追区外鬼影（如 `(24.1, 26.0)`）；配合执行器 `~0.3 s` 制动滞后，`PATROL_V_ZONE = 3.70` / `PATROL_V_RING = 3.65`。
   - **落地 `pose_gnss.vel_y` 收益**：`VLAChassis` 新增零延迟 `is_being_pushed()`（`|vel_y| >= 0.85` 低速侧推或 `>= 1.35`）、侧滑不计 `still_sec`（`|vel_y| < 0.15`）、常规过弯 `|vel_y| > 0.55` 自动轻度压速，日志补打 `vy=` 与 `peak_|vy|=`。
4. **第七轮（全周侧相补盲 + 弯外侧相机优先 + 大半径圆角 + 斜向交汇让行，已真机实测上榜）**：
   - **全周侧相 COCO 补盲 + 转向驱动侧相优先轮询**（`vla_vision.py` / `vla_tasks.py`）：巡检四路（前/左/右/后）统一开启轻量 COCO 车辆补盲（`~8.5 ms/帧`）；右转优先拉高左相机 `cam2`（40%/40%/20%），左转优先拉高右相机 `cam1`，提前捕获斜后方来车。
   - **自适应大半径圆角 + 过弯流畅度 + 斜向交汇让行**（`vla_main.py` / `vla_tasks.py`）：圆角上限放宽至 `0.62`（50×50 场 `r=7.56 m`，40×40/30×30 场 `r=5.5 m`），正常过弯侧向包络 `1.15 -> 1.28`，同车道后追收窄至 `cos_rel > 0.52` 并将斜向交汇前瞻延至 `21 m / 3.5 s`。
   - **真机成绩**：`功能区合规检测任务（三）` 实测连续两局零碰撞 `51.06 s`（**1148.83 分，榜单第 12 名**）与 `51.99 s`（`peak_|raw_a|=2.92`）；`停车区违规检测任务（三）` 零碰撞 `58.16 s`（`peak_|raw_a|=3.16`）。
5. **第八轮（`文本导航与规范停车任务` 独立 2 档高速巡航，已初测 EP 3 快 11.3 s）**：
   - 独立 `allow_high_gear: bool = False` 硬隔离；EP 3（锦汇华庭 B 栋一单元门口）实测 `t=41.84 s` 停稳 / `45.8 s` 结算、`peak_|raw_a|=2.58`，比旧版 1 档同题快 `11.3 s`。
6. **第九轮（3 独立入口隔离 + 静态巡检与文本导航 6 项真机根因修复，33/33 全绿待真机复测）**：
   - **入口 1 独立封存**：`vla_dynamic_frozen\` + `run_vla_dynamic.bat` 锁死高分动态巡检版。
   - **入口 2 纯静态巡检**（`run_vla_static.bat` / `--profile static`）：关侧相 COCO 与移动车闩锁（零假移动、提帧率）；修复 `停车区违规检测任务（二）` 侧翼贴膨胀圈 90 s 倒车乒乓死锁（`_reverse_arc_clearance` 侧翼切向脱困放行 + `rear_clr` 区分移动/静态）；修复 `功能区合规检测任务（一/二）` 已稳锁车邻近影子轨重复 `CHASE_LEG` 烧 25~38 s 时间分。
   - **入口 3 文本导航 2 档高速**（`run_vla_textnav.bat`）：25 m 前向路障/微绕后 3 s 主动压速 `<= 4.0 m/s` + 0.45 s 高速微绕节流 + 14 m 单帧近距路障提前制动；弯道前瞻减速度对齐实车（`0.95 m/s²`）、短距车位（`<= 45 m`）禁升 2 档、偏航纠偏提至 2 次、低速出弯接油提至 `0.028/s`；2 档巡航油门按动力组自适配消 7.72 漂移；`ROUND_RESTART` 清零日志时钟并免疫首秒 Unity 瞬移速度尖峰（`test_retest9` 覆盖）。
7. **第十轮（三入口彻底目录物理隔离 + 去交叉冗余瘦身，34/34 全绿可并行调优）**：
   - 将入口 2 与入口 3 从共享根目录拆为完全独立的 **`vla_static\`**（`4,355` 行，砍掉 2,715 行跨场景代码）与 **`vla_textnav\`**（`3,446` 行，砍掉 3,624 行跨场景代码），仅共享只读 `models\` 权重；`run_vla_static.bat` 与 `run_vla_textnav.bat` 分别直连各自目录，新增 `test_retest10_standalone_slim_static_and_textnav_packages` 子进程隔离验证。

---

## 四、三个独立专责会话、队友包与标准离线门禁

1. **三个 VLA 专责会话彻底物理目录隔离，互不越界、可安全并行改代码**（均严禁修改套一基线，未经明确授权不启动 `SmartCar.exe` / 不向外部实测会话发消息）：
   - **会话 1（带移动 SUV 动态巡检）**（`e4697a30-7b2f-470f-8ed6-426886a1ca51`）：只负责 `vla_dynamic_frozen\` 与 `run_vla_dynamic.bat`（当前已封存 1148.83 分高分基线，除非用户明确要冲更高分，否则保持只读不破稳）。
   - **会话 2（纯静态巡检）**（`9992df64-927e-41b7-80ca-dec84ebde326`）：只负责 **`vla_static\`** 与 `run_vla_static.bat`（待真机复测与提速 `停车区违规检测任务（一/二）` 与 `功能区合规检测任务（一/二）`）。
   - **会话 3（文本导航 2 档高速）**（`c1296494-9b13-43c2-b7b8-31f957a6dcec`）：只负责 **`vla_textnav\`** 与 `run_vla_textnav.bat`（待真机复测与调优 `文本导航与规范停车任务（一/二/四）`）。
2. **当前待办（新会话可直接承接）**：
   - 待用户真机实测 `run_vla_static.bat`、`run_vla_textnav.bat` 及队友实测包（`01_logistics.bat` / `04_vla.bat`），根据实测日志/成绩继续调优或排查；
   - 待真机验证稳定后，按用户指示将第九~十轮改动推送到 `dawn188-ctrl/aic`（不推送临时大虚拟环境目录）。
3. **每次修改后的标准离线验证命令**：
   ```powershell
   Set-Location E:\AIC\official_project
   $files = @('vla_*.py','vla_dynamic_frozen\vla_*.py','vla_static\vla_*.py','vla_textnav\vla_*.py') | ForEach-Object { Get-ChildItem -File $_ | ForEach-Object { $_.FullName } }
   $files += (Resolve-Path 'tests\test_vla_offline.py').Path
   .\.venv312\Scripts\python.exe -B -m py_compile $files
   .\.venv\Scripts\python.exe -B -m py_compile $files
   .\.venv312\Scripts\python.exe -B -m unittest tests.test_vla_offline -v
   ```
