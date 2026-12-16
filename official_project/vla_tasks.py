"""套二 VLA 三类任务状态机实现：文本导航、停车区违规检测、功能区合规审查。"""

from dataclasses import dataclass, field
import logging
import math

import numpy as np

from metacar import (
    FunctionZoneResult,
    FunctionZoneViolation,
    GearMode,
    ParkingResult,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
    VLATextOutput,
)
from metacar.models import ObstacleType, RegionType

from vla_main import (
    BLDG_INFLATE_M,
    REV_POS_RATIO,
    STEER_K_REV,
    V_ALIGN_MAX,
    V_CRUISE_MAX,
    V_REVERSE,
    V_TEXT_HIGH_MAX,
    WHEELBASE,
    RectObstacle,
    VLAChassis,
    append_smooth_centerline,
    build_rounded_rect_loop,
    building_to_rect,
    clamp,
    lerp,
    plan_grid_path,
    point_min_clearance,
    rect_clearance,
    resample_path,
    wrap_pi,
)
from vla_parser import (
    TextNavSpec,
    ZoneRule,
    extract_rule_codes,
    match_building,
    parse_function_zone_rules,
    parse_text_nav,
)
from vla_vision import (
    AsyncVisionWorker,
    DoorSignHit,
    PatrolItem,
    PatrolSnapshot,
    PlateReadHit,
    project_ray_to_wall,
)

logger = logging.getLogger("vla_autodrive")

# ==================== 任务 1 文本导航核心可调参数 ====================
SIGN_SUBMIT_PERIOD_S = 0.28       # 读牌期间向后台异步送图周期 (s)
TEXT_REEMIT_PERIOD_S = 8.0        # 文本载荷周期补发间隔 (s，兼防 100s 重开丢载)
SIGN_CREEP_TIMEOUT_S = 5.5        # 出生处读不到牌时开始缓行靠近的超时阈值 (s)
SIGN_CREEP_DIST_M = 3.2           # 读牌兜底靠近距离 (m)

UNIT_OFFSET_RATIO = 0.34          # 两单元住宅楼一/二单元相对楼心 X 偏移比（实测 -16.84 / +17.7 m）
DOOR_STOP_OUT_M = 4.5             # 楼门口 8m×8m 目标停车区中心距建筑南沿外扩距离 (m，兼顾 B 栋安全边距)
DOOR_STOP_TOL_M = 0.95            # 楼门口停稳判定半径 (m，目标盒 8m×8m 即 ±4m)
SLOT_PRE_ALIGN_M = 8.0            # 空车位直入预对准距离 (m)
SLOT_STOP_TOL_M = 0.30            # 空车位中心停稳判定半径 (m，车位长 5.5m vs 车长 4.81m 须严控 ±0.34m)
SLOT_YAW_TOL_RAD = math.radians(10.0)
DOOR_OCR_DIST_M = 28.0            # 距目标建筑该距离内开启侧视门牌视觉精修 (m)
DOOR_OCR_PERIOD_S = 0.40          # 侧视门牌异步送图周期 (s)
STUCK_GRACE_S = 4.0               # 每段起步脱困宽限期 (s)
STUCK_WINDOW_S = 3.2              # 卡死判定静滞时长 (s)
BARRIER_STUCK_WINDOW_S = 2.2      # 任务 1 遇施工围挡/不可通行路障触发倒车绕行判定时长 (s)
BARRIER_REV_DIST_M = 5.5          # 施工围挡挡路 3 点掉头平稳倒车距离 (m)
LOCAL_REPLAN_PERIOD_S = 0.90      # 任务 1 前视锥桶/水马局部微绕重规划节流周期 (s)

# ==================== 任务 2/3 巡检、跟踪与动/静避障核心可调参数 ====================
PATROL_VISION_PERIOD_S = 0.08     # 快车道高频视觉送检周期 (s，~10-12 Hz 支撑移动车避撞)
FRONT_VISION_PERIOD_S = 0.10      # 任务 1 前视动态车/路障预警送检周期 (s)
PATROL_V_RING = 3.65              # 任务 2 内缩扫场圈巡航车速 (m/s，~13.1 km/h 兼顾提速与执行器 0.3s 制动滞后裕量)
PATROL_V_ZONE = 3.70              # 任务 3 蓝区内圈跑道巡航车速 (m/s，~13.3 km/h，对齐实测零超限甜点并过弯自动压速)
PATROL_V_CHASE = 2.85             # 追车补拍目标车速 (m/s，近目标由 stop_at_goal 平顺减速保清读)
PATROL_RING_STATIONS = 8          # 外围环巡航点数
PATROL_WAYPOINT_TOL_M = 2.8       # 环巡航点流式过点半径 (m)
CHASE_APPROACH_M = 5.2            # 追车停靠观测半径 (m，适配 4.6 m 实车包络同时保贴纸清晰)
CHASE_STOP_TOL_M = 1.15           # 追车停靠到达半径 (m)
CHASE_PAUSE_S = 1.15              # 追车到位驻停多角度抓拍时长 (s)
CHASE_MAX_FACES = 2               # 单车最多换面补拍次数（应对车顶牌背面镜像）
CHASE_MAX_TOTAL = 4               # 全场最大追车腿数（扫场圈已覆盖全场，仅补拍极少数漏读车）
CHASE_LEG_MAX_S = 14.0            # 单条追车腿硬超时 (s，防绕圈死磕耗光全局时限)
CHASE_MAX_OBS_DIST_M = 11.2       # 严禁 >11.2 m 远景抖动轨进入追车队列（防全齐后白追影子轨）
TRACK_MERGE_M = 3.5               # 同车世界坐标聚类合并半径 (m)
REGISTRY_CLUSTER_M = 3.6          # 永久车辆档案单车物理聚类半径 (m，消除同车多号)
TRACK_NEAR_DIST_M = 13.5          # 进入静态地图/障碍圈的有效近距阈值 (m，屏蔽 15-22m 远景单目深度漂移幻影墙)
TRACK_COLOR_DIST_M = 18.0         # 车身颜色投票有效距离上限 (m)
TRACK_STALE_TENTATIVE_S = 1.8     # 未确认弱轨迹超时清理时长 (s)
TRACK_MOVING_HOLD_S = 1.8         # 移动干扰车单目掉帧短时保持时长 (s，防单帧漏检碰撞)
TRACK_STALE_MOVING_S = 2.2        # 移动干扰车消失后的清理时长 (s，不留幽灵障碍)
TRACK_MOVING_V_THRES = 1.85       # 视觉卡尔曼判定无牌移动 SUV 的速度阈值 (m/s，防 4.6m 静止车视差误判)
ROAD_OBS_HOLD_S = 15.0            # 锥桶/水马为静态路障，延长保持时长防回头压桶
ROAD_OBS_CLASSES = ("cone", "barrier")
PARKED_CAR_ROLLOUT_R = 2.15       # 停放 4.6 m 长车放大避障半径 (m，叠加 ego=1.15 共 3.30 m 硬净距)
TRICYCLE_ROLLOUT_R = 1.55         # 三轮车避障半径 (m)
MOVING_CAR_ROLLOUT_R = 2.20       # 移动 SUV 预测避障半径 (m)
CONE_ROLLOUT_R = 0.90             # 橙色锥桶避障半径 (m，叠加 ego=1.15 共 2.05 m 防压黑方座)
BARRIER_ROLLOUT_R = 1.40          # 红色水马避障半径 (m)
CAR_OBS_RADIUS_M = 2.15           # 停放车体 A* 避障半径 (m)
CAR_OBS_INFLATE_M = 2.10          # 巡检场 A* 膨胀裕量 (m)
FRONT_DANGER_DIST_M = 4.5         # 正前方静止挡路触发重规划/脱困的距离 (m)
RECOVER_REV_MAX_S = 6.0           # 单次倒车脱困硬超时护栏 (s，严防卡死耗光全局时限)
SUBMIT_DEADLINE_MARGIN_S = 12.0   # 距时限前提前收尾提交余量 (s，120s 题在 108s 强收)
SUBMIT_EMIT_FRAMES = 3            # 终态结果连续补发帧数（防丢包，不重复计分）
ZONE_RULE_CREEP_MAX_M = 8.5       # 功能区入口读规则牌最大缓行靠近距离 (m)
# =====================================================================


_OCR_PREFIX_CONFUSIONS: dict[str, set[str]] = {
    "C": {"D", "E", "G", "O", "Q", "U", "F"},
    "B": {"8", "D", "E", "O", "P", "R"},
    "A": {"H", "R", "4"},
    "D": {"O", "Q", "C", "B"},
    "E": {"F", "C", "B"},
    "F": {"E", "P", "T"},
    "G": {"C", "O", "6"},
    "O": {"0", "B", "D", "Q", "C"},
    "P": {"R", "B", "F"},
}


def _is_valid_sticker_id(sid: str | None) -> bool:
    """场内不存在 *-00 编号，所有入口统一拒收 B-00/C-00 等镜像误读。"""
    return bool(sid) and (not sid.upper().endswith("-00"))


def _is_sticker_confirmed(hits: int, max_conf: float, max_pw: int) -> bool:
    """轨迹与永久档案共用的唯一锁号门限（屏蔽小框/中框单帧 0.82/45 等弱误读，保留三轮高置信与近景快速确认）。"""
    return (
        (hits >= 2 and max_conf >= 0.74 and max_pw >= 30)
        or (hits >= 3 and max_conf >= 0.84)
        or (hits >= 1 and max_conf >= 0.89 and max_pw >= 38)
        or (hits >= 1 and max_conf >= 0.84 and max_pw >= 48)
        or (hits >= 1 and max_conf >= 0.78 and max_pw >= 58)
    )


def _sticker_score(hits: int, max_conf: float, max_pw: int) -> float:
    """贴纸候选质量分：高置信大框严格压制远景低清重复误读（防 F-88(25px)×2 压过 C-05(55px,0.90)）。"""
    return max_conf * 4.5 + min(1.8, max_pw / 35.0) + min(hits, 4) * 0.75


def _is_sticker_settled(hits: int, max_conf: float, max_pw: int) -> bool:
    """高置信高分辨锁牌门槛（仅用于 skip_world_pts 停止复读，防 0.75~0.85 远/斜框过早封口错失近景真号）。"""
    return (max_conf >= 0.92 and max_pw >= 44) or (hits >= 3 and max_conf >= 0.85 and max_pw >= 36)


def _has_sticker_conflict(
    id_votes: dict[str, list], best_sid: str | None, best_hits: int, best_conf: float, best_pw: int
) -> bool:
    """同车存在高置信异号竞争（如 B-06 0.96 vs B-08 0.90/37px）时禁止封口，迫使近景复读消歧。"""
    if not best_sid or len(id_votes) < 2:
        return False
    other_best_conf = 0.0
    for sid2, obs2 in id_votes.items():
        if sid2 == best_sid or not obs2:
            continue
        c2 = max(o[0] for o in obs2)
        if c2 > other_best_conf:
            other_best_conf = c2
    if other_best_conf < 0.78:
        return False
    if best_hits >= 3 and best_conf >= 0.93 and best_pw >= 48 and best_conf >= other_best_conf + 0.04:
        return False
    return (other_best_conf >= best_conf - 0.05) or (other_best_conf >= 0.85 and best_pw < 48)


@dataclass
class _RoadObstacle:
    """锥桶 / 红色水马世界坐标聚类与短时掉帧保持。"""

    x: float
    y: float
    kind: str  # "cone" | "barrier"
    hits: int = 1
    last_seen_t: float = 0.0
    min_dist_m: float = 99.0

    def is_confirmed(self) -> bool:
        return self.hits >= 2 or self.min_dist_m <= 10.0

    def rollout_radius(self) -> float:
        return BARRIER_ROLLOUT_R if self.kind == "barrier" else CONE_ROLLOUT_R


def _ingest_road_obstacle(obs_list: list[_RoadObstacle], item: PatrolItem, now_t: float):
    wx, wy = item.world_xy
    dist = item.dist_m if item.dist_m > 0.0 else 99.0
    best_ob = None
    best_d = 1.4
    for ob in obs_list:
        d = math.hypot(ob.x - wx, ob.y - wy)
        if d < best_d:
            best_d, best_ob = d, ob
    if best_ob is not None:
        w = min(0.5, 1.0 / (best_ob.hits + 1))
        best_ob.x = best_ob.x * (1.0 - w) + wx * w
        best_ob.y = best_ob.y * (1.0 - w) + wy * w
        best_ob.hits += 1
        best_ob.last_seen_t = max(best_ob.last_seen_t, now_t)
        best_ob.min_dist_m = min(best_ob.min_dist_m, dist)
        if item.cls_name == "barrier":
            best_ob.kind = "barrier"
    else:
        obs_list.append(_RoadObstacle(x=wx, y=wy, kind=item.cls_name, hits=1, last_seen_t=now_t, min_dist_m=dist))


def region_to_rect(r) -> RectObstacle:
    return RectObstacle(
        cx=float(r.pos_x),
        cy=float(r.pos_y),
        yaw=-math.radians(float(r.ori_z)),
        hl=0.5 * float(r.length),
        hw=0.5 * float(r.width),
    )


class BaseVLATask:
    phase = "IDLE"

    def on_round_restart(self, msg: SimCarMsg):
        pass

    def step(
        self,
        msg: SimCarMsg,
        cam_imgs: dict,
        cam_infos: dict,
        chassis: VLAChassis,
        x: float,
        y: float,
        yaw: float,
        speed: float,
        dt: float,
        now_t: float,
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        return chassis.hold_drive(dt), None


# ==================== 2D 世界系常速卡尔曼多车跟踪与前瞻 TTC 防撞 ====================
@dataclass
class _PatrolTrack:
    """世界系 2D 常速卡尔曼车辆轨迹（[x, y, vx, vy] + 动/静分离 + 车型/车身色/贴纸号投票）。"""

    track_id: int
    x: float
    y: float
    pos_weight: float = 0.0
    seen_frames: int = 0
    near_hits: int = 0
    veh_votes: int = 0
    tri_votes: int = 0
    color_votes: dict[str, float] = field(default_factory=dict)
    id_votes: dict[str, list[tuple[float, int, float]]] = field(default_factory=dict)
    chase_attempts: int = 0
    chased_angles: list[float] = field(default_factory=list)
    first_seen_t: float = 0.0
    last_seen_t: float = 0.0
    min_dist_m: float = 999.0
    static_anchor: bool = False
    moving_latched: bool = False
    max_birth_disp: float = 0.0
    recent_obs: list[tuple[float, float, float, float]] = field(default_factory=list)
    kf_obs: list[tuple[float, float, float, float]] = field(default_factory=list)
    recent_ego_yaws: list[tuple[float, float]] = field(default_factory=list)
    kf_x: np.ndarray = field(init=False)
    kf_P: np.ndarray = field(init=False)
    birth_xy: tuple[float, float] = field(init=False)

    def __post_init__(self):
        self.kf_x = np.array([float(self.x), float(self.y), 0.0, 0.0], dtype=float)
        self.kf_P = np.diag([1.5, 1.5, 10.0, 10.0]).astype(float)
        self.birth_xy = (float(self.x), float(self.y))
        self.first_seen_t = float(self.last_seen_t)

    def predict(self, now_t: float):
        if self.seen_frames == 0 or (self.id_votes and not self.moving_latched):
            return
        dt = now_t - self.last_seen_t
        if dt <= 0.015:
            return
        dt = min(dt, 0.75)
        F = np.array(
            [[1.0, 0.0, dt, 0.0], [0.0, 1.0, 0.0, dt], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=float,
        )
        sig_a2 = 2.5 * 2.5
        dt2, dt3, dt4 = dt * dt, dt * dt * dt, dt * dt * dt * dt
        Q = sig_a2 * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=float,
        )
        self.kf_x = F @ self.kf_x
        self.kf_P = F @ self.kf_P @ F.T + Q
        v_mag = math.hypot(float(self.kf_x[2]), float(self.kf_x[3]))
        if v_mag > 10.0:
            self.kf_x[2] *= 10.0 / v_mag
            self.kf_x[3] *= 10.0 / v_mag
        self.x = float(self.kf_x[0])
        self.y = float(self.kf_x[1])

    def update(
        self,
        item: PatrolItem,
        ego_x: float,
        ego_y: float,
        now_t: float | None = None,
        ego_yaw: float | None = None,
    ):
        wx, wy = item.world_xy
        dist = item.dist_m if item.dist_m > 0.0 else math.hypot(wx - ego_x, wy - ego_y)
        w = 1.0 / max(3.5, dist)
        t_cur = self.last_seen_t if now_t is None else float(now_t)

        if item.cls_name != "plate_only":
            self.recent_obs.append((t_cur, wx, wy, dist))
            if len(self.recent_obs) > 2:
                cut_t = t_cur - 2.2
                self.recent_obs = [o for o in self.recent_obs[-14:] if o[0] >= cut_t]
            if ego_yaw is not None:
                self.recent_ego_yaws.append((t_cur, float(ego_yaw)))
                if len(self.recent_ego_yaws) > 2:
                    cut_y = t_cur - 2.2
                    self.recent_ego_yaws = [o for o in self.recent_ego_yaws[-14:] if o[0] >= cut_y]
            if self.seen_frames == 0:
                self.kf_x[:] = [wx, wy, 0.0, 0.0]
                self.birth_xy = (wx, wy)
                self.first_seen_t = t_cur
                self.x, self.y = wx, wy
            else:
                if self.static_anchor and not self.id_votes and not self.moving_latched:
                    w_dt, w_disp, w_str, _ = self._recent_motion()
                    if len(self.recent_obs) >= 5 and w_dt >= 1.0 and w_disp >= 5.0 and (w_disp / w_dt) >= 2.8 and w_str >= 0.85:
                        self.static_anchor = False
                if (self.id_votes or self.static_anchor) and not self.moving_latched:
                    # 已带牌或长期静止锚定车锁定零速，仅反距离平滑坐标，彻底杜绝单目测距抖动误判 TRACK_MOVING
                    tot_w = self.pos_weight + w
                    if tot_w > 1e-6 and math.hypot(wx - self.x, wy - self.y) <= 4.2:
                        self.x = (self.x * self.pos_weight + wx * w) / tot_w
                        self.y = (self.y * self.pos_weight + wy * w) / tot_w
                    self.kf_x[:] = [self.x, self.y, 0.0, 0.0]
                else:
                    dt = t_cur - self.last_seen_t
                    prev_x, prev_y = float(self.kf_x[0]), float(self.kf_x[1])
                    if dt > 0.02:
                        self.predict(t_cur)
                    sig_z = 0.35 + 0.055 * dist
                    R = np.diag([sig_z * sig_z, sig_z * sig_z])
                    H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=float)
                    z = np.array([wx, wy], dtype=float)
                    innov = z - self.kf_x[:2]
                    S = self.kf_P[:2, :2] + R
                    K = self.kf_P[:, :2] @ np.linalg.inv(S)
                    self.kf_x = self.kf_x + K @ innov
                    self.kf_P = (np.eye(4) - K @ H) @ self.kf_P
                    # 仅对近中距或超大真实位移执行首拍初速引导，杜绝 20m 远距静车深度噪声注入 4~6 m/s 假速度
                    disp_1 = math.hypot(wx - prev_x, wy - prev_y) if self.seen_frames == 1 else 0.0
                    min_boot_disp = 0.45 if dist <= 16.5 else 1.45
                    if self.seen_frames == 1 and 0.05 <= dt <= 0.95 and disp_1 >= min_boot_disp:
                        vx_r = clamp((wx - prev_x) / dt, -8.5, 8.5)
                        vy_r = clamp((wy - prev_y) / dt, -8.5, 8.5)
                        w_raw = 0.70 if (disp_1 >= 0.65 and dt >= 0.12) else 0.50
                        self.kf_x[2] = (1.0 - w_raw) * float(self.kf_x[2]) + w_raw * vx_r
                        self.kf_x[3] = (1.0 - w_raw) * float(self.kf_x[3]) + w_raw * vy_r
                    v_mag = math.hypot(float(self.kf_x[2]), float(self.kf_x[3]))
                    if v_mag > 10.0:
                        self.kf_x[2] *= 10.0 / v_mag
                        self.kf_x[3] *= 10.0 / v_mag
                    self.x = float(self.kf_x[0])
                    self.y = float(self.kf_x[1])
                    if self.seen_frames == 1 and disp_1 < 0.60:
                        self.birth_xy = (0.5 * (self.birth_xy[0] + self.x), 0.5 * (self.birth_xy[1] + self.y))

            self.kf_obs.append((t_cur, self.x, self.y, dist))
            if len(self.kf_obs) > 2:
                cut_k = t_cur - 2.2
                self.kf_obs = [o for o in self.kf_obs[-14:] if o[0] >= cut_k]
            self.max_birth_disp = max(
                self.max_birth_disp,
                math.hypot(self.x - self.birth_xy[0], self.y - self.birth_xy[1]),
            )
            self.pos_weight += w
            self.seen_frames += 1
            self.min_dist_m = min(self.min_dist_m, dist)
            if dist <= TRACK_NEAR_DIST_M:
                self.near_hits += 1
            self.last_seen_t = max(self.last_seen_t, t_cur)
            if self.moving_latched:
                # 仅在滤波轨迹持续 >=1.4s 几乎静止时才解闩，彻底消灭多相机切换/过弯期动态车瞬间熄火
                kf_dt, kf_disp, _, _ = self._motion_stats(self.kf_obs)
                if kf_dt >= 1.4 and kf_disp < 0.90 and self.speed() < 0.75:
                    self.moving_latched = False
            elif not self.id_votes and not self.static_anchor and self.seen_frames >= 3 and self._passes_moving_criteria():
                _, win_disp, _, _ = self._recent_motion()
                _, kf_disp, _, _ = self._motion_stats(self.kf_obs)
                if max(self.max_birth_disp, win_disp, kf_disp) >= 2.40 or (self.seen_frames >= 4 and self.speed() >= 2.20):
                    self.moving_latched = True
            if (
                not self.id_votes
                and not self.static_anchor
                and not self.moving_latched
                and self.seen_frames >= 6
                and (self.last_seen_t - self.first_seen_t) >= 1.6
                and math.hypot(self.x - self.birth_xy[0], self.y - self.birth_xy[1]) <= 2.6
                and not self.is_moving()
            ):
                self.static_anchor = True
                self.kf_x[2] = 0.0
                self.kf_x[3] = 0.0
            if dist <= 15.0:
                if item.cls_name == "tricycle":
                    self.tri_votes += 1
                else:
                    self.veh_votes += 1
            # 仅 18 m 内近距观测参与颜色投票，彻底消除 20-32 m 远景紫蓝地面误判
            if dist <= TRACK_COLOR_DIST_M and item.body_color and item.body_color != "unknown":
                self.color_votes[item.body_color] = self.color_votes.get(item.body_color, 0.0) + w

        if item.sticker_id and item.sticker_conf >= 0.68:
            self.add_plate_hit(item.sticker_id, item.sticker_conf, item.plate_w, dist)

    def add_plate_hit(self, sid: str, conf: float, plate_w: int, dist: float):
        # 已确认持续移动的无牌干扰车禁止吸附邻近停放车贴纸变静车
        if self.moving_latched or not _is_valid_sticker_id(sid):
            return
        self.id_votes.setdefault(sid, []).append((conf, plate_w, dist))
        self.kf_x[2] = 0.0
        self.kf_x[3] = 0.0

    def velocity(self) -> tuple[float, float]:
        return float(self.kf_x[2]), float(self.kf_x[3])

    def speed(self) -> float:
        return math.hypot(float(self.kf_x[2]), float(self.kf_x[3]))

    def _motion_stats(self, obs_list: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
        if len(obs_list) < 2:
            return 0.0, 0.0, 0.0, self.min_dist_m
        t0, x0, y0, _ = obs_list[0]
        t1, x1, y1, _ = obs_list[-1]
        win_dt = t1 - t0
        net_d = math.hypot(x1 - x0, y1 - y0)
        path_len = 0.0
        min_wd = obs_list[0][3]
        for i in range(1, len(obs_list)):
            _, xa, ya, _ = obs_list[i - 1]
            _, xb, yb, db = obs_list[i]
            path_len += math.hypot(xb - xa, yb - ya)
            if db < min_wd:
                min_wd = db
        straight = (net_d / path_len) if path_len > 1e-4 else 0.0
        return win_dt, net_d, straight, min_wd

    def _recent_motion(self) -> tuple[float, float, float, float]:
        """滑窗运动一致性指标：(win_dt, net_disp, straightness, min_win_dist)，区分真实行车与单目抖动。"""
        return self._motion_stats(self.recent_obs)

    def _ego_yaw_rate(self) -> float:
        """近期自车最大偏航角速度 (rad/s)，用于按 d*omega*dt 物理估算远距转角延迟漂移噪声。"""
        if len(self.recent_ego_yaws) < 2:
            return 0.0
        max_rate = 0.0
        t0, y0 = self.recent_ego_yaws[0]
        t1, y1 = self.recent_ego_yaws[-1]
        if (t1 - t0) >= 0.10:
            max_rate = abs(wrap_pi(y1 - y0)) / (t1 - t0)
        for i in range(1, len(self.recent_ego_yaws)):
            dt = self.recent_ego_yaws[i][0] - self.recent_ego_yaws[i - 1][0]
            if dt >= 0.08:
                r = abs(wrap_pi(self.recent_ego_yaws[i][1] - self.recent_ego_yaws[i - 1][1])) / dt
                if r > max_rate:
                    max_rate = r
        return min(2.0, max_rate)

    def _passes_moving_criteria(self) -> bool:
        if self.id_votes or self.static_anchor:
            return False
        dt_life = self.last_seen_t - self.first_seen_t
        if self.seen_frames < 2 or dt_life < 0.22:
            return False
        v = self.speed()
        disp = math.hypot(self.x - self.birth_xy[0], self.y - self.birth_xy[1])
        if len(self.recent_obs) >= 2:
            win_dt, win_disp, raw_straight, win_min_d = self._recent_motion()
        else:
            win_dt, win_disp, raw_straight, win_min_d = dt_life, disp, 1.0, self.min_dist_m
        kf_dt, _, kf_straight, _ = self._motion_stats(self.kf_obs)
        straight = max(raw_straight, kf_straight) if kf_dt >= 0.20 else raw_straight
        win_v = (win_disp / win_dt) if win_dt >= 0.20 else 0.0
        yaw_rate = self._ego_yaw_rate()
        yaw_disp_noise = win_min_d * yaw_rate * 0.35
        yaw_v_noise = win_min_d * yaw_rate * 0.55
        if self.seen_frames == 2:
            # 仅放行稳态低转角下 14.5m 内高载超快车，阻断静态 2 帧入画/急转误报
            return (
                self.min_dist_m <= 14.5
                and dt_life >= 0.24
                and disp >= 2.50
                and win_disp >= 2.60
                and v >= 3.30
                and win_v >= 3.80
                and yaw_rate <= 0.14
            )
        if dt_life < 0.25 or win_dt < 0.24 or straight < 0.72:
            return False
        dist_noise = 0.09 * max(0.0, win_min_d - 9.0)
        eff_birth = max(self.max_birth_disp, disp)
        if win_min_d > 15.5:
            if yaw_rate <= 0.12:
                # 自车静止/直行时无转角延迟漂移，4 帧稳健捕获远端车流 (如 20.4m 开局顺流 SUV)
                req_far = 2.60 + dist_noise
                return self.seen_frames >= 4 and win_disp >= req_far and eff_birth >= 2.50 and win_v >= 2.30 and v >= 2.30
            req_far = 3.20 + dist_noise + yaw_disp_noise
            return (
                self.seen_frames >= 6
                and win_disp >= req_far
                and eff_birth >= (3.00 + yaw_disp_noise)
                and win_v >= (2.40 + yaw_v_noise)
                and v >= (2.30 + 0.65 * yaw_v_noise)
            )
        req_disp = 1.35 + dist_noise + yaw_disp_noise
        if self.seen_frames >= 8 and dt_life >= 2.0 and eff_birth < (2.60 + yaw_disp_noise):
            return False
        req_win_v = 2.15 + yaw_v_noise
        req_v = 1.75 + 0.65 * yaw_v_noise
        return (
            (win_disp >= req_disp and eff_birth >= 0.68 * req_disp and win_v >= req_win_v and v >= req_v)
            or (
                self.seen_frames >= 4
                and win_dt >= 0.70
                and win_disp >= max(2.50, req_disp)
                and eff_birth >= max(2.20, 0.80 * req_disp)
                and win_v >= (1.95 + yaw_v_noise)
                and v >= (1.70 + 0.65 * yaw_v_noise)
            )
        )

    def is_moving(self) -> bool:
        # 持续移动闩锁优先（防止多相机切换/过弯瞬间熄火），未闩锁前按严格抗噪门槛判定
        if self.moving_latched:
            return True
        return self._passes_moving_criteria()

    def is_confirmed_static(self) -> bool:
        return self.near_hits >= 2 and not self.is_moving()

    def absorb(self, other: "_PatrolTrack"):
        """合并同编号重复轨迹并更新加权中心，消除一车多轨与反复重生。"""
        tot_w = self.pos_weight + other.pos_weight
        if tot_w > 1e-6:
            nx = (self.x * self.pos_weight + other.x * other.pos_weight) / tot_w
            ny = (self.y * self.pos_weight + other.y * other.pos_weight) / tot_w
            self.x, self.y = nx, ny
            self.kf_x[0], self.kf_x[1] = nx, ny
            self.pos_weight = tot_w
        self.seen_frames += other.seen_frames
        self.near_hits += other.near_hits
        self.veh_votes += other.veh_votes
        self.tri_votes += other.tri_votes
        for col, w in other.color_votes.items():
            self.color_votes[col] = self.color_votes.get(col, 0.0) + w
        for sid, obs in other.id_votes.items():
            self.id_votes.setdefault(sid, []).extend(obs)
        self.chase_attempts = max(self.chase_attempts, other.chase_attempts)
        self.chased_angles.extend(other.chased_angles)
        self.min_dist_m = min(self.min_dist_m, other.min_dist_m)
        self.last_seen_t = max(self.last_seen_t, other.last_seen_t)

    def is_tricycle(self) -> bool:
        tot = self.tri_votes + self.veh_votes
        if self.tri_votes >= 5:
            return True
        if self.tri_votes >= 2 and tot > 0 and (self.tri_votes / tot) >= 0.08:
            return True
        return self.tri_votes >= 1 and self.tri_votes > self.veh_votes

    def dominant_color(self) -> str:
        if not self.color_votes:
            return "unknown"
        return max(self.color_votes.items(), key=lambda kv: kv[1])[0]

    def best_sticker(self) -> tuple[str | None, int, float, int]:
        if not self.id_votes:
            return None, 0, 0.0, 0
        best_sid, best_key = None, (-1, -1.0, -1.0, -1, -1)
        best_meta = (0, 0.0, 0)
        for sid, obs in self.id_votes.items():
            hits = len(obs)
            max_conf = max(o[0] for o in obs)
            max_pw = max(o[1] for o in obs)
            ok = 1 if _is_sticker_confirmed(hits, max_conf, max_pw) else 0
            score = _sticker_score(hits, max_conf, max_pw)
            key = (ok, score, max_conf, hits, max_pw)
            if key > best_key:
                best_key = key
                best_sid = sid
                best_meta = (hits, max_conf, max_pw)
        return best_sid, best_meta[0], best_meta[1], best_meta[2]

    def is_id_confirmed(self) -> bool:
        sid, hits, max_conf, max_pw = self.best_sticker()
        return sid is not None and _is_sticker_confirmed(hits, max_conf, max_pw)

    def has_sticker_conflict(self) -> bool:
        sid, hits, max_conf, max_pw = self.best_sticker()
        return _has_sticker_conflict(self.id_votes, sid, hits, max_conf, max_pw)

    def is_ocr_settled(self) -> bool:
        sid, hits, max_conf, max_pw = self.best_sticker()
        return (
            sid is not None
            and _is_sticker_settled(hits, max_conf, max_pw)
            and (not self.has_sticker_conflict())
        )


@dataclass
class _ConfirmedCar:
    """只增不删的永久车辆档案（按 3.6 m 单车物理簇聚类，每簇只输出最高分唯一编号，杜绝误删漏报与同车多号）。"""

    x: float
    y: float
    pos_weight: float = 0.0
    min_x: float = 0.0
    max_x: float = 0.0
    min_y: float = 0.0
    max_y: float = 0.0
    veh_votes: int = 0
    tri_votes: int = 0
    color_votes: dict[str, float] = field(default_factory=dict)
    id_votes: dict[str, list[tuple[float, int, float, int]]] = field(default_factory=dict)
    moving_hits: int = 0
    static_hits: int = 0
    synced_tids: set[int] = field(default_factory=set)
    chase_attempts: int = 0

    def __post_init__(self):
        self.min_x = self.max_x = self.x
        self.min_y = self.max_y = self.y

    def is_likely_moving(self) -> bool:
        # 彻底移除 spread_m()>4.5 误杀静止长车逻辑，仅依据显式移动票判定
        return self.moving_hits >= 2 and self.moving_hits > self.static_hits

    def add_observation(
        self,
        wx: float,
        wy: float,
        sid: str | None,
        conf: float,
        pw: int,
        dist: float,
        cls_name: str = "vehicle",
        body_color: str = "unknown",
        src_tid: int = 0,
    ):
        w = 1.0 / max(9.0, dist * dist)
        tot = self.pos_weight + w
        self.x = (self.x * self.pos_weight + wx * w) / tot
        self.y = (self.y * self.pos_weight + wy * w) / tot
        self.pos_weight = tot
        self.min_x = min(self.min_x, wx)
        self.max_x = max(self.max_x, wx)
        self.min_y = min(self.min_y, wy)
        self.max_y = max(self.max_y, wy)
        if dist <= 15.0:
            if cls_name == "tricycle":
                self.tri_votes += 1
            elif cls_name == "vehicle":
                self.veh_votes += 1
        if dist <= TRACK_COLOR_DIST_M and body_color and body_color != "unknown":
            self.color_votes[body_color] = self.color_votes.get(body_color, 0.0) + w
        if _is_valid_sticker_id(sid) and conf >= 0.68 and pw >= 18:
            self.id_votes.setdefault(sid, []).append((conf, pw, dist, src_tid))

    def remove_track_votes(self, tid: int) -> bool:
        """撤回已被确认为移动干扰车的轨迹早期误写入票数，绝不误伤邻近静止车。"""
        if tid <= 0:
            return False
        changed = False
        for sid in list(self.id_votes.keys()):
            kept = [v for v in self.id_votes[sid] if v[3] != tid]
            if len(kept) != len(self.id_votes[sid]):
                changed = True
                if kept:
                    self.id_votes[sid] = kept
                else:
                    del self.id_votes[sid]
        return changed

    def spread_m(self) -> float:
        return math.hypot(self.max_x - self.min_x, self.max_y - self.min_y)

    def is_tricycle(self) -> bool:
        tot = self.tri_votes + self.veh_votes
        if self.tri_votes >= 5:
            return True
        if self.tri_votes >= 2 and tot > 0 and (self.tri_votes / tot) >= 0.08:
            return True
        return self.tri_votes >= 1 and self.tri_votes > self.veh_votes

    def dominant_color(self) -> str:
        if not self.color_votes:
            return "unknown"
        return max(self.color_votes.items(), key=lambda kv: kv[1])[0]

    def best_sticker(self) -> tuple[str | None, int, float, int, float]:
        if not self.id_votes:
            return None, 0, 0.0, 0, 0.0
        best_sid, best_key = None, (-1, -1.0, -1.0, -1, -1)
        best_meta = (0, 0.0, 0, 0.0)
        for sid, obs in self.id_votes.items():
            hits = len(obs)
            max_conf = max(o[0] for o in obs)
            max_pw = max(o[1] for o in obs)
            # 已达确认门槛的清晰编号严格优先于未确认低置信重复误读（防 D-06×2 盖死 C-06）
            ok = 1 if _is_sticker_confirmed(hits, max_conf, max_pw) else 0
            score = _sticker_score(hits, max_conf, max_pw)
            key = (ok, score, max_conf, hits, max_pw)
            if key > best_key:
                best_key = key
                best_sid = sid
                best_meta = (hits, max_conf, max_pw, score)
        return best_sid, best_meta[0], best_meta[1], best_meta[2], best_meta[3]

    def ranked_confirmed_stickers(self) -> list[tuple[str, float]]:
        """返回该车所有已达确认门槛的候选编号及得分（降序），供跨车重号消歧回退。"""
        out: list[tuple[str, float]] = []
        for sid, obs in self.id_votes.items():
            hits = len(obs)
            max_conf = max(o[0] for o in obs)
            max_pw = max(o[1] for o in obs)
            if _is_sticker_confirmed(hits, max_conf, max_pw):
                score = _sticker_score(hits, max_conf, max_pw)
                out.append((sid, score))
        out.sort(key=lambda kv: kv[1], reverse=True)
        return out

    def is_confirmed(self) -> bool:
        sid, hits, max_conf, max_pw, _ = self.best_sticker()
        return sid is not None and _is_sticker_confirmed(hits, max_conf, max_pw)

    def has_sticker_conflict(self) -> bool:
        sid, hits, max_conf, max_pw, _ = self.best_sticker()
        return _has_sticker_conflict(self.id_votes, sid, hits, max_conf, max_pw)

    def is_ocr_settled(self) -> bool:
        sid, hits, max_conf, max_pw, _ = self.best_sticker()
        return (
            sid is not None
            and _is_sticker_settled(hits, max_conf, max_pw)
            and (not self.has_sticker_conflict())
        )


def evaluate_dynamic_guard(
    x: float,
    y: float,
    yaw: float,
    speed: float,
    tracks: list[_PatrolTrack],
    msg_obstacles: list,
    now_t: float,
    road_obstacles: list[_RoadObstacle] | None = None,
) -> tuple[float | None, float | None, bool, bool]:
    """全场景前瞻弧线 TTC 与障碍物邻近度调节（覆盖静止停放车、锥桶/水马与移动干扰车/摩托车）。

    返回 (v_cap, stop_dist, static_blocked, moving_yield)：
    - v_cap / stop_dist 直接喂入 VLAChassis.follow_path 实现平滑降速/闭环刹停；
    - moving_yield=True 表示正在礼让移动干扰车/摩托车，禁止误触发卡死倒车；
    - static_blocked=True 表示正前极近静止车/路障阻挡且需换路/倒车绕行。
    """
    threats: list[tuple[float, float, float, float, bool, float]] = []
    for tr in tracks:
        age = now_t - tr.last_seen_t
        is_mov = tr.is_moving()
        max_age = TRACK_MOVING_HOLD_S if is_mov else 1.25
        if age > max_age:
            continue
        if tr.seen_frames < 2 and math.hypot(tr.x - x, tr.y - y) > 14.0:
            continue
        vx, vy = tr.velocity() if is_mov else (0.0, 0.0)
        # 短时掉帧保持：0.8 s 内按常速外推，其后温和阻尼防过冲
        eff_age = max(0.0, min(age, 0.8) + 0.4 * max(0.0, age - 0.8))
        ox = tr.x + vx * eff_age
        oy = tr.y + vy * eff_age
        threats.append((ox, oy, vx, vy, is_mov, 1.50))

    # 纳入已确认锥桶与红色水马（窄走廊静态防护；高速 >4.2m/s 下放宽近距单帧水马/锥桶提前 1 帧预警）
    v_ego_pre = max(0.0, speed)
    for ob in (road_obstacles or []):
        if (now_t - ob.last_seen_t) > ROAD_OBS_HOLD_S:
            continue
        if not (ob.is_confirmed() or (v_ego_pre > 4.2 and ob.min_dist_m <= 14.0)):
            continue
        lat_half = 1.45 if ob.kind == "barrier" else 1.15
        threats.append((ob.x, ob.y, 0.0, 0.0, False, lat_half))

    # 同时兼容仿真器通过 msg.obstacles 下发的动态交通车/行人
    for obs in (msg_obstacles or []):
        if getattr(obs, "type", None) == ObstacleType.PARKING_SLOT:
            continue
        ox, oy = float(obs.pos_x), float(obs.pos_y)
        vx = float(getattr(obs, "vel_x", 0.0) or 0.0)
        vy = float(getattr(obs, "vel_y", 0.0) or 0.0)
        v_obs = math.hypot(vx, vy)
        threats.append((ox, oy, vx, vy, v_obs >= 0.5, 1.50))

    if not threats:
        return None, None, False, False

    c, s = math.cos(yaw), math.sin(yaw)
    v_ego = max(0.0, speed)
    v_cap: float | None = None
    stop_dist: float | None = None
    static_blocked = False
    moving_yield = False

    max_guard_d = max(24.0, 8.0 + 3.2 * v_ego)
    brake_d_ego = (v_ego * v_ego) / 3.2 + 0.35 * v_ego
    ttc_horizons = (0.35, 0.70, 1.10, 1.55, 2.00, 2.55, 3.10) if v_ego > 5.0 else (0.35, 0.70, 1.10, 1.55, 2.00)

    for ox, oy, vx, vy, is_mov, lat_static in threats:
        dx, dy = ox - x, oy - y
        lon = dx * c + dy * s
        lat = -dx * s + dy * c
        dist0 = math.hypot(dx, dy)
        if dist0 > max_guard_d:
            continue

        # 1) 速度联动前视走廊与近距刹停（移动 SUV/摩托车提前礼让，高速段静止障碍同步按物理刹距放远防追尾）
        lat_lim = 2.35 if is_mov else lat_static
        lon_lim = max(12.5, 9.0 + 1.8 * v_ego, 5.0 + brake_d_ego) if is_mov else max(8.5, 4.2 + brake_d_ego)
        if 0.6 <= lon <= lon_lim and abs(lat) <= lat_lim:
            stop_lon = max(5.8 + 0.35 * v_ego, 4.2 + 0.75 * brake_d_ego) if is_mov else max(5.2, 3.8 + 0.75 * brake_d_ego)
            if abs(lat) <= lat_static and lon <= stop_lon:
                sd = max(0.05, lon - 3.6)
                stop_dist = sd if stop_dist is None else min(stop_dist, sd)
                v_cap = 0.0
                if is_mov:
                    moving_yield = True
                elif lon <= FRONT_DANGER_DIST_M:
                    static_blocked = True
            else:
                vc = lerp(lon, 4.2, lon_lim, 0.90 if is_mov else 1.00, 3.2)
                v_cap = vc if v_cap is None else min(v_cap, vc)
                if is_mov and lon <= 9.5:
                    moving_yield = True

        # 2) 前瞻 0.35~3.1 s 移动轨迹交汇 TTC 预警（处理横穿/对向移动 SUV 与摩托车）
        if is_mov or v_ego > 0.45:
            for t_h in ttc_horizons:
                ex_h = x + v_ego * t_h * c
                ey_h = y + v_ego * t_h * s
                tx_h = ox + vx * t_h
                ty_h = oy + vy * t_h
                d_h = math.hypot(tx_h - ex_h, ty_h - ey_h)
                if d_h < 3.60 and (d_h < dist0 - 0.10 or d_h < 3.15):
                    lon_h = (tx_h - ex_h) * c + (ty_h - ey_h) * s
                    if lon_h < -1.2 and lon < -0.5:
                        continue
                    if t_h <= 1.20:
                        v_cap = 0.0
                        sd = max(0.05, (lon - 3.4) if lon > 0.6 else 0.5)
                        stop_dist = sd if stop_dist is None else min(stop_dist, sd)
                        if is_mov:
                            moving_yield = True
                    else:
                        vc = lerp(t_h, 1.20, 2.0, 0.75, 2.2)
                        v_cap = vc if v_cap is None else min(v_cap, vc)
                        if is_mov:
                            moving_yield = True
                    break

    return v_cap, stop_dist, static_blocked, moving_yield


# ==================== 任务 1：文本导航与规范停车 ====================
class TextNavTask(BaseVLATask):
    """任务 1 · 文本导航与规范停车（楼门口 8m×8m 停稳 / 空车位规范泊入）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker):
        self.static_data = static_data
        self.vision = vision
        self.buildings = list(static_data.vla_extension.buildings or []) if static_data.vla_extension else []
        self.rects: list[RectObstacle] = [building_to_rect(b) for b in self.buildings]

        self.phase = "READ_SIGN"
        self.spec: TextNavSpec | None = None
        self.text_out: VLATextOutput | None = None
        self.ocr_votes: dict[str, tuple[int, TextNavSpec]] = {}
        self.last_sign_req_t = -1.0
        self.last_tx_t = -99.0
        self.read_start_t: float | None = None
        self.creep_origin: tuple[float, float] | None = None
        self.creep_done = False

        self.target_bldg = None
        self.goal_xy: tuple[float, float] | None = None
        self.slot_yaw: float | None = None
        self.slot_open_dir: tuple[float, float] | None = None
        self.path: list[tuple[float, float]] = []
        self.door_refined = False
        self.door_x_samples: list[float] = []
        self.last_door_req_t = -1.0
        self.parked_since_t: float | None = None
        self.wall_sweep_idx = 0
        self.wall_sweep_targets: list[tuple[float, float]] = []

        self.leg_start_t = 0.0
        self.stuck_timer = 0.0
        self.stuck_ref: tuple[float, float] | None = None
        self.rev_origin: tuple[float, float] | None = None
        self.rev_start_t = 0.0
        self.rev_target_dist = 3.0
        self.rev_steer = 0.0
        self.slot_realign_tries = 0
        self.parked_tx_sent = False
        self.parked_since_t = None
        self.wall_sweep_idx = 0
        self.wall_sweep_targets.clear()
        self.launched_once = False
        self.dyn_tracks: list[_PatrolTrack] = []
        self.road_obstacles: list[_RoadObstacle] = []
        self.blocked_rects: list[RectObstacle] = []
        self._next_dyn_tid = 1
        self.last_front_req_t = -1.0
        self.last_local_replan_t = -99.0
        self.last_swerve_t = -99.0
        self.static_block_timer = 0.0

    def on_round_restart(self, msg: SimCarMsg):
        self.last_tx_t = -99.0
        self.last_sign_req_t = -1.0
        self.last_door_req_t = -1.0
        self.last_front_req_t = -1.0
        self.last_local_replan_t = -99.0
        self.last_swerve_t = -99.0
        self.static_block_timer = 0.0
        self.dyn_tracks.clear()
        self.road_obstacles.clear()
        self.blocked_rects.clear()
        self.parked_tx_sent = False
        self.parked_since_t = None
        self.wall_sweep_idx = 0
        self.wall_sweep_targets.clear()
        self.launched_once = False
        if self.spec is not None and self.text_out is not None:
            self.path = []
            self.phase = "PLAN"
        else:
            self.phase = "READ_SIGN"
            self.read_start_t = None

    def _build_text_ext(self) -> VLAExtensionOutput | None:
        if self.text_out is None:
            return None
        return VLAExtensionOutput(text_info=self.text_out, parking_result=None, function_zone_result=None)

    def _confirm_sign(self, res) -> bool:
        if not res.full_text:
            return False
        spec = parse_text_nav(res.full_text)
        logger.info(
            "SIGN_OCR src=%s wh=%s conf=%.2f ok=%s ocr='%s' time='%s' loc='%s' act='%s'",
            res.source, res.box_wh, res.conf, spec.confirmed,
            spec.ocr_text, spec.time_phrase, spec.location_phrase, spec.action_phrase,
        )
        if not spec.confirmed:
            return False

        key = f"{spec.time_phrase}|{spec.location_phrase}|{spec.action_phrase}"
        cnt, _ = self.ocr_votes.get(key, (0, spec))
        cnt += 1
        self.ocr_votes[key] = (cnt, spec)

        if cnt >= 2 or (res.conf >= 0.90 and len(spec.ocr_text) >= 16 and res.box_wh[0] >= 160):
            self.spec = spec
            self.text_out = VLATextOutput(
                ocr_text=spec.ocr_text,
                time_phrase=spec.time_phrase,
                location_phrase=spec.location_phrase,
                action_phrase=spec.action_phrase,
            )
            print(
                f"[VLA 读牌确认] 地点='{spec.location_phrase}' | 限速={spec.speed_limit_mps*3.6:.0f}km/h | "
                f"车位模式={spec.is_parking_slot} | 原文='{spec.ocr_text}'",
                flush=True,
            )
            return True
        return False

    def _target_wall_frame(
        self, b, spec: TextNavSpec, ego_x: float, ego_y: float
    ) -> tuple[tuple[float, float], tuple[float, float], float, float, float]:
        """计算目标立面 (normal, tangent, normal_half, tangent_half, init_tan_off)，兼容任意建筑朝向与四向方位。"""
        byaw = -math.radians(float(b.ori_z))
        ex = (math.cos(byaw), math.sin(byaw))
        ey = (-math.sin(byaw), math.cos(byaw))
        hl, hw = 0.5 * float(b.length), 0.5 * float(b.width)
        walls = (
            (ex, ey, hl, hw),
            ((-ex[0], -ex[1]), ey, hl, hw),
            (ey, ex, hw, hl),
            ((-ey[0], -ey[1]), ex, hw, hl),
        )
        compass_dir = {
            "东": (1.0, 0.0),
            "西": (-1.0, 0.0),
            "北": (0.0, 1.0),
            "南": (0.0, -1.0),
        }.get(spec.compass)
        if compass_dir is not None:
            norm, tang, nh, th = max(walls, key=lambda w: w[0][0] * compass_dir[0] + w[0][1] * compass_dir[1])
            return norm, tang, nh, th, 0.0
        if spec.unit_num is not None:
            off = (-UNIT_OFFSET_RATIO if spec.unit_num == 1 else UNIT_OFFSET_RATIO) * float(b.length)
            return (-ey[0], -ey[1]), ex, hw, hl, off
        side = -1.0 if (ego_y <= float(b.pos_y)) else 1.0
        return (side * ey[0], side * ey[1]), ex, hw, hl, 0.0

    def _resolve_building_goal(self, b, spec: TextNavSpec, ego_x: float, ego_y: float) -> tuple[float, float]:
        norm, tang, nh, _, tan_off = self._target_wall_frame(b, spec, ego_x, ego_y)
        out_d = nh + DOOR_STOP_OUT_M
        return (
            float(b.pos_x) + out_d * norm[0] + tan_off * tang[0],
            float(b.pos_y) + out_d * norm[1] + tan_off * tang[1],
        )

    def _nav_obstacle_circles(self, now_t: float) -> list[tuple[float, float, float]]:
        """收集任务 1 当前活跃锥桶、红色水马与静止占道车（跳过紧贴目标停点 2.8m 内的孤立锥桶防封门）。"""
        circles: list[tuple[float, float, float]] = []
        gx, gy = self.goal_xy if self.goal_xy is not None else (1e9, 1e9)
        for ob in self.road_obstacles:
            if (now_t - ob.last_seen_t) > ROAD_OBS_HOLD_S or not ob.is_confirmed():
                continue
            if math.hypot(ob.x - gx, ob.y - gy) <= 2.8:
                continue
            rad = 0.75 if ob.kind == "barrier" else 0.40
            circles.append((ob.x, ob.y, rad))
        for tr in self.dyn_tracks:
            if tr.is_moving() or tr.seen_frames < 2 or (now_t - tr.last_seen_t) > 2.5:
                continue
            if math.hypot(tr.x - gx, tr.y - gy) <= 3.2:
                continue
            circles.append((tr.x, tr.y, 1.20))
        return circles

    def _plan_with_obstacles(
        self, start: tuple[float, float], goal: tuple[float, float], now_t: float
    ) -> list[tuple[float, float]]:
        """融合建筑矩形、已标记封堵路段与活跃锥桶/水马的 A* 规划（含防过度封死回退）。"""
        circles = self._nav_obstacle_circles(now_t)
        rects_all = self.rects + self.blocked_rects
        path = plan_grid_path(start, goal, rects_all, circles=circles)
        min_bldg = min(point_min_clearance(px, py, self.rects, []) for px, py in path) if path else 0.0
        if min_bldg >= BLDG_INFLATE_M - 0.55:
            return path
        # 若局部障碍圆叠加封路块造成无路可走，先忽略小圆重试，再收窄最新封路块保底产出无碰绕行路
        path2 = plan_grid_path(start, goal, rects_all, circles=[])
        min_bldg2 = min(point_min_clearance(px, py, self.rects, []) for px, py in path2) if path2 else 0.0
        if min_bldg2 >= BLDG_INFLATE_M - 0.55:
            return path2
        if self.blocked_rects:
            narrowed = list(self.blocked_rects)
            last = narrowed[-1]
            narrowed[-1] = RectObstacle(last.cx, last.cy, last.yaw, min(last.hl, 1.5), min(last.hw, 3.5))
            path3 = plan_grid_path(start, goal, self.rects + narrowed, circles=[])
            min_bldg3 = min(point_min_clearance(px, py, self.rects, []) for px, py in path3) if path3 else 0.0
            if min_bldg3 >= BLDG_INFLATE_M - 0.55:
                self.blocked_rects = narrowed
                return path3
            self.blocked_rects = self.blocked_rects[-1:]
        return plan_grid_path(start, goal, self.rects, circles=circles)

    def _mark_road_blocked(
        self,
        x: float,
        y: float,
        yaw: float,
        now_t: float,
        reason: str,
        obs_xy: tuple[float, float] | None = None,
    ):
        """标记前方不可通行路段/施工围挡封堵并切入平稳倒车，随后触发 A* 重规划绕行另一通道。"""
        c, s = math.cos(yaw), math.sin(yaw)
        bx, by = obs_xy if obs_xy is not None else (x + 3.5 * c, y + 3.5 * s)
        hl, hw = 2.0, 8.5
        if self.goal_xy is not None:
            d_goal = math.hypot(self.goal_xy[0] - bx, self.goal_xy[1] - by)
            if d_goal < hl + BLDG_INFLATE_M + 0.8:
                shift = max(0.0, (hl + BLDG_INFLATE_M + 0.8) - d_goal)
                bx -= min(2.2, shift) * c
                by -= min(2.2, shift) * s
                hl = max(1.0, min(hl, math.hypot(self.goal_xy[0] - bx, self.goal_xy[1] - by) - BLDG_INFLATE_M - 0.5))
        bar_rect = RectObstacle(cx=bx, cy=by, yaw=yaw, hl=hl, hw=hw)
        if not any(math.hypot(r.cx - bx, r.cy - by) < 4.0 for r in self.blocked_rects):
            self.blocked_rects.append(bar_rect)
            if len(self.blocked_rects) > 6:
                self.blocked_rects.pop(0)
        # 3 点掉头倒车：车尾朝向安全侧并偏转车头 ~60°，切回 D 挡一把完成绕行掉头不二次碰围挡
        left_clr = point_min_clearance(x - 4.0 * s, y + 4.0 * c, self.rects, [])
        right_clr = point_min_clearance(x + 4.0 * s, y - 4.0 * c, self.rects, [])
        self.rev_steer = 0.85 if left_clr >= right_clr else -0.85
        self.rev_origin = (x, y)
        self.rev_start_t = now_t
        self.rev_target_dist = BARRIER_REV_DIST_M
        self.static_block_timer = 0.0
        self.stuck_timer = 0.0
        self.phase = "RECOVER_REV"
        logger.warning(
            "BARRIER_BLOCKED reason=%s ego=(%.2f,%.2f) bar=(%.2f,%.2f) blocked_cnt=%d -> RECOVER_REV",
            reason, x, y, bx, by, len(self.blocked_rects),
        )

    def _has_obstacle_ahead_corridor(
        self, x: float, y: float, yaw: float, now_t: float, max_d: float = 25.0
    ) -> bool:
        """检测前向宽走廊 (<=25m) 内是否存在道路锥桶/水马或占道静车，用于高速段提前退回 4.0 m/s 安全绕障。"""
        c, s = math.cos(yaw), math.sin(yaw)
        gx, gy = self.goal_xy if self.goal_xy is not None else (1e9, 1e9)
        for ob in self.road_obstacles:
            if (now_t - ob.last_seen_t) > ROAD_OBS_HOLD_S:
                continue
            if math.hypot(ob.x - gx, ob.y - gy) <= 2.8:
                continue
            dx, dy = ob.x - x, ob.y - y
            lon = dx * c + dy * s
            lat = -dx * s + dy * c
            if 0.5 <= lon <= max_d and abs(lat) <= 4.5:
                return True
        for tr in self.dyn_tracks:
            if tr.is_moving() or tr.seen_frames < 2 or (now_t - tr.last_seen_t) > 2.5:
                continue
            if math.hypot(tr.x - gx, tr.y - gy) <= 3.2:
                continue
            dx, dy = tr.x - x, tr.y - y
            lon = dx * c + dy * s
            lat = -dx * s + dy * c
            if 0.5 <= lon <= max_d and abs(lat) <= 3.8:
                return True
        return False

    def _path_obstructed_ahead(self, x: float, y: float, now_t: float, fast: bool = False) -> bool:
        """检测前方 22 m 路径上是否新落入锥桶/水马/静止车，需触发顺滑微绕重规划。"""
        if not self.path:
            return False
        circles = self._nav_obstacle_circles(now_t)
        if fast:
            gx, gy = self.goal_xy if self.goal_xy is not None else (1e9, 1e9)
            for ob in self.road_obstacles:
                if (now_t - ob.last_seen_t) <= ROAD_OBS_HOLD_S and (not ob.is_confirmed()) and ob.min_dist_m <= 14.5:
                    if math.hypot(ob.x - gx, ob.y - gy) > 2.8:
                        circles.append((ob.x, ob.y, 0.75 if ob.kind == "barrier" else 0.40))
        if not circles:
            return False
        near_i = min(range(len(self.path)), key=lambda i: (self.path[i][0] - x) ** 2 + (self.path[i][1] - y) ** 2)
        acc_s = 0.0
        for i in range(near_i, len(self.path)):
            if i > near_i:
                acc_s += math.hypot(self.path[i][0] - self.path[i - 1][0], self.path[i][1] - self.path[i - 1][1])
                if acc_s > 22.0:
                    break
            px, py = self.path[i]
            for ox, oy, rad in circles:
                if math.hypot(px - ox, py - oy) < (1.75 + rad):
                    return True
        return False

    def _plan_mission(self, msg: SimCarMsg, x: float, y: float, yaw: float, now_t: float = 0.0):
        assert self.spec is not None
        fwd_x, fwd_y = math.cos(yaw), math.sin(yaw)
        launch_pt = (x + 6.0 * fwd_x, y + 6.0 * fwd_y)
        use_launch = (
            not self.launched_once
            and point_min_clearance(launch_pt[0], launch_pt[1], self.rects + self.blocked_rects, []) >= BLDG_INFLATE_M
        )
        self.launched_once = True
        plan_start = launch_pt if use_launch else (x, y)

        if self.spec.is_parking_slot:
            slots = [o for o in msg.obstacles if o.type == ObstacleType.PARKING_SLOT]
            if not slots:
                logger.warning("No PARKING_SLOT found in obstacles; holding")
                self.goal_xy = (x, y)
                self.path = [(x, y)]
                return
            slot = min(slots, key=lambda o: math.hypot(o.pos_x - x, o.pos_y - y))
            sx, sy = float(slot.pos_x), float(slot.pos_y)
            syaw = wrap_pi(-math.radians(float(slot.ori_z)))
            ux, uy = math.cos(syaw), math.sin(syaw)

            cand_p = (sx + SLOT_PRE_ALIGN_M * ux, sy + SLOT_PRE_ALIGN_M * uy)
            cand_m = (sx - SLOT_PRE_ALIGN_M * ux, sy - SLOT_PRE_ALIGN_M * uy)
            cp = point_min_clearance(cand_p[0], cand_p[1], self.rects, [])
            cm = point_min_clearance(cand_m[0], cand_m[1], self.rects, [])
            if cp >= cm:
                open_dir, pre_pt = (ux, uy), cand_p
            else:
                open_dir, pre_pt = (-ux, -uy), cand_m

            self.goal_xy = (sx, sy)
            self.slot_yaw = syaw
            self.slot_open_dir = open_dir

            approach = self._plan_with_obstacles(plan_start, pre_pt, now_t)
            mid_pt = (sx + 4.0 * open_dir[0], sy + 4.0 * open_dir[1])
            tail = resample_path([pre_pt, mid_pt, (sx, sy)], step=0.8)
            full = ([(x, y)] if use_launch else []) + approach + tail[1:]
            self.path = resample_path(full, step=0.9)
            logger.info(
                "PLAN_SLOT slot=(%.2f,%.2f) syaw=%.1f open=(%.2f,%.2f) pre=(%.2f,%.2f) pts=%d blocked=%d",
                sx, sy, math.degrees(syaw), open_dir[0], open_dir[1], pre_pt[0], pre_pt[1],
                len(self.path), len(self.blocked_rects),
            )
            return

        bldg = match_building(self.spec, self.buildings)
        if bldg is None and self.buildings:
            bldg = min(self.buildings, key=lambda b: math.hypot(b.pos_x - x, b.pos_y - y))
            logger.warning("Building match fallback to nearest: %s", bldg.name)
        self.target_bldg = bldg
        if bldg is None:
            self.goal_xy = (x, y)
            self.path = [(x, y)]
            return

        gx, gy = self._resolve_building_goal(bldg, self.spec, x, y)
        self.goal_xy = (gx, gy)
        core = self._plan_with_obstacles(plan_start, (gx, gy), now_t)
        full = ([(x, y)] if use_launch else []) + core
        self.path = resample_path(full, step=1.0)
        logger.info(
            "PLAN_BLDG name='%s' unit=%s compass='%s' goal=(%.2f,%.2f) pts=%d blocked=%d",
            bldg.name, self.spec.unit_num, self.spec.compass, gx, gy, len(self.path), len(self.blocked_rects),
        )

    def _maybe_refine_door_sign(
        self, cam_imgs: dict, cam_infos: dict, x: float, y: float, yaw: float, now_t: float
    ):
        if self.target_bldg is None or self.spec is None or self.spec.is_parking_slot or self.goal_xy is None:
            return
        bx, by = float(self.target_bldg.pos_x), float(self.target_bldg.pos_y)
        norm, _, nh, th, _ = self._target_wall_frame(self.target_bldg, self.spec, x, y)
        wall_axis = "x" if abs(norm[0]) >= abs(norm[1]) else "y"
        wall_len = 2.0 * th
        # 已精修且距停点 < 4.0m 时锁定，避免末段改目标；若尚未精修且方位墙存在偏心门牌，放宽至 1.8m 继续吸牌
        lock_d = 4.0 if (self.door_refined or not self.spec.compass) else 1.8
        if math.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y) < lock_d:
            return
        if math.hypot(bx - x, by - y) > max(DOOR_OCR_DIST_M, nh + 18.0):
            return

        hits: list[DoorSignHit] = self.vision.pop_door_hits()
        unit_cn = {1: "一", 2: "二", 3: "三", 4: "四"}.get(self.spec.unit_num or 0, "")
        for h in hits:
            t_norm = h.text.upper().replace(" ", "")
            if any(bad in t_norm for bad in ("停车区", "车位")):
                continue
            if self.spec.compass:
                # 东/西/南/北入口匹配同方位门牌（如“西入口/西门”），排除无关侧牌
                if self.spec.compass not in t_norm:
                    continue
                if not any(k in t_norm for k in ("入口", "门", "口")):
                    continue
            else:
                letter_ok = (not self.spec.building_letter) or (self.spec.building_letter in t_norm)
                unit_ok = (not unit_cn) or (f"{unit_cn}单元" in t_norm) or (f"{self.spec.unit_num}单元" in t_norm)
                if not (letter_ok and unit_ok):
                    continue
            if wall_axis == "x":
                sgn = 1.0 if norm[0] >= 0.0 else -1.0
                wall_val = bx + sgn * max(2.0, nh - 3.5)
                pt = project_ray_to_wall(h.u, cam_infos.get(h.cam_id), h.ego_x, h.ego_y, h.ego_yaw, wall_val, wall_axis="x")
                if pt is None:
                    continue
                coord, center_c, old_c = pt[1], by, self.goal_xy[1]
            else:
                sgn = 1.0 if norm[1] >= 0.0 else -1.0
                wall_val = by + sgn * max(2.0, nh - 4.5)
                pt = project_ray_to_wall(h.u, cam_infos.get(h.cam_id), h.ego_x, h.ego_y, h.ego_yaw, wall_val, wall_axis="y")
                if pt is None:
                    continue
                coord, center_c, old_c = pt[0], bx, self.goal_xy[0]

            max_shift = max(8.0, 0.48 * wall_len) if self.spec.compass else 8.0
            if abs(coord - center_c) <= 0.46 * wall_len and abs(coord - old_c) <= max_shift:
                self.door_x_samples.append(coord)
                avg_c = sum(self.door_x_samples) / len(self.door_x_samples)
                old_x, old_y = self.goal_xy
                if abs(avg_c - old_c) >= 0.6:
                    self.goal_xy = (old_x, avg_c) if wall_axis == "x" else (avg_c, old_y)
                    self.path = self._plan_with_obstacles((x, y), self.goal_xy, now_t)
                    self.door_refined = True
                    logger.info(
                        "DOOR_SIGN_REFINE txt='%s' cam=%s axis=%s c=%.2f -> goal=(%.2f,%.2f)",
                        h.text, h.cam_id, wall_axis, coord, self.goal_xy[0], self.goal_xy[1],
                    )

        if now_t - self.last_door_req_t < DOOR_OCR_PERIOD_S:
            return
        to_b = (bx - x, by - y)
        best_cid = None
        best_dot = 0.25
        for cid in ("1", "2", "0"):
            if cid not in cam_imgs or cid not in cam_infos:
                continue
            cyaw = wrap_pi(yaw - math.radians(float(cam_infos[cid].orientation.ori_z)))
            dot = (math.cos(cyaw) * to_b[0] + math.sin(cyaw) * to_b[1]) / max(1.0, math.hypot(*to_b))
            if dot > best_dot:
                best_dot = dot
                best_cid = cid
        if best_cid is not None and self.vision.submit_door_sign(best_cid, cam_imgs[best_cid], x, y, yaw):
            self.last_door_req_t = now_t

    def _build_wall_sweep_targets(self, x: float, y: float) -> list[tuple[float, float]]:
        """停靠立面中点久未结算时，生成沿目标墙切向的通用扫墙停靠序列，自动搜寻偏心入口牌并落点。"""
        if self.target_bldg is None or self.spec is None:
            return []
        bx, by = float(self.target_bldg.pos_x), float(self.target_bldg.pos_y)
        norm, tang, nh, th, _ = self._target_wall_frame(self.target_bldg, self.spec, x, y)
        out_d = nh + DOOR_STOP_OUT_M
        wall_len = 2.0 * th
        cands: list[tuple[float, float]] = []
        for frac in (0.34, -0.34, 0.18, -0.18):
            off = frac * wall_len
            px = bx + out_d * norm[0] + off * tang[0]
            py = by + out_d * norm[1] + off * tang[1]
            if self.goal_xy is not None and math.hypot(px - self.goal_xy[0], py - self.goal_xy[1]) < 4.0:
                continue
            if point_min_clearance(px, py, self.rects, []) >= BLDG_INFLATE_M - 0.35:
                cands.append((px, py))
        # 优先扫离当前位置较近的一端再折返另一端，最短路径覆盖整面立面
        cands.sort(key=lambda pt: math.hypot(pt[0] - x, pt[1] - y))
        return cands

    def _check_stuck(self, x: float, y: float, dt: float, now_t: float, window_s: float = STUCK_WINDOW_S) -> bool:
        if now_t - self.leg_start_t < STUCK_GRACE_S:
            self.stuck_timer = 0.0
            self.stuck_ref = (x, y)
            return False
        if self.stuck_ref is None or math.hypot(x - self.stuck_ref[0], y - self.stuck_ref[1]) >= 0.35:
            self.stuck_ref = (x, y)
            self.stuck_timer = 0.0
            return False
        self.stuck_timer += dt
        return self.stuck_timer >= window_s

    def step(
        self, msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        vla_ext: VLAExtensionOutput | None = None
        if self.text_out is not None and (now_t - self.last_tx_t) >= TEXT_REEMIT_PERIOD_S:
            vla_ext = self._build_text_ext()
            self.last_tx_t = now_t

        if self.phase == "READ_SIGN":
            if self.read_start_t is None:
                self.read_start_t = now_t
            if not self.vision.ready:
                return chassis.hold_drive(dt), None

            res = self.vision.pop_sign()
            if res is not None and self._confirm_sign(res):
                self.phase = "PLAN"
                vla_ext = self._build_text_ext()
                self.last_tx_t = now_t
                return chassis.hold_drive(dt), vla_ext

            if "0" in cam_imgs and (now_t - self.last_sign_req_t) >= SIGN_SUBMIT_PERIOD_S:
                if self.vision.submit_sign(cam_imgs["0"]):
                    self.last_sign_req_t = now_t

            if not self.creep_done and (now_t - self.read_start_t) >= SIGN_CREEP_TIMEOUT_S:
                self.phase = "CREEP_SIGN"
                self.creep_origin = (x, y)
                logger.info("READ_SIGN timeout %.1fs -> CREEP_SIGN", now_t - self.read_start_t)
            return chassis.hold_drive(dt), None

        if self.phase == "CREEP_SIGN":
            res = self.vision.pop_sign()
            if res is not None and self._confirm_sign(res):
                self.phase = "PLAN"
                vla_ext = self._build_text_ext()
                self.last_tx_t = now_t
                return chassis.hold_drive(dt), vla_ext
            if "0" in cam_imgs and (now_t - self.last_sign_req_t) >= SIGN_SUBMIT_PERIOD_S:
                if self.vision.submit_sign(cam_imgs["0"]):
                    self.last_sign_req_t = now_t
            moved = math.hypot(x - self.creep_origin[0], y - self.creep_origin[1]) if self.creep_origin else SIGN_CREEP_DIST_M
            if moved >= SIGN_CREEP_DIST_M:
                self.creep_done = True
                self.phase = "READ_SIGN"
                self.read_start_t = now_t
                return chassis.hold_drive(dt), None
            fwd_path = [(x, y), (x + 5.0 * math.cos(yaw), y + 5.0 * math.sin(yaw))]
            vc, _ = chassis.follow_path(msg, x, y, yaw, speed, dt, fwd_path, v_max=1.3, stop_at_end=False)
            return vc, None

        if self.phase == "PLAN":
            self._plan_mission(msg, x, y, yaw, now_t=now_t)
            self.phase = "NAVIGATE"
            self.leg_start_t = now_t
            self.stuck_timer = 0.0
            self.static_block_timer = 0.0
            self.stuck_ref = (x, y)
            return chassis.hold_drive(dt), vla_ext

        if self.phase == "RECOVER_REV":
            moved = math.hypot(x - self.rev_origin[0], y - self.rev_origin[1]) if self.rev_origin else self.rev_target_dist
            rem = max(0.0, self.rev_target_dist - moved)
            timed_out = (now_t - self.rev_start_t) >= RECOVER_REV_MAX_S
            if (rem <= 0.15 and chassis.still_sec >= 0.18) or timed_out:
                if timed_out:
                    logger.warning("TEXT_REV_TIMEOUT %.1fs -> PLAN", now_t - self.rev_start_t)
                self.phase = "PLAN"
                return chassis.hold_drive(dt), vla_ext
            vc = chassis.step_reverse(msg, dt, self.rev_steer, target_v=V_REVERSE, stop_dist=rem)
            return vc, vla_ext

        if self.phase == "NAVIGATE":
            assert self.spec is not None and self.goal_xy is not None
            self._maybe_refine_door_sign(cam_imgs, cam_infos, x, y, yaw, now_t)
            # 快车道 cam0 前视车辆与锥桶/水马检测（~37 ms 零 OCR）+ 动态车/摩托车 TTC 防撞
            pop_patrol_fn = getattr(self.vision, "pop_patrol", None)
            if pop_patrol_fn is not None:
                snap = pop_patrol_fn()
                if snap is not None:
                    for item in snap.items:
                        if item.cls_name in ROAD_OBS_CLASSES:
                            _ingest_road_obstacle(self.road_obstacles, item, now_t)
                            continue
                        if item.cls_name == "plate_only":
                            continue
                        wx, wy = item.world_xy
                        best_tr = None
                        best_d = TRACK_MERGE_M
                        for tr in self.dyn_tracks:
                            tr.predict(now_t)
                            d = math.hypot(tr.x - wx, tr.y - wy)
                            if d < best_d:
                                best_d, best_tr = d, tr
                        if best_tr is not None:
                            best_tr.update(item, snap.ego_x, snap.ego_y, now_t=now_t)
                        else:
                            tr = _PatrolTrack(track_id=self._next_dyn_tid, x=wx, y=wy, last_seen_t=now_t)
                            self._next_dyn_tid += 1
                            tr.update(item, snap.ego_x, snap.ego_y, now_t=now_t)
                            self.dyn_tracks.append(tr)
            self.dyn_tracks = [tr for tr in self.dyn_tracks if (now_t - tr.last_seen_t) <= TRACK_STALE_MOVING_S]
            self.road_obstacles = [ob for ob in self.road_obstacles if (now_t - ob.last_seen_t) <= ROAD_OBS_HOLD_S]
            sub_front_fn = getattr(self.vision, "submit_front_detect", None)
            if sub_front_fn is not None and "0" in cam_imgs and (now_t - self.last_front_req_t) >= FRONT_VISION_PERIOD_S:
                if sub_front_fn(cam_imgs["0"], cam_infos.get("0"), x, y, yaw):
                    self.last_front_req_t = now_t

            v_guard, sd_guard, stat_blk, mov_yield = evaluate_dynamic_guard(
                x, y, yaw, speed, self.dyn_tracks, msg.obstacles, now_t, road_obstacles=self.road_obstacles
            )
            if mov_yield:
                self.stuck_timer = 0.0
                self.static_block_timer = 0.0

            dist_goal = math.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y)
            # 文本导航宽路直道启用 2 挡高速巡航（稳低于 30km/h 且严格服从路牌限速×0.90）；遇前方路障/微绕/短距车位提前退回可控速度
            v_lim = min(V_TEXT_HIGH_MAX, self.spec.speed_limit_mps * 0.90)
            obs_slow = self._has_obstacle_ahead_corridor(x, y, yaw, now_t) or ((now_t - self.last_swerve_t) <= 3.0)
            if obs_slow:
                v_lim = min(v_lim, 4.0)
            tight_d = 16.0 if (getattr(chassis, "in_high_gear", False) or abs(speed) > 4.5) else 10.0
            tight = self.spec.is_parking_slot and dist_goal < tight_d
            if tight:
                v_lim = min(v_lim, V_ALIGN_MAX)
            allow_hg = (
                (not tight)
                and (not obs_slow)
                and (v_lim > 5.0)
                and ((not self.spec.is_parking_slot) or dist_goal > 45.0)
            )

            # 前视单个锥桶/水马/占道车平滑微绕（高速段缩短节流至 0.45s 防盲冲；保留空车位末段直入主干不动）
            replan_period = 0.45 if abs(speed) > 4.2 else LOCAL_REPLAN_PERIOD_S
            if not tight and dist_goal > 3.8 and (now_t - self.last_local_replan_t) >= replan_period:
                if self._path_obstructed_ahead(x, y, now_t, fast=(abs(speed) > 4.2)):
                    self.last_local_replan_t = now_t
                    self.last_swerve_t = now_t
                    self.path = self._plan_with_obstacles((x, y), self.goal_xy, now_t)
                    v_lim = min(v_lim, 4.0)
                    allow_hg = False
                    logger.info("TEXT_LOCAL_SWERVE ego=(%.1f,%.1f) obs=%d pts=%d", x, y, len(self.road_obstacles), len(self.path))

            stop_tol = SLOT_STOP_TOL_M if self.spec.is_parking_slot else DOOR_STOP_TOL_M
            if dist_goal <= stop_tol and abs(speed) <= 0.18:
                if self.spec.is_parking_slot and self.slot_yaw is not None and self.slot_realign_tries < 2:
                    yerr = min(abs(wrap_pi(yaw - self.slot_yaw)), abs(wrap_pi(yaw - self.slot_yaw - math.pi)))
                    if yerr > SLOT_YAW_TOL_RAD or dist_goal > 0.55:
                        self.slot_realign_tries += 1
                        self.phase = "RECOVER_REV"
                        self.rev_origin = (x, y)
                        self.rev_start_t = now_t
                        self.rev_target_dist = 5.5
                        self.rev_steer = 0.0
                        logger.info("SLOT_REALIGN yerr=%.1fdeg dist=%.2fm -> RECOVER_REV", math.degrees(yerr), dist_goal)
                        return chassis.hold_drive(dt), vla_ext
                self.phase = "PARKED"
                self.parked_tx_sent = False
                self.parked_since_t = now_t
                logger.info("ARRIVED goal=(%.2f,%.2f) ego=(%.2f,%.2f) dist=%.2fm", self.goal_xy[0], self.goal_xy[1], x, y, dist_goal)
                return chassis.lock_parking(msg, dt), self._build_text_ext()

            # 遇不可通行路障/金属施工围挡挡路：自动平稳倒车并标记当前路段封堵，触发 A* 重规划绕行另一条通道
            if not mov_yield:
                if stat_blk and abs(speed) <= 0.35 and dist_goal > 4.0:
                    self.static_block_timer += dt
                else:
                    self.static_block_timer = max(0.0, self.static_block_timer - dt)

                in_slot_final = self.spec.is_parking_slot and dist_goal < 6.0
                # 首次破冰标定完成前（最长宽限 10s）免除空路误判 stuck_barrier，防轻动力组起步慢触发无故倒车封路
                calibrating_launch = (not chassis.break_calibrated) and ((now_t - self.leg_start_t) < 10.0)
                if calibrating_launch:
                    self.stuck_timer = 0.0
                    self.stuck_ref = (x, y)
                if not in_slot_final and dist_goal > 4.0 and (
                    self.static_block_timer >= 0.75
                    or (not calibrating_launch and self._check_stuck(x, y, dt, now_t, window_s=BARRIER_STUCK_WINDOW_S))
                ):
                    reason = "visual_barrier" if self.static_block_timer >= 0.75 else "stuck_barrier"
                    self._mark_road_blocked(x, y, yaw, now_t, reason=reason)
                    return chassis.hold_drive(dt), vla_ext
                if in_slot_final and self._check_stuck(x, y, dt, now_t):
                    self.phase = "RECOVER_REV"
                    self.rev_origin = (x, y)
                    self.rev_start_t = now_t
                    self.rev_target_dist = 3.2
                    self.rev_steer = -0.35 if chassis.steer >= 0.0 else 0.35
                    logger.warning("SLOT_STUCK at (%.2f,%.2f) -> RECOVER_REV", x, y)
                    return chassis.hold_drive(dt), vla_ext

            vc, _ = chassis.follow_path(
                msg, x, y, yaw, speed, dt, self.path, v_max=v_lim,
                stop_at_end=True, tight_align=tight,
                v_ext_cap=v_guard, stop_dist_override=sd_guard,
                allow_high_gear=allow_hg,
            )
            return vc, vla_ext

        if self.phase == "PARKED":
            if not self.parked_tx_sent and self.text_out is not None:
                self.parked_tx_sent = True
                vla_ext = self._build_text_ext()
                self.last_tx_t = now_t
            # 楼门口停稳超过 8.5s 仍未触发结算（正常命中 2~4s 结算），说明真实入口偏离几何中点 -> 自动沿目标墙扫牌重停
            t_limit = float(msg.scene_status.time_limit) if msg.scene_status.time_limit > 10.0 else 100.0
            if (
                self.spec is not None
                and not self.spec.is_parking_slot
                and self.target_bldg is not None
                and self.parked_since_t is not None
                and (now_t - self.parked_since_t) >= 8.5
                and now_t < t_limit - 18.0
            ):
                if not self.wall_sweep_targets:
                    self.wall_sweep_targets = self._build_wall_sweep_targets(x, y)
                if self.wall_sweep_idx < len(self.wall_sweep_targets):
                    nxt_goal = self.wall_sweep_targets[self.wall_sweep_idx]
                    self.wall_sweep_idx += 1
                    self.goal_xy = nxt_goal
                    self.path = self._plan_with_obstacles((x, y), nxt_goal, now_t)
                    self.phase = "NAVIGATE"
                    self.parked_since_t = None
                    self.leg_start_t = now_t
                    self.stuck_timer = 0.0
                    self.stuck_ref = (x, y)
                    logger.warning(
                        "PARKED_UNSETTLED_SWEEP #%d -> goal=(%.2f,%.2f) pts=%d",
                        self.wall_sweep_idx, nxt_goal[0], nxt_goal[1], len(self.path),
                    )
                    return chassis.hold_drive(dt), vla_ext
            return chassis.lock_parking(msg, dt), vla_ext

        return chassis.hold_drive(dt), vla_ext


# ==================== 任务 2/3 共用：视觉建图与环巡+追车补拍底座 ====================
class _BasePatrolTask(BaseVLATask):
    """停车区违规检测与功能区合规审查共用的巡检骨架（严守巡完前 vla_extension=None）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker, static_mode: bool = False):
        self.static_data = static_data
        self.vision = vision
        self.static_mode = bool(static_mode)
        self.regions = list(static_data.vla_extension.regions or []) if static_data.vla_extension else []
        self.target_rect: RectObstacle | None = None
        self.avoid_rects: list[RectObstacle] = []
        self.bounds_rect: RectObstacle | None = None

        self.tracks: list[_PatrolTrack] = []
        self.road_obstacles: list[_RoadObstacle] = []
        self.registry: list[_ConfirmedCar] = []
        self._next_tid = 1
        self.last_vision_req_t = -1.0

        self.ring_pts: list[tuple[float, float]] = []
        self.ring_idx = 0
        self.ring_done = False

        # 光滑圆角矩形扫场跑道（支持闭合内圈与 40×40 顺滑场心中线）
        self.loop_pts: list[tuple[float, float]] = []
        self.loop_closed = True
        self.loop_idx = 0
        self.loop_total_m = 0.0
        self.loop_travel_m = 0.0
        self.entered_loop = False
        self.entry_pt: tuple[float, float] | None = None
        self.entry_yaw: float | None = None
        self.entry_gate_mode = False
        self.entry_block_count = 0

        self.active_path: list[tuple[float, float]] = []
        self.chase_track: _PatrolTrack | None = None
        self.chase_goal: tuple[float, float] | None = None
        self.chase_pause_until = 0.0
        self.chase_total = 0

        self.leg_start_t = 0.0
        self.stuck_timer = 0.0
        self.stuck_ref: tuple[float, float] | None = None
        self.rev_origin: tuple[float, float] | None = None
        self.rev_start_t = 0.0
        self.rev_target_dist = 3.5
        self.rev_return_phase = "PATROL_RING"
        self.rev_steer = 0.0
        self.rev_flipped = False
        self.last_rev_guard_t = -99.0
        self.static_block_cooldown_until = 0.0
        self.rev_abort_streak = 0
        self.chase_verify_mode = False
        self.loop_dir = "CCW"
        self.loop_dir_flipped = False
        self.flow_votes_cw = 0.0
        self.flow_votes_ccw = 0.0
        self.entry_gate_wait_start_t: float | None = None
        self.bypass_goal_xy: tuple[float, float] | None = None
        self.bypass_until = 0.0
        self.chase_init_dist = 0.0
        self.chase_best_dist = 999.0
        self.chase_progress_t = 0.0
        self.chase_circle_recoveries = 0

        self.submit_payload: VLAExtensionOutput | None = None
        self.submit_emits = 0
        self.phase = "WARMUP"

    # ---- 子类覆写接口 ----
    def _point_in_target_zone(self, px: float, py: float) -> bool:
        return self.target_rect is not None and rect_clearance(px, py, self.target_rect) <= 1.0

    def _track_in_target_zone(self, tr: _PatrolTrack) -> bool:
        return self._point_in_target_zone(tr.x, tr.y)

    def _chase_priority(self, tr: _PatrolTrack) -> int:
        return 0

    def _patrol_ring_speed(self) -> float:
        return PATROL_V_RING

    def _loop_spec(self, rect: RectObstacle) -> tuple[float, float, float, bool]:
        """返回 (inset_x, inset_y, corner_r, add_centerline)：自适应任意矩形停车区尺寸，兼顾全场视距覆盖与顺滑高速过弯。"""
        max_dim = max(2.0 * rect.hl, 2.0 * rect.hw)
        if max_dim <= 34.0:
            return 2.5, 2.5, 5.5, False
        # 大场采用中心-边界等距内环（minimax 最优覆盖：40×40->20×20，顺滑圆角 r=5.5m 提顺弯速并远离正常车排）
        half_x = clamp(0.50 * rect.hl, 8.0, 13.5)
        half_y = clamp(0.50 * rect.hw, 8.0, 13.5)
        ix = max(2.5, rect.hl - half_x)
        iy = max(2.5, rect.hw - half_y)
        cr = min(6.5, 0.55 * min(half_x, half_y))
        return ix, iy, cr, False

    def _build_final_submission(self) -> VLAExtensionOutput:
        raise NotImplementedError

    def _orbit_radii(self, rect: RectObstacle) -> tuple[float, float]:
        # 自适应区域尺寸：30×30 -> 12.3 m，50×50 -> 17.0 m
        L, W = 2.0 * rect.hl, 2.0 * rect.hw
        ratio = 0.41 if max(L, W) <= 36.0 else 0.34
        return max(7.5, ratio * L), max(7.5, ratio * W)

    # ---- 只增不删永久车辆档案（按 3.6 m 物理单车簇聚类，绝不因驶过或抖动被删） ----
    def _find_registry_car(self, wx: float, wy: float, rad: float = REGISTRY_CLUSTER_M) -> _ConfirmedCar | None:
        best_car = None
        best_d = rad
        for car in self.registry:
            d = math.hypot(car.x - wx, car.y - wy)
            if d < best_d:
                best_d = d
                best_car = car
        return best_car

    def _purge_moving_track_from_registry(self, tr: _PatrolTrack):
        """当短期轨迹被确认为移动干扰车时，撤回其早期写入档案的贴纸票，防污染邻近静止车。"""
        tid = tr.track_id
        kept: list[_ConfirmedCar] = []
        for car in self.registry:
            car.remove_track_votes(tid)
            if not car.id_votes and car.static_hits < 2:
                continue
            kept.append(car)
        self.registry = kept

    def _record_plate_evidence(
        self,
        wx: float,
        wy: float,
        sid: str | None,
        conf: float,
        pw: int,
        dist: float,
        cls_name: str = "vehicle",
        body_color: str = "unknown",
        src_track: _PatrolTrack | None = None,
        from_plate_hit: bool = False,
    ) -> _ConfirmedCar | None:
        if not _is_valid_sticker_id(sid) or conf < 0.68 or pw < 18:
            return None
        if src_track is not None and src_track.is_moving():
            return None
        car = self._find_registry_car(wx, wy, REGISTRY_CLUSTER_M)
        created = car is None
        if car is None:
            car = _ConfirmedCar(x=wx, y=wy)
            self.registry.append(car)
            if src_track is not None and (from_plate_hit or src_track.seen_frames > 1):
                car.veh_votes += src_track.veh_votes
                car.tri_votes += src_track.tri_votes
                for col, w in src_track.color_votes.items():
                    car.color_votes[col] = car.color_votes.get(col, 0.0) + w
        elif src_track is not None:
            if not car.color_votes and src_track.color_votes:
                for col, w in src_track.color_votes.items():
                    car.color_votes[col] = car.color_votes.get(col, 0.0) + w
            if src_track.is_tricycle() and car.tri_votes == 0:
                car.tri_votes += src_track.tri_votes

        prev_ok = car.is_confirmed()
        src_tid = src_track.track_id if src_track is not None else 0
        car.add_observation(wx, wy, sid, conf, pw, dist, cls_name=cls_name, body_color=body_color, src_tid=src_tid)
        if not prev_ok and car.is_confirmed():
            w_sid, hits, mconf, mpw, _ = car.best_sticker()
            logger.info(
                "REG_LOCK id=%s hits=%d conf=%.2f pw=%d cls=%s color=%s pos=(%.1f,%.1f) in_zone=%s total=%d",
                w_sid, hits, mconf, mpw,
                "tricycle" if car.is_tricycle() else "vehicle",
                car.dominant_color(), car.x, car.y,
                self._point_in_target_zone(car.x, car.y), len(self.registry),
            )
        elif created:
            logger.info("REG_NEW sid=%s conf=%.2f pw=%d pos=(%.1f,%.1f)", sid, conf, pw, wx, wy)
        return car

    def _confirmed_in_registry_near(self, wx: float, wy: float, rad: float = 4.8) -> bool:
        for car in self.registry:
            if car.is_confirmed() and not self._registry_is_moving(car):
                if math.hypot(car.x - wx, car.y - wy) <= rad:
                    return True
        return False

    def _registry_is_moving(self, car: _ConfirmedCar) -> bool:
        # 彻底解耦无牌移动车避让与带牌停放车永久档案：绝不因无牌 SUV 路过就误删邻近停放车
        return car.is_likely_moving()

    # ---- 视觉建图、卡尔曼跟踪、异步贴纸融合与同号合并 ----
    def _merge_same_id_tracks(self):
        """将锁定同一贴纸编号的相邻重复轨迹合并为主轨，消除一车多轨与假障碍。"""
        by_sid: dict[str, _PatrolTrack] = {}
        drop: set[int] = set()
        for tr in self.tracks:
            if not tr.is_id_confirmed():
                continue
            sid, _, _, _ = tr.best_sticker()
            if sid is None:
                continue
            prev = by_sid.get(sid)
            if prev is None:
                by_sid[sid] = tr
                continue
            if math.hypot(prev.x - tr.x, prev.y - tr.y) > 9.5:
                continue
            if (tr.near_hits, tr.pos_weight) > (prev.near_hits, prev.pos_weight):
                tr.absorb(prev)
                drop.add(prev.track_id)
                by_sid[sid] = tr
                if self.chase_track is prev:
                    self.chase_track = tr
            else:
                prev.absorb(tr)
                drop.add(tr.track_id)
                if self.chase_track is tr:
                    self.chase_track = prev
        if drop:
            self.tracks = [tr for tr in self.tracks if tr.track_id not in drop]
            logger.info("TRACK_MERGE_ID dropped=%s remain=%d", sorted(drop), len(self.tracks))

    def _prune_stale_tracks(self, now_t: float, ego_x: float | None = None, ego_y: float | None = None):
        """清理过期未确认弱轨、近距消失的远景单目幻影、已被确认为水马的误报轨与已驶离的移动干扰车。"""
        conf_barriers = [ob for ob in self.road_obstacles if ob.kind == "barrier" and ob.is_confirmed()]
        kept: list[_PatrolTrack] = []
        for tr in self.tracks:
            age = now_t - tr.last_seen_t
            if tr.is_moving() and age > TRACK_STALE_MOVING_S:
                continue
            if tr.near_hits < 2 and not tr.is_id_confirmed() and age > TRACK_STALE_TENTATIVE_S:
                continue
            # 无任何车牌票且与已确认红色水马重合 (<=2.3m) 的静态弱轨必为水马残留误判，及时清除防追水马
            if (
                not tr.id_votes
                and not tr.is_moving()
                and any(math.hypot(tr.x - ob.x, tr.y - ob.y) <= 2.3 for ob in conf_barriers)
            ):
                continue
            # 四路 360° 相机贴近 8.5m 内仍超过 5.5s 零复现的无号轨迹必为单目深度幻影，及时清除防挡路/乱追
            if (
                ego_x is not None
                and ego_y is not None
                and not tr.is_id_confirmed()
                and age > 5.5
                and math.hypot(tr.x - ego_x, tr.y - ego_y) <= 8.5
            ):
                continue
            kept.append(tr)
        self.tracks = kept
        self.road_obstacles = [ob for ob in self.road_obstacles if (now_t - ob.last_seen_t) <= ROAD_OBS_HOLD_S]

    def _ingest_snapshot(
        self, snap: PatrolSnapshot, x: float, y: float, yaw: float, now_t: float | None = None
    ) -> bool:
        """融合快车道视觉检测结果到卡尔曼轨迹与永久档案，返回是否存在正前极近静止障碍。"""
        t_cur = snap.ts if now_t is None else now_t
        front_danger = False
        c, s = math.cos(yaw), math.sin(yaw)

        for item in snap.items:
            if item.cls_name in ROAD_OBS_CLASSES:
                _ingest_road_obstacle(self.road_obstacles, item, t_cur)
                continue
            wx, wy = item.world_xy
            dist_obs = item.dist_m if item.dist_m > 0.0 else math.hypot(wx - snap.ego_x, wy - snap.ego_y)
            if item.cls_name != "plate_only":
                dx, dy = wx - x, wy - y
                lon = dx * c + dy * s
                lat = -dx * s + dy * c
                if 0.6 <= lon <= FRONT_DANGER_DIST_M and abs(lat) <= 1.50:
                    front_danger = True
                # 入轨前直接拦截落在已确认红色水马 2.3m 内的无牌 vehicle/tricycle 误检，消除 2.05m 假车闪烁气泡挡住内侧逃生口
                if (
                    item.sticker_id is None
                    and any(
                        ob.kind == "barrier" and ob.is_confirmed() and math.hypot(wx - ob.x, wy - ob.y) <= 2.3
                        for ob in self.road_obstacles
                    )
                    and not self._confirmed_in_registry_near(wx, wy, rad=2.3)
                ):
                    continue

            base_merge_r = 3.8 if item.cls_name == "plate_only" else TRACK_MERGE_M
            best_tr = None
            best_d = 999.0
            for tr in self.tracks:
                px_tr, py_tr = tr.x, tr.y
                tr_mov = tr.is_moving()
                if tr_mov:
                    dt_p = clamp(t_cur - tr.last_seen_t, 0.0, 0.75)
                    vx_t, vy_t = tr.velocity()
                    px_tr = tr.x + vx_t * dt_p
                    py_tr = tr.y + vy_t * dt_p
                tr_merge_r = base_merge_r
                if item.cls_name != "plate_only" and not tr.id_votes and not tr.static_anchor:
                    dt_gap = clamp(t_cur - tr.last_seen_t, 0.0, 0.90)
                    if tr_mov:
                        # 仅对已确认移动车放宽动态关联门限，杜绝静车吞并 4~6m 外邻车制造假高速轨迹
                        tr_merge_r = min(5.4, base_merge_r + 0.45 * tr.speed())
                    elif tr.seen_frames == 1 and 0.25 <= dt_gap <= 0.85:
                        # 高负载 0.25~0.85s 帧间隔下，仅首帧新建无牌轨按时间放宽关联门限防快车断轨
                        tr_merge_r = max(base_merge_r, min(4.6, 2.2 + 4.8 * dt_gap))
                d = math.hypot(px_tr - wx, py_tr - wy)
                if d < tr_merge_r and d < best_d:
                    best_d = d
                    best_tr = tr
            if best_tr is not None:
                prev_ok = best_tr.is_id_confirmed()
                prev_mov = best_tr.is_moving()
                best_tr.update(item, snap.ego_x, snap.ego_y, now_t=t_cur, ego_yaw=snap.ego_yaw)
                if self.static_mode:
                    best_tr.moving_frames = 0
                    best_tr.moving_latched = False
                if best_tr.is_moving():
                    self._accumulate_flow_vote(best_tr)
                if not prev_mov and best_tr.is_moving():
                    vx_m, vy_m = best_tr.velocity()
                    logger.info(
                        "TRACK_MOVING tid=%d pos=(%.1f,%.1f) v=(%.1f,%.1f) sp=%.1f frames=%d",
                        best_tr.track_id, best_tr.x, best_tr.y, vx_m, vy_m, best_tr.speed(), best_tr.seen_frames,
                    )
                    self._purge_moving_track_from_registry(best_tr)
                if not prev_ok and best_tr.is_id_confirmed():
                    sid, hits, conf, pw = best_tr.best_sticker()
                    logger.info(
                        "TRACK_ID_LOCK tid=%d id=%s hits=%d conf=%.2f pw=%d cls=%s color=%s pos=(%.1f,%.1f) in_zone=%s",
                        best_tr.track_id, sid, hits, conf, pw,
                        "tricycle" if best_tr.is_tricycle() else "vehicle",
                        best_tr.dominant_color(), best_tr.x, best_tr.y,
                        self._track_in_target_zone(best_tr),
                    )
            elif item.cls_name != "plate_only" and (dist_obs <= 22.0 or item.sticker_id):
                tr = _PatrolTrack(track_id=self._next_tid, x=wx, y=wy, last_seen_t=t_cur)
                self._next_tid += 1
                tr.update(item, snap.ego_x, snap.ego_y, now_t=t_cur, ego_yaw=snap.ego_yaw)
                self.tracks.append(tr)
                best_tr = tr
                logger.info(
                    "TRACK_NEW tid=%d cls=%s color=%s pos=(%.1f,%.1f) d=%.1fm sid=%s",
                    tr.track_id, item.cls_name, item.body_color, wx, wy, dist_obs, item.sticker_id,
                )

            # 移动无牌车仅参与动态避障，绝不触发删除永久档案中的已读带牌静止车
            if best_tr is not None and best_tr.is_moving():
                continue

            # 同步写入只增不删永久车辆档案（含贴纸证据与近距车身类型/颜色/动静属性）
            if item.sticker_id:
                car = self._record_plate_evidence(
                    wx, wy, item.sticker_id, item.sticker_conf, item.plate_w, dist_obs,
                    cls_name=item.cls_name, body_color=item.body_color, src_track=best_tr,
                )
            elif item.cls_name != "plate_only":
                car = self._find_registry_car(wx, wy, REGISTRY_CLUSTER_M)
                if car is not None:
                    car.add_observation(wx, wy, None, 0.0, 0, dist_obs, cls_name=item.cls_name, body_color=item.body_color)
            else:
                car = None

            if car is not None and best_tr is not None and best_tr.seen_frames >= 4 and (t_cur - best_tr.first_seen_t) >= 0.40:
                car.static_hits += 1

        self._merge_same_id_tracks()
        return front_danger

    def _ingest_plate_hits(self, hits: list[PlateReadHit]):
        """融合慢车道异步 OCR 解出的贴纸编号到最近轨迹及只增不删永久档案。"""
        if not hits:
            return
        changed = False
        for h in hits:
            if not _is_valid_sticker_id(h.sticker_id):
                continue
            wx, wy = h.world_xy
            dist = math.hypot(wx - h.ego_x, wy - h.ego_y)
            best_tr = None
            best_d = 3.8
            for tr in self.tracks:
                # 移动干扰车均无贴纸，关联慢车道贴纸时跳过移动轨，避免误写/污染
                if tr.is_moving():
                    continue
                d = math.hypot(tr.x - wx, tr.y - wy)
                if d < best_d:
                    best_d = d
                    best_tr = tr
            self._record_plate_evidence(
                wx, wy, h.sticker_id, h.conf, h.plate_w, dist,
                cls_name=getattr(h, "cls_name", "vehicle"),
                body_color=getattr(h, "body_color", "unknown"),
                src_track=best_tr,
                from_plate_hit=True,
            )
            if best_tr is None:
                continue
            prev_ok = best_tr.is_id_confirmed()
            best_tr.add_plate_hit(h.sticker_id, h.conf, h.plate_w, dist)
            changed = True
            if not prev_ok and best_tr.is_id_confirmed():
                sid, n_hits, conf, pw = best_tr.best_sticker()
                logger.info(
                    "TRACK_ID_LOCK tid=%d id=%s hits=%d conf=%.2f pw=%d cls=%s color=%s pos=(%.1f,%.1f) in_zone=%s",
                    best_tr.track_id, sid, n_hits, conf, pw,
                    "tricycle" if best_tr.is_tricycle() else "vehicle",
                    best_tr.dominant_color(), best_tr.x, best_tr.y,
                    self._track_in_target_zone(best_tr),
                )
        if changed:
            self._merge_same_id_tracks()

    def _car_circles(self, exclude_tid: int | None = None) -> list[tuple[float, float, float]]:
        circles = [
            (tr.x, tr.y, CAR_OBS_RADIUS_M)
            for tr in self.tracks
            if tr.is_confirmed_static() and tr.track_id != exclude_tid
        ]
        # 将已确认锥桶/红色水马同步注入追车 A* 避障圆，彻底消除 CHASE_CAR 切线压桶/撞水马
        for ob in self.road_obstacles:
            if ob.is_confirmed():
                circles.append((ob.x, ob.y, 1.05 if ob.kind == "barrier" else 0.55))
        return circles

    def _collect_rollout_obstacles(
        self, msg, x: float, y: float, now_t: float
    ) -> tuple[list[tuple[float, float, float]], list[tuple[float, float, float, float, float]]]:
        static_cars: list[tuple[float, float, float]] = []
        moving_cars: list[tuple[float, float, float, float, float]] = []
        for tr in self.tracks:
            age = now_t - tr.last_seen_t
            if (not self.static_mode) and tr.is_moving():
                # 移动 SUV 单目掉帧短时保持（1.8 s），前 0.8 s 常速外推，其后温和阻尼防过冲
                if age <= TRACK_MOVING_HOLD_S:
                    vx, vy = tr.velocity()
                    eff_age = max(0.0, min(age, 0.8) + 0.4 * max(0.0, age - 0.8))
                    moving_cars.append((tr.x + vx * eff_age, tr.y + vy * eff_age, vx, vy, MOVING_CAR_ROLLOUT_R))
            elif tr.is_confirmed_static():
                rad = TRICYCLE_ROLLOUT_R if tr.is_tricycle() else PARKED_CAR_ROLLOUT_R
                static_cars.append((tr.x, tr.y, rad))
            elif age <= 1.20 and math.hypot(tr.x - x, tr.y - y) <= 14.0:
                static_cars.append((tr.x, tr.y, 2.05))

        for ob in self.road_obstacles:
            if (now_t - ob.last_seen_t) <= ROAD_OBS_HOLD_S and ob.is_confirmed():
                static_cars.append((ob.x, ob.y, ob.rollout_radius()))

        for obs in (msg.obstacles or []):
            if getattr(obs, "type", None) == ObstacleType.PARKING_SLOT:
                continue
            ox, oy = float(obs.pos_x), float(obs.pos_y)
            vx = float(getattr(obs, "vel_x", 0.0) or 0.0)
            vy = float(getattr(obs, "vel_y", 0.0) or 0.0)
            if math.hypot(vx, vy) >= 0.5:
                moving_cars.append((ox, oy, vx, vy, MOVING_CAR_ROLLOUT_R))
            else:
                static_cars.append((ox, oy, PARKED_CAR_ROLLOUT_R))
        return static_cars, moving_cars

    def _accumulate_flow_vote(self, tr: _PatrolTrack):
        """用真实移动车相对区域中心的角动量叉积自适应投票动态交通流向 (CW / CCW)，不硬编码任何地图方向。"""
        if self.target_rect is None or not tr.is_moving() or tr.seen_frames < 3:
            return
        vx, vy = tr.velocity()
        sp = math.hypot(vx, vy)
        # 仅在自车急转弯期阻断 >16.5m 远距切向投影漂移；自车静止/直行时放行 22m 内真实车流（恢复开局 1.5s 提前顺流翻环）
        if tr.min_dist_m > 16.5 and tr._ego_yaw_rate() > 0.10:
            return
        if sp < 2.5 or max(tr.max_birth_disp, tr._recent_motion()[1]) < 2.4 or rect_clearance(tr.x, tr.y, self.target_rect) > 5.5:
            return
        rx, ry = tr.x - self.target_rect.cx, tr.y - self.target_rect.cy
        r_mag = math.hypot(rx, ry)
        if r_mag < 4.0:
            return
        cross = rx * vy - ry * vx
        sin_tan = abs(cross) / max(1e-4, r_mag * sp)
        if sin_tan < 0.45:
            return
        vote = sp * sin_tan
        if cross < 0.0:
            self.flow_votes_cw += vote
        else:
            self.flow_votes_ccw += vote

    def _detected_flow_dir(self) -> str | None:
        """仅当单向动态车流形成显著优势 (>=7.5 且 >=2:1) 时返回顺流方向，避免双向车流来回翻转。"""
        cw, ccw = self.flow_votes_cw, self.flow_votes_ccw
        if cw >= 7.5 and cw >= 2.0 * max(1.0, ccw):
            return "CW"
        if ccw >= 7.5 and ccw >= 2.0 * max(1.0, cw):
            return "CCW"
        return None

    def _maybe_flip_loop_coflow(self, x: float, y: float, yaw: float):
        """入环前或刚入环 (<=14m) 探测到逆流动态车流时，原地顺流翻转巡检环，将迎面对冲变为同向跟流。"""
        if self.static_mode or self.loop_dir_flipped or not self.loop_pts or not self.loop_closed:
            return
        if self.entered_loop and self.loop_travel_m > 14.0:
            return
        want_dir = self._detected_flow_dir()
        if want_dir is None or want_dir == self.loop_dir:
            return
        if self.entered_loop:
            # 已入环后要求更强车流票数 (>=10) 且场内确有已闩锁移动车，杜绝纯静态场景半途误翻
            dom_votes = self.flow_votes_cw if want_dir == "CW" else self.flow_votes_ccw
            if dom_votes < 10.0 or not any(tr.moving_latched for tr in self.tracks):
                return
        old_dir = self.loop_dir
        was_entered = self.entered_loop
        was_gate = self.entry_gate_mode
        old_entry, old_entry_yaw = self.entry_pt, self.entry_yaw
        self._build_perimeter_loop(x, y, yaw, preferred_dir=want_dir)
        self.entered_loop = was_entered
        self.entry_gate_mode = was_gate
        if not was_entered and was_gate and old_entry is not None:
            self.entry_pt = old_entry
            self.entry_yaw = old_entry_yaw
        elif was_entered and self.loop_pts:
            self.loop_idx = min(
                range(len(self.loop_pts)),
                key=lambda i: (self.loop_pts[i][0] - x) ** 2 + (self.loop_pts[i][1] - y) ** 2,
            )
        self.loop_dir_flipped = True
        logger.info(
            "PATROL_LOOP_COFLOW_FLIP %s -> %s entered=%s votes=(cw=%.1f,ccw=%.1f)",
            old_dir, want_dir, self.entered_loop, self.flow_votes_cw, self.flow_votes_ccw,
        )

    # ---- 光滑自适应圆角矩形跑道（含 40×40 顺滑场心中线）与追车腿生成 ----
    def _build_perimeter_loop(self, ego_x: float, ego_y: float, ego_yaw: float, preferred_dir: str | None = None):
        if self.target_rect is None:
            self.loop_pts = []
            self.loop_total_m = 0.0
            self.loop_closed = True
            return
        r = self.target_rect
        inset_x, inset_y, corner_r, add_centerline = self._loop_spec(r)
        raw_loop = build_rounded_rect_loop(r, inset_x, inset_y, corner_r, step=1.0)
        if len(raw_loop) < 8:
            self.loop_pts = []
            self.loop_total_m = 0.0
            self.loop_closed = True
            return

        n = len(raw_loop)
        start_i = min(range(n), key=lambda i: math.hypot(raw_loop[i][0] - ego_x, raw_loop[i][1] - ego_y))
        p0 = raw_loop[start_i]
        ccw_next = raw_loop[(start_i + 3) % n]
        cw_next = raw_loop[(start_i - 3) % n]
        h_ccw = abs(wrap_pi(math.atan2(ccw_next[1] - p0[1], ccw_next[0] - p0[0]) - ego_yaw))
        h_cw = abs(wrap_pi(math.atan2(cw_next[1] - p0[1], cw_next[0] - p0[0]) - ego_yaw))
        if preferred_dir == "CW":
            oriented = [raw_loop[(start_i - k) % n] for k in range(n)]
            direction = "CW"
        elif preferred_dir == "CCW":
            oriented = [raw_loop[(start_i + k) % n] for k in range(n)]
            direction = "CCW"
        elif h_ccw <= h_cw + 0.12:
            # 静态无车流场景对称角度优先 CCW，令外圈目标落入右侧清晰读牌带
            oriented = [raw_loop[(start_i + k) % n] for k in range(n)]
            direction = "CCW"
        else:
            oriented = [raw_loop[(start_i - k) % n] for k in range(n)]
            direction = "CW"
        self.loop_dir = direction

        if add_centerline:
            self.loop_pts = append_smooth_centerline(r, oriented, inset_x, inset_y, corner_r, step=1.0)
            self.loop_closed = False
            self.loop_total_m = sum(
                math.hypot(self.loop_pts[i + 1][0] - self.loop_pts[i][0], self.loop_pts[i + 1][1] - self.loop_pts[i][1])
                for i in range(len(self.loop_pts) - 1)
            )
        else:
            self.loop_pts = oriented
            self.loop_closed = True
            self.loop_total_m = sum(
                math.hypot(self.loop_pts[(i + 1) % n][0] - self.loop_pts[i][0], self.loop_pts[(i + 1) % n][1] - self.loop_pts[i][1])
                for i in range(n)
            )

        self.loop_idx = 0
        self.loop_travel_m = 0.0
        self.entry_pt = self.loop_pts[0]
        t_next = self.loop_pts[min(3, len(self.loop_pts) - 1)]
        self.entry_yaw = math.atan2(t_next[1] - self.entry_pt[1], t_next[0] - self.entry_pt[0])
        self.entry_gate_mode = False
        self.entered_loop = math.hypot(self.entry_pt[0] - ego_x, self.entry_pt[1] - ego_y) <= 3.2
        logger.info(
            "PATROL_LOOP_INIT dir=%s inset=(%.1f,%.1f) r=%.1f mid=%s len=%.1fm entry=(%.1f,%.1f) n=%d",
            direction, inset_x, inset_y, corner_r, add_centerline, self.loop_total_m,
            self.entry_pt[0], self.entry_pt[1], len(self.loop_pts),
        )

    def _init_orbit_ring(self, ego_x: float, ego_y: float, ego_yaw: float, preferred_dir: str | None = None):
        if self.target_rect is None:
            self.ring_pts = []
            self.ring_done = True
            self.loop_pts = []
            return
        r = self.target_rect
        rx, ry = self._orbit_radii(r)
        c, s = math.cos(r.yaw), math.sin(r.yaw)
        pts = []
        for k in range(PATROL_RING_STATIONS):
            ang = 2.0 * math.pi * k / PATROL_RING_STATIONS
            lx, ly = rx * math.cos(ang), ry * math.sin(ang)
            pts.append((r.cx + lx * c - ly * s, r.cy + lx * s + ly * c))

        start_i = min(range(len(pts)), key=lambda i: math.hypot(pts[i][0] - ego_x, pts[i][1] - ego_y))
        cw_next = pts[(start_i - 1) % len(pts)]
        ccw_next = pts[(start_i + 1) % len(pts)]
        p0 = pts[start_i]
        h_ccw = abs(wrap_pi(math.atan2(ccw_next[1] - p0[1], ccw_next[0] - p0[0]) - ego_yaw))
        h_cw = abs(wrap_pi(math.atan2(cw_next[1] - p0[1], cw_next[0] - p0[0]) - ego_yaw))
        if preferred_dir == "CW" or (preferred_dir != "CCW" and h_cw < h_ccw):
            self.ring_pts = [pts[(start_i - k) % len(pts)] for k in range(len(pts))]
        else:
            self.ring_pts = [pts[(start_i + k) % len(pts)] for k in range(len(pts))]
        self.ring_idx = 0
        self.ring_done = False
        self._build_perimeter_loop(ego_x, ego_y, ego_yaw, preferred_dir=preferred_dir)
        logger.info(
            "PATROL_RING_INIT center=(%.1f,%.1f) r=(%.1f,%.1f) start_wp=(%.1f,%.1f) n=%d",
            r.cx, r.cy, rx, ry, self.ring_pts[0][0], self.ring_pts[0][1], len(self.ring_pts),
        )

    def _plan_to(self, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
        circles = self._car_circles()
        return plan_grid_path(
            start, goal, self.avoid_rects, circles=circles,
            inflate=CAR_OBS_INFLATE_M, soft_margin=3.6, res=1.0,
        )

    def _confirmed_sid_counts(self) -> dict[str, int]:
        """统计当前永久档案中各已确认编号被几台物理独立静止车同时认领（>1 表示存在重号冲突须继续复读）。"""
        counts: dict[str, int] = {}
        for car in self.registry:
            if not car.is_confirmed() or self._registry_is_moving(car):
                continue
            sid = car.best_sticker()[0]
            if sid is not None:
                counts[sid] = counts.get(sid, 0) + 1
        return counts

    def _dominant_episode_prefix(self) -> str | None:
        """自适应识别本局高置信车队的主前缀（>=3 台且占比>=75%，不硬编码 B/C），用于识别 E-04/D-04 等单笔前缀误读。"""
        pref_counts: dict[str, int] = {}
        total_hi = 0
        for car in self.registry:
            if not car.is_confirmed() or self._registry_is_moving(car):
                continue
            sid, _, mconf, mpw, _ = car.best_sticker()
            if sid and "-" in sid and mconf >= 0.86 and mpw >= 35:
                p = sid.split("-", 1)[0]
                pref_counts[p] = pref_counts.get(p, 0) + 1
                total_hi += 1
        if total_hi < 3 or not pref_counts:
            return None
        best_p, best_n = max(pref_counts.items(), key=lambda kv: kv[1])
        return best_p if (best_n >= 3 and best_n / total_hi >= 0.75) else None

    def _is_prefix_outlier(self, sid: str | None, mconf: float, dom_p: str | None) -> bool:
        return bool(dom_p and sid and "-" in sid and sid.split("-", 1)[0] != dom_p and mconf < 0.88)

    def _track_needs_reverify(self, tr: _PatrolTrack, sid_counts: dict[str, int], dom_p: str | None) -> bool:
        """统一判定已锁号车是否仍需近景复核（前缀异常、重号、异号高置信冲突或低置信非特写读数）。"""
        reg_rad = 4.2 if self.static_mode else 3.8
        near_car = self._find_registry_car(tr.x, tr.y, reg_rad)
        # 若永久档案里同位静止车已高置信稳锁且无冲突/无重号/无前缀异常，不再回头复追该车的单帧影子轨
        if near_car is not None and near_car.is_confirmed() and not self._registry_is_moving(near_car):
            nsid, _, nmconf, _, _ = near_car.best_sticker()
            if (
                near_car.is_ocr_settled()
                and not near_car.has_sticker_conflict()
                and not self._is_prefix_outlier(nsid, nmconf, dom_p)
                and sid_counts.get(nsid or "", 0) <= 1
            ):
                return False
        if tr.is_id_confirmed():
            sid, n_hits, mconf, mpw = tr.best_sticker()
            if self._is_prefix_outlier(sid, mconf, dom_p):
                return True
            if tr.has_sticker_conflict() or (near_car is not None and near_car.has_sticker_conflict()):
                return True
            if mconf < 0.85 and mpw < 52:
                return True
            if n_hits == 1 and mconf < 0.92:
                return True
            return bool(sid and sid_counts.get(sid, 0) > 1 and not tr.is_ocr_settled())
        if near_car is not None and near_car.is_confirmed() and not self._registry_is_moving(near_car):
            sid, n_hits, mconf, mpw, _ = near_car.best_sticker()
            if self._is_prefix_outlier(sid, mconf, dom_p):
                return True
            if near_car.has_sticker_conflict():
                return True
            if mconf < 0.85 and mpw < 52:
                return True
            if n_hits == 1 and mconf < 0.92:
                return True
            return bool(sid and sid_counts.get(sid, 0) > 1 and not near_car.is_ocr_settled())
        return False

    def _pick_next_chase(self, ego_x: float, ego_y: float, ego_yaw: float | None = None) -> bool:
        """从目标区域内挑选下一台在 <=11.2 m 多帧实拍过、尚未锁号或存在冲突/重号/低置信异常的静止车。"""
        if self.chase_total >= CHASE_MAX_TOTAL:
            return False
        sid_counts = self._confirmed_sid_counts()
        dom_p = self._dominant_episode_prefix()

        def _in_chase_zone(px: float, py: float) -> bool:
            if self.target_rect is None:
                return False
            # 有硬围墙区严禁把区外道路鬼影 (如 y=26.0 超出 ±25 蓝界) 纳入追车列表
            lim = -0.3 if self.bounds_rect is not None else 0.6
            return rect_clearance(px, py, self.target_rect) <= lim

        def _needs_chase(tr: _PatrolTrack) -> bool:
            if not (
                tr.is_confirmed_static()
                and (tr.near_hits >= 3 or (tr.near_hits >= 2 and tr.min_dist_m <= 8.5))
                and tr.min_dist_m <= CHASE_MAX_OBS_DIST_M
                and _in_chase_zone(tr.x, tr.y)
                and tr.chase_attempts < CHASE_MAX_FACES
            ):
                return False
            if (not tr.id_votes) and any(
                ob.kind == "barrier" and ob.is_confirmed() and math.hypot(tr.x - ob.x, tr.y - ob.y) <= 2.6
                for ob in self.road_obstacles
            ):
                return False
            reg_rad = 4.2 if self.static_mode else 3.8
            has_conf = tr.is_id_confirmed() or self._confirmed_in_registry_near(tr.x, tr.y, rad=reg_rad)
            if has_conf:
                if tr.chase_attempts > 0:
                    near_car = self._find_registry_car(tr.x, tr.y, reg_rad)
                    sid = tr.best_sticker()[0] if tr.is_id_confirmed() else (near_car.best_sticker()[0] if near_car else None)
                    mconf = tr.best_sticker()[2] if tr.is_id_confirmed() else (near_car.best_sticker()[2] if near_car else 1.0)
                    return self._is_prefix_outlier(sid, mconf, dom_p) or bool(sid and sid_counts.get(sid, 0) > 1)
                return self._track_needs_reverify(tr, sid_counts, dom_p)
            return True

        cands = [tr for tr in self.tracks if _needs_chase(tr)]
        # 将永久档案中未锁号或存在高置信异号冲突/低置信的区内停放车纳入追车补拍，防轨迹掉线漏报或错锁
        for car in self.registry:
            if (
                self._registry_is_moving(car)
                or car.chase_attempts >= CHASE_MAX_FACES
                or not _in_chase_zone(car.x, car.y)
            ):
                continue
            car_needs_verify = False
            if car.is_confirmed():
                _, chits, cmconf, cmpw, _ = car.best_sticker()
                car_needs_verify = (car.chase_attempts == 0) and (
                    car.has_sticker_conflict()
                    or (cmconf < 0.85 and cmpw < 52)
                    or (chits == 1 and cmconf < 0.92)
                )
                if not car_needs_verify:
                    continue
            else:
                if self._confirmed_in_registry_near(car.x, car.y, rad=3.8):
                    continue
                max_pw_car = max((o[1] for obs in car.id_votes.values() for o in obs), default=0)
                if car.static_hits < 2 and sum(len(obs) for obs in car.id_votes.values()) <= 1 and max_pw_car < 36:
                    continue
            if any(math.hypot(tr.x - car.x, tr.y - car.y) <= 3.8 for tr in self.tracks if not tr.is_moving()):
                continue
            syn = _PatrolTrack(
                track_id=self._next_tid,
                x=car.x,
                y=car.y,
                seen_frames=4,
                near_hits=3,
                min_dist_m=6.0,
                last_seen_t=max((t.last_seen_t for t in self.tracks), default=0.0),
                chase_attempts=0,
            )
            self._next_tid += 1
            self.tracks.append(syn)
            cands.append(syn)
            car.chase_attempts = CHASE_MAX_FACES
        if not cands:
            return False

        def _cand_key(tr: _PatrolTrack):
            dist = math.hypot(tr.x - ego_x, tr.y - ego_y)
            behind_pen = 0.0
            if ego_yaw is not None and dist > 0.5:
                ang = abs(wrap_pi(math.atan2(tr.y - ego_y, tr.x - ego_x) - ego_yaw))
                if ang > 0.65 * math.pi:
                    behind_pen = 8.0
            return (self._chase_priority(tr), dist + behind_pen)

        cands.sort(key=_cand_key)
        for tr in cands:
            base_ang = math.atan2(ego_y - tr.y, ego_x - tr.x)
            offsets_deg = (0.0, 90.0, -90.0, 180.0, 45.0, -45.0, 135.0, -135.0)
            other_circles = self._car_circles(exclude_tid=tr.track_id)
            chosen_pt = None
            chosen_ang = base_ang
            best_face_cost = 1e9
            for deg in offsets_deg:
                ang = wrap_pi(base_ang + math.radians(deg))
                if any(abs(wrap_pi(ang - prev)) < math.radians(55.0) for prev in tr.chased_angles):
                    continue
                px = tr.x + CHASE_APPROACH_M * math.cos(ang)
                py = tr.y + CHASE_APPROACH_M * math.sin(ang)
                if self.bounds_rect is not None and rect_clearance(px, py, self.bounds_rect) > -1.8:
                    continue
                if point_min_clearance(px, py, self.avoid_rects, other_circles) >= 2.2:
                    d_pt = math.hypot(px - ego_x, py - ego_y)
                    turn_pen = 0.0
                    if ego_yaw is not None and d_pt > 0.4:
                        h_diff = abs(wrap_pi(math.atan2(py - ego_y, px - ego_x) - ego_yaw))
                        turn_pen = 3.8 * h_diff + (6.5 if (h_diff > 0.65 * math.pi and d_pt < 5.2) else 0.0)
                    f_cost = d_pt + turn_pen
                    if f_cost < best_face_cost:
                        best_face_cost = f_cost
                        chosen_pt = (px, py)
                        chosen_ang = ang
            if chosen_pt is None:
                tr.chase_attempts = CHASE_MAX_FACES
                continue

            tr.chase_attempts += 1
            tr.chased_angles.append(chosen_ang)
            self.chase_total += 1
            self.chase_track = tr
            self.chase_goal = chosen_pt
            self.chase_verify_mode = tr.is_id_confirmed() or self._confirmed_in_registry_near(tr.x, tr.y, rad=3.8)
            self.chase_init_dist = math.hypot(chosen_pt[0] - ego_x, chosen_pt[1] - ego_y)
            self.chase_best_dist = self.chase_init_dist
            self.chase_circle_recoveries = 0
            self.active_path = self._plan_to((ego_x, ego_y), chosen_pt)
            logger.info(
                "CHASE_LEG #%d tid=%d attempt=%d verify=%s car=(%.1f,%.1f) goal=(%.1f,%.1f) pri=%d pts=%d",
                self.chase_total, tr.track_id, tr.chase_attempts, self.chase_verify_mode, tr.x, tr.y,
                chosen_pt[0], chosen_pt[1], self._chase_priority(tr), len(self.active_path),
            )
            return True
        return False

    def _sync_confirmed_tracks_to_registry(self):
        """终态提交前幂等兜底同步：每轨最多合并一次，且绝不覆盖已有不同确认编号的邻近车或跨车叠三轮票。"""
        for tr in self.tracks:
            if not tr.is_id_confirmed() or tr.is_moving():
                continue
            sid, _, max_conf, max_pw = tr.best_sticker()
            if not _is_valid_sticker_id(sid):
                continue
            cls_n = "tricycle" if tr.is_tricycle() else "vehicle"
            col = tr.dominant_color()
            car = self._find_registry_car(tr.x, tr.y, REGISTRY_CLUSTER_M)
            if car is not None and car.is_confirmed() and car.best_sticker()[0] != sid:
                # 邻近永久档案已稳锁不同编号（如 B-04 vs B-05 / C-03 vs C-06），绝不跨车覆写或串票
                car = None
            if car is None:
                for ex_car in self.registry:
                    if ex_car.is_confirmed() and ex_car.best_sticker()[0] == sid and math.hypot(ex_car.x - tr.x, ex_car.y - tr.y) <= 9.5:
                        car = ex_car
                        break
            if car is None:
                car = _ConfirmedCar(x=tr.x, y=tr.y)
                self.registry.append(car)
            if tr.track_id in car.synced_tids:
                continue
            car.synced_tids.add(tr.track_id)
            if not car.is_confirmed():
                for conf, pw, dist in tr.id_votes.get(sid, []):
                    car.add_observation(
                        tr.x, tr.y, sid, conf, pw, dist,
                        cls_name=cls_n, body_color=col, src_tid=tr.track_id,
                    )
            if not car.color_votes and tr.color_votes:
                for c_k, c_w in tr.color_votes.items():
                    car.color_votes[c_k] = car.color_votes.get(c_k, 0.0) + c_w
            if tr.is_tricycle() and car.tri_votes == 0 and car.best_sticker()[0] == sid:
                car.tri_votes += tr.tri_votes

    def _repair_outlier_prefix(self, sid: str, mconf: float, dom_p: str | None, taken: set[str]) -> str:
        """若本局高置信车队已形成单一主前缀 dom_p，且当前低置信单笔形近前缀（如 E-04/D-04）归位后无冲突则修复。"""
        if not self._is_prefix_outlier(sid, mconf, dom_p):
            return sid
        pref, num_part = sid.split("-", 1)
        if pref in _OCR_PREFIX_CONFUSIONS.get(dom_p or "", ()):
            repaired = f"{dom_p}-{num_part}"
            if repaired not in taken:
                logger.info("PREFIX_CONSENSUS_REPAIR %s (conf=%.2f) -> %s (dom=%s)", sid, mconf, repaired, dom_p)
                return repaired
        return sid

    def _resolve_unique_zone_cars(self) -> dict[str, _ConfirmedCar]:
        """为目标区内每台已确认静止车分配唯一贴纸号：高分车优先认领，屏蔽远距单帧深度幻影并做主前缀形近修复。"""
        in_zone_confirmed: list[tuple[float, int, float, _ConfirmedCar]] = []
        for car in self.registry:
            if not car.is_confirmed() or self._registry_is_moving(car):
                continue
            if not self._point_in_target_zone(car.x, car.y):
                continue
            _, _, _, _, score = car.best_sticker()
            tot_id_hits = sum(len(obs) for obs in car.id_votes.values())
            min_id_dist = min((o[2] for obs in car.id_votes.values() for o in obs), default=99.0)
            in_zone_confirmed.append((score, tot_id_hits, min_id_dist, car))

        # 屏蔽遮挡引起的远距单帧深度漂移影分身（如后排车在 >11m 被单帧误读为邻号并落到真车后方 6~7m）
        strong_cars = [
            car for _, hits, md, car in in_zone_confirmed
            if hits >= 2 or md <= 9.5 or (car.veh_votes + car.tri_votes) >= 3
        ]
        cands: list[tuple[float, _ConfirmedCar]] = []
        for score, tot_id_hits, min_id_dist, car in in_zone_confirmed:
            if (
                tot_id_hits == 1
                and min_id_dist > 11.0
                and (car.veh_votes + car.tri_votes) < 3
                and any(
                    sc is not car and math.hypot(sc.x - car.x, sc.y - car.y) <= 7.5
                    for sc in strong_cars
                )
            ):
                logger.info(
                    "SUPPRESS_FAR_SHADOW_CAR sid=%s dist=%.1fm pos=(%.1f,%.1f) votes=%d/%d",
                    car.best_sticker()[0], min_id_dist, car.x, car.y, car.veh_votes, car.tri_votes,
                )
                continue
            cands.append((score, car))

        cands.sort(key=lambda kv: kv[0], reverse=True)
        dom_p = self._dominant_episode_prefix()
        assigned: dict[str, _ConfirmedCar] = {}
        for _, car in cands:
            _, _, top_conf, _, _ = car.best_sticker()
            for sid, _ in car.ranked_confirmed_stickers():
                eff_sid = self._repair_outlier_prefix(sid, top_conf, dom_p, set(assigned.keys()))
                if eff_sid not in assigned:
                    assigned[eff_sid] = car
                    break
        return assigned

    def _enter_submit(self, now_t: float, reason: str):
        self._sync_confirmed_tracks_to_registry()
        for ci, car in enumerate(self.registry):
            if not car.is_confirmed() or self._registry_is_moving(car):
                continue
            sid, hits, mconf, mpw, sc = car.best_sticker()
            logger.info(
                "REG_SUMMARY #%d id=%s hits=%d conf=%.2f pw=%d sc=%.2f tri=%d/%d col=%s pos=(%.1f,%.1f) in_zone=%s",
                ci, sid, hits, mconf, mpw, sc, car.tri_votes, car.veh_votes,
                car.dominant_color(), car.x, car.y, self._point_in_target_zone(car.x, car.y),
            )
        self.submit_payload = self._build_final_submission()
        self.submit_emits = 0
        self.phase = "SUBMIT"
        logger.info(
            "PATROL_FINISH reason=%s t=%.2f tracks=%d reg=%d payload=%s",
            reason, now_t, len(self.tracks), len(self.registry),
            self.submit_payload.model_dump(by_alias=True, exclude_none=True),
        )
        print(
            f"[VLA 巡检提交] reason={reason} t={now_t:.1f}s -> "
            f"{self.submit_payload.model_dump(by_alias=True, exclude_none=True)}",
            flush=True,
        )

    def _check_stuck(self, x: float, y: float, dt: float, now_t: float, window_s: float = STUCK_WINDOW_S) -> bool:
        if now_t - self.leg_start_t < STUCK_GRACE_S:
            self.stuck_timer = 0.0
            self.stuck_ref = (x, y)
            return False
        if self.stuck_ref is None or math.hypot(x - self.stuck_ref[0], y - self.stuck_ref[1]) >= 0.35:
            self.stuck_ref = (x, y)
            self.stuck_timer = 0.0
            return False
        self.stuck_timer += dt
        return self.stuck_timer >= window_s

    def _poll_patrol_vision(
        self, cam_imgs: dict, cam_infos: dict, x: float, y: float, yaw: float, now_t: float, steer: float = 0.0
    ):
        snap = self.vision.pop_patrol()
        if snap is not None:
            self._ingest_snapshot(snap, x, y, yaw, now_t=now_t)
        pop_plates_fn = getattr(self.vision, "pop_plate_hits", None)
        if pop_plates_fn is not None:
            self._ingest_plate_hits(pop_plates_fn())
        self._prune_stale_tracks(now_t, ego_x=x, ego_y=y)
        if cam_imgs and (now_t - self.last_vision_req_t) >= PATROL_VISION_PERIOD_S:
            # 仅对高置信锁清、无重号且无前缀异常的车跳过 OCR；低/中置信、重号或前缀异类继续在近景复读
            sid_counts = self._confirmed_sid_counts()
            dom_p = self._dominant_episode_prefix()
            locked_pts: list[tuple[float, float]] = []
            for car in self.registry:
                if car.is_ocr_settled() and not self._registry_is_moving(car):
                    sid, _, mconf, _, _ = car.best_sticker()
                    if sid is not None and sid_counts.get(sid, 0) == 1 and not self._is_prefix_outlier(sid, mconf, dom_p):
                        locked_pts.append((car.x, car.y))
            for tr in self.tracks:
                if tr.is_ocr_settled():
                    sid, _, mconf, _ = tr.best_sticker()
                    if sid is not None and sid_counts.get(sid, 0) <= 1 and not self._is_prefix_outlier(sid, mconf, dom_p):
                        if not any(math.hypot(tr.x - lx, tr.y - ly) <= 3.0 for lx, ly in locked_pts):
                            locked_pts.append((tr.x, tr.y))
            rear_prio = (not self.static_mode) and (
                self.flow_votes_cw > 0.0
                or self.flow_votes_ccw > 0.0
                or any(tr.is_moving() for tr in self.tracks)
            )
            # 动态车流转弯时将外侧来车侧相机（右转看左 cam2、左转看右 cam1）纳入高优轮询；纯静态模式关闭 COCO 提帧率
            priority_side: str | None = None
            if rear_prio:
                if steer >= 0.15:
                    priority_side = "2"
                elif steer <= -0.15:
                    priority_side = "1"
            use_coco = not self.static_mode
            try:
                ok = self.vision.submit_patrol(
                    cam_imgs, cam_infos, x, y, yaw,
                    skip_world_pts=locked_pts, rear_priority=rear_prio, priority_side=priority_side,
                    use_coco=use_coco,
                )
            except TypeError:
                try:
                    ok = self.vision.submit_patrol(
                        cam_imgs, cam_infos, x, y, yaw,
                        skip_world_pts=locked_pts, rear_priority=rear_prio, priority_side=priority_side,
                    )
                except TypeError:
                    try:
                        ok = self.vision.submit_patrol(
                            cam_imgs, cam_infos, x, y, yaw, skip_world_pts=locked_pts, rear_priority=rear_prio
                        )
                    except TypeError:
                        try:
                            ok = self.vision.submit_patrol(cam_imgs, cam_infos, x, y, yaw, skip_world_pts=locked_pts)
                        except TypeError:
                            ok = self.vision.submit_patrol(cam_imgs, cam_infos, x, y, yaw)
            if ok:
                self.last_vision_req_t = now_t

    def _reverse_arc_clearance(
        self,
        x: float,
        y: float,
        yaw: float,
        rev_steer: float,
        dist_m: float,
        static_cars: list[tuple[float, float, float]],
        moving_cars: list[tuple[float, float, float, float, float]],
        bounds_rect: RectObstacle | None,
    ) -> float:
        """按真实阿克曼倒车几何扫掠全车身 3 圆盘（车尾/中心/车头外摆），统一校验静障碍、移动车与区域边界净距。"""
        k_st = math.tan(clamp(rev_steer, -1.0, 1.0) * STEER_K_REV) / WHEELBASE
        dyaw_per_m = (k_st * REV_POS_RATIO) if rev_steer > 0.0 else k_st
        n_steps = max(2, int(math.ceil(max(0.4, dist_m) / 0.55)))
        step = max(0.4, dist_m) / n_steps
        ax, ay, ayaw = x, y, yaw
        ego_disk_r = 1.10
        # 起始全车身 3 圆盘静态净距与边界净距：若车头顶障或侧面已贴近停放车，放行严格增大净距的脱困倒车，杜绝 2~8cm 秒退死磨
        c0, s0 = math.cos(yaw), math.sin(yaw)
        fx0, fy0 = x + 1.35 * c0, y + 1.35 * s0
        start_st_clrs = tuple(
            point_min_clearance(sx, sy, self.avoid_rects, static_cars) - ego_disk_r
            for sx, sy in ((x, y), (x - 1.55 * c0, y - 1.55 * s0), (fx0, fy0))
        )
        start_bd_clrs = (
            tuple(
                -rect_clearance(sx, sy, bounds_rect) - ego_disk_r
                for sx, sy in ((x, y), (x - 1.55 * c0, y - 1.55 * s0), (fx0, fy0))
            )
            if bounds_rect is not None
            else None
        )
        min_clr = 99.0
        min_st_raw = 99.0
        min_bd_clr = 99.0
        end_tail_st = start_st_clrs[1]
        for i in range(1, n_steps + 1):
            mid_yaw = ayaw + 0.5 * dyaw_per_m * step
            ax -= step * math.cos(mid_yaw)
            ay -= step * math.sin(mid_yaw)
            ayaw = wrap_pi(ayaw + dyaw_per_m * step)
            ca, sa = math.cos(ayaw), math.sin(ayaw)
            t_arc = (i * step) / max(0.8, V_REVERSE)
            for disk_i, (px, py) in enumerate(((ax, ay), (ax - 1.55 * ca, ay - 1.55 * sa), (ax + 1.35 * ca, ay + 1.35 * sa))):
                c_raw = point_min_clearance(px, py, self.avoid_rects, static_cars) - ego_disk_r
                if c_raw < min_st_raw:
                    min_st_raw = c_raw
                if i == n_steps and disk_i == 1:
                    end_tail_st = c_raw
                c_st = c_raw
                if start_st_clrs[disk_i] < 0.25:
                    tol_inc = -0.08 if disk_i == 2 else 0.02
                    if c_st >= start_st_clrs[disk_i] + tol_inc:
                        c_st = max(c_st, 0.25)
                if c_st < min_clr:
                    min_clr = c_st
                if bounds_rect is not None:
                    c_bd = -rect_clearance(px, py, bounds_rect) - ego_disk_r
                    if start_bd_clrs is not None and start_bd_clrs[disk_i] < 0.20 and c_bd >= start_bd_clrs[disk_i] + 0.05:
                        c_bd = max(c_bd, 0.25)
                    if c_bd < min_bd_clr:
                        min_bd_clr = c_bd
                    if c_bd < min_clr:
                        min_clr = c_bd
                for ox, oy, vx, vy, mrad in moving_cars:
                    for t_e in (0.0, 0.5, t_arc):
                        c_mv = math.hypot(px - (ox + vx * t_e), py - (oy + vy * t_e)) - (mrad + ego_disk_r)
                        if c_mv < min_clr:
                            min_clr = c_mv
        # 侧翼贴近膨胀静车圈 (r=2.15+1.10=3.25m) 时的切向脱困放行：无移动车、不出界、车尾严格倒向开阔区且物理净距充足 (min_st_raw>=-0.35即心距>=2.90m)
        if (
            (not moving_cars)
            and min_bd_clr >= 0.0
            and min_st_raw >= -0.35
            and end_tail_st >= start_st_clrs[1] + 0.15
        ):
            min_clr = max(min_clr, 0.25)
        return min_clr

    def _try_moving_evade_rev(
        self,
        x: float,
        y: float,
        yaw: float,
        pref_steer: float,
        static_cars: list[tuple[float, float, float]],
        moving_cars: list[tuple[float, float, float, float, float]],
        bounds_rect: RectObstacle | None,
        return_phase: str,
        now_t: float,
    ) -> bool:
        """统一校验移动车逼近短退：受冷却保护且必须在整条 2.6m 弯弧上对静态车/移动车/边界均净空，杜绝乒乓倒撞。"""
        if (now_t - self.last_rev_guard_t) < 2.2:
            return False
        best_st, best_clr = pref_steer, -99.0
        for cand_st in (pref_steer, -pref_steer, 0.0):
            clr = self._reverse_arc_clearance(x, y, yaw, cand_st, 2.6, static_cars, moving_cars, bounds_rect)
            if clr > best_clr:
                best_clr, best_st = clr, cand_st
        if best_clr < 0.40:
            return False
        self.rev_origin = (x, y)
        self.rev_start_t = now_t
        self.rev_target_dist = 2.6
        self.rev_return_phase = return_phase
        self.rev_steer = best_st
        self.rev_flipped = False
        self.phase = "RECOVER_REV"
        tag = "MOVING_EVADE_REV" if return_phase == "PATROL_RING" else "CHASE_MOVING_EVADE_REV"
        logger.warning("%s at (%.1f,%.1f) steer=%.2f arc_clr=%.2f -> RECOVER_REV", tag, x, y, best_st, best_clr)
        return True

    def _choose_patrol_rev_steer(self, x: float, y: float, yaw: float, cur_steer: float) -> float:
        """倒车脱困大舵角转向：优先把车头甩向区域开阔中心，一把脱困不绕 240° 圈。"""
        if self.target_rect is not None:
            d_ang = wrap_pi(math.atan2(self.target_rect.cy - y, self.target_rect.cx - x) - yaw)
            return 0.85 if d_ang >= 0.0 else -0.85
        return -0.85 if cur_steer >= 0.0 else 0.85

    def _step_patrol_body(
        self, msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        t_limit = float(msg.scene_status.time_limit) if msg.scene_status.time_limit > 10.0 else 120.0
        deadline = max(25.0, t_limit - SUBMIT_DEADLINE_MARGIN_S)

        # 终态提交阶段：连发 3 帧同一结果后稳停等结算
        if self.phase == "SUBMIT":
            ext = None
            if self.submit_payload is not None and self.submit_emits < SUBMIT_EMIT_FRAMES:
                ext = self.submit_payload
                self.submit_emits += 1
            return chassis.hold_drive(dt), ext

        # 巡检阶段始终保持高频异步视觉建图与读牌，且严格不发送任何 vla_extension
        self._poll_patrol_vision(cam_imgs, cam_infos, x, y, yaw, now_t, steer=getattr(chassis, "steer", 0.0))

        # 超时红线强制收尾提交，绝不拖爆 120s 零分
        if now_t >= deadline:
            self._enter_submit(now_t, "deadline")
            return chassis.hold_drive(dt), None

        static_cars, moving_cars = self._collect_rollout_obstacles(msg, x, y, now_t)
        active_bounds = self.bounds_rect if self.entered_loop else None
        is_push_fn = getattr(chassis, "is_being_pushed", None)
        being_pushed = (
            bool(is_push_fn(speed))
            if callable(is_push_fn)
            else ((getattr(chassis, "pos_speed", 0.0) - abs(speed)) >= 1.20 or getattr(chassis, "lat_speed", 0.0) >= 0.85)
        )

        # 倒车脱困（自适应目标距 + 后向障碍/区域边界防撞守卫 + 被顶推即刻退出 + 真顶死 2.4s 反打脱钩 + 6.0 s 硬超时）
        if self.phase == "RECOVER_REV":
            if being_pushed:
                self.static_block_cooldown_until = max(self.static_block_cooldown_until, now_t + 2.0)
                self.rev_target_dist = 3.5
                self.phase = self.rev_return_phase
                self.leg_start_t = now_t
                logger.warning(
                    "PATROL_REV_PUSH_ABORT pos_v=%.2f wheel_v=%.2f vy=%+.2f -> %s",
                    chassis.pos_speed, speed, getattr(chassis, "vel_y", 0.0), self.rev_return_phase,
                )
                return chassis.hold_drive(dt), None
            tgt_rev = self.rev_target_dist if self.rev_target_dist > 0.5 else 3.5
            moved = math.hypot(x - self.rev_origin[0], y - self.rev_origin[1]) if self.rev_origin else tgt_rev
            rem = max(0.0, tgt_rev - moved)
            elapsed_rev = now_t - self.rev_start_t
            # 检查车尾 1.65m 处与静态障碍、移动车及区域边界的净距，防止倒车撞车或倒出功能区蓝界；若自车已出界且车尾朝内则放行回退
            rx_b = x - 1.65 * math.cos(yaw)
            ry_b = y - 1.65 * math.sin(yaw)
            rear_clr = point_min_clearance(rx_b, ry_b, self.avoid_rects, static_cars)
            rev_bounds = self.bounds_rect if (self.entered_loop or self.rev_return_phase == "CHASE_CAR") else None
            if rev_bounds is not None:
                bd_ego = -rect_clearance(x, y, rev_bounds)
                bd_rear = -rect_clearance(rx_b, ry_b, rev_bounds)
                if not (bd_ego < 1.35 and bd_rear > bd_ego + 0.15):
                    rear_clr = min(rear_clr, bd_rear)
            rear_mov_clr = 99.0
            for ox, oy, vx, vy, mrad in moving_cars:
                for t_r in (0.0, 0.6, 1.2):
                    c_rm = math.hypot(rx_b - (ox + vx * t_r), ry_b - (oy + vy * t_r)) - mrad
                    rear_mov_clr = min(rear_mov_clr, c_rm)
                    rear_clr = min(rear_clr, c_rm)
            arc_clr = self._reverse_arc_clearance(
                x, y, yaw, self.rev_steer, min(1.2, max(0.5, rem)), static_cars, moving_cars, rev_bounds
            )
            # 后向无移动车且整条倒车弧净空/严格远离静态膨胀圈时放行倒车（仅紧贴 <0.65m 或弧线恶化才拦截），根治 0m 乒乓死锁
            rear_mov_close = rear_mov_clr < 1.35
            rear_clr_lim = 1.35 if (rear_mov_close or arc_clr < 0.15) else 0.65
            arc_lim = -0.08 if (self.rev_abort_streak >= 2 and not moving_cars and rear_clr >= 0.65) else 0.10
            rear_blocked = (rear_clr < rear_clr_lim or arc_clr < arc_lim) and (moved >= 0.45 or elapsed_rev >= 0.9)
            if rear_blocked and moved < 0.85 and not self.rev_flipped:
                # 倒车初段首遇后向守卫时先试切反舵/直退安全弧，避免原地反复退出死磨
                alt_st, alt_clr = None, -99.0
                for cand_st in (-self.rev_steer, 0.0, 0.85, -0.85):
                    if abs(cand_st - self.rev_steer) < 0.05:
                        continue
                    c_alt = self._reverse_arc_clearance(x, y, yaw, cand_st, 1.6, static_cars, moving_cars, rev_bounds)
                    if c_alt > alt_clr:
                        alt_clr, alt_st = c_alt, cand_st
                alt_req = -0.05 if (self.rev_abort_streak >= 2 and not moving_cars and rear_clr >= 0.65) else 0.25
                if alt_st is not None and alt_clr >= alt_req:
                    self.rev_steer = alt_st
                    self.rev_flipped = True
                    logger.warning("PATROL_REV_ALT_STEER steer=%.2f arc_clr=%.2f at (%.1f,%.1f)", alt_st, alt_clr, x, y)
                    rear_blocked = False
            if elapsed_rev >= 2.4 and moved < 0.10 and abs(speed) < 0.08 and not self.rev_flipped:
                self.rev_steer = -self.rev_steer if abs(self.rev_steer) > 0.1 else 0.0
                self.rev_flipped = True
                logger.warning("PATROL_REV_UNWEDGE flip_steer=%.2f at (%.1f,%.1f)", self.rev_steer, x, y)
            timed_out = elapsed_rev >= RECOVER_REV_MAX_S
            if (rem <= 0.15 and chassis.still_sec >= 0.18) or timed_out or rear_blocked:
                if rear_blocked:
                    self.last_rev_guard_t = now_t
                    self.static_block_cooldown_until = max(self.static_block_cooldown_until, now_t + 1.5)
                    logger.warning(
                        "PATROL_REV_REAR_GUARD clr=%.2fm arc=%.2fm moved=%.2fm -> %s",
                        rear_clr, arc_clr, moved, self.rev_return_phase,
                    )
                    if moved < 0.35:
                        self.rev_abort_streak += 1
                        self.static_block_cooldown_until = max(self.static_block_cooldown_until, now_t + 2.5)
                        # 严禁 0m 倒车失败时虚增 loop_travel_m（杜绝原地假完圈与 >7.5m 跳点弹回死锁）
                        if self.rev_return_phase == "PATROL_RING" and self.entered_loop and self.loop_pts:
                            n_lp = len(self.loop_pts)
                            step_skip = 4
                            self.loop_idx = (self.loop_idx + step_skip) % n_lp if self.loop_closed else min(n_lp - 1, self.loop_idx + step_skip)
                            if self.rev_abort_streak >= 2 and self.target_rect is not None:
                                # 连续 2 次倒车被堵时设置临时开阔内侧绕行点，让前向规划从另一侧绕出
                                dx_c = self.target_rect.cx - x
                                dy_c = self.target_rect.cy - y
                                dn = math.hypot(dx_c, dy_c)
                                if dn > 1.0:
                                    for d_try in (5.0, 7.0, 3.5):
                                        bx = x + dx_c / dn * d_try
                                        by = y + dy_c / dn * d_try
                                        if point_min_clearance(bx, by, self.avoid_rects, static_cars) >= 2.2:
                                            self.bypass_goal_xy = (bx, by)
                                            self.bypass_until = now_t + 4.0
                                            break
                    else:
                        self.rev_abort_streak = 0
                elif timed_out:
                    logger.warning("PATROL_REV_TIMEOUT %.1fs -> %s", elapsed_rev, self.rev_return_phase)
                else:
                    self.rev_abort_streak = 0
                self.rev_target_dist = 3.5
                self.phase = self.rev_return_phase
                self.leg_start_t = now_t
                return chassis.hold_drive(dt), None
            return chassis.step_reverse(msg, dt, self.rev_steer, target_v=V_REVERSE, stop_dist=rem), None

        # ---- 阶段 A：光滑外围圆角矩形跑道 + 阿克曼局部避障滚动规划 ----
        if self.phase == "PATROL_RING":
            if not self.loop_pts:
                self.ring_done = True
                if self._pick_next_chase(x, y):
                    self.phase = "CHASE_CAR"
                    self.leg_start_t = now_t
                    self.chase_progress_t = now_t
                else:
                    self._enter_submit(now_t, "lap_all_clear")
                return chassis.hold_drive(dt), None

            # 若探测到单向动态车流与当前环向逆行，在入环前或前 14m 内原地顺流翻转，彻底消灭迎面对冲
            self._maybe_flip_loop_coflow(x, y, yaw)

            n_loop = len(self.loop_pts)
            if not self.entered_loop:
                assert self.entry_pt is not None
                d_entry = math.hypot(self.entry_pt[0] - x, self.entry_pt[1] - y)
                in_zone_clr = rect_clearance(x, y, self.target_rect) if self.target_rect is not None else -1.0
                if self.entry_gate_mode:
                    # 入口龙门穿门段：须越过立柱并直抵内圈边缘再转弯，杜绝提前 4m 切弯远离外圈车
                    reached_entry = (d_entry <= 2.8 and in_zone_clr <= -2.0)
                else:
                    reached_entry = d_entry <= 3.6
                if reached_entry:
                    self.entered_loop = True
                    self.entry_gate_wait_start_t = None
                    search_n = n_loop if self.loop_closed else min(30, n_loop)
                    self.loop_idx = min(range(search_n), key=lambda i: math.hypot(self.loop_pts[i][0] - x, self.loop_pts[i][1] - y))
                    self.leg_start_t = now_t
                    logger.info("PATROL_LOOP_ENTERED idx=%d dir=%s pos=(%.1f,%.1f)", self.loop_idx, self.loop_dir, x, y)

            if not self.entered_loop:
                assert self.entry_pt is not None
                # 入口错峰礼让：若当前位置在移动车走廊外安全可停且正前方/入环口 2.6s 内有高速车横穿，短暂停等让其驶过再顺流并入
                entry_hazard = None
                ex_fwd, ey_fwd = x + 3.0 * math.cos(yaw), y + 3.0 * math.sin(yaw)
                for ox, oy, vx, vy, mrad in moving_cars:
                    v_m = math.hypot(vx, vy)
                    if v_m < 2.0 or math.hypot(ox - x, oy - y) > 16.5:
                        continue
                    t_e = clamp(((x - ox) * vx + (y - oy) * vy) / (v_m * v_m), -0.3, 3.2)
                    d_ego_line = math.hypot(x - (ox + vx * t_e), y - (oy + vy * t_e))
                    if d_ego_line < 2.6:
                        continue  # 自车已在对方走廊内不可原地刹停
                    for tp in (0.0, 0.5, 1.1, 1.8, 2.5):
                        mx, my = ox + vx * tp, oy + vy * tp
                        if math.hypot(mx - ex_fwd, my - ey_fwd) <= mrad + 2.0 or (
                            d_entry <= 10.0 and math.hypot(mx - self.entry_pt[0], my - self.entry_pt[1]) <= mrad + 2.0
                        ):
                            entry_hazard = (ox, oy, vx, vy)
                            break
                    if entry_hazard is not None:
                        break
                if entry_hazard is not None:
                    if self.entry_gate_wait_start_t is None:
                        self.entry_gate_wait_start_t = now_t
                        logger.info(
                            "ENTRY_PHASE_YIELD moving=(%.1f,%.1f) v=(%.1f,%.1f) at (%.1f,%.1f)",
                            entry_hazard[0], entry_hazard[1], entry_hazard[2], entry_hazard[3], x, y,
                        )
                    if (now_t - self.entry_gate_wait_start_t) < 3.8:
                        self.stuck_timer = 0.0
                        return chassis.hold_drive(dt), None
                else:
                    self.entry_gate_wait_start_t = None
                goal_xy = self.entry_pt
                goal_yaw = self.entry_yaw
            else:
                # 单调前向投影累计已跑程，兼容闭合圈与 40×40 开环+中线
                win = min(20, n_loop if self.loop_closed else (n_loop - self.loop_idx))
                if self.loop_closed:
                    best_dk = min(
                        range(win),
                        key=lambda dk: (self.loop_pts[(self.loop_idx + dk) % n_loop][0] - x) ** 2
                        + (self.loop_pts[(self.loop_idx + dk) % n_loop][1] - y) ** 2,
                    )
                    cand_pt = self.loop_pts[(self.loop_idx + best_dk) % n_loop]
                    if math.hypot(cand_pt[0] - x, cand_pt[1] - y) > 7.5:
                        # 避障大幅偏离原环时重投影回最近环点但不虚增已跑里程，杜绝 loop_idx 冻结在对岸
                        self.loop_idx = min(
                            range(n_loop),
                            key=lambda i: (self.loop_pts[i][0] - x) ** 2 + (self.loop_pts[i][1] - y) ** 2,
                        )
                    elif best_dk > 0:
                        for step_k in range(best_dk):
                            pa = self.loop_pts[(self.loop_idx + step_k) % n_loop]
                            pb = self.loop_pts[(self.loop_idx + step_k + 1) % n_loop]
                            self.loop_travel_m += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                        self.loop_idx = (self.loop_idx + best_dk) % n_loop
                    lap_ratio = 0.94 if self.entry_gate_mode else 1.02
                    lap_done = self.loop_travel_m >= lap_ratio * self.loop_total_m
                else:
                    best_dk = min(
                        range(max(1, win)),
                        key=lambda dk: (self.loop_pts[self.loop_idx + dk][0] - x) ** 2
                        + (self.loop_pts[self.loop_idx + dk][1] - y) ** 2,
                    )
                    if best_dk > 0:
                        for step_k in range(best_dk):
                            pa = self.loop_pts[self.loop_idx + step_k]
                            pb = self.loop_pts[self.loop_idx + step_k + 1]
                            self.loop_travel_m += math.hypot(pb[0] - pa[0], pb[1] - pa[1])
                        self.loop_idx += best_dk
                    end_d = math.hypot(self.loop_pts[-1][0] - x, self.loop_pts[-1][1] - y)
                    lap_done = (self.loop_idx >= n_loop - 3) or (end_d <= 3.5 and self.loop_travel_m >= 0.85 * self.loop_total_m)

                if lap_done:
                    self.ring_done = True
                    logger.info("PATROL_LAP_COMPLETE travel=%.1fm/%.1fm reg=%d", self.loop_travel_m, self.loop_total_m, len(self.registry))
                    if self._pick_next_chase(x, y, yaw):
                        self.phase = "CHASE_CAR"
                        self.leg_start_t = now_t
                        self.chase_progress_t = now_t
                    else:
                        self._enter_submit(now_t, "lap_all_clear")
                    return chassis.hold_drive(dt), None

                # 沿跑道前瞻 4.2~7.6 m 取光滑引导萝卜点（随车速扩展适配 14~15 km/h 提前入弯压速）
                lookahead_m = clamp(4.2 + 0.90 * max(0.0, speed), 4.2, 7.6)
                ci = self.loop_idx
                acc_s = 0.0
                for _ in range(n_loop):
                    if not self.loop_closed and ci >= n_loop - 1:
                        break
                    ni = (ci + 1) % n_loop if self.loop_closed else (ci + 1)
                    acc_s += math.hypot(self.loop_pts[ni][0] - self.loop_pts[ci][0], self.loop_pts[ni][1] - self.loop_pts[ci][1])
                    ci = ni
                    if acc_s >= lookahead_m:
                        break
                goal_xy = self.loop_pts[ci]
                for _ in range(14):
                    px_c, py_c = self.loop_pts[ci]
                    if point_min_clearance(px_c, py_c, self.avoid_rects, static_cars) >= 2.6:
                        goal_xy = (px_c, py_c)
                        break
                    shifted = None
                    if self.target_rect is not None:
                        vx_in = self.target_rect.cx - px_c
                        vy_in = self.target_rect.cy - py_c
                        vn = math.hypot(vx_in, vy_in)
                        if vn > 1.0:
                            for d_in in (1.8, 3.4):
                                sx, sy = px_c + vx_in / vn * d_in, py_c + vy_in / vn * d_in
                                if point_min_clearance(sx, sy, self.avoid_rects, static_cars) >= 2.6:
                                    shifted = (sx, sy)
                                    break
                    if shifted is not None:
                        goal_xy = shifted
                        break
                    if not self.loop_closed and ci >= n_loop - 1:
                        goal_xy = (px_c, py_c)
                        break
                    ci = (ci + 1) % n_loop if self.loop_closed else (ci + 1)
                    goal_xy = self.loop_pts[ci]
                p_prev = self.loop_pts[(ci - 1) % n_loop if self.loop_closed else max(0, ci - 1)]
                p_next = self.loop_pts[(ci + 1) % n_loop if self.loop_closed else min(n_loop - 1, ci + 1)]
                goal_yaw = math.atan2(p_next[1] - p_prev[1], p_next[0] - p_prev[0])
                if self.bypass_goal_xy is not None:
                    if now_t < self.bypass_until and math.hypot(self.bypass_goal_xy[0] - x, self.bypass_goal_xy[1] - y) > 1.8:
                        goal_xy = self.bypass_goal_xy
                        goal_yaw = None
                    else:
                        self.bypass_goal_xy = None

            ring_v_max = (
                min(self._patrol_ring_speed(), 2.55)
                if (not self.entered_loop and self.entry_gate_mode)
                else self._patrol_ring_speed()
            )
            vc, info = chassis.follow_rollout(
                msg, x, y, yaw, speed, dt, goal_xy, goal_yaw,
                self.avoid_rects, static_cars, moving_cars,
                v_max=ring_v_max, stop_at_goal=False,
                bounds_rect=active_bounds, zone_rect=self.target_rect if self.entered_loop else None,
            )
            if info["moving_yield"]:
                self.stuck_timer = 0.0

            if info.get("moving_evade_rev"):
                pref_st = float(info.get("evade_rev_steer", self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)))
                if self._try_moving_evade_rev(
                    x, y, yaw, pref_st, static_cars, moving_cars, active_bounds, "PATROL_RING", now_t
                ):
                    return chassis.hold_drive(dt), None

            if info["static_blocked"] and (not info.get("rear_threat")) and (not being_pushed) and now_t >= self.static_block_cooldown_until:
                # 入环前遇挡路：沿环切向前移 entry_pt（必要时直接就地入环），彻底消除反复顶向同一入口车死循环
                if not self.entered_loop and self.loop_pts:
                    self.entry_block_count += 1
                    shift_base = (self.loop_idx + 6) % n_loop if self.loop_closed else min(n_loop - 1, self.loop_idx + 6)
                    picked_i = shift_base
                    for off_k in range(0, min(24, n_loop)):
                        cand_i = (shift_base + off_k) % n_loop if self.loop_closed else min(n_loop - 1, shift_base + off_k)
                        cpx, cpy = self.loop_pts[cand_i]
                        if point_min_clearance(cpx, cpy, self.avoid_rects, static_cars) >= 2.6:
                            picked_i = cand_i
                            break
                    self.loop_idx = picked_i
                    self.entry_pt = self.loop_pts[picked_i]
                    p_nxt = self.loop_pts[(picked_i + 2) % n_loop if self.loop_closed else min(n_loop - 1, picked_i + 2)]
                    self.entry_yaw = math.atan2(p_nxt[1] - self.entry_pt[1], p_nxt[0] - self.entry_pt[0])
                    if self.entry_block_count >= 2 and self.target_rect is not None and rect_clearance(x, y, self.target_rect) <= -1.2:
                        self.entered_loop = True
                elif self.entered_loop and self.loop_pts:
                    # 环内静态受阻仅适度前推 loop_idx（<=4m 防 >7.5m 重投影弹回），绝不虚增 loop_travel_m
                    step_adv = 4
                    if self.loop_closed:
                        self.loop_idx = (self.loop_idx + step_adv) % n_loop
                    else:
                        self.loop_idx = min(n_loop - 1, self.loop_idx + step_adv)
                self.rev_origin = (x, y)
                self.rev_start_t = now_t
                self.rev_target_dist = 3.5
                self.rev_return_phase = "PATROL_RING"
                self.rev_steer = self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)
                self.rev_flipped = False
                self.phase = "RECOVER_REV"
                nearest_obs = min(
                    ((math.hypot(cx - x, cy - y) - cr, cx, cy, cr) for cx, cy, cr in static_cars),
                    default=(99.0, 0.0, 0.0, 0.0),
                )
                logger.warning(
                    "PATROL_STATIC_BLOCKED at (%.1f,%.1f) idx=%d ent=%s near_obs=(%.1f,%.1f,r=%.1f,clr=%.1f) n_st=%d n_mv=%d -> RECOVER_REV",
                    x, y, self.loop_idx, self.entered_loop, nearest_obs[1], nearest_obs[2], nearest_obs[3], nearest_obs[0],
                    len(static_cars), len(moving_cars),
                )
                return chassis.hold_drive(dt), None

            if self._check_stuck(x, y, dt, now_t):
                if self.entered_loop:
                    if self.loop_closed:
                        self.loop_idx = (self.loop_idx + 4) % n_loop
                    else:
                        self.loop_idx = min(n_loop - 1, self.loop_idx + 4)
                elif self.target_rect is not None and rect_clearance(x, y, self.target_rect) <= 0.5:
                    self.entered_loop = True
                    search_n = n_loop if self.loop_closed else min(30, n_loop)
                    self.loop_idx = min(range(search_n), key=lambda i: math.hypot(self.loop_pts[i][0] - x, self.loop_pts[i][1] - y))
                self.rev_origin = (x, y)
                self.rev_start_t = now_t
                self.rev_return_phase = "PATROL_RING"
                self.rev_steer = self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)
                self.rev_flipped = False
                self.phase = "RECOVER_REV"
                logger.warning("PATROL_LOOP_STUCK idx=%d -> RECOVER_REV", self.loop_idx)
                return chassis.hold_drive(dt), None

            return vc, None

        # ---- 阶段 B：未读清车辆近距追车补拍（带到位停稳防冲过、防满舵画圆与按距离伸缩超时护栏） ----
        if self.phase == "CHASE_CAR":
            leg_max_s = clamp(12.0 + 0.55 * self.chase_init_dist, CHASE_LEG_MAX_S, 24.0)
            leg_timeout = (now_t - self.leg_start_t) >= leg_max_s
            if leg_timeout and self.chase_track is not None:
                logger.warning("CHASE_LEG_TIMEOUT tid=%d %.1fs -> skip", self.chase_track.track_id, now_t - self.leg_start_t)
                self.chase_track.chase_attempts = CHASE_MAX_FACES
                self.chase_track = None
            if self.chase_track is None or self.chase_goal is None:
                chase_done = True
            elif self.chase_verify_mode:
                chase_done = not self._track_needs_reverify(
                    self.chase_track, self._confirmed_sid_counts(), self._dominant_episode_prefix()
                )
            else:
                chase_done = (
                    self.chase_track.is_id_confirmed()
                    or self._confirmed_in_registry_near(self.chase_track.x, self.chase_track.y, rad=3.8)
                )
            if chase_done:
                if self._pick_next_chase(x, y, yaw):
                    self.leg_start_t = now_t
                    self.chase_progress_t = now_t
                else:
                    self._enter_submit(now_t, "all_read")
                return chassis.hold_drive(dt), None

            dist = math.hypot(self.chase_goal[0] - x, self.chase_goal[1] - y)
            if dist < self.chase_best_dist - 0.8:
                self.chase_best_dist = dist
                self.chase_progress_t = now_t
            if dist <= CHASE_STOP_TOL_M + 0.65:
                if abs(speed) <= 0.45:
                    self.phase = "CHASE_PAUSE"
                    self.chase_pause_until = now_t + CHASE_PAUSE_S
                    return chassis.hold_drive(dt), None
                # 已进入目标停靠圈但仍有余速：原地平顺刹停进入驻拍，绝不冲过点后绕大圈 40 秒
                _, brk = chassis._step_brake_move(abs(speed), 0.0, dt)
                return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=chassis.steer), None

            # 反满舵画圆护栏：连续 5.5s 大舵未逼近目标则原地三点掉头+重规划，避免空绕耗光追车配额
            if (now_t - self.chase_progress_t) >= 5.5 and dist > 4.5 and abs(chassis.steer) >= 0.70:
                self.chase_progress_t = now_t
                self.active_path = self._plan_to((x, y), self.chase_goal)
                d_to_goal = wrap_pi(math.atan2(self.chase_goal[1] - y, self.chase_goal[0] - x) - yaw)
                pref_rev = 0.85 if d_to_goal >= 0.0 else -0.85
                rev_ok_clr = self._reverse_arc_clearance(
                    x, y, yaw, pref_rev, 2.6, static_cars, moving_cars, self.bounds_rect
                )
                if self.chase_circle_recoveries < 1 and rev_ok_clr >= 0.35:
                    self.chase_circle_recoveries += 1
                    self.rev_origin = (x, y)
                    self.rev_start_t = now_t
                    self.rev_target_dist = 2.6
                    self.rev_return_phase = "CHASE_CAR"
                    self.rev_steer = pref_rev
                    self.rev_flipped = False
                    self.phase = "RECOVER_REV"
                    logger.warning("CHASE_ANTI_CIRCLE_REV tid=%d dist=%.1f steer=%.2f -> RECOVER_REV", self.chase_track.track_id, dist, pref_rev)
                    return chassis.hold_drive(dt), None
                logger.warning("CHASE_CIRCLE_ABORT tid=%d dist=%.1f -> next", self.chase_track.track_id, dist)
                self.chase_track = None
                return chassis.hold_drive(dt), None

            # 沿 A* 绕障路径取前瞻引导点喂入局部采样，杜绝跨场追车被中途停放车挡入画圈局部极小
            chase_target = self.chase_goal
            chase_yaw_hint = None
            if dist > 6.5 and len(self.active_path) >= 3:
                near_i = min(range(len(self.active_path)), key=lambda i: (self.active_path[i][0] - x) ** 2 + (self.active_path[i][1] - y) ** 2)
                ci = near_i
                acc_s = 0.0
                while ci < len(self.active_path) - 1 and acc_s < 7.5:
                    acc_s += math.hypot(self.active_path[ci + 1][0] - self.active_path[ci][0], self.active_path[ci + 1][1] - self.active_path[ci][1])
                    ci += 1
                chase_target = self.active_path[ci]
                if ci > 0:
                    chase_yaw_hint = math.atan2(
                        self.active_path[ci][1] - self.active_path[ci - 1][1],
                        self.active_path[ci][0] - self.active_path[ci - 1][0],
                    )

            vc, info = chassis.follow_rollout(
                msg, x, y, yaw, speed, dt, chase_target, chase_yaw_hint,
                self.avoid_rects, static_cars, moving_cars,
                v_max=PATROL_V_CHASE, stop_at_goal=(dist <= 6.5),
                bounds_rect=self.bounds_rect, zone_rect=self.target_rect,
            )
            if info["moving_yield"]:
                self.stuck_timer = 0.0

            if info.get("moving_evade_rev"):
                pref_st = float(info.get("evade_rev_steer", self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)))
                if self._try_moving_evade_rev(
                    x, y, yaw, pref_st, static_cars, moving_cars, self.bounds_rect, "CHASE_CAR", now_t
                ):
                    return chassis.hold_drive(dt), None

            if info["static_blocked"] and (not info.get("rear_threat")) and (not being_pushed) and now_t >= self.static_block_cooldown_until:
                logger.warning("CHASE_STATIC_BLOCKED tid=%d -> RECOVER_REV", self.chase_track.track_id)
                self.chase_track = None
                self.rev_origin = (x, y)
                self.rev_start_t = now_t
                self.rev_target_dist = 3.5
                self.rev_return_phase = "CHASE_CAR"
                self.rev_steer = self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)
                self.rev_flipped = False
                self.phase = "RECOVER_REV"
                return chassis.hold_drive(dt), None

            if self._check_stuck(x, y, dt, now_t):
                self.chase_track = None
                self.rev_origin = (x, y)
                self.rev_start_t = now_t
                self.rev_return_phase = "CHASE_CAR"
                self.rev_steer = self._choose_patrol_rev_steer(x, y, yaw, chassis.steer)
                self.rev_flipped = False
                self.phase = "RECOVER_REV"
                logger.warning("CHASE_STUCK -> RECOVER_REV")
                return chassis.hold_drive(dt), None

            return vc, None

        if self.phase == "CHASE_PAUSE":
            if self.chase_track is None:
                resolved = True
            elif self.chase_verify_mode:
                resolved = not self._track_needs_reverify(
                    self.chase_track, self._confirmed_sid_counts(), self._dominant_episode_prefix()
                )
            else:
                resolved = (
                    self.chase_track.is_id_confirmed()
                    or self._confirmed_in_registry_near(self.chase_track.x, self.chase_track.y, rad=3.8)
                )
            done_pause = resolved or now_t >= self.chase_pause_until
            if done_pause:
                if self._pick_next_chase(x, y, yaw):
                    self.phase = "CHASE_CAR"
                    self.leg_start_t = now_t
                    self.chase_progress_t = now_t
                else:
                    self._enter_submit(now_t, "chase_done")
            return chassis.hold_drive(dt), None

        return chassis.hold_drive(dt), None


# ==================== 任务 2：停车区违规检测任务 ====================
class ParkingViolationTask(_BasePatrolTask):
    """任务 2 · 停车区违规检测（识别禁停区违规车辆编号，排除正常停车区，一次性提交 ParkingResult）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker, static_mode: bool = False):
        super().__init__(static_data, vision, static_mode=static_mode)
        restricted = [region_to_rect(r) for r in self.regions if r.type == RegionType.RESTRICTED_PARKING]
        normal = [region_to_rect(r) for r in self.regions if r.type == RegionType.NORMAL_PARKING]
        self.target_rect = restricted[0] if restricted else None
        self.normal_rects = normal
        # 将正常停车区作为静态禁入块，避免环巡/切入时撞到合法车排
        self.avoid_rects = list(normal)
        self.phase = "WARMUP"

    def _point_in_target_zone(self, px: float, py: float) -> bool:
        if self.target_rect is None:
            return False
        if any(rect_clearance(px, py, nr) <= 0.8 for nr in self.normal_rects):
            return False
        return rect_clearance(px, py, self.target_rect) <= 0.8

    def _build_final_submission(self) -> VLAExtensionOutput:
        self._sync_confirmed_tracks_to_registry()
        # 复用区内唯一贴纸解析（含重号弱车次选回退与主前缀修复），并剔除由正常停车区强锁占用的误读重号
        out_scores: dict[str, float] = {}
        for car in self.registry:
            if not car.is_confirmed() or self._registry_is_moving(car):
                continue
            if self._point_in_target_zone(car.x, car.y):
                continue
            sid, _, _, _, score = car.best_sticker()
            if sid is not None and score > out_scores.get(sid, -1.0):
                out_scores[sid] = score

        assigned = self._resolve_unique_zone_cars()
        violating = sorted(
            sid for sid, car in assigned.items()
            if sid not in out_scores or car.best_sticker()[4] >= out_scores[sid] - 0.5
        )
        return VLAExtensionOutput(
            text_info=None,
            parking_result=ParkingResult(violating_sticker_ids=violating),
            function_zone_result=None,
        )

    def step(
        self, msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        if self.phase == "WARMUP":
            if not self.vision.ready:
                return chassis.hold_drive(dt), None
            self._init_orbit_ring(x, y, yaw)
            self.phase = "PATROL_RING"
            self.leg_start_t = now_t
            return chassis.hold_drive(dt), None
        return self._step_patrol_body(msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t)


# ==================== 任务 3：功能区合规检测任务 ====================
class FunctionZoneTask(_BasePatrolTask):
    """任务 3 · 功能区合规审查（入口读规则牌 + 环巡追车辨色/辨三轮车 + 按 rule_code 提交 FunctionZoneResult）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker, static_mode: bool = False):
        super().__init__(static_data, vision, static_mode=static_mode)
        fzs = [region_to_rect(r) for r in self.regions if r.type == RegionType.FUNCTION_ZONE]
        self.target_rect = fzs[0] if fzs else None
        self.bounds_rect = self.target_rect
        self.rules: list[ZoneRule] = []
        self.seen_rule_codes: set[str] = set()
        self.rule_code_votes: dict[str, dict[str, tuple[int, ZoneRule]]] = {}
        self.rules_by_code: dict[str, ZoneRule] = {}
        self.last_sign_req_t = -1.0
        self.read_start_t: float | None = None
        self.creep_origin: tuple[float, float] | None = None
        self.phase = "READ_RULES"

    def _patrol_ring_speed(self) -> float:
        return PATROL_V_ZONE

    def _loop_spec(self, rect: RectObstacle) -> tuple[float, float, float, bool]:
        # 任务 3 通用自适应内圈（按场地半宽 0.46 内缩，50×50 为 [-13.5,+13.5]，大圆角 r≈7.6m 降满舵失速并兼顾 4~7m 清晰读牌带）
        ix = rect.hl * 0.46
        iy = rect.hw * 0.46
        cr = min(8.0, 0.56 * min(max(4.0, rect.hl - ix), max(4.0, rect.hw - iy)))
        return ix, iy, cr, False

    def _point_in_target_zone(self, px: float, py: float) -> bool:
        if self.target_rect is None:
            return False
        return rect_clearance(px, py, self.target_rect) <= 1.5

    def _violates_rule(self, obj, rule: ZoneRule) -> bool:
        if rule.feature_kind == "vehicle_type":
            is_tri = obj.is_tricycle()
            if rule.feature_val == "tricycle":
                return is_tri if rule.polarity == "forbid" else (not is_tri)
            return (not is_tri) if rule.polarity == "forbid" else is_tri
        if rule.feature_kind == "color":
            # 颜色类“小轿车”规则不把绿黄三轮车误判为轿车
            if obj.is_tricycle() and rule.polarity == "forbid":
                return False
            col = obj.dominant_color()
            if col == "unknown":
                return False
            if rule.polarity == "forbid":
                return col == rule.feature_val
            return col != rule.feature_val
        return False

    def _chase_priority(self, tr: _PatrolTrack) -> int:
        # 优先追疑似违规车（三轮车或命中禁停色），再追其余未读车
        if any(self._violates_rule(tr, r) for r in self.rules):
            return 0
        return 1

    def _collect_best_rules(self) -> list[ZoneRule]:
        merged = dict(self.rules_by_code)
        for code, votes in self.rule_code_votes.items():
            if code not in merged and votes:
                merged[code] = max(votes.values(), key=lambda kv: kv[0])[1]
        return [merged[c] for c in sorted(merged.keys())]

    def _try_accept_rules(self, res) -> bool:
        if not res.lines:
            return False
        codes_now = extract_rule_codes(res.lines)
        self.seen_rule_codes |= codes_now
        parsed = parse_function_zone_rules(res.lines)
        logger.info(
            "ZONE_SIGN_OCR src=%s wh=%s conf=%.2f lines=%s parsed=%d seen_codes=%s",
            res.source, res.box_wh, res.conf, res.lines, len(parsed), sorted(self.seen_rule_codes),
        )
        for r in parsed:
            self.seen_rule_codes.add(r.rule_code)
            sig = f"{r.polarity}:{r.feature_kind}:{r.feature_val}"
            bucket = self.rule_code_votes.setdefault(r.rule_code, {})
            cnt, _ = bucket.get(sig, (0, r))
            cnt += 1
            bucket[sig] = (cnt, r)
            if cnt >= 2 or (res.conf >= 0.88 and res.box_wh[0] >= 165):
                self.rules_by_code[r.rule_code] = r

        if not self.rules_by_code:
            return False
        # 完整性锁牌：所有已检出的 Rxx 编号都必须解析确认后才准锁定，杜绝早锁漏掉 R02
        expected_n = max(1, len(self.seen_rule_codes))
        all_resolved = all(c in self.rules_by_code for c in self.seen_rule_codes) and len(self.rules_by_code) >= expected_n
        close_enough = len(self.rules_by_code) >= 2 or res.box_wh[0] >= 185
        if all_resolved and close_enough:
            self.rules = [self.rules_by_code[c] for c in sorted(self.rules_by_code.keys())]
            print(
                f"[VLA 规则牌确认] 共 {len(self.rules)} 条: "
                + ", ".join(f"{r.rule_code}({r.polarity}:{r.feature_val})" for r in self.rules),
                flush=True,
            )
            return True
        return False

    def _build_final_submission(self) -> VLAExtensionOutput:
        self._sync_confirmed_tracks_to_registry()
        # 从只增不删永久车辆档案聚合每台物理静止车的唯一贴纸号（含重号冲突次选回退）并按规则判定违规
        best_car_by_id = self._resolve_unique_zone_cars()

        violations: list[FunctionZoneViolation] = []
        for rule in self.rules:
            sids = sorted(
                sid for sid, car in best_car_by_id.items() if self._violates_rule(car, rule)
            )
            violations.append(FunctionZoneViolation(rule_code=rule.rule_code, sticker_ids=sids))

        return VLAExtensionOutput(
            text_info=None,
            parking_result=None,
            function_zone_result=FunctionZoneResult(violations=violations),
        )

    def _start_zone_patrol(self, x: float, y: float, yaw: float, now_t: float):
        pref_dir = self._detected_flow_dir()
        self._init_orbit_ring(x, y, yaw, preferred_dir=pref_dir)
        # 若仍在功能区外侧（入口挂牌立柱前），沿出生直线穿门直抵内圈边缘再顺流汇入
        if self.target_rect is not None and rect_clearance(x, y, self.target_rect) > 0.5:
            self.ring_pts.insert(0, (x + 7.5 * math.cos(yaw), y + 7.5 * math.sin(yaw)))
            self.entry_gate_mode = True
            self.entry_yaw = yaw
            if self.entry_pt is not None:
                c, s = math.cos(yaw), math.sin(yaw)
                proj = max(4.0, (self.entry_pt[0] - x) * c + (self.entry_pt[1] - y) * s)
                self.entry_pt = (x + proj * c, y + proj * s)
            self.entered_loop = False
        self.phase = "PATROL_RING"
        self.leg_start_t = now_t

    def step(
        self, msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        if self.phase == "READ_RULES":
            if self.read_start_t is None:
                self.read_start_t = now_t
                self.creep_origin = (x, y)
            if not self.vision.ready:
                return chassis.hold_drive(dt), None

            # 读规则牌期间同步融合前视车辆快照，零额外耗时提前探测入口动态车流方向
            snap = self.vision.pop_patrol()
            if snap is not None:
                self._ingest_snapshot(snap, x, y, yaw, now_t=now_t)
                self._prune_stale_tracks(now_t, ego_x=x, ego_y=y)

            res = self.vision.pop_sign()
            need_creep = False
            if res is not None:
                if self._try_accept_rules(res):
                    self._start_zone_patrol(x, y, yaw, now_t)
                    return chassis.hold_drive(dt), None
                # 实测出生点 sign_board 约 119px 偏远，看到小牌直接缓行靠近清晰读牌
                if res.box_wh[0] > 0 and res.box_wh[0] < 185:
                    need_creep = True

            if "0" in cam_imgs and (now_t - self.last_sign_req_t) >= SIGN_SUBMIT_PERIOD_S:
                try:
                    ok_s = self.vision.submit_sign(
                        cam_imgs["0"], cam_info=cam_infos.get("0"), ego_x=x, ego_y=y, ego_yaw=yaw
                    )
                except TypeError:
                    ok_s = self.vision.submit_sign(cam_imgs["0"])
                if ok_s:
                    self.last_sign_req_t = now_t

            moved = math.hypot(x - self.creep_origin[0], y - self.creep_origin[1]) if self.creep_origin else 0.0
            if moved >= ZONE_RULE_CREEP_MAX_M:
                self.rules = self._collect_best_rules()
                self._start_zone_patrol(x, y, yaw, now_t)
                return chassis.hold_drive(dt), None

            if need_creep or (now_t - self.read_start_t) >= 1.4:
                fwd = [(x, y), (x + 12.0 * math.cos(yaw), y + 12.0 * math.sin(yaw))]
                vc, _ = chassis.follow_path(msg, x, y, yaw, speed, dt, fwd, v_max=1.65, stop_at_end=False)
                return vc, None
            return chassis.hold_drive(dt), None

        return self._step_patrol_body(msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t)


def create_vla_task(
    kind: str, static_data: SceneStaticData, vision: AsyncVisionWorker, profile: str = "auto"
) -> BaseVLATask:
    static_mode = profile == "static"
    if kind == "text_nav":
        return TextNavTask(static_data, vision)
    if kind == "parking_violation":
        return ParkingViolationTask(static_data, vision, static_mode=static_mode)
    if kind == "function_zone":
        return FunctionZoneTask(static_data, vision, static_mode=static_mode)
    return BaseVLATask()
