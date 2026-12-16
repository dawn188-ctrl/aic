"""套二 VLA · 入口2 纯静态巡检任务状态机（停车区违规检测 + 功能区合规审查）。

彻底移除文本导航 (TextNavTask)、移动车卡尔曼测速/流向翻转/错峰礼让/侧逃倒车逻辑，
专注静态停放车高覆盖巡检、防死锁脱困与高精度贴纸/颜色/三轮车识别。
"""

from dataclasses import dataclass, field
import logging
import math

from metacar import (
    FunctionZoneResult,
    FunctionZoneViolation,
    ParkingResult,
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
)
from metacar.models import ObstacleType, RegionType

from vla_main import (
    REV_POS_RATIO,
    STEER_K_REV,
    V_REVERSE,
    WHEELBASE,
    RectObstacle,
    VLAChassis,
    append_smooth_centerline,
    build_rounded_rect_loop,
    clamp,
    plan_grid_path,
    point_min_clearance,
    rect_clearance,
    wrap_pi,
)
from vla_parser import ZoneRule, extract_rule_codes, parse_function_zone_rules
from vla_vision import AsyncVisionWorker, PatrolItem, PatrolSnapshot, PlateReadHit

logger = logging.getLogger("vla_static")

# ==================== 纯静态巡检核心可调参数 ====================
SIGN_SUBMIT_PERIOD_S = 0.28       # 功能区读规则牌异步送图周期 (s)
STUCK_GRACE_S = 4.0               # 每段起步脱困宽限期 (s)
STUCK_WINDOW_S = 3.2              # 卡死判定静滞时长 (s)

PATROL_VISION_PERIOD_S = 0.08     # 高频视觉送检周期 (s)
PATROL_V_RING = 3.65              # 停车区扫场圈巡航车速 (m/s)
PATROL_V_ZONE = 3.70              # 功能区内圈跑道巡航车速 (m/s)
PATROL_V_CHASE = 2.85             # 追车补拍目标车速 (m/s)
PATROL_RING_STATIONS = 8          # 外围环巡航点数
CHASE_APPROACH_M = 5.2            # 追车停靠观测半径 (m)
CHASE_STOP_TOL_M = 1.15           # 追车停靠到达半径 (m)
CHASE_PAUSE_S = 1.15              # 追车到位驻停多角度抓拍时长 (s)
CHASE_MAX_FACES = 2               # 单车最多换面补拍次数
CHASE_MAX_TOTAL = 4               # 全场最大追车腿数
CHASE_LEG_MAX_S = 14.0            # 单条追车腿硬超时下限 (s)
CHASE_MAX_OBS_DIST_M = 11.2       # 严禁 >11.2 m 远景抖动轨进入追车队列

TRACK_MERGE_M = 3.5               # 同车世界坐标聚类合并半径 (m)
REGISTRY_CLUSTER_M = 3.6          # 永久车辆档案单车物理聚类半径 (m)
REGISTRY_REVERIFY_RAD_M = 4.2     # 静态同位稳锁去重半径 (m，防追已稳锁车的单帧影子轨)
TRACK_NEAR_DIST_M = 13.5          # 进入静态地图/障碍圈的有效近距阈值 (m)
TRACK_COLOR_DIST_M = 18.0         # 车身颜色投票有效距离上限 (m)
TRACK_STALE_TENTATIVE_S = 1.8     # 未确认弱轨迹超时清理时长 (s)
ROAD_OBS_HOLD_S = 15.0            # 锥桶/水马静态路障保持时长 (s)
ROAD_OBS_CLASSES = ("cone", "barrier")

PARKED_CAR_ROLLOUT_R = 2.15       # 停放 4.6 m 长车避障半径 (m)
TRICYCLE_ROLLOUT_R = 1.55         # 三轮车避障半径 (m)
CONE_ROLLOUT_R = 0.90             # 橙色锥桶避障半径 (m)
BARRIER_ROLLOUT_R = 1.40          # 红色水马避障半径 (m)
CAR_OBS_RADIUS_M = 2.15           # 停放车体 A* 避障半径 (m)
CAR_OBS_INFLATE_M = 2.10          # 巡检场 A* 膨胀裕量 (m)
FRONT_DANGER_DIST_M = 4.5         # 正前方静止挡路判定距离 (m)
RECOVER_REV_MAX_S = 6.0           # 单次倒车脱困硬超时护栏 (s)
SUBMIT_DEADLINE_MARGIN_S = 12.0   # 距时限前提前收尾提交余量 (s)
SUBMIT_EMIT_FRAMES = 3            # 终态结果连续补发帧数
ZONE_RULE_CREEP_MAX_M = 8.5       # 功能区入口读规则牌最大缓行靠近距离 (m)
# ===============================================================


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
    """场内不存在 *-00 编号，统一拒收 B-00/C-00 等镜像误读。"""
    return bool(sid) and (not sid.upper().endswith("-00"))


def _is_sticker_confirmed(hits: int, max_conf: float, max_pw: int) -> bool:
    """轨迹与永久档案共用的唯一锁号门限。"""
    return (
        (hits >= 2 and max_conf >= 0.74 and max_pw >= 30)
        or (hits >= 3 and max_conf >= 0.84)
        or (hits >= 1 and max_conf >= 0.89 and max_pw >= 38)
        or (hits >= 1 and max_conf >= 0.84 and max_pw >= 48)
        or (hits >= 1 and max_conf >= 0.78 and max_pw >= 58)
    )


def _sticker_score(hits: int, max_conf: float, max_pw: int) -> float:
    """贴纸候选质量分：高置信大框压制远景低清重复误读。"""
    return max_conf * 4.5 + min(1.8, max_pw / 35.0) + min(hits, 4) * 0.75


def _is_sticker_settled(hits: int, max_conf: float, max_pw: int) -> bool:
    """高置信高分辨锁牌门槛（仅用于 skip_world_pts 停止复读）。"""
    return (max_conf >= 0.92 and max_pw >= 44) or (hits >= 3 and max_conf >= 0.85 and max_pw >= 36)


def _has_sticker_conflict(
    id_votes: dict[str, list], best_sid: str | None, best_hits: int, best_conf: float, best_pw: int
) -> bool:
    """同车存在高置信异号竞争时禁止封口，迫使近景复读消歧。"""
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
    """锥桶 / 红色水马世界坐标聚类与保持。"""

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


# ==================== 纯静态车辆聚类轨迹与永久档案 ====================
@dataclass
class _PatrolTrack:
    """纯静态世界系停放车辆聚类轨迹（反距离坐标平滑 + 车型/车身色/贴纸号投票）。"""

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

    def __post_init__(self):
        self.first_seen_t = float(self.last_seen_t)

    def update(self, item: PatrolItem, ego_x: float, ego_y: float, now_t: float | None = None):
        wx, wy = item.world_xy
        dist = item.dist_m if item.dist_m > 0.0 else math.hypot(wx - ego_x, wy - ego_y)
        w = 1.0 / max(3.5, dist)
        t_cur = self.last_seen_t if now_t is None else float(now_t)

        if item.cls_name != "plate_only":
            if self.seen_frames == 0:
                self.first_seen_t = t_cur
                self.x, self.y = wx, wy
            else:
                tot_w = self.pos_weight + w
                if tot_w > 1e-6 and math.hypot(wx - self.x, wy - self.y) <= 4.2:
                    self.x = (self.x * self.pos_weight + wx * w) / tot_w
                    self.y = (self.y * self.pos_weight + wy * w) / tot_w
            self.pos_weight += w
            self.seen_frames += 1
            self.min_dist_m = min(self.min_dist_m, dist)
            if dist <= TRACK_NEAR_DIST_M:
                self.near_hits += 1
            self.last_seen_t = max(self.last_seen_t, t_cur)
            if dist <= 15.0:
                if item.cls_name == "tricycle":
                    self.tri_votes += 1
                else:
                    self.veh_votes += 1
            if dist <= TRACK_COLOR_DIST_M and item.body_color and item.body_color != "unknown":
                self.color_votes[item.body_color] = self.color_votes.get(item.body_color, 0.0) + w

        if item.sticker_id and item.sticker_conf >= 0.68:
            self.add_plate_hit(item.sticker_id, item.sticker_conf, item.plate_w, dist)

    def add_plate_hit(self, sid: str, conf: float, plate_w: int, dist: float):
        if not _is_valid_sticker_id(sid):
            return
        self.id_votes.setdefault(sid, []).append((conf, plate_w, dist))

    def is_confirmed_static(self) -> bool:
        return self.near_hits >= 2

    def absorb(self, other: "_PatrolTrack"):
        """合并同编号重复轨迹并更新加权中心，消除一车多轨与假障碍。"""
        tot_w = self.pos_weight + other.pos_weight
        if tot_w > 1e-6:
            self.x = (self.x * self.pos_weight + other.x * other.pos_weight) / tot_w
            self.y = (self.y * self.pos_weight + other.y * other.pos_weight) / tot_w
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
    """只增不删的永久静态车辆档案（按 3.6 m 单车物理簇聚类，每簇只输出最高分唯一编号）。"""

    x: float
    y: float
    pos_weight: float = 0.0
    veh_votes: int = 0
    tri_votes: int = 0
    color_votes: dict[str, float] = field(default_factory=dict)
    id_votes: dict[str, list[tuple[float, int, float, int]]] = field(default_factory=dict)
    static_hits: int = 0
    synced_tids: set[int] = field(default_factory=set)
    chase_attempts: int = 0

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
        if dist <= 15.0:
            if cls_name == "tricycle":
                self.tri_votes += 1
            elif cls_name == "vehicle":
                self.veh_votes += 1
        if dist <= TRACK_COLOR_DIST_M and body_color and body_color != "unknown":
            self.color_votes[body_color] = self.color_votes.get(body_color, 0.0) + w
        if _is_valid_sticker_id(sid) and conf >= 0.68 and pw >= 18:
            self.id_votes.setdefault(sid, []).append((conf, pw, dist, src_tid))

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
            ok = 1 if _is_sticker_confirmed(hits, max_conf, max_pw) else 0
            score = _sticker_score(hits, max_conf, max_pw)
            key = (ok, score, max_conf, hits, max_pw)
            if key > best_key:
                best_key = key
                best_sid = sid
                best_meta = (hits, max_conf, max_pw, score)
        return best_sid, best_meta[0], best_meta[1], best_meta[2], best_meta[3]

    def ranked_confirmed_stickers(self) -> list[tuple[str, float]]:
        out: list[tuple[str, float]] = []
        for sid, obs in self.id_votes.items():
            hits = len(obs)
            max_conf = max(o[0] for o in obs)
            max_pw = max(o[1] for o in obs)
            if _is_sticker_confirmed(hits, max_conf, max_pw):
                out.append((sid, _sticker_score(hits, max_conf, max_pw)))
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


# ==================== 纯静态巡检底座 ====================
class _BasePatrolTask(BaseVLATask):
    """停车区违规检测与功能区合规审查共用的纯静态巡检骨架（巡完前严格 vla_extension=None）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker):
        self.static_data = static_data
        self.vision = vision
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
        """自适应任意矩形停车区尺寸，兼顾全场视距覆盖与顺滑过弯。"""
        max_dim = max(2.0 * rect.hl, 2.0 * rect.hw)
        if max_dim <= 34.0:
            return 2.5, 2.5, 5.5, False
        half_x = clamp(0.50 * rect.hl, 8.0, 13.5)
        half_y = clamp(0.50 * rect.hw, 8.0, 13.5)
        ix = max(2.5, rect.hl - half_x)
        iy = max(2.5, rect.hw - half_y)
        cr = min(6.5, 0.55 * min(half_x, half_y))
        return ix, iy, cr, False

    def _build_final_submission(self) -> VLAExtensionOutput:
        raise NotImplementedError

    def _orbit_radii(self, rect: RectObstacle) -> tuple[float, float]:
        L, W = 2.0 * rect.hl, 2.0 * rect.hw
        ratio = 0.41 if max(L, W) <= 36.0 else 0.34
        return max(7.5, ratio * L), max(7.5, ratio * W)

    # ---- 只增不删永久静态车辆档案 ----
    def _find_registry_car(self, wx: float, wy: float, rad: float = REGISTRY_CLUSTER_M) -> _ConfirmedCar | None:
        best_car = None
        best_d = rad
        for car in self.registry:
            d = math.hypot(car.x - wx, car.y - wy)
            if d < best_d:
                best_d = d
                best_car = car
        return best_car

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
            if car.is_confirmed() and math.hypot(car.x - wx, car.y - wy) <= rad:
                return True
        return False

    # ---- 纯静态视觉建图、异步贴纸融合与同号合并 ----
    def _merge_same_id_tracks(self):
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
        conf_barriers = [ob for ob in self.road_obstacles if ob.kind == "barrier" and ob.is_confirmed()]
        kept: list[_PatrolTrack] = []
        for tr in self.tracks:
            age = now_t - tr.last_seen_t
            if tr.near_hits < 2 and not tr.is_id_confirmed() and age > TRACK_STALE_TENTATIVE_S:
                continue
            if (
                not tr.id_votes
                and any(math.hypot(tr.x - ob.x, tr.y - ob.y) <= 2.3 for ob in conf_barriers)
            ):
                continue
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
                if (
                    item.sticker_id is None
                    and any(
                        ob.kind == "barrier" and ob.is_confirmed() and math.hypot(wx - ob.x, wy - ob.y) <= 2.3
                        for ob in self.road_obstacles
                    )
                    and not self._confirmed_in_registry_near(wx, wy, rad=2.3)
                ):
                    continue

            merge_r = 3.8 if item.cls_name == "plate_only" else TRACK_MERGE_M
            best_tr = None
            best_d = merge_r
            for tr in self.tracks:
                d = math.hypot(tr.x - wx, tr.y - wy)
                if d < best_d:
                    best_d = d
                    best_tr = tr
            if best_tr is not None:
                prev_ok = best_tr.is_id_confirmed()
                best_tr.update(item, snap.ego_x, snap.ego_y, now_t=t_cur)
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
                tr.update(item, snap.ego_x, snap.ego_y, now_t=t_cur)
                self.tracks.append(tr)
                best_tr = tr
                logger.info(
                    "TRACK_NEW tid=%d cls=%s color=%s pos=(%.1f,%.1f) d=%.1fm sid=%s",
                    tr.track_id, item.cls_name, item.body_color, wx, wy, dist_obs, item.sticker_id,
                )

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
        for ob in self.road_obstacles:
            if ob.is_confirmed():
                circles.append((ob.x, ob.y, 1.05 if ob.kind == "barrier" else 0.55))
        return circles

    def _collect_static_obstacles(self, msg, x: float, y: float, now_t: float) -> list[tuple[float, float, float]]:
        static_cars: list[tuple[float, float, float]] = []
        for tr in self.tracks:
            age = now_t - tr.last_seen_t
            if tr.is_confirmed_static():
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
            static_cars.append((float(obs.pos_x), float(obs.pos_y), PARKED_CAR_ROLLOUT_R))
        return static_cars

    # ---- 光滑自适应圆角矩形跑道与追车腿生成 ----
    def _build_perimeter_loop(self, ego_x: float, ego_y: float, ego_yaw: float):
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
        if h_ccw <= h_cw + 0.12:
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

    def _init_orbit_ring(self, ego_x: float, ego_y: float, ego_yaw: float):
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
        if h_cw < h_ccw:
            self.ring_pts = [pts[(start_i - k) % len(pts)] for k in range(len(pts))]
        else:
            self.ring_pts = [pts[(start_i + k) % len(pts)] for k in range(len(pts))]
        self.ring_idx = 0
        self.ring_done = False
        self._build_perimeter_loop(ego_x, ego_y, ego_yaw)
        logger.info(
            "PATROL_RING_INIT center=(%.1f,%.1f) r=(%.1f,%.1f) start_wp=(%.1f,%.1f) n=%d",
            r.cx, r.cy, rx, ry, self.ring_pts[0][0], self.ring_pts[0][1], len(self.ring_pts),
        )

    def _plan_to(self, start: tuple[float, float], goal: tuple[float, float]) -> list[tuple[float, float]]:
        return plan_grid_path(
            start, goal, self.avoid_rects, circles=self._car_circles(),
            inflate=CAR_OBS_INFLATE_M, soft_margin=3.6, res=1.0,
        )

    def _confirmed_sid_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for car in self.registry:
            if not car.is_confirmed():
                continue
            sid = car.best_sticker()[0]
            if sid is not None:
                counts[sid] = counts.get(sid, 0) + 1
        return counts

    def _dominant_episode_prefix(self) -> str | None:
        pref_counts: dict[str, int] = {}
        total_hi = 0
        for car in self.registry:
            if not car.is_confirmed():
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
        """统一判定已锁号车是否仍需近景复核（同位永久档案已稳锁则直接跳过影子轨，省去无效追车）。"""
        near_car = self._find_registry_car(tr.x, tr.y, REGISTRY_REVERIFY_RAD_M)
        if near_car is not None and near_car.is_confirmed():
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
        if near_car is not None and near_car.is_confirmed():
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
        if self.chase_total >= CHASE_MAX_TOTAL:
            return False
        sid_counts = self._confirmed_sid_counts()
        dom_p = self._dominant_episode_prefix()

        def _in_chase_zone(px: float, py: float) -> bool:
            if self.target_rect is None:
                return False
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
            has_conf = tr.is_id_confirmed() or self._confirmed_in_registry_near(tr.x, tr.y, rad=REGISTRY_REVERIFY_RAD_M)
            if has_conf:
                if tr.chase_attempts > 0:
                    near_car = self._find_registry_car(tr.x, tr.y, REGISTRY_REVERIFY_RAD_M)
                    sid = tr.best_sticker()[0] if tr.is_id_confirmed() else (near_car.best_sticker()[0] if near_car else None)
                    mconf = tr.best_sticker()[2] if tr.is_id_confirmed() else (near_car.best_sticker()[2] if near_car else 1.0)
                    return self._is_prefix_outlier(sid, mconf, dom_p) or bool(sid and sid_counts.get(sid, 0) > 1)
                return self._track_needs_reverify(tr, sid_counts, dom_p)
            return True

        cands = [tr for tr in self.tracks if _needs_chase(tr)]
        for car in self.registry:
            if car.chase_attempts >= CHASE_MAX_FACES or not _in_chase_zone(car.x, car.y):
                continue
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
            if any(math.hypot(tr.x - car.x, tr.y - car.y) <= 3.8 for tr in self.tracks):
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
            self.chase_verify_mode = tr.is_id_confirmed() or self._confirmed_in_registry_near(tr.x, tr.y, rad=REGISTRY_REVERIFY_RAD_M)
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
        for tr in self.tracks:
            if not tr.is_id_confirmed():
                continue
            sid, _, _, _ = tr.best_sticker()
            if not _is_valid_sticker_id(sid):
                continue
            cls_n = "tricycle" if tr.is_tricycle() else "vehicle"
            col = tr.dominant_color()
            car = self._find_registry_car(tr.x, tr.y, REGISTRY_CLUSTER_M)
            if car is not None and car.is_confirmed() and car.best_sticker()[0] != sid:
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
        in_zone_confirmed: list[tuple[float, int, float, _ConfirmedCar]] = []
        for car in self.registry:
            if not car.is_confirmed():
                continue
            if not self._point_in_target_zone(car.x, car.y):
                continue
            _, _, _, _, score = car.best_sticker()
            tot_id_hits = sum(len(obs) for obs in car.id_votes.values())
            min_id_dist = min((o[2] for obs in car.id_votes.values() for o in obs), default=99.0)
            in_zone_confirmed.append((score, tot_id_hits, min_id_dist, car))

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
            if not car.is_confirmed():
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
            f"[VLA-Static 巡检提交] reason={reason} t={now_t:.1f}s -> "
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

    def _poll_patrol_vision(self, cam_imgs: dict, cam_infos: dict, x: float, y: float, yaw: float, now_t: float):
        snap = self.vision.pop_patrol()
        if snap is not None:
            self._ingest_snapshot(snap, x, y, yaw, now_t=now_t)
        pop_plates_fn = getattr(self.vision, "pop_plate_hits", None)
        if pop_plates_fn is not None:
            self._ingest_plate_hits(pop_plates_fn())
        self._prune_stale_tracks(now_t, ego_x=x, ego_y=y)
        if cam_imgs and (now_t - self.last_vision_req_t) >= PATROL_VISION_PERIOD_S:
            sid_counts = self._confirmed_sid_counts()
            dom_p = self._dominant_episode_prefix()
            locked_pts: list[tuple[float, float]] = []
            for car in self.registry:
                if car.is_ocr_settled():
                    sid, _, mconf, _, _ = car.best_sticker()
                    if sid is not None and sid_counts.get(sid, 0) == 1 and not self._is_prefix_outlier(sid, mconf, dom_p):
                        locked_pts.append((car.x, car.y))
            for tr in self.tracks:
                if tr.is_ocr_settled():
                    sid, _, mconf, _ = tr.best_sticker()
                    if sid is not None and sid_counts.get(sid, 0) <= 1 and not self._is_prefix_outlier(sid, mconf, dom_p):
                        if not any(math.hypot(tr.x - lx, tr.y - ly) <= 3.0 for lx, ly in locked_pts):
                            locked_pts.append((tr.x, tr.y))
            if self.vision.submit_patrol(cam_imgs, cam_infos, x, y, yaw, skip_world_pts=locked_pts):
                self.last_vision_req_t = now_t

    def _reverse_arc_clearance(
        self,
        x: float,
        y: float,
        yaw: float,
        rev_steer: float,
        dist_m: float,
        static_cars: list[tuple[float, float, float]],
        bounds_rect: RectObstacle | None,
    ) -> float:
        """按真实阿克曼倒车几何扫掠全车身 3 圆盘（含侧翼切向脱困放行，杜绝 0m 乒乓死锁）。"""
        k_st = math.tan(clamp(rev_steer, -1.0, 1.0) * STEER_K_REV) / WHEELBASE
        dyaw_per_m = (k_st * REV_POS_RATIO) if rev_steer > 0.0 else k_st
        n_steps = max(2, int(math.ceil(max(0.4, dist_m) / 0.55)))
        step = max(0.4, dist_m) / n_steps
        ax, ay, ayaw = x, y, yaw
        ego_disk_r = 1.10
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
        if min_bd_clr >= 0.0 and min_st_raw >= -0.35 and end_tail_st >= start_st_clrs[1] + 0.15:
            min_clr = max(min_clr, 0.25)
        return min_clr

    def _choose_patrol_rev_steer(self, x: float, y: float, yaw: float, cur_steer: float) -> float:
        if self.target_rect is not None:
            d_ang = wrap_pi(math.atan2(self.target_rect.cy - y, self.target_rect.cx - x) - yaw)
            return 0.85 if d_ang >= 0.0 else -0.85
        return -0.85 if cur_steer >= 0.0 else 0.85

    def _step_patrol_body(
        self, msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t
    ) -> tuple[VehicleControl, VLAExtensionOutput | None]:
        t_limit = float(msg.scene_status.time_limit) if msg.scene_status.time_limit > 10.0 else 120.0
        deadline = max(25.0, t_limit - SUBMIT_DEADLINE_MARGIN_S)

        if self.phase == "SUBMIT":
            ext = None
            if self.submit_payload is not None and self.submit_emits < SUBMIT_EMIT_FRAMES:
                ext = self.submit_payload
                self.submit_emits += 1
            return chassis.hold_drive(dt), ext

        self._poll_patrol_vision(cam_imgs, cam_infos, x, y, yaw, now_t)

        if now_t >= deadline:
            self._enter_submit(now_t, "deadline")
            return chassis.hold_drive(dt), None

        static_cars = self._collect_static_obstacles(msg, x, y, now_t)
        active_bounds = self.bounds_rect if self.entered_loop else None

        # 倒车脱困（含 3-disk 侧翼切向放行 + 反舵备选 + 防死锁内侧绕行点 + 6s 硬超时）
        if self.phase == "RECOVER_REV":
            tgt_rev = self.rev_target_dist if self.rev_target_dist > 0.5 else 3.5
            moved = math.hypot(x - self.rev_origin[0], y - self.rev_origin[1]) if self.rev_origin else tgt_rev
            rem = max(0.0, tgt_rev - moved)
            elapsed_rev = now_t - self.rev_start_t
            rx_b = x - 1.65 * math.cos(yaw)
            ry_b = y - 1.65 * math.sin(yaw)
            rear_clr = point_min_clearance(rx_b, ry_b, self.avoid_rects, static_cars)
            rev_bounds = self.bounds_rect if (self.entered_loop or self.rev_return_phase == "CHASE_CAR") else None
            if rev_bounds is not None:
                bd_ego = -rect_clearance(x, y, rev_bounds)
                bd_rear = -rect_clearance(rx_b, ry_b, rev_bounds)
                if not (bd_ego < 1.35 and bd_rear > bd_ego + 0.15):
                    rear_clr = min(rear_clr, bd_rear)
            arc_clr = self._reverse_arc_clearance(
                x, y, yaw, self.rev_steer, min(1.2, max(0.5, rem)), static_cars, rev_bounds
            )
            rear_clr_lim = 1.35 if arc_clr < 0.15 else 0.65
            arc_lim = -0.08 if (self.rev_abort_streak >= 2 and rear_clr >= 0.65) else 0.10
            rear_blocked = (rear_clr < rear_clr_lim or arc_clr < arc_lim) and (moved >= 0.45 or elapsed_rev >= 0.9)
            if rear_blocked and moved < 0.85 and not self.rev_flipped:
                alt_st, alt_clr = None, -99.0
                for cand_st in (-self.rev_steer, 0.0, 0.85, -0.85):
                    if abs(cand_st - self.rev_steer) < 0.05:
                        continue
                    c_alt = self._reverse_arc_clearance(x, y, yaw, cand_st, 1.6, static_cars, rev_bounds)
                    if c_alt > alt_clr:
                        alt_clr, alt_st = c_alt, cand_st
                alt_req = -0.05 if (self.rev_abort_streak >= 2 and rear_clr >= 0.65) else 0.25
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
                        if self.rev_return_phase == "PATROL_RING" and self.entered_loop and self.loop_pts:
                            n_lp = len(self.loop_pts)
                            self.loop_idx = (self.loop_idx + 4) % n_lp if self.loop_closed else min(n_lp - 1, self.loop_idx + 4)
                            if self.rev_abort_streak >= 2 and self.target_rect is not None:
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

        # ---- 阶段 A：光滑圆角矩形跑道 + 纯静态阿克曼圆弧避障 ----
        if self.phase == "PATROL_RING":
            if not self.loop_pts:
                self.ring_done = True
                if self._pick_next_chase(x, y, yaw):
                    self.phase = "CHASE_CAR"
                    self.leg_start_t = now_t
                    self.chase_progress_t = now_t
                else:
                    self._enter_submit(now_t, "lap_all_clear")
                return chassis.hold_drive(dt), None

            n_loop = len(self.loop_pts)
            if not self.entered_loop:
                assert self.entry_pt is not None
                d_entry = math.hypot(self.entry_pt[0] - x, self.entry_pt[1] - y)
                in_zone_clr = rect_clearance(x, y, self.target_rect) if self.target_rect is not None else -1.0
                reached_entry = (d_entry <= 2.8 and in_zone_clr <= -2.0) if self.entry_gate_mode else (d_entry <= 3.6)
                if reached_entry:
                    self.entered_loop = True
                    search_n = n_loop if self.loop_closed else min(30, n_loop)
                    self.loop_idx = min(range(search_n), key=lambda i: math.hypot(self.loop_pts[i][0] - x, self.loop_pts[i][1] - y))
                    self.leg_start_t = now_t
                    logger.info("PATROL_LOOP_ENTERED idx=%d dir=%s pos=(%.1f,%.1f)", self.loop_idx, self.loop_dir, x, y)

            if not self.entered_loop:
                assert self.entry_pt is not None
                goal_xy = self.entry_pt
                goal_yaw = self.entry_yaw
            else:
                win = min(20, n_loop if self.loop_closed else (n_loop - self.loop_idx))
                if self.loop_closed:
                    best_dk = min(
                        range(win),
                        key=lambda dk: (self.loop_pts[(self.loop_idx + dk) % n_loop][0] - x) ** 2
                        + (self.loop_pts[(self.loop_idx + dk) % n_loop][1] - y) ** 2,
                    )
                    cand_pt = self.loop_pts[(self.loop_idx + best_dk) % n_loop]
                    if math.hypot(cand_pt[0] - x, cand_pt[1] - y) > 7.5:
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
                self.avoid_rects, static_cars,
                v_max=ring_v_max, stop_at_goal=False,
                bounds_rect=active_bounds, zone_rect=self.target_rect if self.entered_loop else None,
            )

            if info["static_blocked"] and now_t >= self.static_block_cooldown_until:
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
                    self.loop_idx = (self.loop_idx + 4) % n_loop if self.loop_closed else min(n_loop - 1, self.loop_idx + 4)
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
                    "PATROL_STATIC_BLOCKED at (%.1f,%.1f) idx=%d ent=%s near_obs=(%.1f,%.1f,r=%.1f,clr=%.1f) n_st=%d -> RECOVER_REV",
                    x, y, self.loop_idx, self.entered_loop, nearest_obs[1], nearest_obs[2], nearest_obs[3], nearest_obs[0],
                    len(static_cars),
                )
                return chassis.hold_drive(dt), None

            if self._check_stuck(x, y, dt, now_t):
                if self.entered_loop:
                    self.loop_idx = (self.loop_idx + 4) % n_loop if self.loop_closed else min(n_loop - 1, self.loop_idx + 4)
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

        # ---- 阶段 B：未读清车辆近距追车补拍 ----
        if self.phase == "CHASE_CAR":
            leg_max_s = clamp(12.0 + 0.55 * self.chase_init_dist, CHASE_LEG_MAX_S, 24.0)
            if (now_t - self.leg_start_t) >= leg_max_s and self.chase_track is not None:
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
                    or self._confirmed_in_registry_near(self.chase_track.x, self.chase_track.y, rad=REGISTRY_REVERIFY_RAD_M)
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
                _, brk = chassis._step_brake_move(abs(speed), 0.0, dt)
                return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=chassis.steer), None

            if (now_t - self.chase_progress_t) >= 5.5 and dist > 4.5 and abs(chassis.steer) >= 0.70:
                self.chase_progress_t = now_t
                self.active_path = self._plan_to((x, y), self.chase_goal)
                d_to_goal = wrap_pi(math.atan2(self.chase_goal[1] - y, self.chase_goal[0] - x) - yaw)
                pref_rev = 0.85 if d_to_goal >= 0.0 else -0.85
                rev_ok_clr = self._reverse_arc_clearance(x, y, yaw, pref_rev, 2.6, static_cars, self.bounds_rect)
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
                self.avoid_rects, static_cars,
                v_max=PATROL_V_CHASE, stop_at_goal=(dist <= 6.5),
                bounds_rect=self.bounds_rect, zone_rect=self.target_rect,
            )

            if info["static_blocked"] and now_t >= self.static_block_cooldown_until:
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
                    or self._confirmed_in_registry_near(self.chase_track.x, self.chase_track.y, rad=REGISTRY_REVERIFY_RAD_M)
                )
            if resolved or now_t >= self.chase_pause_until:
                if self._pick_next_chase(x, y, yaw):
                    self.phase = "CHASE_CAR"
                    self.leg_start_t = now_t
                    self.chase_progress_t = now_t
                else:
                    self._enter_submit(now_t, "chase_done")
            return chassis.hold_drive(dt), None

        return chassis.hold_drive(dt), None


# ==================== 任务 2：纯静态停车区违规检测任务 ====================
class ParkingViolationTask(_BasePatrolTask):
    """停车区违规检测（识别禁停区违规车辆编号，排除正常停车区，一次性提交 ParkingResult）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker):
        super().__init__(static_data, vision)
        restricted = [region_to_rect(r) for r in self.regions if r.type == RegionType.RESTRICTED_PARKING]
        normal = [region_to_rect(r) for r in self.regions if r.type == RegionType.NORMAL_PARKING]
        self.target_rect = restricted[0] if restricted else None
        self.normal_rects = normal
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
        out_scores: dict[str, float] = {}
        for car in self.registry:
            if not car.is_confirmed():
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


# ==================== 任务 3：纯静态功能区合规检测任务 ====================
class FunctionZoneTask(_BasePatrolTask):
    """功能区合规审查（入口读规则牌 + 环巡追车辨色/辨三轮车 + 提交 FunctionZoneResult）。"""

    def __init__(self, static_data: SceneStaticData, vision: AsyncVisionWorker):
        super().__init__(static_data, vision)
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
        expected_n = max(1, len(self.seen_rule_codes))
        all_resolved = all(c in self.rules_by_code for c in self.seen_rule_codes) and len(self.rules_by_code) >= expected_n
        close_enough = len(self.rules_by_code) >= 2 or res.box_wh[0] >= 185
        if all_resolved and close_enough:
            self.rules = [self.rules_by_code[c] for c in sorted(self.rules_by_code.keys())]
            print(
                f"[VLA-Static 规则牌确认] 共 {len(self.rules)} 条: "
                + ", ".join(f"{r.rule_code}({r.polarity}:{r.feature_val})" for r in self.rules),
                flush=True,
            )
            return True
        return False

    def _build_final_submission(self) -> VLAExtensionOutput:
        self._sync_confirmed_tracks_to_registry()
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
        self._init_orbit_ring(x, y, yaw)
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

            res = self.vision.pop_sign()
            need_creep = False
            if res is not None:
                if self._try_accept_rules(res):
                    self._start_zone_patrol(x, y, yaw, now_t)
                    return chassis.hold_drive(dt), None
                if res.box_wh[0] > 0 and res.box_wh[0] < 185:
                    need_creep = True

            if "0" in cam_imgs and (now_t - self.last_sign_req_t) >= SIGN_SUBMIT_PERIOD_S:
                if self.vision.submit_sign(cam_imgs["0"]):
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


def create_vla_task(kind: str, static_data: SceneStaticData, vision: AsyncVisionWorker) -> BaseVLATask:
    if kind == "parking_violation":
        return ParkingViolationTask(static_data, vision)
    if kind == "function_zone":
        return FunctionZoneTask(static_data, vision)
    return BaseVLATask()
