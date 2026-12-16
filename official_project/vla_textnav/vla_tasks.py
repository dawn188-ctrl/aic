"""套二 VLA · 入口3 文本导航与规范停车专用任务状态机。

彻底移除停车区/功能区巡检底座 (_BasePatrolTask / ParkingViolationTask / FunctionZoneTask / _ConfirmedCar)，
仅保留前视交通流 2D 卡尔曼防撞、A* 绕障重规划、2 档高速巡航调速、门牌视觉精修与规范停车逻辑。
"""

from dataclasses import dataclass, field
import logging
import math

import numpy as np

from metacar import (
    SceneStaticData,
    SimCarMsg,
    VehicleControl,
    VLAExtensionOutput,
    VLATextOutput,
)
from metacar.models import ObstacleType

from vla_main import (
    BLDG_INFLATE_M,
    V_ALIGN_MAX,
    V_REVERSE,
    V_TEXT_HIGH_MAX,
    RectObstacle,
    VLAChassis,
    building_to_rect,
    clamp,
    lerp,
    plan_grid_path,
    point_min_clearance,
    resample_path,
    wrap_pi,
)
from vla_parser import TextNavSpec, match_building, parse_text_nav
from vla_vision import AsyncVisionWorker, DoorSignHit, PatrolItem, project_ray_to_wall

logger = logging.getLogger("vla_textnav")

# ==================== 文本导航与前视防撞核心参数 ====================
SIGN_SUBMIT_PERIOD_S = 0.28       # 读牌期间向后台异步送图周期 (s)
TEXT_REEMIT_PERIOD_S = 8.0        # 文本载荷周期补发间隔 (s，兼防 100s 重开丢载)
SIGN_CREEP_TIMEOUT_S = 5.5        # 出生处读不到牌时开始缓行靠近的超时阈值 (s)
SIGN_CREEP_DIST_M = 3.2           # 读牌兜底靠近距离 (m)

UNIT_OFFSET_RATIO = 0.34          # 两单元住宅楼一/二单元相对楼心偏移比
DOOR_STOP_OUT_M = 4.5             # 楼门口 8m×8m 目标停车区中心距墙外扩距离 (m)
DOOR_STOP_TOL_M = 0.95            # 楼门口停稳判定半径 (m)
SLOT_PRE_ALIGN_M = 8.0            # 空车位直入预对准距离 (m)
SLOT_STOP_TOL_M = 0.30            # 空车位中心停稳判定半径 (m)
SLOT_YAW_TOL_RAD = math.radians(10.0)
DOOR_OCR_DIST_M = 28.0            # 距目标建筑该距离内开启侧视门牌精修 (m)
DOOR_OCR_PERIOD_S = 0.40          # 侧视门牌异步送图周期 (s)

STUCK_GRACE_S = 4.0               # 每段起步脱困宽限期 (s)
STUCK_WINDOW_S = 3.2              # 常规卡死静滞时长 (s)
BARRIER_STUCK_WINDOW_S = 2.2      # 施工围挡/路障挡路触发倒车绕行判定时长 (s)
BARRIER_REV_DIST_M = 5.5          # 施工围挡挡路 3 点掉头平稳倒车距离 (m)
RECOVER_REV_MAX_S = 6.0           # 单次倒车硬超时护栏 (s)
LOCAL_REPLAN_PERIOD_S = 0.90      # 低速前视微绕重规划节流周期 (s)
FRONT_VISION_PERIOD_S = 0.10      # 前视动态车/路障送检周期 (s)

TRACK_MERGE_M = 3.5               # 前视车辆聚类合并半径 (m)
TRACK_MOVING_HOLD_S = 1.8         # 移动车单目掉帧短时保持时长 (s)
TRACK_STALE_MOVING_S = 2.2        # 移动车消失后清理时长 (s)
ROAD_OBS_HOLD_S = 15.0            # 锥桶/水马保持时长 (s)
ROAD_OBS_CLASSES = ("cone", "barrier")
FRONT_DANGER_DIST_M = 4.5         # 正前极近静止路障挡路判定距离 (m)
# ====================================================================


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


# ==================== 前视交通车 2D 常速卡尔曼跟踪与 TTC 防撞 ====================
@dataclass
class _TrafficTrack:
    """文本导航前视交通车/摩托车 2D 常速卡尔曼轨迹（[x, y, vx, vy]）。"""

    track_id: int
    x: float
    y: float
    pos_weight: float = 0.0
    seen_frames: int = 0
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
        if self.seen_frames == 0:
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
            if self.static_anchor and not self.moving_latched:
                w_dt, w_disp, w_str, _ = self._motion_stats(self.recent_obs)
                if len(self.recent_obs) >= 5 and w_dt >= 1.0 and w_disp >= 5.0 and (w_disp / w_dt) >= 2.8 and w_str >= 0.85:
                    self.static_anchor = False
            if self.static_anchor and not self.moving_latched:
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
        self.last_seen_t = max(self.last_seen_t, t_cur)
        if self.moving_latched:
            kf_dt, kf_disp, _, _ = self._motion_stats(self.kf_obs)
            if kf_dt >= 1.4 and kf_disp < 0.90 and self.speed() < 0.75:
                self.moving_latched = False
        elif not self.static_anchor and self.seen_frames >= 3 and self._passes_moving_criteria():
            _, win_disp, _, _ = self._motion_stats(self.recent_obs)
            _, kf_disp, _, _ = self._motion_stats(self.kf_obs)
            if max(self.max_birth_disp, win_disp, kf_disp) >= 2.40 or (self.seen_frames >= 4 and self.speed() >= 2.20):
                self.moving_latched = True
        if (
            not self.static_anchor
            and not self.moving_latched
            and self.seen_frames >= 6
            and (self.last_seen_t - self.first_seen_t) >= 1.6
            and math.hypot(self.x - self.birth_xy[0], self.y - self.birth_xy[1]) <= 2.6
            and not self.is_moving()
        ):
            self.static_anchor = True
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

    def _ego_yaw_rate(self) -> float:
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
        if self.static_anchor:
            return False
        dt_life = self.last_seen_t - self.first_seen_t
        if self.seen_frames < 2 or dt_life < 0.22:
            return False
        v = self.speed()
        disp = math.hypot(self.x - self.birth_xy[0], self.y - self.birth_xy[1])
        if len(self.recent_obs) >= 2:
            win_dt, win_disp, raw_straight, win_min_d = self._motion_stats(self.recent_obs)
        else:
            win_dt, win_disp, raw_straight, win_min_d = dt_life, disp, 1.0, self.min_dist_m
        kf_dt, _, kf_straight, _ = self._motion_stats(self.kf_obs)
        straight = max(raw_straight, kf_straight) if kf_dt >= 0.20 else raw_straight
        win_v = (win_disp / win_dt) if win_dt >= 0.20 else 0.0
        yaw_rate = self._ego_yaw_rate()
        yaw_disp_noise = win_min_d * yaw_rate * 0.35
        yaw_v_noise = win_min_d * yaw_rate * 0.55
        if self.seen_frames == 2:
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
        if self.moving_latched:
            return True
        return self._passes_moving_criteria()


def evaluate_dynamic_guard(
    x: float,
    y: float,
    yaw: float,
    speed: float,
    tracks: list[_TrafficTrack],
    msg_obstacles: list,
    now_t: float,
    road_obstacles: list[_RoadObstacle] | None = None,
) -> tuple[float | None, float | None, bool, bool]:
    """前视高速 TTC 与路障邻近度防护（覆盖动态交通车/摩托车、占道静车与锥桶/红色水马）。"""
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
        eff_age = max(0.0, min(age, 0.8) + 0.4 * max(0.0, age - 0.8))
        threats.append((tr.x + vx * eff_age, tr.y + vy * eff_age, vx, vy, is_mov, 1.50))

    v_ego_pre = max(0.0, speed)
    for ob in (road_obstacles or []):
        if (now_t - ob.last_seen_t) > ROAD_OBS_HOLD_S:
            continue
        if not (ob.is_confirmed() or (v_ego_pre > 4.2 and ob.min_dist_m <= 14.0)):
            continue
        lat_half = 1.45 if ob.kind == "barrier" else 1.15
        threats.append((ob.x, ob.y, 0.0, 0.0, False, lat_half))

    for obs in (msg_obstacles or []):
        if getattr(obs, "type", None) == ObstacleType.PARKING_SLOT:
            continue
        ox, oy = float(obs.pos_x), float(obs.pos_y)
        vx = float(getattr(obs, "vel_x", 0.0) or 0.0)
        vy = float(getattr(obs, "vel_y", 0.0) or 0.0)
        threats.append((ox, oy, vx, vy, math.hypot(vx, vy) >= 0.5, 1.50))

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


# ==================== 文本导航与规范停车任务 ====================
class TextNavTask(BaseVLATask):
    """文本导航与规范停车（2 档高速直道 + 遇障退速微绕 + 楼门口/空车位规范泊停）。"""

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
        self.launched_once = False
        self.dyn_tracks: list[_TrafficTrack] = []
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
                f"[VLA-TextNav 读牌确认] 地点='{spec.location_phrase}' | 限速={spec.speed_limit_mps*3.6:.0f}km/h | "
                f"车位模式={spec.is_parking_slot} | 原文='{spec.ocr_text}'",
                flush=True,
            )
            return True
        return False

    def _target_wall_frame(
        self, b, spec: TextNavSpec, ego_x: float, ego_y: float
    ) -> tuple[tuple[float, float], tuple[float, float], float, float, float]:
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
        circles = self._nav_obstacle_circles(now_t)
        rects_all = self.rects + self.blocked_rects
        path = plan_grid_path(start, goal, rects_all, circles=circles)
        min_bldg = min(point_min_clearance(px, py, self.rects, []) for px, py in path) if path else 0.0
        if min_bldg >= BLDG_INFLATE_M - 0.55:
            return path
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
            open_dir, pre_pt = ((ux, uy), cand_p) if cp >= cm else ((-ux, -uy), cand_m)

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
            snap = self.vision.pop_patrol()
            if snap is not None:
                for item in snap.items:
                    if item.cls_name in ROAD_OBS_CLASSES:
                        _ingest_road_obstacle(self.road_obstacles, item, now_t)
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
                        best_tr.update(item, snap.ego_x, snap.ego_y, now_t=now_t, ego_yaw=snap.ego_yaw)
                    else:
                        tr = _TrafficTrack(track_id=self._next_dyn_tid, x=wx, y=wy, last_seen_t=now_t)
                        self._next_dyn_tid += 1
                        tr.update(item, snap.ego_x, snap.ego_y, now_t=now_t, ego_yaw=snap.ego_yaw)
                        self.dyn_tracks.append(tr)
            self.dyn_tracks = [tr for tr in self.dyn_tracks if (now_t - tr.last_seen_t) <= TRACK_STALE_MOVING_S]
            self.road_obstacles = [ob for ob in self.road_obstacles if (now_t - ob.last_seen_t) <= ROAD_OBS_HOLD_S]
            if "0" in cam_imgs and (now_t - self.last_front_req_t) >= FRONT_VISION_PERIOD_S:
                if self.vision.submit_front_detect(cam_imgs["0"], cam_infos.get("0"), x, y, yaw):
                    self.last_front_req_t = now_t

            v_guard, sd_guard, stat_blk, mov_yield = evaluate_dynamic_guard(
                x, y, yaw, speed, self.dyn_tracks, msg.obstacles, now_t, road_obstacles=self.road_obstacles
            )
            if mov_yield:
                self.stuck_timer = 0.0
                self.static_block_timer = 0.0

            dist_goal = math.hypot(self.goal_xy[0] - x, self.goal_xy[1] - y)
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

            if not mov_yield:
                if stat_blk and abs(speed) <= 0.35 and dist_goal > 4.0:
                    self.static_block_timer += dt
                else:
                    self.static_block_timer = max(0.0, self.static_block_timer - dt)

                in_slot_final = self.spec.is_parking_slot and dist_goal < 6.0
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


def create_vla_task(kind: str, static_data: SceneStaticData, vision: AsyncVisionWorker) -> BaseVLATask:
    if kind == "text_nav":
        return TextNavTask(static_data, vision)
    return BaseVLATask()
