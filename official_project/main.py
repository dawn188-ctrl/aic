from collections import deque
import logging
import math
import os
import time

# 防止本机代理软件劫持 127.0.0.1:5061 / 5063 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from blackbox import AnomalyBlackBox
from metacar import GearMode, SceneAPI, SceneStaticData, SimCarMsg, Vector3, VehicleControl
from metacar.models import LineType, ObstacleType, TrafficLightState
from parking import ParkingController

# shortcut: 临时跳关调试开关（默认 "" 跑完整连续场景，正式提交前整段删除）
DEBUG_SKIP_TO = ""  # 留空 "" 则从第 1 关完整跑

# ==================== 核心可调参数（集中管理，保留已验证黄金值） ====================
# 1) 巡航、起步破冰与 1->2 黄金脉冲升挡
TARGET_SPEED = 12.0           # 默认巡航车速 (m/s)
OVERTAKE_SPEED = 12.2         # 直道超车加速上限 (m/s，约 43.9 km/h，稳超 10 m/s 慢车且留足静车刹停余量)
STATIC_START_THR = 0.0015     # 静摩擦起步起始油门
STATIC_PEAK_THR = 0.0115      # 平地破冰参考油门上限（用于自标定场景动力增益）
STATIC_RAMP_RATE = 0.0052     # 静摩擦蓄力斜率 (/s)
BREAKAWAY_CUT_SEC = 0.34      # 破冰卸力时长 (s)
ROLLING_RESUME_THR = 0.0052   # 破冰卸力后接油上限
STAGE1_MAX_THR = 0.019        # 1 挡油门上限
STAGE2_MAX_THR = 0.14         # 2 挡巡航油门上限
THR_RATE_STAGE2 = 0.064       # 2 挡推油斜率 (/s)
LAUNCH_ACC_SOFT = 1.50        # 低速段 (v < 1.8) 加速软限幅 (m/s²)
LAUNCH_ACC_CUT = 1.75         # 低速段单帧加速快门 (m/s²)
ACCEL_SOFT_LIMIT = 2.60       # 中高速加速软限幅 (m/s²)
CRUISE_ACC_CUT = 3.55         # 中高速单帧加速快门 (m/s²)
UPSHIFT_TRIGGER_THR = 0.805   # 1->2 黄金脉冲触发油门
UPSHIFT_HOLD_SEC = 0.038      # 脉冲按住时长 (s，确保 28~30 fps 下至少覆盖 2 个物理步不漏挡)
UPSHIFT_WAIT_THR = 0.018      # 提前松油等待 2 挡结合微油门
UPSHIFT_WAIT_SEC = 0.48       # 等待 2 挡结合观察时长 (s)
SHIFT_CUT_SEC = 0.25          # 2 挡咬合后卸力时长 (s)
POST_SHIFT_RESUME_THR = 0.030 # 2 挡卸力结束接油值

# 2) 平顺刹车与物理闭环定点刹停（严守 |a| <= 5 m/s²）
DECEL_TARGET = -1.95          # 常规舒适减速度上限 (m/s²)
DECEL_SOFT_LIMIT = -2.45      # 常规刹车回退门槛 (m/s²)
DECEL_HARD_CUT = -3.65        # 单帧急减快门 (m/s²)
BRAKE_MAX_HIGH_V = 0.048      # 高速段 (v >= 5.5) 常规刹车上限（避免 0.056 在 ~10 m/s 触发单帧 -5.6~-5.9 m/s²）
BRAKE_MAX_LOW_V = 0.090       # 低速段 (v <= 2.5) 常规刹车上限
BRAKE_EMERG_MAX = 0.130       # 急刹硬天花板
BRAKE_RATE_UP = 0.065         # 加刹斜率 (/s)
BRAKE_RATE_DOWN = 0.22        # 松刹斜率 (/s)
BRAKE_HOLD_FLAT = 0.022       # 平地轻刹驻停（避开 brk>=0.08 触发 Unity 轮速正负抖动）
BRAKE_HOLD_SLOPE = 0.095      # 坡道 D 挡过渡驻停刹车（<=0.105 防轮速震荡，随后速锁 P 挡）
STOP_COMFORT_DEC = 0.90       # 定点刹停启动舒适减速度 (m/s²)
STOP_MAX_DEC = 2.65           # 定点刹停最大目标减速度 (m/s²)

# 3) 弯道曲率前瞻、横向循迹与坡道/跟车/超车
CURVE_LOOKAHEAD_M = 60.0      # 曲率前瞻弧长 (m)
CURVE_A_LAT_MAX = 3.90        # 常规双车道弯侧向加速度上限 (m/s²，确保 1.4 km 环形转弯稳在 175 s 内完赛)
CURVE_KINK_A_LAT = 1.50       # 极急切口 (R < 4.2 m，如环岛 90° 折角) 侧向加速度上限
CURVE_MIN_SPEED = 2.40        # 极急切口最低车速 (m/s，兼顾环岛不龟速与满舵不触发 -5 m/s² 搓胎减速)
STEER_CURV_GAIN = 3.45        # 曲率->方向盘增益（实测前进 R_min ≈ 3.43 m）
STEER_CTE_GAIN = 0.28         # 横向偏差回正增益
SLOPE_STAGE2_HOLD_K = 0.86    # 上坡 2 挡防后溜保底系数
SLOPE_STAGE2_CAP_K = 1.15     # 上坡 2 挡额外油门上限系数
DOWNHILL_MAX_SPEED = 6.0      # 明显下坡 (<-4°) 控速上限 (m/s，避免高速重刹叠出 -5 m/s²)
SPEED_LIMIT_MARGIN = 0.92     # 限速牌安全系数
FOLLOW_BUMPER_GAP = 6.2       # 跟车净距 (m，稳保 >5 m 不扣分)
EMERG_STOP_CENTER_DIST = 5.0  # 紧急停止目标中心距 (m)
OVERTAKE_LOOK_DIST = 44.0     # 超车慢车探测距离 (m)
OVERTAKE_PASS_CLEAR = 6.5     # 正常归队后方安全净距 (m)
OVERTAKE_END_MARGIN = 26.0    # 临近终点强制优先归队距离 (m)

# 4) 路口信号灯、绿灯防堵与交叉口/行人礼让
INTER_STOP_MARGIN = 1.15      # 红灯/禁行车头距停止线目标留距 (m，稳落 0~3 m 且更快起步清线)
INTER_EXIT_CLEAR_M = 7.8      # 绿灯进路口所需出口车道最小净空 (m，须 > 车长 4.81 m)
INTER_EXIT_REL_M = 9.5        # 绿灯禁行解除所需出口净空迟滞 (m)
INTER_VRU_STOP_GAP = 4.2      # 行人/非机动车车头安全停车净距 (m，碰行人 0 分须严守)
INTER_CROSS_STOP_GAP = 3.6    # 横向/对向冲突车车头安全礼让净距 (m)
# ==============================================================================

NON_COLLISION_TYPES = {
    ObstacleType.ROAD_MARK,
    ObstacleType.TRAFFIC_SIGN,
    ObstacleType.TRAFFIC_LIGHT,
    ObstacleType.SPEED_LIMIT_SIGN,
    ObstacleType.PARKING_SLOT,
}
VRU_TYPES = {
    ObstacleType.PEDESTRIAN,
    ObstacleType.BICYCLE,
    ObstacleType.RIDER,
    ObstacleType.BICYCLE_STATIC,
}
STOP_END_KEYWORDS = ("车辆停止", "上下坡", "驻车")
OVERTAKE_FORBID_KEYWORDS = ("停止", "驻车", "泊车", "跟随", "路口", "左转", "右转", "绿灯")

logging.basicConfig(
    filename="autodrive.log",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    encoding="utf-8",
)
logger = logging.getLogger("autodrive")


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def dist2d(a: Vector3, b: Vector3) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 <= x0:
        return y0
    return y0 + clamp((x - x0) / (x1 - x0), 0.0, 1.0) * (y1 - y0)


class VehicleState:
    """维护单局运动学估计、自动标定、1->2 换挡状态、踏板记忆与超车状态。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_time: float | None = None
        self.last_speed = 0.0
        self.raw_acc = 0.0
        self.meas_acc = 0.0
        self.peak_raw_acc = 0.0
        self.pos_speed = 0.0
        self.pos_hist: deque[tuple[float, float, float]] = deque(maxlen=16)

        self.frame_idx = 0
        self.throttle = 0.0
        self.brake = 0.0
        self.steer = 0.0
        self.broke_static = False
        self.break_thr_calibrated = False
        self.calib_break_thr = STATIC_PEAK_THR
        self.scene_thr_scale = 1.0
        self.cut_timer = 0.0
        self.acc_cut_timer = 0.0
        self.brake_cut_timer = 0.0

        self.in_high_gear = False
        self.high_gear_wall_sec = 0.0
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        self.upshift_retries = 0
        self.at_1st_top_sec = 0.0
        self.shift_log_budget = 0

        self.slope_sin = 0.0
        self.slope_boost = 0.0
        self.stall_sec = 0.0
        self.stop_hold_sec = 0.0
        self.parked_lock = False
        self.slope_drive_hold_sec = 0.0
        self.stop_active = False
        self.active_limit_mps = 16.0  # 默认限速 60 km/h 以内安全上限
        self.obs_tracks: list[tuple[ObstacleType, float, float, float, float]] = []
        self.cone_lat_shift = 0.0
        self.edge_lat_shift = 0.0
        self.min_hard_border_m = 99.0

        self.ot_lane_k = 0
        self.ot_hold_timer = 0.0
        self.ot_active = False

        self.relaunch_armed = False
        self.exit_blocked = False
        self.exit_clear_sec = 0.0
        self.crs_wait_sec = 0.0
        self.crs_log_timer = 0.0
        self.last_inter_tag = ""
        self.last_tl_str = ""

        self.last_sub_name = ""
        self.last_end_pt: Vector3 | None = None
        self.last_pos: Vector3 | None = None
        self.last_used_time = -1.0
        self.unlock_gear_wait = False
        self.unlock_gear_timer = 0.0

        self.last_target_speed = TARGET_SPEED
        self.last_cte = 0.0
        self.last_d_end = -1.0
        self.route_idx_hint: int | None = None
        self.road_bboxes_id: int | None = None
        self.road_bboxes: list[tuple[float, float, float, float]] = []

    def step_kinematics(self, speed: float, pos: Vector3, yaw: float) -> float:
        self.frame_idx += 1
        now = time.monotonic()
        if self.last_time is None:
            dt = 1.0 / 30.0
            self.raw_acc = 0.0
        else:
            dt = clamp(now - self.last_time, 0.005, 0.10)
            self.raw_acc = (speed - self.last_speed) / max(dt, 0.026)
        self.last_time, self.last_speed = now, speed
        self.meas_acc = 0.6 * self.meas_acc + 0.4 * self.raw_acc
        if abs(self.raw_acc) < 18.0:
            self.peak_raw_acc = max(self.peak_raw_acc, abs(self.raw_acc))

        # 滑窗位置差分估算有符号纵速（抗轮速底噪与坡道慢溜）
        self.pos_hist.append((now, pos.x, pos.y))
        ref = self.pos_hist[0]
        for item in self.pos_hist:
            if now - item[0] >= 0.15:
                ref = item
        dt_pos = now - ref[0]
        if dt_pos >= 0.06:
            self.pos_speed = ((pos.x - ref[1]) * math.cos(yaw) + (pos.y - ref[2]) * math.sin(yaw)) / dt_pos
        else:
            self.pos_speed = speed

        self.cut_timer = max(0.0, self.cut_timer - dt)
        self.acc_cut_timer = max(0.0, self.acc_cut_timer - dt)
        self.brake_cut_timer = max(0.0, self.brake_cut_timer - dt)
        self.shift_log_budget = max(0, self.shift_log_budget - 1)

        # 1 挡静摩擦破冰检测 + 平地自动标定场景动力增益；2 挡完全停稳后再起步亦启用柔和破冰
        if not self.in_high_gear and abs(speed) < 0.005 and self.throttle < 0.0012:
            self.broke_static = False
        if self.in_high_gear and abs(speed) < 0.03 and self.brake >= 0.04 and self.slope_sin <= 0.04:
            self.relaunch_armed = True
        if self.in_high_gear and self.relaunch_armed and speed >= 0.025 and self.throttle > 0.001:
            self.relaunch_armed = False
            self.cut_timer = 0.24
            if self.throttle <= 0.0135 and abs(self.slope_sin) < 0.03:
                # 低油门即破冰说明仿真端停稳后已自动退回 1 挡，直接切回 1 挡控制防二次急冲
                self.in_high_gear = False
                self.broke_static = True
                self.throttle = min(ROLLING_RESUME_THR, max(0.0020, self.throttle * 0.45))
            else:
                self.throttle *= 0.55
        if not self.in_high_gear and not self.broke_static and speed >= 0.008 and self.throttle >= 0.002 and self.brake <= 0.001:
            # 忽略出生悬架落地或低油门微抖动，避免误锁 broke_static 跳过 AUTO_CALIB 或标偏增益
            if self.frame_idx < 8 or (speed < 0.020 and self.pos_speed < 0.012) or (self.throttle < 0.0038 and speed < 0.08):
                pass
            else:
                self.broke_static = True
                break_thr = max(0.002, self.throttle)
                if break_thr > 0.018 and abs(self.slope_sin) < 0.03:
                    # 曾触发升挡途中被刹停、实车仍处于 2 挡：高油门破冰时自动识别并切回 2 挡状态
                    self.in_high_gear = True
                    self.upshift_phase = "IDLE"
                    self.cut_timer = 0.22
                    self.throttle = max(0.014, break_thr * 0.60)
                else:
                    if not self.break_thr_calibrated and abs(self.slope_sin) < 0.03 and break_thr >= 0.0038:
                        self.break_thr_calibrated = True
                        self.calib_break_thr = break_thr
                        self.scene_thr_scale = clamp(break_thr / 0.0112, 0.48, 1.05)
                        logger.info("AUTO_CALIB break_thr=%.4f -> scene_thr_scale=%.2f", break_thr, self.scene_thr_scale)
                    if self.slope_sin > 0.04:
                        # 陡上坡破冰严禁降油或切零（防动力瞬间跌破保坡线后溜）
                        self.cut_timer = 0.0
                        self.throttle = break_thr
                    else:
                        self.cut_timer = lerp(self.scene_thr_scale, 0.50, 0.90, BREAKAWAY_CUT_SEC, 0.22)
                        self.throttle = min(ROLLING_RESUME_THR, max(0.0020, break_thr * 0.52))
                        self.slope_boost = self.stall_sec = 0.0

        # 1->2 挡咬合判定（Unity 升入 2 挡后减速至 0 仍保持 2 挡，仅真撞 4.78 墙时才回落）
        if not self.in_high_gear:
            # 严禁仅凭坡顶颠簸 raw_acc>1.2 在 v<5.0 时误判已进 2 挡而过早截断 RAMP
            caught_ramp = self.upshift_phase == "RAMP" and (
                (self.throttle >= 0.72 and speed >= 5.15)
                or (self.throttle >= 0.15 and speed >= 5.02)
            )
            caught_wait = self.upshift_phase == "WAIT" and (
                speed >= 5.15
                or (self.upshift_timer >= 0.20 and (speed >= 4.95 or (speed >= 4.86 and self.raw_acc > 0.8)))
            )
            caught_probe = self.upshift_phase == "PROBE" and speed >= 4.95
            if speed >= 5.60 or caught_ramp or caught_wait or caught_probe:
                from_probe = self.upshift_phase == "PROBE"
                self.in_high_gear = True
                self.high_gear_wall_sec = self.upshift_timer = 0.0
                self.upshift_retries = 0
                self.upshift_phase = "IDLE"
                self.shift_log_budget = 10
                if from_probe and self.raw_acc < 2.0:
                    self.throttle = max(POST_SHIFT_RESUME_THR, self.throttle)
                else:
                    self.cut_timer = SHIFT_CUT_SEC
                    self.throttle = POST_SHIFT_RESUME_THR
        elif 4.70 <= speed <= 4.92 and self.throttle >= 0.07 and self.meas_acc <= 0.10:
            self.high_gear_wall_sec += dt
            if self.high_gear_wall_sec >= 0.40:
                self.in_high_gear = False
                self.high_gear_wall_sec = self.upshift_timer = 0.0
                self.upshift_phase = "IDLE"
        else:
            self.high_gear_wall_sec = 0.0

        if not self.in_high_gear and 4.72 <= speed <= 5.05 and self.raw_acc <= 0.15:
            self.at_1st_top_sec += dt
        elif speed < 4.40:
            self.at_1st_top_sec = 0.0
        return dt


pedal = VehicleState()
park_ctrl = ParkingController()
blackbox = AnomalyBlackBox()


# ==================== 感知与几何基础工具 ====================

def is_overhead_gantry(obs, tl_positions: list[tuple[float, float]]) -> bool:
    """过滤路口龙门架/信号灯架等高空静态体（实测 height≈10.6m，避免误判为地面障碍急刹）。"""
    if obs.type != ObstacleType.STATIC:
        return False
    if obs.height >= 4.5:
        return True
    if obs.height >= 3.2 and min(obs.width, obs.length) <= 1.5:
        return any(math.hypot(obs.pos_x - tx, obs.pos_y - ty) < 3.0 for tx, ty in tl_positions)
    return False


def collect_tl_positions(msg: SimCarMsg) -> list[tuple[float, float]]:
    return [
        (tl.position.x, tl.position.y)
        for grp in msg.traffic_light_groups
        for tl in grp.traffic_lights
    ]


def estimate_obstacle_velocities(obstacles: list, dt: float) -> list[tuple[float, float, float]]:
    """位置最近邻跨帧匹配 + 朝向投影估算真实世界速度（兼顾首帧无延迟与跨车 ID 复用）。"""
    prev, used, next_tracks, results = pedal.obs_tracks, set(), [], []
    dt_safe = max(dt, 0.025)
    max_match = max(1.6, 28.0 * dt_safe)
    for obs in obstacles:
        if obs.type in NON_COLLISION_TYPES:
            results.append((0.0, 0.0, 0.0))
            continue
        oy = -math.radians(obs.ori_z)
        ovx = obs.vel_x * math.cos(oy) - obs.vel_y * math.sin(oy)
        ovy = obs.vel_x * math.sin(oy) + obs.vel_y * math.cos(oy)
        raw_spd = math.hypot(ovx, ovy)
        best_j, best_d = -1, max_match
        for j, (ptyp, px, py, _, _) in enumerate(prev):
            if j not in used and ptyp == obs.type:
                d = math.hypot(obs.pos_x - px, obs.pos_y - py)
                if d < best_d:
                    best_d, best_j = d, j
        if best_j >= 0:
            used.add(best_j)
            _, px, py, pvx, pvy = prev[best_j]
            dvx, dvy = (obs.pos_x - px) / dt_safe, (obs.pos_y - py) / dt_safe
            vx = 0.55 * pvx + 0.45 * dvx
            vy = 0.55 * pvy + 0.45 * dvy
            if raw_spd > 0.3 and (dvx * ovx + dvy * ovy) > 0.0 and math.hypot(vx, vy) < 0.85 * raw_spd:
                vx, vy = 0.45 * vx + 0.55 * ovx, 0.45 * vy + 0.55 * ovy
        else:
            vx, vy = ovx, ovy
        spd = math.hypot(vx, vy)
        next_tracks.append((obs.type, obs.pos_x, obs.pos_y, vx, vy))
        results.append((vx, vy, spd))
    pedal.obs_tracks = next_tracks
    return results


def pitch_sin_from_ori_y(ori_y_deg: float) -> float:
    """将 Unity ori_y（平地约 -359.8°=+0.2°）转为瞬时坡度 sin(theta)。"""
    pitch_deg = (((ori_y_deg + 180.0) % 360.0) - 180.0) - 0.2
    return 0.0 if abs(pitch_deg) < 1.2 else clamp(math.sin(math.radians(pitch_deg)), -0.40, 0.40)


def point_at_arc_dist(path: list[Vector3], dist_m: float) -> Vector3 | None:
    if not path:
        return None
    if dist_m <= 0.0 or len(path) == 1:
        return path[0]
    acc = 0.0
    for i in range(1, len(path)):
        seg = dist2d(path[i], path[i - 1])
        if acc + seg >= dist_m:
            r = clamp((dist_m - acc) / max(seg, 1e-4), 0.0, 1.0)
            a, b = path[i - 1], path[i]
            return Vector3(a.x + r * (b.x - a.x), a.y + r * (b.y - a.y), a.z + r * (b.z - a.z))
        acc += seg
    return path[-1]


def path_heading(path: list[Vector3], fallback_yaw: float) -> float:
    if len(path) < 2:
        return fallback_yaw
    p_fwd = point_at_arc_dist(path, 4.0) or path[-1]
    return math.atan2(p_fwd.y - path[0].y, p_fwd.x - path[0].x) if dist2d(p_fwd, path[0]) >= 0.5 else fallback_yaw


def ensure_road_bboxes(static_data: SceneStaticData | None) -> list[tuple[float, float, float, float]]:
    """按局缓存每条道路精确 AABB，消除大图逐帧全量扫描上万车道点导致的 20+ ms 抖动。"""
    if static_data is None or not static_data.roads:
        return []
    sid = id(static_data)
    if pedal.road_bboxes_id == sid and len(pedal.road_bboxes) == len(static_data.roads):
        return pedal.road_bboxes
    boxes: list[tuple[float, float, float, float]] = []
    for r in static_data.roads:
        xs = [r.begin_pos.x, r.end_pos.x]
        ys = [r.begin_pos.y, r.end_pos.y]
        for lane in r.lanes:
            for pt in lane.path_points:
                xs.append(pt.x)
                ys.append(pt.y)
        boxes.append((min(xs), max(xs), min(ys), max(ys)))
    pedal.road_bboxes_id = sid
    pedal.road_bboxes = boxes
    return boxes


def find_nearest_idx(pos: Vector3, yaw: float, pts: list[Vector3], hint: int | None = None) -> int:
    """检索与自车最近且大体同向的点索引；优先局部滑窗 (O(1))，偏离或传送自动退回全量扫描。"""
    n = len(pts)
    if n <= 1:
        return 0
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    def scan_range(lo: int, hi: int) -> tuple[int, float]:
        bi, bs = lo, float("inf")
        for i in range(lo, hi):
            j = i + 1 if i + 1 < n else n - 1
            k = j - 1 if j > 0 else 0
            tx, ty = pts[j].x - pts[k].x, pts[j].y - pts[k].y
            tn = math.hypot(tx, ty)
            pen = 20.0 if (tn > 1e-3 and (tx * cos_y + ty * sin_y) / tn < -0.2) else 0.0
            score = dist2d(pts[i], pos) + pen
            if score < bs:
                bs, bi = score, i
        return bi, bs

    if hint is not None and 0 <= hint < n and n > 200:
        bi, bs = scan_range(max(0, hint - 20), min(n, hint + 150))
        if bs < 12.0:
            return bi
    bi, _ = scan_range(0, n)
    return bi


def build_lookahead_path(
    pos: Vector3, yaw: float, trajectory: list[Vector3], static_route: list[Vector3],
    end_point: Vector3 | None, route_hint: int | None = None,
) -> tuple[list[Vector3], int]:
    """拼接实时 trajectory 与 static_route，提供 60 m 连续前瞻。"""
    if not trajectory:
        return [], 0
    idx_near = find_nearest_idx(pos, yaw, trajectory)
    path = list(trajectory[idx_near:])
    arc_len = sum(dist2d(path[i], path[i - 1]) for i in range(1, len(path)))
    if arc_len < CURVE_LOOKAHEAD_M and len(static_route) >= 2 and len(path) >= 2:
        tail = path[-1]
        if end_point is not None and dist2d(tail, end_point) < 2.5:
            return path, idx_near
        tx, ty = tail.x - path[-2].x, tail.y - path[-2].y
        tn = math.hypot(tx, ty)
        if tn > 1e-3:
            tx, ty = tx / tn, ty / tn
            n_sr = len(static_route)

            def match_tail(lo: int, hi: int) -> int:
                bri, bd = -1, 3.5
                for i in range(lo, hi):
                    d = dist2d(static_route[i], tail)
                    if d < bd:
                        rx, ry = static_route[i + 1].x - static_route[i].x, static_route[i + 1].y - static_route[i].y
                        rn = math.hypot(rx, ry)
                        if rn > 1e-3 and (rx * tx + ry * ty) / rn > 0.5:
                            bd, bri = d, i
                return bri

            best_ri = -1
            if route_hint is not None and 0 <= route_hint < n_sr and n_sr > 200:
                best_ri = match_tail(max(0, route_hint - 10), min(n_sr - 1, route_hint + 120))
            if best_ri < 0:
                best_ri = match_tail(0, n_sr - 1)
            if best_ri >= 0:
                prev = tail
                for pt in static_route[best_ri + 1 :]:
                    step = dist2d(pt, prev)
                    if step < 0.2:
                        continue
                    path.append(pt)
                    arc_len += step
                    prev = pt
                    if (end_point is not None and dist2d(pt, end_point) < 1.8) or arc_len >= CURVE_LOOKAHEAD_M + 6.0:
                        break
    return path, idx_near


def calc_road_slope(path: list[Vector3]) -> float:
    """利用前瞻路径 3 m / 10 m 高程差 dz/ds 估算坡度 sin(theta)。"""
    if len(path) < 2:
        return 0.0
    p0 = path[0]
    p_near = point_at_arc_dist(path, 3.0) or path[-1]
    p_far = point_at_arc_dist(path, 10.0)

    def seg_sin(a: Vector3, b: Vector3) -> float | None:
        ds = math.sqrt((b.x - a.x) ** 2 + (b.y - a.y) ** 2 + (b.z - a.z) ** 2)
        return None if ds < 1.0 else clamp((b.z - a.z) / ds, -0.40, 0.40)

    s1 = seg_sin(p0, p_near)
    s2 = seg_sin(p_near, p_far) if p_far is not None else None
    if s1 is not None and s2 is not None:
        return 0.65 * s1 + 0.35 * s2
    return s1 if s1 is not None else (s2 or 0.0)


def calc_curve_speed_limit(path: list[Vector3], max_speed: float) -> tuple[float, float]:
    """相位不变滑窗弦长曲率前瞻限速（前后各 2.5 m 弦窗），消除降采样混叠跳变与急切口满舵搓胎。"""
    if len(path) < 3:
        return max_speed, 0.0
    pts: list[Vector3] = [path[0]]
    arc_s: list[float] = [0.0]
    for pt in path[1:]:
        step = dist2d(pt, pts[-1])
        if step < 0.15:
            continue
        pts.append(pt)
        arc_s.append(arc_s[-1] + step)
        if arc_s[-1] >= CURVE_LOOKAHEAD_M + 8.0:
            break
    n = len(pts)
    if n < 3 or arc_s[-1] < 2.4:
        return max_speed, 0.0

    def interp_at(target_s: float, hint: int) -> tuple[Vector3, int]:
        j = hint
        while j + 1 < n and arc_s[j + 1] < target_s:
            j += 1
        while j > 0 and arc_s[j] > target_s:
            j -= 1
        if j + 1 >= n:
            return pts[-1], n - 1
        ds = arc_s[j + 1] - arc_s[j]
        r = clamp((target_s - arc_s[j]) / max(ds, 1e-4), 0.0, 1.0)
        a, b = pts[j], pts[j + 1]
        return Vector3(a.x + r * (b.x - a.x), a.y + r * (b.y - a.y), a.z + r * (b.z - a.z)), j

    v_allow, near_signed_k, near_max = max_speed, 0.0, 0.0
    local_signed_k, local_max = 0.0, 0.0
    lo_hint = hi_hint = 0
    s_tot = arc_s[-1]
    for i in range(1, n - 1):
        s_mid = arc_s[i]
        if s_mid > CURVE_LOOKAHEAD_M:
            break
        if s_mid < 2.5 or s_tot - s_mid < 2.5:
            continue
        p1, lo_hint = interp_at(s_mid - 2.5, lo_hint)
        p2 = pts[i]
        p3, hi_hint = interp_at(s_mid + 2.5, hi_hint)
        v1x, v1y, v2x, v2y = p2.x - p1.x, p2.y - p1.y, p3.x - p2.x, p3.y - p2.y
        a, b, c = math.hypot(v1x, v1y), math.hypot(v2x, v2y), math.hypot(p3.x - p1.x, p3.y - p1.y)
        if min(a, b, c) < 0.4:
            continue
        signed_k = (2.0 * (v1x * v2y - v1y * v2x)) / (a * b * c)
        d_yaw = wrap_pi(math.atan2(v2y, v2x) - math.atan2(v1y, v1x))
        k_eff = max(abs(signed_k), abs(d_yaw) / max(0.5 * (a + b), 0.5))
        if s_mid <= 8.0 and k_eff > near_max:
            near_max = k_eff
            near_signed_k = math.copysign(k_eff, signed_k if abs(signed_k) > 1e-4 else d_yaw)
        if s_mid <= 4.0 and k_eff > local_max:
            local_max = k_eff
            local_signed_k = math.copysign(k_eff, signed_k if abs(signed_k) > 1e-4 else d_yaw)
        if k_eff > 0.008:
            if k_eff > 0.24:
                a_lat, a_dec, margin = CURVE_KINK_A_LAT, 0.85, 7.5
            elif k_eff > 0.15:
                a_lat, a_dec, margin = 3.65, 1.25, 2.6
            else:
                a_lat, a_dec, margin = CURVE_A_LAT_MAX, 1.28, 2.0
            v_c = max(CURVE_MIN_SPEED, math.sqrt(a_lat / k_eff))
            v_allow = min(v_allow, math.sqrt(v_c * v_c + 2.0 * a_dec * max(0.0, s_mid - margin)))
    # 常规弯道保持连续平滑的 8 m 曲率前瞻；仅在 4~8 m 外出现 R<4.2 m 极急折角时限幅防过早切内角
    if abs(near_signed_k) <= 0.24:
        steer_k = near_signed_k
    elif abs(local_signed_k) > 0.16:
        steer_k = local_signed_k
    else:
        steer_k = clamp(near_signed_k, -0.16, 0.16)
    return v_allow, steer_k


# ==================== 横向循迹与多车道左侧超车 ====================

def calc_steering_lateral(
    pos: Vector3, yaw: float, speed: float, trajectory: list[Vector3],
    idx_near: int, near_kappa: float, dt: float, lat_shift: float = 0.0,
) -> tuple[float, float]:
    """累计弧长 Pure Pursuit + 曲率前馈 + CTE 回正（直道高速变道自动限侧向加速度）。"""
    if not trajectory:
        return 0.0, 0.0
    n, p0 = len(trajectory), trajectory[idx_near]
    p_tan = trajectory[min(idx_near + 1, n - 1)]
    for pt in trajectory[idx_near + 1 :]:
        if dist2d(pt, p0) >= 1.5:
            p_tan = pt
            break
    if dist2d(p_tan, p0) >= 0.2:
        path_yaw = math.atan2(p_tan.y - p0.y, p_tan.x - p0.x)
    elif idx_near > 0:
        path_yaw = math.atan2(p0.y - trajectory[idx_near - 1].y, p0.x - trajectory[idx_near - 1].x)
    else:
        path_yaw = yaw

    cos_p, sin_p = math.cos(path_yaw), math.sin(path_yaw)
    cte_raw = -(pos.x - p0.x) * sin_p + (pos.y - p0.y) * cos_p
    cte_ctrl = cte_raw - lat_shift
    abs_v = abs(speed)

    is_straight = abs(near_kappa) < 0.025
    heading_err = abs(wrap_pi(yaw - path_yaw))
    is_lc = is_straight and heading_err < 0.35 and (abs(lat_shift) > 0.25 or pedal.ot_active)
    if is_lc:
        # 低速紧距归队(v<4.2)收紧前瞻至 2.5 m 敏捷入道；中高速保持 0.72*v 稳健防超调压线
        min_lh = 2.5 if (abs(lat_shift) <= 0.05 and pedal.ot_active and abs_v < 4.2) else 3.8
        lookahead = clamp(0.72 * abs_v, min_lh, 10.5)
    else:
        min_lh_k = lerp(abs(near_kappa), 0.10, 0.22, 1.95, 1.60) if abs_v < 3.2 else 1.95
        lookahead = clamp((1.65 + 0.68 * abs_v) * lerp(abs(near_kappa), 0.04, 0.25, 1.0, 0.56), min_lh_k, 12.5)

    # 沿路径累计弧长取平移后的前瞻点（兼顾 180°/360° 弯道与跨多车道变道）
    sx, sy = -lat_shift * sin_p, lat_shift * cos_p
    prev_raw, prev_pt = p0, Vector3(p0.x + sx, p0.y + sy, p0.z)
    prev_s = cur_s = (p0.x - pos.x) * cos_p + (p0.y - pos.y) * sin_p
    target_pos = Vector3(trajectory[-1].x + sx, trajectory[-1].y + sy, trajectory[-1].z)
    found = False
    for raw_pt in trajectory[idx_near + 1 :]:
        seg = dist2d(raw_pt, prev_raw)
        cur_s = prev_s + seg
        sh_pt = Vector3(raw_pt.x + sx, raw_pt.y + sy, raw_pt.z)
        if cur_s >= lookahead and seg > 1e-4:
            r = clamp((lookahead - prev_s) / seg, 0.0, 1.0)
            target_pos = Vector3(
                prev_pt.x + r * (sh_pt.x - prev_pt.x),
                prev_pt.y + r * (sh_pt.y - prev_pt.y),
                prev_pt.z + r * (sh_pt.z - prev_pt.z),
            )
            found = True
            break
        prev_raw, prev_pt, prev_s = raw_pt, sh_pt, cur_s
    if not found and cur_s < lookahead and is_straight and (abs(lat_shift) > 0.05 or abs(cte_ctrl) > 0.6 or pedal.ot_active):
        extra = lookahead - prev_s
        target_pos = Vector3(prev_pt.x + extra * cos_p, prev_pt.y + extra * sin_p, prev_pt.z)

    alpha = wrap_pi((target_pos - pos).yaw_rad() - yaw)
    kappa_pp = 2.0 * math.sin(alpha) / max(1.2, dist2d(target_pos, pos))
    cte_w = lerp(abs(cte_ctrl), 0.8, 2.2, 1.0, 0.0) if is_lc else 1.0
    # 补偿 Unity 高速转向衰减：中高速变道给予足够回正舵量；常规弯与急弯连续平滑过渡，杜绝阶跃抖动
    steer_gain = STEER_CURV_GAIN * (1.0 + 0.14 * max(0.0, abs_v - 4.5)) if is_lc else STEER_CURV_GAIN
    k_ff = clamp(near_kappa, -0.18, 0.18)
    cte_boost = lerp(abs(near_kappa), 0.10, 0.22, 1.0, 1.32) if not is_lc else 1.0
    cte_denom = max(lerp(abs(near_kappa), 0.10, 0.22, 2.2, 1.8), 0.58 * abs_v)
    raw_steer = (
        -kappa_pp * steer_gain
        - 0.18 * k_ff * STEER_CURV_GAIN
        + cte_w * (STEER_CTE_GAIN * cte_boost) * math.atan2(cte_ctrl, cte_denom)
    )
    if is_lc or (is_straight and abs_v > 5.0 and heading_err < 0.25):
        # 低速起步并线适度限舵防搓胎，同时保留足够转弯能力供近距静车绕行脱困
        low_cap = 0.48 if (abs(lat_shift) > 0.25 and abs_v < 3.5) else 0.65
        max_steer_v = clamp(2.45 / max(abs_v, 1.0), 0.17, low_cap)
    else:
        max_steer_v = 1.0
    max_delta = lerp(abs_v, 2.5, 8.5, 3.2, 1.8) * dt
    pedal.steer = clamp(clamp(raw_steer, -max_steer_v, max_steer_v), pedal.steer - max_delta, pedal.steer + max_delta)
    return pedal.steer, cte_raw


def calc_lane_edge_guard_shift(
    pos: Vector3, yaw: float, path: list[Vector3],
    static_data: SceneStaticData | None, dt: float, enabled: bool,
) -> float:
    """多点前瞻(0/6/12/18 m)车道内边沿线居中守护：提前将车身拉向本车道几何中心，彻底防弯中擦道路边沿线。"""
    des = 0.0
    pedal.min_hard_border_m = 99.0
    if static_data is not None and static_data.roads and path:
        samples: list[tuple[Vector3, float, bool]] = []
        acc = 0.0
        prev = path[0]
        targets = (0.0, 6.0, 12.0, 18.0) if enabled else (0.0,)
        ti = 0
        for k, pt in enumerate(path):
            if k > 0:
                acc += dist2d(pt, prev)
                prev = pt
            while ti < len(targets) and acc >= targets[ti]:
                p_nxt = path[min(len(path) - 1, k + 2)]
                pyaw = math.atan2(p_nxt.y - pt.y, p_nxt.x - pt.x) if dist2d(p_nxt, pt) > 0.2 else yaw
                samples.append((pt, pyaw, ti == 0))
                ti += 1
            if ti >= len(targets):
                break

        bboxes = ensure_road_bboxes(static_data)
        hard_types = (LineType.SIDE_LINE, LineType.SOLID_LINE, LineType.MIDDLE_LINE)
        best_pos = best_neg = 0.0
        for sp, pyaw, is_ego_pt in samples:
            cos_p, sin_p = math.cos(pyaw), math.sin(pyaw)
            best_lane, best_d = None, 2.4
            for r_i, road in enumerate(static_data.roads):
                if r_i < len(bboxes):
                    x0, x1, y0, y1 = bboxes[r_i]
                    if sp.x < x0 - 4.0 or sp.x > x1 + 4.0 or sp.y < y0 - 4.0 or sp.y > y1 + 4.0:
                        continue
                for lane in road.lanes:
                    pts = lane.path_points
                    if len(pts) < 2:
                        continue
                    for k, pt in enumerate(pts):
                        d = math.hypot(pt.x - sp.x, pt.y - sp.y)
                        if d < best_d:
                            p_a = pts[max(0, k - 1)]
                            p_b = pts[min(len(pts) - 1, k + 1)]
                            ldx, ldy = p_b.x - p_a.x, p_b.y - p_a.y
                            llen = math.hypot(ldx, ldy)
                            if llen > 0.2 and (ldx * cos_p + ldy * sin_p) / llen > 0.70:
                                best_d, best_lane = d, lane
            if best_lane is None:
                continue

            def border_dist(qx: float, qy: float, b_pts) -> float:
                md = 99.0
                for a, b in zip(b_pts, b_pts[1:]):
                    if (abs(a.x - qx) > 8.0 and abs(b.x - qx) > 8.0) or (abs(a.y - qy) > 8.0 and abs(b.y - qy) > 8.0):
                        continue
                    dx, dy = b.x - a.x, b.y - a.y
                    l2 = dx * dx + dy * dy
                    t = clamp(((qx - a.x) * dx + (qy - a.y) * dy) / max(l2, 1e-6), 0.0, 1.0)
                    dd = math.hypot(qx - (a.x + t * dx), qy - (a.y + t * dy))
                    if dd < md:
                        md = dd
                return md

            if is_ego_pt:
                # 同步计算实车当前外沿到硬边沿线的近似净距供黑匣子监测（零额外扫描开销）
                if best_lane.right_border.type in hard_types:
                    pedal.min_hard_border_m = min(pedal.min_hard_border_m, border_dist(pos.x, pos.y, best_lane.right_border.path_points) - 1.09)
                if best_lane.left_border.type in hard_types:
                    pedal.min_hard_border_m = min(pedal.min_hard_border_m, border_dist(pos.x, pos.y, best_lane.left_border.path_points) - 1.09)
            if not enabled:
                continue
            d_l = border_dist(sp.x, sp.y, best_lane.left_border.path_points)
            d_r = border_dist(sp.x, sp.y, best_lane.right_border.path_points)
            if 3.45 <= d_l + d_r <= 5.6:
                if best_lane.right_border.type in (LineType.SIDE_LINE, LineType.SOLID_LINE) and d_r < 1.95 and d_l >= 2.00:
                    best_pos = max(best_pos, clamp(0.5 * (d_l - d_r) + 0.06, 0.0, min(0.42, d_l - 1.82)))
                elif best_lane.left_border.type in hard_types and d_l < 1.95 and d_r >= 2.00:
                    best_neg = max(best_neg, clamp(0.5 * (d_r - d_l) + 0.06, 0.0, min(0.42, d_r - 1.82)))
        if enabled:
            des = best_pos if best_pos >= best_neg else -best_neg
    pedal.edge_lat_shift = clamp(des, pedal.edge_lat_shift - 0.85 * dt, pedal.edge_lat_shift + 1.25 * dt)
    return pedal.edge_lat_shift


def get_overtake_lanes(ref_pt: Vector3, ref_yaw: float, static_data: SceneStaticData | None) -> tuple[list[float], int]:
    """双向扫描原路线车道左/右侧所有仅跨 DASH_LINE 可达的同向车道偏移（右负左正），返回 (offsets, base_idx)。"""
    if static_data is None or not static_data.roads:
        return [0.0], 0
    best_road = best_lane = None
    best_d = 4.5
    bboxes = ensure_road_bboxes(static_data)
    rx0, ry0 = ref_pt.x, ref_pt.y
    for r_i, road in enumerate(static_data.roads):
        if r_i < len(bboxes):
            x0, x1, y0, y1 = bboxes[r_i]
            if rx0 < x0 - 5.0 or rx0 > x1 + 5.0 or ry0 < y0 - 5.0 or ry0 > y1 + 5.0:
                continue
        for lane in road.lanes:
            for pt in lane.path_points:
                d = math.hypot(pt.x - rx0, pt.y - ry0)
                if d < best_d:
                    best_d, best_road, best_lane = d, road, lane
    if best_road is None or best_lane is None:
        return [0.0], 0
    if len(best_road.stop_line) >= 2:
        mx = sum(p.x for p in best_road.stop_line) / len(best_road.stop_line)
        my = sum(p.y for p in best_road.stop_line) / len(best_road.stop_line)
        # 仅在前方确实存在道路末端入口停止线时禁超，不因路口出口道首端停止线(BEG)误禁超车
        is_entry_sl = math.hypot(mx - best_road.end_pos.x, my - best_road.end_pos.y) < math.hypot(mx - best_road.begin_pos.x, my - best_road.begin_pos.y)
        if is_entry_sl and math.hypot(mx - ref_pt.x, my - ref_pt.y) < 55.0:
            return [0.0], 0
    if len(best_road.successor_ids) >= 2 and math.hypot(best_road.end_pos.x - ref_pt.x, best_road.end_pos.y - ref_pt.y) < 48.0:
        return [0.0], 0

    lanes_by_id = {l.id: l for l in best_road.lanes}
    sin_y, cos_y = math.sin(ref_yaw), math.cos(ref_yaw)

    # 向左扫描（正偏移）
    left_offs, cur, visited = [], best_lane, {best_lane.id}
    prev_off = 0.0
    while cur.left_border.type == LineType.DASH_LINE:
        lid = cur.left_lane_id
        if not lid or lid == "-1" or lid in visited or lid not in lanes_by_id:
            break
        nxt = lanes_by_id[lid]
        visited.add(lid)
        bp = min(nxt.path_points, key=lambda p: math.hypot(p.x - ref_pt.x, p.y - ref_pt.y))
        off = -(bp.x - ref_pt.x) * sin_y + (bp.y - ref_pt.y) * cos_y
        if prev_off + 2.0 < off < prev_off + 5.5:
            # 紧邻双黄中线(MIDDLE_LINE)的最左快车道向内缩 0.35 m 安全余量，绝不压黄线
            if nxt.left_border.type == LineType.MIDDLE_LINE:
                off -= 0.35
            left_offs.append(off)
            prev_off = off
            cur = nxt
        else:
            break

    # 向右扫描（负偏移，供最左/左侧车道被死堵时的安全右侧绕行）
    right_offs, cur = [], best_lane
    prev_off = 0.0
    while cur.right_border.type == LineType.DASH_LINE:
        rid = cur.right_lane_id
        if not rid or rid == "-1" or rid in visited or rid not in lanes_by_id:
            break
        nxt = lanes_by_id[rid]
        visited.add(rid)
        bp = min(nxt.path_points, key=lambda p: math.hypot(p.x - ref_pt.x, p.y - ref_pt.y))
        off = -(bp.x - ref_pt.x) * sin_y + (bp.y - ref_pt.y) * cos_y
        if prev_off - 5.5 < off < prev_off - 2.0:
            # 紧邻路缘/实线的最右车道向内缩 0.35 m 安全余量，绝不压边沿线
            if nxt.right_border.type in (LineType.SIDE_LINE, LineType.SOLID_LINE):
                off += 0.35
            right_offs.append(off)
            prev_off = off
            cur = nxt
        else:
            break

    right_offs.reverse()
    offsets = right_offs + [0.0] + left_offs
    return offsets, len(right_offs)


def plan_overtake(
    msg: SimCarMsg, pos: Vector3, yaw: float, route_path: list[Vector3],
    obs_vels: list[tuple[float, float, float]], static_data: SceneStaticData | None,
    route_kappa: float, dt: float, near_tl: bool = False,
) -> tuple[float, float, float]:
    """左优先 + 死堵右侧绕行多车道超车：pedal.ot_lane_k 为相对原路线车道的有符号索引（0=原道, +左, -右）。"""
    pedal.ot_hold_timer = max(0.0, pedal.ot_hold_timer - dt)
    sub_name = msg.scene_status.sub_scene_name or ""

    def idle_exit() -> tuple[float, float, float]:
        pedal.ot_lane_k = 0
        pedal.ot_active = False
        return 0.0, TARGET_SPEED, 0.0

    forbid = any(k in sub_name for k in OVERTAKE_FORBID_KEYWORDS)
    if not route_path or near_tl or abs(route_kappa) > 0.025 or forbid:
        return idle_exit()

    ref_pt = route_path[0]
    ref_yaw = path_heading(route_path, yaw)
    cos_r, sin_r = math.cos(ref_yaw), math.sin(ref_yaw)

    lane_offsets, base_idx = get_overtake_lanes(ref_pt, ref_yaw, static_data)
    max_k = len(lane_offsets) - 1
    if max_k <= 0:
        return idle_exit()

    cur_idx = int(clamp(base_idx + pedal.ot_lane_k, 0, max_k))
    pedal.ot_lane_k = cur_idx - base_idx
    ego_lat = -(pos.x - ref_pt.x) * sin_r + (pos.y - ref_pt.y) * cos_r
    v_abs = abs(msg.main_vehicle.speed)

    ep = msg.scene_status.end_point
    dist_to_end = ((ep.x - pos.x) * cos_r + (ep.y - pos.y) * sin_r) if ep is not None else 999.0
    cruise_lim = min(TARGET_SPEED, pedal.active_limit_mps)

    # 收集同向车辆在固定 route 坐标系下的 (lon_rel_ego, lat_to_route, spd)
    cars: list[tuple[float, float, float]] = []
    for idx, obs in enumerate(msg.obstacles):
        if obs.type in NON_COLLISION_TYPES or obs.type == ObstacleType.STATIC:
            continue
        lon = (obs.pos_x - pos.x) * cos_r + (obs.pos_y - pos.y) * sin_r
        if -18.0 <= lon <= 75.0:
            lat_r = -(obs.pos_x - ref_pt.x) * sin_r + (obs.pos_y - ref_pt.y) * cos_r
            spd = obs_vels[idx][2] if idx < len(obs_vels) else 0.0
            cars.append((lon, lat_r, spd if pedal.frame_idx >= 4 else max(spd, 4.0)))

    def lane_cars(k: int) -> list[tuple[float, float, float]]:
        return [c for c in cars if abs(c[1] - lane_offsets[k]) < 1.85]

    def lane_clear(k: int, back: float, front: float, allow_stat_side: bool = False) -> bool:
        for lon, _, spd in lane_cars(k):
            # 被前静车堵停低速脱困时，旁侧静止车若中心已不超前(+0.5 m 以内)，前移切道天然越过且 4 角净距 >0.5 m
            lo = 0.55 if (allow_stat_side and spd < 0.5) else -back
            if lo <= lon <= front:
                return False
        return True

    def front_info(k: int) -> tuple[float, float]:
        # 仅统计中心超前 >1.2 m 的真正前方车辆，避免把并排静止旁车(lon≈+0.2 m)误判为前方堵死
        slow = [(lon, spd) for lon, _, spd in lane_cars(k) if lon > 1.2 and (spd < cruise_lim - 1.8 or lon < 18.0)]
        if not slow:
            return 999.0, cruise_lim
        return min(slow, key=lambda x: x[0])

    cur_front, cur_front_spd = front_info(cur_idx)
    # 静止起步阶段仅在未被近距停放车死堵时暂缓变道；一旦前方 18 m 内有静车则允许低速直接绕行脱困
    if cur_idx == base_idx and v_abs < 1.5 and not pedal.ot_active and not (cur_front < 18.0 and cur_front_spd < 0.8):
        return 0.0, TARGET_SPEED, ego_lat

    def return_toward_base(near_end_flag: bool) -> int:
        if cur_idx == base_idx:
            return cur_idx
        step = -1 if cur_idx > base_idx else 1
        # 从左道常规向右归队时，若当前车道仍有移动慢车在旁且并非死堵，严禁右侧超慢车
        if step < 0 and any(-2.0 <= lon <= 26.0 and spd < cruise_lim - 1.0 for lon, _, spd in lane_cars(cur_idx)):
            return cur_idx
        back = 4.0 if near_end_flag else OVERTAKE_PASS_CLEAR
        front = min(max(12.0, dist_to_end - 2.0), 42.0) if near_end_flag else (OVERTAKE_LOOK_DIST + 12.0)
        best = cur_idx
        j = cur_idx + step
        while (j >= base_idx if step < 0 else j <= base_idx):
            if lane_clear(j, back, front):
                best = j
                j += step
            else:
                break
        return best

    dist_lanes = abs(cur_idx - base_idx)
    near_end = dist_to_end <= max(OVERTAKE_END_MARGIN, dist_lanes * 16.0 + 10.0)
    aligned_in_lane = abs(ego_lat - lane_offsets[cur_idx]) < 1.6
    # 低速/停稳脱困时适当收紧变道前后净空门限，保证停在交错静止车阵中也能安全切出
    stat_escape = v_abs < 2.5 and cur_front < 15.0 and cur_front_spd < 0.8
    merge_back = 5.5 if v_abs < 1.5 else 7.0
    merge_front = 8.0 if v_abs < 1.5 else 10.0

    def lane_better(j: int, extra_d: float) -> bool:
        fj_d, fj_v = front_info(j)
        # 相邻车道更空旷，或本道遇静/蠕行车(<2.5 m/s)而邻道车流畅行(快 >=3.5 m/s 且前距 >8 m)均视为更优
        return fj_d > max(cur_front + extra_d, 20.0) or (
            cur_front_spd < 2.5 and fj_v >= cur_front_spd + 3.5 and fj_d > 8.0
        )

    has_better_left = any(lane_better(j, 6.0) for j in range(cur_idx + 1, max_k + 1))
    has_better_right = any(lane_better(j, 8.0) for j in range(0, cur_idx))
    # 左侧无更优通道且本道受阻（遇静车提前至 44 m 避让，防高速贴近追尾）-> 允许向右安全绕行
    dead_dist = 44.0 if cur_front_spd < 2.5 else 28.0
    left_dead_blocked = (
        not has_better_left
        and cur_idx > 0
        and cur_front <= dead_dist
        and (cur_front_spd < 3.0 or cur_idx == max_k or v_abs < 2.5)
    )

    new_idx = cur_idx
    # 规则 1：临近终点优先安全归回原路线车道(base_idx)
    if cur_idx != base_idx and near_end:
        ret = return_toward_base(near_end_flag=True)
        if ret != cur_idx:
            new_idx, pedal.ot_hold_timer = ret, 0.25
        elif left_dead_blocked and cur_idx > base_idx and lane_clear(cur_idx - 1, merge_back, merge_front, stat_escape):
            new_idx, pedal.ot_hold_timer = cur_idx - 1, 0.35
    # 规则 2（高速左侧优先）：本道遇慢车且左侧有更优虚线车道 -> 向左逐级超车
    elif cur_idx < max_k and aligned_in_lane and dist_to_end > (abs(cur_idx + 1 - base_idx) * 15.0 + 14.0) and cur_front <= OVERTAKE_LOOK_DIST and has_better_left:
        if lane_clear(cur_idx + 1, back=merge_back, front=merge_front, allow_stat_side=stat_escape):
            new_idx, pedal.ot_hold_timer = cur_idx + 1, 0.45
    # 规则 3（左侧死堵右侧绕行）：最左道或全部左道受阻且右侧虚线车道明显畅通 -> 向右切道绕行脱困
    elif left_dead_blocked and aligned_in_lane and dist_to_end > (abs(cur_idx - 1 - base_idx) * 15.0 + 12.0) and has_better_right:
        if lane_clear(cur_idx - 1, back=merge_back, front=merge_front, allow_stat_side=stat_escape):
            new_idx, pedal.ot_hold_timer = cur_idx - 1, 0.45
    # 规则 4：已偏离原道且回归方向车道前后彻底净空 -> 平滑归回原路线车道(base_idx)
    elif cur_idx != base_idx and pedal.ot_hold_timer <= 0.0:
        ret = return_toward_base(near_end_flag=False)
        if ret != cur_idx:
            new_idx, pedal.ot_hold_timer = ret, 0.25

    pedal.ot_lane_k = new_idx - base_idx
    target_off = lane_offsets[new_idx]
    off_from_base = abs(ego_lat)
    returning = (pedal.ot_lane_k == 0 and off_from_base > 0.25) or (
        pedal.ot_lane_k != 0 and abs(ego_lat - target_off) > 1.25 and abs(target_off) < off_from_base
    )
    ot_speed_cap = OVERTAKE_SPEED if (pedal.ot_lane_k != 0 or pedal.ot_active) else TARGET_SPEED
    # 向紧邻双黄线(max_k)或最右路缘(0)的外侧车道并线时控速 9.5 m/s，入道更稳绝不漂移压线
    entering_edge = (
        (new_idx == max_k and (target_off - ego_lat) > 0.6)
        or (new_idx == 0 and base_idx > 0 and (ego_lat - target_off) > 0.6)
    )
    if entering_edge:
        ot_speed_cap = min(ot_speed_cap, 9.5)
    if returning and off_from_base > 0.25:
        v_ret_lo = 1.8 if (dist_to_end < 16.0 and off_from_base < 5.0) else 3.2
        v_ret = clamp(max(0.8, dist_to_end - 3.0) / (off_from_base / 1.8 + 0.55), v_ret_lo, 6.2)
        ot_speed_cap = min(ot_speed_cap, v_ret)
    elif pedal.ot_lane_k != 0 and off_from_base > 0.5 and dist_to_end < 85.0:
        # 归队前瞻包络：临近终点若回归路径侧有前车并行，主动平顺减速过车后稳切回原道
        s_ret = max(11.0, off_from_base * 2.5 + 3.0)
        v_ret_entry = clamp(max(2.0, dist_to_end - 2.5) / (off_from_base / 2.2 + 0.45), 2.5, 6.2)
        v_env = math.sqrt(v_ret_entry * v_ret_entry + 2.0 * 2.05 * max(0.0, dist_to_end - s_ret))
        lo_j, hi_j = (base_idx, new_idx) if new_idx > base_idx else (new_idx + 1, base_idx + 1)
        side_front = [c for j in range(lo_j, hi_j) for c in lane_cars(j) if -4.0 <= c[0] <= min(dist_to_end, 42.0)]
        if side_front:
            max_lon = max(c[0] for c in side_front)
            max_spd = max(c[2] for c in side_front)
            if max_lon > 7.5:
                v_env = max(v_env, max_spd + 6.5)
            elif dist_to_end <= max(28.0, s_ret + 8.0):
                v_env = min(v_env, max(2.8, max_spd + 1.8))
        ot_speed_cap = min(ot_speed_cap, v_env)

    if pedal.ot_lane_k != 0:
        pedal.ot_active = True
    elif pedal.ot_active and abs(ego_lat) < 0.25 and abs(wrap_pi(yaw - ref_yaw)) < 0.05:
        pedal.ot_active = False

    return target_off, ot_speed_cap, ego_lat


# ==================== 路口信号灯、绿灯防堵与动态冲突礼让 ====================

def eval_intersection(
    msg: SimCarMsg, pos: Vector3, yaw: float, plan_path: list[Vector3],
    static_route: list[Vector3], obs_vels: list[tuple[float, float, float]],
    static_data: SceneStaticData | None, tl_positions: list[tuple[float, float]], dt: float,
    route_idx: int | None = None,
) -> tuple[float | None, int, str]:
    """通用路口决策：返回 (inter_stop_dist, inter_blinker, reason_tag)。"""
    cur_spd = max(0.0, msg.main_vehicle.speed)
    ego_len = msg.main_vehicle.length if msg.main_vehicle.length > 1.0 else 4.81
    ego_half_w = 0.5 * (msg.main_vehicle.width if msg.main_vehicle.width > 1.0 else 2.18)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    stop_dist: float | None = None
    reason = ""
    blinker = 0

    def apply_stop(s_val: float, tag: str):
        nonlocal stop_dist, reason
        s_val = max(0.0, s_val)
        if stop_dist is None or s_val < stop_dist:
            stop_dist, reason = s_val, tag

    # ---------- 1) 定位进路口车道、真实入口停止线与转向意图 ----------
    roads = static_data.roads if (static_data and static_data.roads) else []
    roads_by_id = {r.id: r for r in roads}
    ego_road = None
    sl_x = sl_y = rfx = rfy = 0.0
    s_bumper_sl: float | None = None
    is_branch_approach = False

    best_sl_s = 55.0
    for r in roads:
        dx, dy = r.end_pos.x - r.begin_pos.x, r.end_pos.y - r.begin_pos.y
        rlen = math.hypot(dx, dy)
        if rlen < 2.0:
            continue
        fx, fy = dx / rlen, dy / rlen
        if fx * cos_y + fy * sin_y < 0.65:
            continue
        # 分岔无灯路口（如丁字路口）识别转向灯用
        if len(r.successor_ids) >= 2:
            s_end = (r.end_pos.x - pos.x) * fx + (r.end_pos.y - pos.y) * fy
            lat_r = abs(-(pos.x - r.end_pos.x) * fy + (pos.y - r.end_pos.y) * fx)
            if -8.0 < s_end < 42.0 and lat_r < 6.5:
                is_branch_approach = True
        if len(r.stop_line) < 2:
            continue
        mx = sum(p.x for p in r.stop_line) / len(r.stop_line)
        my = sum(p.y for p in r.stop_line) / len(r.stop_line)
        # 仅认位于道路末端的入口停止线，排除对面出口道路首端的出口线
        if math.hypot(mx - r.end_pos.x, my - r.end_pos.y) >= math.hypot(mx - r.begin_pos.x, my - r.begin_pos.y):
            continue
        sl_w = math.hypot(r.stop_line[-1].x - r.stop_line[0].x, r.stop_line[-1].y - r.stop_line[0].y)
        s_c = (mx - pos.x) * fx + (my - pos.y) * fy
        lat_sl = abs(-(pos.x - mx) * fy + (pos.y - my) * fx)
        if -1.5 < s_c < best_sl_s and lat_sl < max(6.5, 0.5 * sl_w + 1.8):
            best_sl_s = s_c
            ego_road, sl_x, sl_y, rfx, rfy = r, mx, my, fx, fy
            s_bumper_sl = s_c - 0.5 * ego_len

    # 由全局 route 前后切线差判定直行/左转/右转（取停止线后约 45 m 处切向，避免连续场景远端弯道干扰）
    turn_intent = "STRAIGHT"
    if route_idx is not None and 0 <= route_idx < len(static_route):
        r_idx = route_idx
    else:
        r_idx = find_nearest_idx(pos, yaw, static_route, pedal.route_idx_hint) if len(static_route) >= 2 else 0
    if len(static_route) >= 6:
        h_in = math.atan2(rfy, rfx) if ego_road is not None else path_heading(plan_path, yaw)
        look_n = int(clamp((s_bumper_sl if s_bumper_sl is not None else 20.0) + 42.0, 42.0, 85.0))
        end_i = min(len(static_route) - 1, r_idx + look_n)
        start_o = max(0, end_i - 5)
        ox, oy = static_route[end_i].x - static_route[start_o].x, static_route[end_i].y - static_route[start_o].y
        if math.hypot(ox, oy) >= 1.5:
            dh = wrap_pi(math.atan2(oy, ox) - h_in)
            if dh > math.radians(35.0):
                turn_intent = "LEFT"
            elif dh < -math.radians(35.0):
                turn_intent = "RIGHT"
    if (ego_road is not None or is_branch_approach) and turn_intent != "STRAIGHT":
        blinker = 1 if turn_intent == "LEFT" else -1

    # ---------- 2) 面向信号灯匹配与红/黄/残绿平稳刹停（车头停于停止线前 0~3 m） ----------
    tl_state = None
    tl_rem = 99.0
    pedal.last_tl_str = ""
    before_sl = ego_road is not None and s_bumper_sl is not None and -0.35 < s_bumper_sl < 50.0
    if before_sl and msg.traffic_light_groups:
        all_tls = [tl for grp in msg.traffic_light_groups for tl in grp.traffic_lights]
        chosen_tl, best_lat = None, 999.0
        for tl in all_tls:
            r_tl = roads_by_id.get(tl.road_id)
            if r_tl is None:
                continue
            tdx, tdy = r_tl.end_pos.x - r_tl.begin_pos.x, r_tl.end_pos.y - r_tl.begin_pos.y
            tlen = math.hypot(tdx, tdy)
            if tlen < 2.0 or (tdx * rfx + tdy * rfy) / tlen < 0.70:
                continue
            lon_tl = (tl.position.x - sl_x) * rfx + (tl.position.y - sl_y) * rfy
            lat_tl = abs(-(tl.position.x - sl_x) * rfy + (tl.position.y - sl_y) * rfx)
            if 5.0 < lon_tl < 85.0 and lat_tl < best_lat:
                chosen_tl, best_lat = tl, lat_tl
        if chosen_tl is None:
            for tl in all_tls:
                lon_tl = (tl.position.x - sl_x) * rfx + (tl.position.y - sl_y) * rfy
                lat_tl = abs(-(tl.position.x - sl_x) * rfy + (tl.position.y - sl_y) * rfx)
                if 5.0 < lon_tl < 85.0 and lat_tl < best_lat:
                    chosen_tl, best_lat = tl, lat_tl

        if chosen_tl is not None:
            if turn_intent == "LEFT":
                tl_state, tl_rem = chosen_tl.left_state, chosen_tl.left_remaining_time
            elif turn_intent == "RIGHT":
                tl_state, tl_rem = chosen_tl.right_state, chosen_tl.right_remaining_time
            else:
                tl_state, tl_rem = chosen_tl.straight_state, chosen_tl.straight_remaining_time
            pedal.last_tl_str = f"{turn_intent[0]}:{tl_state.name[0]}{tl_rem:.1f}"

            s_sl_tgt = max(0.0, s_bumper_sl - INTER_STOP_MARGIN)
            if tl_state == TrafficLightState.RED:
                apply_stop(s_sl_tgt, "RED")
            elif tl_state == TrafficLightState.YELLOW:
                if s_bumper_sl > 0.3 and (cur_spd * cur_spd) / (2.0 * max(0.25, s_bumper_sl)) <= 3.2:
                    apply_stop(s_sl_tgt, "YEL")
            elif tl_state == TrafficLightState.GREEN:
                stale_wait = cur_spd < 1.0 and s_bumper_sl > 0.2 and tl_rem < 2.6
                stale_app = (
                    s_bumper_sl > 2.5
                    and tl_rem < s_bumper_sl / max(cur_spd, 3.5) + 0.35
                    and s_bumper_sl > (cur_spd * cur_spd) / (2.0 * 2.4)
                )
                if stale_wait or stale_app:
                    apply_stop(s_sl_tgt, "YEL")

    # ---------- 3) 绿灯禁行：出口车道净空校验（出口堵死则绿灯亦停在停止线前） ----------
    if before_sl and s_bumper_sl is not None and -0.25 < s_bumper_sl < 34.0 and len(static_route) >= 4:
        # 沿 route 找到驶入出口道路的首个交界点
        p_exit = None
        efx = efy = 0.0
        cand_ids = set(ego_road.successor_ids) if ego_road.successor_ids else {r.id for r in roads if r.id != ego_road.id}
        cand_roads = [roads_by_id[rid] for rid in cand_ids if rid in roads_by_id]
        for pt in static_route[r_idx:]:
            for cr in cand_roads:
                cdx, cdy = cr.end_pos.x - cr.begin_pos.x, cr.end_pos.y - cr.begin_pos.y
                clen = math.hypot(cdx, cdy)
                if clen < 2.0:
                    continue
                cfx, cfy = cdx / clen, cdy / clen
                s_in = (pt.x - cr.begin_pos.x) * cfx + (pt.y - cr.begin_pos.y) * cfy
                lat_in = abs(-(pt.x - cr.begin_pos.x) * cfy + (pt.y - cr.begin_pos.y) * cfx)
                if -0.5 <= s_in <= 8.0 and lat_in < 6.5:
                    p_exit, efx, efy = pt, cfx, cfy
                    break
            if p_exit is not None:
                break

        raw_blocked = False
        if p_exit is not None:
            need_clear = INTER_EXIT_REL_M if pedal.exit_blocked else INTER_EXIT_CLEAR_M
            for idx, obs in enumerate(msg.obstacles):
                if obs.type in NON_COLLISION_TYPES or obs.type in VRU_TYPES or is_overhead_gantry(obs, tl_positions):
                    continue
                if obs.type == ObstacleType.STATIC and max(obs.width, obs.length) < 0.35:
                    continue
                ex_lon = (obs.pos_x - p_exit.x) * efx + (obs.pos_y - p_exit.y) * efy
                ex_lat = abs(-(obs.pos_x - p_exit.x) * efy + (obs.pos_y - p_exit.y) * efx)
                obs_half_w = 0.5 * (obs.width if obs.width > 0.1 else 1.8)
                obs_len = obs.length if obs.length > 0.1 else 4.0
                if -12.0 < ex_lon < 20.0 and ex_lat < ego_half_w + obs_half_w + 0.35:
                    rear_lon = ex_lon - 0.5 * obs_len
                    vx, vy, _ = obs_vels[idx] if idx < len(obs_vels) else (0.0, 0.0, 0.0)
                    v_exit = vx * efx + vy * efy
                    moving_away = v_exit >= 2.0 and rear_lon >= 5.2
                    if rear_lon < need_clear and not moving_away:
                        raw_blocked = True
                        break
        if raw_blocked:
            pedal.exit_blocked = True
            pedal.exit_clear_sec = 0.0
        elif pedal.exit_blocked:
            pedal.exit_clear_sec += dt
            if pedal.exit_clear_sec >= 0.25:
                pedal.exit_blocked = False
        if pedal.exit_blocked and tl_state == TrafficLightState.GREEN:
            apply_stop(max(0.0, s_bumper_sl - INTER_STOP_MARGIN), "BLK")
    else:
        pedal.exit_blocked = False
        pedal.exit_clear_sec = 0.0

    # ---------- 4) 动态路径冲突预测：行人/非机动车零容忍 + 交叉/对向车流礼让 ----------
    if len(plan_path) >= 2 and not pedal.ot_active and pedal.ot_lane_k == 0:
        samples: list[tuple[float, float, float, float, float]] = []
        acc_s = next_s = 0.0
        for i in range(len(plan_path)):
            if i > 0:
                acc_s += dist2d(plan_path[i], plan_path[i - 1])
            if i == 0 or acc_s >= next_s:
                j = min(i + 1, len(plan_path) - 1)
                k = max(0, j - 1)
                tx, ty = plan_path[j].x - plan_path[k].x, plan_path[j].y - plan_path[k].y
                tn = math.hypot(tx, ty)
                if tn > 1e-3:
                    samples.append((acc_s, plan_path[i].x, plan_path[i].y, tx / tn, ty / tn))
                    next_s = acc_s + 1.5
                    if acc_s >= 46.0:
                        break

        for idx, obs in enumerate(msg.obstacles):
            if obs.type in NON_COLLISION_TYPES or obs.type == ObstacleType.STATIC:
                continue
            d_ego = math.hypot(obs.pos_x - pos.x, obs.pos_y - pos.y)
            if d_ego > 65.0:
                continue
            vx, vy, spd = obs_vels[idx] if idx < len(obs_vels) else (0.0, 0.0, 0.0)

            # 4A) 行人/非机动车：预测 0~4.5 s，宁可提前稳停绝不贴近
            if obs.type in VRU_TYPES:
                vru_r = ego_half_w + max(0.5 * obs.width, 0.5 * obs.length, 0.5) + 1.35
                hit_s = None
                for step_k in range(13):
                    t_p = step_k * 0.35
                    ox, oy = obs.pos_x + vx * t_p, obs.pos_y + vy * t_p
                    r_lim = vru_r if step_k == 0 else (vru_r - 0.30)
                    for sp, sx, sy, _, _ in samples:
                        if sp > 34.0:
                            break
                        if sp >= 0.4 and math.hypot(ox - sx, oy - sy) < r_lim:
                            if step_k == 0:
                                hit_s = sp if hit_s is None else min(hit_s, sp)
                            else:
                                t_e_min = max(0.0, sp - 0.5 * ego_len - 2.0) / max(cur_spd, 4.5)
                                t_e_max = (sp + 0.5 * ego_len + 2.0) / max(cur_spd, 2.2)
                                if t_e_min - 1.5 <= t_p <= t_e_max + 2.0:
                                    hit_s = sp if hit_s is None else min(hit_s, sp)
                            break
                if hit_s is not None:
                    s_vru = max(0.0, hit_s - 0.5 * ego_len - INTER_VRU_STOP_GAP)
                    if before_sl and s_bumper_sl is not None and 0.2 < s_bumper_sl < hit_s + 2.0:
                        s_vru = min(s_vru, max(0.0, s_bumper_sl - INTER_STOP_MARGIN))
                    apply_stop(s_vru, "VRU")
                continue

            # 4B) 移动交叉/对向车辆：严格使用实测单位速度向量 + 逐点时空重合判定，根治停滞车 OBB 膨胀与环岛/对向车道假死锁
            v_mag = math.hypot(vx, vy)
            if v_mag < 0.6 or not samples or d_ego > 42.0:
                continue
            odx, ody = vx / v_mag, vy / v_mag
            near_sp = min(samples, key=lambda sm: math.hypot(obs.pos_x - sm[1], obs.pos_y - sm[2]))
            d0_path = math.hypot(obs.pos_x - near_sp[1], obs.pos_y - near_sp[2])
            dot0 = odx * near_sp[3] + ody * near_sp[4]
            if d0_path < 2.2 and dot0 > 0.72:
                continue
            # 严格对向平行邻道（双黄线对面且横向明显分离）不靠直线外推跨弯道/环岛误报冲突
            if dot0 < -0.82 and d0_path > 2.8:
                continue

            obs_half_l = 0.5 * (obs.length if obs.length > 0.5 else 4.2) + ego_half_w + 0.50
            obs_half_w = 0.5 * (obs.width if obs.width > 0.5 else 1.8) + ego_half_w + 0.40
            lead_buf = lerp(pedal.crs_wait_sec, 4.0, 10.0, 0.85, 0.35)
            hit_s = None
            hit_tp = 99.0
            for step_k in range(13):
                t_p = step_k * 0.25
                cx, cy = obs.pos_x + vx * t_p, obs.pos_y + vy * t_p
                for sp, sx, sy, _, _ in samples:
                    if sp < 1.5 or sp > 28.0:
                        continue
                    rx, ry = sx - cx, sy - cy
                    if abs(rx * odx + ry * ody) < obs_half_l and abs(-rx * ody + ry * odx) < obs_half_w:
                        t_e_in = max(0.0, sp - 0.5 * ego_len - 1.5) / max(cur_spd, 4.2)
                        t_e_out = (sp + 0.5 * ego_len + 1.5) / max(cur_spd * 0.85, 3.2)
                        if t_e_in - 0.70 <= t_p <= t_e_out + lead_buf:
                            if hit_s is None or sp < hit_s:
                                hit_s, hit_tp = sp, t_p
                            break

            if hit_s is not None:
                # 车身若已冲入冲突点且有速度则不原地刹死在来车正中
                if hit_s < 0.5 * ego_len + 0.8 and cur_spd > 2.0:
                    continue
                s_yield = max(0.0, hit_s - 0.5 * ego_len - INTER_CROSS_STOP_GAP)
                if before_sl and s_bumper_sl is not None and 0.3 < s_bumper_sl < s_yield + 3.0 and hit_s < 16.0:
                    s_yield = min(s_yield, max(0.0, s_bumper_sl - INTER_STOP_MARGIN))
                apply_stop(s_yield, "CRS")
                if pedal.crs_wait_sec >= 3.0 and pedal.crs_log_timer <= 0.0:
                    pedal.crs_log_timer = 5.0
                    logger.info(
                        "CRS_DIAG wait=%.1fs type=%s d=%.1f v=%.2f dot0=%+.2f d0=%.1f hit_s=%.1f hit_t=%.2f",
                        pedal.crs_wait_sec, obs.type.name, d_ego, v_mag, dot0, d0_path, hit_s, hit_tp,
                    )

    # 已经在合理区域（如停止线前 0.5~2.3 m）停稳等待时直接锁零，杜绝红灯前微蠕动
    if stop_dist is not None and cur_spd <= 0.20 and stop_dist <= 0.90:
        stop_dist = 0.0
    pedal.crs_log_timer = max(0.0, pedal.crs_log_timer - dt)
    if reason == "CRS" and cur_spd < 0.25:
        pedal.crs_wait_sec += dt
    else:
        pedal.crs_wait_sec = 0.0
        pedal.crs_log_timer = 0.0
    pedal.last_inter_tag = reason
    return stop_dist, blinker, reason


# ==================== 目标车速、跟车避障与定点停车规划 ====================

def calc_target_speed(
    msg: SimCarMsg, pos: Vector3, yaw: float, plan_path: list[Vector3],
    obs_vels: list[tuple[float, float, float]], dt: float,
    ot_corridor: tuple[float, float] | None = None, ot_speed_cap: float = TARGET_SPEED,
    tl_positions: list[tuple[float, float]] | None = None,
) -> tuple[float, bool, bool, float, float, float, float | None]:
    """返回 (target_speed, emergency, want_park_stop, near_kappa, d_end_signed, cone_shift, stop_dist)。"""
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)
    cur_spd = msg.main_vehicle.speed
    sub_name = msg.scene_status.sub_scene_name or ""

    # 1) 限速牌解析（降速提前 38 m 响应，提速等到靠近/越过标志牌放开）
    for obs in msg.obstacles:
        info = obs.extra_info or ""
        if "SpeedLimit|" not in info:
            continue
        lon = (obs.pos_x - pos.x) * cos_y + (obs.pos_y - pos.y) * sin_y
        lat = abs(-(obs.pos_x - pos.x) * sin_y + (obs.pos_y - pos.y) * cos_y)
        if -2.5 <= lon <= 38.0 and lat < 12.0:
            try:
                kmh = float(info.split("SpeedLimit|", 1)[1].split("|")[0])
                if kmh > 0:
                    lim = (kmh / 3.6) * SPEED_LIMIT_MARGIN
                    if lim < pedal.active_limit_mps or lon <= 4.0:
                        pedal.active_limit_mps = lim
            except ValueError:
                pass

    v_tgt, near_kappa = calc_curve_speed_limit(plan_path, min(pedal.active_limit_mps, ot_speed_cap))

    # 2) 上下坡控速（防坡顶 11.8 m/s 腾空失载尖峰）+ 满舵防搓胎 + 急弯出弯航向未回正前暂限速
    slope_deg_now = math.degrees(math.asin(clamp(pedal.slope_sin, -0.99, 0.99)))
    if slope_deg_now < -4.0:
        v_tgt = min(v_tgt, DOWNHILL_MAX_SPEED)
    elif slope_deg_now > 5.0:
        v_tgt = min(v_tgt, 7.5)
    if abs(pedal.steer) > 0.55:
        v_tgt = min(v_tgt, 2.45)
    if abs(wrap_pi(yaw - path_heading(plan_path, yaw))) > 0.35:
        v_tgt = min(v_tgt, 2.45)

    # 3) 定点停车目标距离提取（交给统一物理闭环刹停器，不硬卡分段）
    emergency = want_park_stop = False
    stop_dist: float | None = None
    d_end_signed = -1.0
    is_stop_end = any(k in sub_name for k in STOP_END_KEYWORDS) and "泊车" not in sub_name and "紧急停止" not in sub_name
    if is_stop_end and msg.scene_status.end_point is not None:
        ep = msg.scene_status.end_point
        s_rem = (ep.x - pos.x) * cos_y + (ep.y - pos.y) * sin_y
        d_end_signed = s_rem
        if math.hypot(ep.x - pos.x, ep.y - pos.y) < 90.0 and s_rem > -3.0:
            # 2 挡陡上坡 D 挡驻停 5 s 存在 ~0.08 m 极缓溜移，目标前移 0.12 m 使结算时 |e|<=0.10 m 零位置扣分
            stop_bias = 0.12 if (pedal.slope_sin > 0.05 and pedal.in_high_gear) else 0.0
            stop_dist, want_park_stop = s_rem + stop_bias, True

    # 4) 障碍物走廊筛选：锥桶平滑绕避 / 紧急停止 / 常规跟驰防撞
    is_emerg_scene = "紧急停止" in sub_name
    ego_len = msg.main_vehicle.length if msg.main_vehicle.length > 1.0 else 4.8
    ego_half_w = 0.5 * (msg.main_vehicle.width if msg.main_vehicle.width > 1.0 else 2.18)
    vel_ready = pedal.frame_idx >= 4

    c_yaw = path_heading(plan_path, yaw) if ot_corridor is not None else yaw
    c_cos, c_sin = math.cos(c_yaw), math.sin(c_yaw)
    far_pt = point_at_arc_dist(plan_path, 22.0)
    far_trend = (-(far_pt.x - pos.x) * sin_y + (far_pt.y - pos.y) * cos_y) if far_pt is not None else 0.0
    des_cone_shift = 0.0

    tl_pos_list = tl_positions or []
    for idx, obs in enumerate(msg.obstacles):
        if obs.type in NON_COLLISION_TYPES or is_overhead_gantry(obs, tl_pos_list):
            continue
        dx, dy = obs.pos_x - pos.x, obs.pos_y - pos.y
        lon = dx * c_cos + dy * c_sin
        if not (0.5 < lon < 78.0):
            continue
        path_pt = point_at_arc_dist(plan_path, lon) if lon <= CURVE_LOOKAHEAD_M else None
        if path_pt is not None:
            raw_lat = -(obs.pos_x - path_pt.x) * c_sin + (obs.pos_y - path_pt.y) * c_cos
        else:
            raw_lat = -dx * c_sin + dy * c_cos
        # 低速并线横移更快(约 6.2 m 完成)，避免并线中把已让开的旧车道前车误判在目标走廊内死锁
        lc_len = lerp(cur_spd, 2.0, 10.0, 6.2, 14.0)
        lat_to_path = raw_lat - lerp(lon, 1.5, lc_len, ot_corridor[0], ot_corridor[1]) if ot_corridor else raw_lat

        obs_half_w = 0.5 * (obs.width if obs.width > 0.1 else 1.8)
        obs_len = obs.length if obs.length > 0.1 else 4.0
        ovx, ovy, est_spd = obs_vels[idx] if idx < len(obs_vels) else (0.0, 0.0, 0.0)

        # 小锥桶顺轨迹趋势平滑绕避
        if obs.type == ObstacleType.STATIC and obs.width < 1.0 and obs.length < 1.0:
            if lon < 24.0 and abs(lat_to_path) < ego_half_w + obs_half_w + 0.35:
                avoid_dir = -1.0 if (far_trend < -0.5 or lat_to_path >= 0.0) else 1.0
                need = (ego_half_w + obs_half_w + 0.45) + avoid_dir * lat_to_path
                if need > 0.0 and min(1.5, need) > abs(des_cone_shift):
                    des_cone_shift = avoid_dir * min(1.5, need)
            continue

        if abs(lat_to_path) >= ego_half_w + obs_half_w + 0.35:
            continue

        bumper_gap = max(0.0, lon - 0.5 * (ego_len + obs_len))
        # 对向或横向穿过车辆不可当作同向远离前车，只认沿自车前向分量为正的速度
        v_along = ovx * c_cos + ovy * c_sin
        dir_spd = est_spd if (est_spd < 0.2 or v_along > 0.25 * est_spd) else max(0.0, v_along)
        eff_spd = dir_spd if (vel_ready or obs.type == ObstacleType.STATIC) else max(dir_spd, 4.0)

        if is_stop_end and eff_spd < 0.35 and d_end_signed > -1.0 and lon > d_end_signed + 1.0:
            if bumper_gap < 0.45:
                v_tgt, emergency = 0.0, emergency or (cur_spd > 0.8)
            continue

        if is_emerg_scene:
            if vel_ready and eff_spd < 0.35:
                s_car = lon - EMERG_STOP_CENTER_DIST
                d_end_signed = s_car
                stop_dist = s_car if stop_dist is None else min(stop_dist, s_car)
                want_park_stop = True
                continue
            v_obs = math.sqrt(eff_spd * eff_spd + 2.0 * STOP_COMFORT_DEC * max(0.0, lon - (EMERG_STOP_CENTER_DIST + 6.5)))
        else:
            v_obs = 0.0 if bumper_gap < 2.2 else math.sqrt(eff_spd * eff_spd + 2.0 * 1.10 * max(0.0, bumper_gap - FOLLOW_BUMPER_GAP))
        v_tgt = min(v_tgt, v_obs)

        dv = cur_spd - eff_spd
        clear = max(0.5, bumper_gap - (0.35 if (is_emerg_scene and vel_ready and eff_spd < 0.35) else 1.0))
        if dv > 1.0 and (dv * dv) / (2.0 * clear) > 3.2:
            emergency = True

    pedal.cone_lat_shift = clamp(des_cone_shift, pedal.cone_lat_shift - 1.6 * dt, pedal.cone_lat_shift + 1.6 * dt)
    return v_tgt, emergency, want_park_stop, near_kappa, d_end_signed, pedal.cone_lat_shift, stop_dist


# ==================== 纵向控制（破冰起步 + 黄金升挡 + 闭环刹车 + 物理定点刹停） ====================

def _hold_brake(dt: float, speed: float = 0.0) -> tuple[float, float]:
    pedal.throttle = 0.0
    is_slope = abs(pedal.slope_sin) > 0.05
    if is_slope:
        # 2 挡斜坡 D 挡驻停用 0.080（压小极缓溜移至 ~0.07 m 且避开 0.095 附近的 ±4 m/s² 轮速抖动）
        tgt_s = 0.080 if (pedal.in_high_gear and pedal.parked_lock) else BRAKE_HOLD_SLOPE
        pedal.brake = min(tgt_s, pedal.brake + 0.38 * dt) if pedal.brake < tgt_s else max(tgt_s, pedal.brake - 0.30 * dt)
    else:
        # 平地先轻刹停稳(0.036)，停稳后退至轻驻车力(0.022)，彻底消除 Unity 轮速正负抖动
        tgt = 0.036 if abs(speed) > 0.06 else BRAKE_HOLD_FLAT
        if pedal.brake < tgt:
            pedal.brake = min(tgt, pedal.brake + 0.14 * dt)
        else:
            pedal.brake = max(tgt, pedal.brake - 0.30 * dt)
    return 0.0, pedal.brake


def _step_smooth_brake(speed: float, target_speed: float, dt: float, emergency: bool, near_zero: bool) -> tuple[float, float]:
    """统一闭环平顺刹车：先滑行、按车速坡度限幅、按实测减速度闭环回退。"""
    abs_v, slope_sin = abs(speed), pedal.slope_sin
    if emergency:
        pedal.throttle = pedal.brake_cut_timer = 0.0
        if pedal.raw_acc < -4.15:
            pedal.brake *= 0.70
            return 0.0, pedal.brake
        if pedal.meas_acc < -3.0:
            pedal.brake = max(0.0, pedal.brake - BRAKE_RATE_DOWN * dt)
        else:
            pedal.brake = min(BRAKE_EMERG_MAX, pedal.brake + 0.18 * dt)
        return 0.0, pedal.brake
    if near_zero and abs_v <= 0.45:
        return _hold_brake(dt, speed)
    if pedal.raw_acc < DECEL_HARD_CUT:
        pedal.brake *= 0.45
        pedal.brake_cut_timer = 0.07
        return 0.0, 0.0
    if pedal.brake_cut_timer > 0.0:
        pedal.brake = max(0.0, pedal.brake - BRAKE_RATE_DOWN * 0.4 * dt)
        return 0.0, 0.0

    brk_cap = lerp(abs_v, 2.5, 5.5, BRAKE_MAX_LOW_V, BRAKE_MAX_HIGH_V)
    if slope_sin < -0.04:
        # 下坡高速限刹上限(<=0.067)，杜绝 0.082 持续重刹在 -10.9° 坡叠出 -4.9~-5.3 m/s²
        brk_cap += min(0.020, (-slope_sin) * 0.10)
    elif slope_sin > 0.04:
        brk_cap = max(0.015, brk_cap - slope_sin * 0.12)

    overspeed = max(0.0, speed - target_speed - (0.0 if near_zero else 0.35))
    downhill_ff = min(0.024, max(0.0, -slope_sin - 0.03) * 0.10)
    urgent_brk = (overspeed > 2.2 and slope_sin >= -0.04) or (pedal.ot_active and pedal.ot_lane_k == 0 and overspeed > 0.8)
    if not near_zero and not urgent_brk and pedal.meas_acc <= -1.25:
        des_brk = 0.0
    else:
        des_brk = min(brk_cap, overspeed * (0.035 if (near_zero or urgent_brk) else 0.025) + downhill_ff)

    if slope_sin < -0.04 and not near_zero:
        dec_tgt, dec_soft = -1.70, -2.20
    else:
        dec_tgt = -2.45 if urgent_brk else DECEL_TARGET
        dec_soft = -2.95 if urgent_brk else DECEL_SOFT_LIMIT
    if pedal.meas_acc < dec_soft:
        pedal.brake = max(0.0, pedal.brake - BRAKE_RATE_DOWN * dt)
    elif pedal.meas_acc < dec_tgt:
        pedal.brake = max(0.0, pedal.brake - BRAKE_RATE_DOWN * 0.25 * dt)
    elif des_brk > pedal.brake:
        up_rate = 0.075 if urgent_brk else BRAKE_RATE_UP
        pedal.brake = min(des_brk, pedal.brake + up_rate * dt)
    else:
        pedal.brake = max(des_brk, pedal.brake - BRAKE_RATE_DOWN * dt)
    return 0.0, pedal.brake


def _step_precision_stop(speed: float, stop_dist: float, dt: float) -> tuple[float, float] | None:
    """统一物理闭环定点刹停器：按 a_req = -v²/(2*(s - 0.12*v)) 追踪减速度，零过冲。"""
    v_fwd = max(0.0, speed)
    if stop_dist <= 0.05 or (abs(stop_dist) <= 0.16 and speed <= 0.18):
        pedal.stop_active = True
        if v_fwd <= 0.22:
            return _hold_brake(dt, speed)
        a_kin = -STOP_MAX_DEC
    else:
        trig_dec = max(STOP_COMFORT_DEC, 9.81 * pedal.slope_sin * 0.74) if pedal.slope_sin > 0.04 else STOP_COMFORT_DEC
        rel_dec = max(0.35, trig_dec * 0.42) if pedal.slope_sin > 0.04 else 0.35
        a_kin = -(v_fwd * v_fwd) / (2.0 * max(0.04, stop_dist - v_fwd * 0.12))
        if a_kin <= -trig_dec:
            pedal.stop_active = True
        elif pedal.stop_active and a_kin > -rel_dec and stop_dist > 0.25:
            pedal.stop_active, pedal.brake = False, 0.0
            return None
    if not pedal.stop_active:
        return None

    pedal.slope_boost = pedal.stall_sec = 0.0
    if pedal.throttle > 0.004:
        pedal.throttle = max(0.0, pedal.throttle - 1.2 * dt)
        return pedal.throttle, 0.0
    pedal.throttle = 0.0
    if v_fwd <= 0.18 and stop_dist <= 0.20:
        return _hold_brake(dt, speed)
    if pedal.raw_acc < DECEL_HARD_CUT:
        pedal.brake *= 0.55
        pedal.brake_cut_timer = 0.06
        return 0.0, 0.0
    if pedal.brake_cut_timer > 0.0:
        return 0.0, 0.0

    acc_err = pedal.meas_acc - clamp(a_kin, -STOP_MAX_DEC, -0.55)
    base_cap = 0.062 if (abs(pedal.slope_sin) < 0.04 and v_fwd < 0.30) else 0.095
    if pedal.slope_sin < -0.04:
        brk_cap = base_cap + min(0.04, (-pedal.slope_sin) * 0.16)
    elif pedal.slope_sin > 0.10:
        # 陡上坡重力自带 -2.0..-2.5 m/s² 减速度：v>0.7 且未逼近冲线时严禁叠刹(0.0)，彻底消除 0.25 s 滞后叠刹触发 -5.96 m/s²
        brk_cap = 0.0 if (v_fwd > 0.70 and a_kin > -2.65) else 0.008
    elif pedal.slope_sin > 0.04:
        brk_cap = max(0.014, 0.036 - pedal.slope_sin * 0.12)
    else:
        brk_cap = base_cap
    if acc_err > 0.05:
        pedal.brake = min(brk_cap, pedal.brake + clamp(acc_err * 0.055, 0.004, 0.10) * dt)
    elif acc_err < -0.05:
        pedal.brake = max(0.0, pedal.brake + clamp(acc_err * 0.088, -0.24, -0.006) * dt)
    pedal.brake = min(pedal.brake, brk_cap)
    return 0.0, pedal.brake


def _uphill_eq0(slope_sin: float, s_gain: float) -> float:
    """1 挡陡上坡过零破冰安全甜点油门（低于离合猛咬阈值，高于后溜阈值）。"""
    return clamp((0.0072 + slope_sin * 0.034) * min(s_gain, 0.91), 0.0052, 0.0124)


def calc_throttle_brake(
    speed: float, target_speed: float, dt: float, emergency: bool, steer: float, stop_dist: float | None = None
) -> tuple[float, float]:
    if pedal.stop_active or pedal.brake > 0.02 or emergency or target_speed < speed - 0.55 or abs(steer) > 0.40:
        if pedal.upshift_phase in ("RAMP", "HOLD", "WAIT", "PROBE"):
            pedal.upshift_phase, pedal.upshift_timer = "IDLE", 0.0
    if not emergency and stop_dist is not None:
        cmd = _step_precision_stop(speed, stop_dist, dt)
        if cmd is not None:
            return cmd
        if stop_dist > 0.0:
            c_dec = max(STOP_COMFORT_DEC, 9.81 * pedal.slope_sin * 0.74) if pedal.slope_sin > 0.04 else STOP_COMFORT_DEC
            target_speed = min(target_speed, max(0.38, math.sqrt(2.0 * c_dec * stop_dist)))
    else:
        pedal.stop_active = False

    if emergency:
        return _step_smooth_brake(speed, target_speed, dt, emergency=True, near_zero=False)
    if target_speed <= 0.05:
        pedal.slope_boost = pedal.stall_sec = 0.0
        pedal.throttle = max(0.0, pedal.throttle - 0.60 * dt)
        if pedal.throttle > 0.004 and speed > 0.45:
            return pedal.throttle, 0.0
        pedal.throttle = 0.0
        return _step_smooth_brake(speed, 0.0, dt, emergency=False, near_zero=True)
    if pedal.frame_idx <= 2:
        pedal.throttle = pedal.brake = 0.0
        return 0.0, 0.0
    if pedal.cut_timer > 0.0 or pedal.acc_cut_timer > 0.0:
        pedal.brake = 0.0
        # 陡上坡严禁把油门归零至 0.0000（否则重力瞬间拉出后溜陷入拉锯死循环）
        if pedal.slope_sin > 0.05 and not pedal.in_high_gear:
            return max(pedal.throttle, _uphill_eq0(pedal.slope_sin, pedal.scene_thr_scale) * 0.96), 0.0
        return 0.0, 0.0

    err = target_speed - speed
    slope_sin = pedal.slope_sin
    slope_deg = math.degrees(math.asin(clamp(slope_sin, -0.99, 0.99)))
    uphill_sin = max(0.0, slope_sin - 0.02)
    thr_hold_2nd = (uphill_sin * SLOPE_STAGE2_HOLD_K) if (pedal.in_high_gear and uphill_sin > 0.03) else 0.0

    # 滑行死区：平地柔和松油，陡上坡保底防溜
    if -0.35 <= err <= 0.0 and pedal.upshift_phase == "IDLE":
        pedal.brake = max(0.0, pedal.brake - BRAKE_RATE_DOWN * dt)
        pedal.stall_sec = 0.0
        if thr_hold_2nd > 0.0:
            pedal.throttle = max(thr_hold_2nd * 0.85, pedal.throttle - 0.30 * dt)
            return pedal.throttle, 0.0
        if slope_sin > 0.05 and not pedal.in_high_gear:
            pedal.throttle = max(_uphill_eq0(slope_sin, pedal.scene_thr_scale) * 0.96, pedal.throttle - 0.04 * dt)
            return pedal.throttle, 0.0
        pedal.throttle = max(0.0, pedal.throttle - 0.60 * dt)
        pedal.slope_boost = max(0.0, pedal.slope_boost - 0.04 * dt)
        return (pedal.throttle, 0.0) if pedal.throttle > 0.002 else (0.0, 0.0)

    # 加速 / 巡航分支（含 1->2 黄金脉冲状态机，失败冷却后自动重试，杜绝永久锁死 4.78 m/s）
    if pedal.upshift_phase == "COOLDOWN":
        pedal.upshift_timer += dt
        if pedal.upshift_timer >= 2.0:
            pedal.upshift_phase, pedal.upshift_timer = "IDLE", 0.0
    if err > 0.0 or pedal.upshift_phase in ("RAMP", "HOLD", "WAIT", "PROBE"):
        pedal.brake = pedal.brake_cut_timer = 0.0
        allow_shift = abs(slope_deg) <= 3.5 and abs(steer) <= 0.18 and target_speed > 6.5
        if not pedal.in_high_gear and pedal.upshift_phase == "IDLE" and pedal.at_1st_top_sec >= 0.06 and allow_shift:
            pedal.upshift_phase, pedal.upshift_timer = "RAMP", 0.0

        if pedal.upshift_phase == "RAMP":
            pedal.throttle = min(UPSHIFT_TRIGGER_THR, pedal.throttle + 3.0 * dt)
            if pedal.throttle >= UPSHIFT_TRIGGER_THR - 1e-4:
                pedal.throttle, pedal.upshift_phase, pedal.upshift_timer = UPSHIFT_TRIGGER_THR, "HOLD", 0.0
            return pedal.throttle, 0.0
        if pedal.upshift_phase == "HOLD":
            pedal.upshift_timer += dt
            hold_t = min(0.060, UPSHIFT_HOLD_SEC + 0.015 * min(pedal.upshift_retries, 2))
            if pedal.upshift_timer >= hold_t:
                pedal.upshift_phase, pedal.upshift_timer, pedal.throttle = "WAIT", 0.0, UPSHIFT_WAIT_THR
            else:
                pedal.throttle = UPSHIFT_TRIGGER_THR
            return pedal.throttle, 0.0
        if pedal.upshift_phase in ("WAIT", "PROBE"):
            pedal.upshift_timer += dt
            if pedal.upshift_phase == "WAIT":
                pedal.throttle = UPSHIFT_WAIT_THR
                if pedal.upshift_timer >= UPSHIFT_WAIT_SEC:
                    pedal.upshift_phase, pedal.upshift_timer, pedal.throttle = "PROBE", 0.0, max(0.019, UPSHIFT_WAIT_THR)
            else:
                if pedal.upshift_timer >= 1.0:
                    pedal.upshift_retries += 1
                    pedal.upshift_phase, pedal.upshift_timer, pedal.throttle = "COOLDOWN", 0.0, STAGE1_MAX_THR
                    return pedal.throttle, 0.0
                pedal.throttle = min(0.045 if speed >= 4.75 else 0.019, pedal.throttle + THR_RATE_STAGE2 * dt)
            return (0.0, 0.0) if pedal.raw_acc > CRUISE_ACC_CUT else (pedal.throttle, 0.0)

        # 1 挡陡上坡专用爬坡带：v<0.25 守过零甜点，v∈[0.25,1.8] 按实测安全包络缓抬防 >5 m/s² 滞后爆冲
        s_gain = pedal.scene_thr_scale
        if slope_sin > 0.05 and not pedal.in_high_gear:
            eq0 = _uphill_eq0(slope_sin, s_gain)
            hold_floor = eq0 * 0.95
            s_ratio = clamp(min(s_gain, 0.92) / 0.91, 0.52, 1.01)
            up_stalled = (speed < 0.15 and pedal.raw_acc < 0.45) or (
                0.15 <= speed < 4.55 and pedal.meas_acc < 0.15 and pedal.raw_acc < 0.35
            )
            if up_stalled:
                pedal.stall_sec += dt
                if pedal.stall_sec >= 0.45:
                    unlock_2nd = speed >= 0.25 or pedal.stall_sec >= 1.5
                    max_sb = 0.015 if unlock_2nd else 0.0004
                    pedal.slope_boost = min(max_sb, pedal.slope_boost + (0.012 if unlock_2nd else 0.0025) * dt)
            else:
                pedal.stall_sec = 0.0
                if pedal.meas_acc > 1.2 and speed > 0.35:
                    pedal.slope_boost = max(0.0, pedal.slope_boost - 0.010 * dt)
            if pedal.stall_sec >= 1.6 and pedal.throttle >= 0.0185 and (speed <= 0.02 or speed < -0.15):
                pedal.in_high_gear = pedal.broke_static = True
                pedal.upshift_phase = "IDLE"
                pedal.slope_boost = 0.0
                return pedal.throttle, 0.0

            if speed < 0.25:
                cap_up = eq0 + 0.0003 + pedal.slope_boost
                des_thr = min(cap_up, eq0 + pedal.slope_boost)
                rate_up = 0.014 if pedal.stall_sec >= 1.5 else 0.0040
            else:
                # 1 挡兜底爬坡包络（仅当确实被迫落入 1 挡时使用）：保底能 13 s 爬出不卡死
                lo_top = eq0 + 0.0030 * s_ratio
                mid_top = eq0 + 0.0066 * s_ratio
                climb_top = (STAGE1_MAX_THR + slope_sin * 0.130) * s_ratio
                if speed < 0.65:
                    cap_up = lerp(speed, 0.25, 0.65, eq0 + 0.0004, lo_top) + pedal.slope_boost
                elif speed < 1.80:
                    cap_up = lerp(speed, 0.65, 1.80, lo_top, mid_top) + pedal.slope_boost
                else:
                    cap_up = lerp(speed, 1.80, 3.00, mid_top, climb_top) + pedal.slope_boost
                ff_v = eq0 + lerp(speed, 0.25, 4.76, 0.0, slope_sin * 0.140 * s_ratio)
                des_thr = min(cap_up, ff_v + clamp(err, 0.0, 3.0) * 0.0040 + pedal.slope_boost)
                rate_up = 0.011 if speed < 1.80 else 0.012

            if pedal.throttle > cap_up:
                pedal.throttle = cap_up
            trim_floor = eq0 if speed >= 0.25 else hold_floor
            if pedal.throttle < hold_floor:
                pedal.throttle = hold_floor
            elif speed > 0.12 and pedal.raw_acc > 3.85:
                pedal.throttle = max(trim_floor, pedal.throttle * (0.92 if pedal.raw_acc > 4.40 else 0.96))
            elif speed > 0.12 and pedal.meas_acc > 2.85:
                pedal.throttle = max(trim_floor, pedal.throttle - 0.006 * dt)
            elif pedal.raw_acc > 3.90:
                pedal.throttle = max(hold_floor, min(pedal.throttle, eq0))
            elif des_thr > pedal.throttle:
                pedal.throttle = min(des_thr, pedal.throttle + rate_up * dt)
            else:
                pedal.throttle = max(des_thr, pedal.throttle - 0.04 * dt)
            return pedal.throttle, 0.0

        # 受阻/缓坡自适应补油（平地与 2 挡通用）
        slope_ff = uphill_sin * (0.028 * min(s_gain, 0.91) if (not pedal.in_high_gear and speed < 2.2) else 0.065)
        eff_cap_1st = lerp(speed, 1.4, 2.6, 0.0084 * s_gain, STAGE1_MAX_THR * s_gain) + slope_ff
        base_cap = STAGE2_MAX_THR if pedal.in_high_gear else eff_cap_1st
        static_stuck = not pedal.broke_static and pedal.throttle >= STATIC_PEAK_THR + slope_ff - 0.0005 and abs(speed) < 0.02
        low_v_stuck = not pedal.in_high_gear and abs(speed) < 0.04 and abs(pedal.pos_speed) < 0.04 and pedal.throttle >= 0.004
        stalled = (
            err > 0.35
            and pedal.meas_acc < 0.25
            and pedal.raw_acc < 0.50
            and ((uphill_sin > 0.03 and (pedal.throttle >= base_cap - 0.0015 or speed < 0.25)) or static_stuck or low_v_stuck)
            and not (not pedal.in_high_gear and speed >= 4.65)
        )
        if stalled:
            pedal.stall_sec += dt
            if pedal.broke_static and low_v_stuck and pedal.stall_sec >= 0.55:
                pedal.broke_static = False
            stall_wait = 0.25 if (uphill_sin > 0.03 or static_stuck or low_v_stuck) else 0.90
            if pedal.stall_sec >= stall_wait:
                pedal.slope_boost = min(0.16, pedal.slope_boost + (0.022 if (static_stuck or low_v_stuck) else 0.012) * dt)
        else:
            pedal.stall_sec = 0.0
            if (pedal.meas_acc > 1.2 and speed > 0.35) or (uphill_sin <= 0.01 and speed > 0.5):
                pedal.slope_boost = max(0.0, pedal.slope_boost - 0.03 * dt)

        dh_scale = lerp(-slope_sin, 0.03, 0.18, 1.0, 0.25) if slope_sin < -0.03 else 1.0
        # 1 挡持续试探超过 0.65 s 扭矩窗仍停滞 -> 实车确实处于 2 挡，平稳切回 2 挡脱困
        if not pedal.in_high_gear and pedal.stall_sec >= 0.65 and pedal.throttle >= 0.0195 and abs(speed) <= 0.02:
            pedal.in_high_gear = True
            pedal.broke_static = True
            pedal.upshift_phase = "IDLE"
            pedal.slope_boost = 0.0
            thr_hold_2nd = uphill_sin * SLOPE_STAGE2_HOLD_K
        relaunch_low = pedal.in_high_gear and speed < 1.8 and uphill_sin <= 0.03
        if pedal.in_high_gear:
            base_s2_cap = STAGE2_MAX_THR if uphill_sin > 0.03 else lerp(speed, 4.8, 7.0, 0.105, STAGE2_MAX_THR)
            max_thr = (base_s2_cap + uphill_sin * SLOPE_STAGE2_CAP_K + min(0.08, pedal.slope_boost)) * dh_scale
            if pedal.throttle > max_thr:
                pedal.throttle = max(max_thr, pedal.throttle - 0.60 * dt)
            if uphill_sin > 0.04 and speed < 2.0 and pedal.throttle < uphill_sin * 0.65:
                # 2 挡陡上坡从 0 起步（含前车刚驶离松刹瞬间）立刻预载保坡油门(~0.104 @ 10.4°)，消除 -0.74 m/s 后溜
                pedal.throttle = max(pedal.throttle, uphill_sin * 0.65)
            des_thr = min(max_thr, (thr_hold_2nd + 0.045 + err * 0.040 + pedal.slope_boost) * dh_scale)
            if pedal.relaunch_armed and speed < 0.03 and uphill_sin <= 0.03:
                pedal.throttle = max(pedal.throttle, STATIC_START_THR)
                rate_up = 0.009 if pedal.throttle < 0.014 else 0.025
            elif relaunch_low:
                rate_up = 0.018
            elif uphill_sin > 0.04 and speed < 0.35:
                rate_up = 0.095
            else:
                rate_up = 0.115 if uphill_sin > 0.04 else THR_RATE_STAGE2
        elif not pedal.broke_static:
            if pedal.break_thr_calibrated and uphill_sin <= 0.02:
                start_thr = max(STATIC_START_THR, pedal.calib_break_thr * 0.72)
                rate_up = 0.0085
            else:
                start_thr = STATIC_START_THR
                rate_up = STATIC_RAMP_RATE if uphill_sin <= 0.02 else max(STATIC_RAMP_RATE, 0.010)
            des_thr = STATIC_PEAK_THR + slope_ff + pedal.slope_boost
            pedal.throttle = max(pedal.throttle, start_thr)
        else:
            # v∈[1.4,2.6] 平滑过渡 1 挡油门上限与升率，杜绝 Unity 0.35 s 扭矩滞后绕高油门及 v=1.8 阶跃尖峰
            cap_base = lerp(speed, 1.4, 2.6, 0.0084 * s_gain, STAGE1_MAX_THR)
            s_mid = lerp(speed, 1.4, 2.6, s_gain, 1.0)
            max_thr1 = (cap_base + slope_ff + pedal.slope_boost) * dh_scale
            des_thr = min(max_thr1, max(ROLLING_RESUME_THR * s_gain, (0.0080 + err * 0.0022) * s_mid + slope_ff + pedal.slope_boost))
            if uphill_sin <= 0.02 and pedal.slope_boost <= 0.001:
                r_low = lerp(s_gain, 0.50, 0.90, 0.0020, 0.0036)
                rate_up = lerp(speed, 1.4, 2.6, r_low, 0.014)
            else:
                rate_up = lerp(speed, 1.4, 2.6, 0.0065, 0.014)

        in_high_pwr = pedal.in_high_gear or pedal.throttle > STAGE1_MAX_THR + 1e-4
        launch_soft = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_SOFT, 1.65)
        soft_lim = launch_soft if relaunch_low else (ACCEL_SOFT_LIMIT if in_high_pwr else lerp(speed, 1.5, 2.6, launch_soft, 2.05))
        if pedal.meas_acc > soft_lim:
            trim_rate = 0.14 if in_high_pwr else (0.004 * s_gain)
            floor_1st = lerp(s_gain, 0.50, 0.90, 0.0024, 0.0050)
            trim_floor = (0.004 * s_gain) if relaunch_low else ((0.030 * dh_scale) if in_high_pwr else floor_1st)
            pedal.throttle = max(trim_floor, pedal.throttle - trim_rate * dt)
            pedal.slope_boost = max(0.0, pedal.slope_boost - 0.03 * dt)
        elif des_thr > pedal.throttle:
            pedal.throttle = min(des_thr, pedal.throttle + rate_up * dt)
        else:
            pedal.throttle = max(des_thr, pedal.throttle - 0.60 * dt)

        launch_cut = lerp(s_gain, 0.50, 0.90, 1.85, 2.00)
        acc_cut = launch_cut if relaunch_low else (CRUISE_ACC_CUT if in_high_pwr else lerp(speed, 1.6, 2.6, launch_cut, CRUISE_ACC_CUT))
        if pedal.raw_acc > acc_cut:
            pedal.throttle *= 0.78 if in_high_pwr else 0.85
            pedal.slope_boost *= 0.70
            pedal.acc_cut_timer = 0.06
            return 0.0, 0.0
        return pedal.throttle, 0.0

    # 超速减速分支
    pedal.slope_boost = pedal.stall_sec = 0.0
    pedal.throttle = max(0.0, pedal.throttle - (1.6 if err < -2.5 else 0.60) * dt)
    if pedal.throttle > 0.004:
        return pedal.throttle, 0.0
    pedal.throttle = 0.0
    return _step_smooth_brake(speed, target_speed, dt, emergency=False, near_zero=False)


# ==================== 主控制帧与运行循环 ====================

def get_vehicle_control_from_algorithm(msg: SimCarMsg, static_data: SceneStaticData | None) -> VehicleControl:
    vc = VehicleControl()
    speed = msg.main_vehicle.speed
    pos = Vector3(msg.pose_gnss.pos_x, msg.pose_gnss.pos_y, msg.pose_gnss.pos_z)
    yaw = -math.radians(msg.pose_gnss.ori_z)
    dt = pedal.step_kinematics(speed, pos, yaw)

    static_route = static_data.route if (static_data and static_data.route) else []
    r_idx_global: int | None = None
    if len(static_route) >= 2:
        r_idx_global = find_nearest_idx(pos, yaw, static_route, pedal.route_idx_hint)
        pedal.route_idx_hint = r_idx_global
    lookahead_path, idx_near = build_lookahead_path(
        pos, yaw, msg.trajectory, static_route, msg.scene_status.end_point, r_idx_global
    )

    # 双源坡度融合（轨迹高程前瞻 + 实时俯仰角 ori_y，路线尽头也不丢坡度）
    traj_slp, pitch_slp = calc_road_slope(lookahead_path), pitch_sin_from_ori_y(msg.pose_gnss.ori_y)
    if traj_slp > 0.03 or pitch_slp > 0.03:
        raw_slp = max(traj_slp, pitch_slp)
    elif traj_slp < -0.03 or pitch_slp < -0.03:
        raw_slp = min(traj_slp, pitch_slp)
    else:
        raw_slp = 0.5 * (traj_slp + pitch_slp)
    pedal.slope_sin = 0.65 * pedal.slope_sin + 0.35 * raw_slp

    # 连续场景子关卡切换 / 传送重开自动感知与状态重置（注意：正常跨子关卡时 used_time 也会归零，绝不可误判为传送清空 2 挡态）
    sub_name = msg.scene_status.sub_scene_name or ""
    ep_now = msg.scene_status.end_point
    used_t = msg.scene_status.used_time
    teleported = pedal.last_pos is not None and dist2d(pos, pedal.last_pos) > 8.0
    time_reset = pedal.last_used_time > 1.0 and used_t < pedal.last_used_time - 0.5
    sub_changed = (
        pedal.frame_idx > 1
        and (
            sub_name != pedal.last_sub_name
            or (
                ep_now is not None
                and pedal.last_end_pt is not None
                and dist2d(ep_now, pedal.last_end_pt) > 5.0
            )
        )
    )
    true_teleport = teleported or (time_reset and not sub_changed)
    if true_teleport or sub_changed:
        ep_s = f"({ep_now.x:.1f},{ep_now.y:.1f},{ep_now.z:.1f})" if ep_now else "None"
        tag_t = "TELEPORT" if true_teleport else "SUB"
        logger.info(
            "[%s] f=%d '%s'->'%s' | t=%.1f/%.0f | end=%s | locked=%s",
            tag_t, pedal.frame_idx, pedal.last_sub_name, sub_name,
            used_t, msg.scene_status.time_limit, ep_s, pedal.parked_lock,
        )
        if pedal.parked_lock:
            pedal.parked_lock = False
            pedal.slope_drive_hold_sec = 0.0
            if pedal.slope_sin > 0.04 and pedal.in_high_gear and msg.main_vehicle.gear == GearMode.DRIVE:
                # 全程在 D 挡驻停可 100% 保留 2 挡（平地红灯 14s & 陡坡均已实测），直接预载 2 挡保坡点零后溜丝滑爬坡
                pedal.throttle = max(0.0, pedal.slope_sin - 0.02) * 0.68
                pedal.brake = pedal.slope_boost = pedal.stall_sec = 0.0
            else:
                pedal.unlock_gear_wait = True
                pedal.unlock_gear_timer = 0.0
                pedal.in_high_gear = False
                pedal.broke_static = False
                pedal.throttle = pedal.brake = pedal.slope_boost = pedal.stall_sec = 0.0
        pedal.stop_hold_sec = 0.0
        pedal.stop_active = False
        pedal.active_limit_mps = 16.0
        pedal.exit_blocked = False
        pedal.exit_clear_sec = 0.0
        pedal.crs_wait_sec = 0.0
        pedal.crs_log_timer = 0.0
        pedal.ot_lane_k = 0
        pedal.ot_active = False
        if pedal.upshift_phase == "COOLDOWN":
            pedal.upshift_phase, pedal.upshift_timer = "IDLE", 0.0
        if true_teleport:
            pedal.in_high_gear = False
            pedal.broke_static = False
            pedal.relaunch_armed = False
            pedal.slope_drive_hold_sec = 0.0
            pedal.upshift_phase = "IDLE"
            pedal.upshift_timer = 0.0
            pedal.upshift_retries = 0
            pedal.throttle = pedal.brake = pedal.slope_boost = pedal.stall_sec = 0.0
            pedal.last_speed = speed
            pedal.raw_acc = pedal.meas_acc = 0.0
            pedal.pos_speed = speed
            pedal.pos_hist.clear()
            pedal.route_idx_hint = None
            pedal.edge_lat_shift = 0.0
            park_ctrl.reset()
        elif park_ctrl.active and "泊车" not in sub_name:
            park_ctrl.reset()
    pedal.last_sub_name = sub_name
    pedal.last_end_pt = ep_now
    pedal.last_pos = pos
    pedal.last_used_time = used_t
    blackbox.set_context(teleport=true_teleport, sub_changed=sub_changed)

    is_slope = abs(pedal.slope_sin) > 0.05
    if pedal.parked_lock:
        if ep_now is not None:
            pedal.last_d_end = (ep_now.x - pos.x) * math.cos(yaw) + (ep_now.y - pos.y) * math.sin(yaw)
        # 2 挡陡坡驻停优先保持 D 挡轻刹保住 2 挡不落入 1 挡高敏悬崖；超 7.5 s 未切关则自动兜底锁 P 挡
        if is_slope and pedal.in_high_gear and pedal.slope_drive_hold_sec < 7.5:
            pedal.slope_drive_hold_sec += dt
            vc.throttle, vc.brake = _hold_brake(dt, speed)
            vc.gear, vc.steering = GearMode.DRIVE, pedal.steer
            return vc
        brk_p = 1.0 if msg.main_vehicle.gear == GearMode.PARKING else (BRAKE_HOLD_SLOPE if is_slope else BRAKE_HOLD_FLAT)
        vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.PARKING, 0.0, brk_p, pedal.steer
        return vc
    if pedal.unlock_gear_wait:
        pedal.unlock_gear_timer += dt
        if msg.main_vehicle.gear == GearMode.DRIVE or pedal.unlock_gear_timer >= 0.65:
            pedal.unlock_gear_wait = False
            if pedal.slope_sin > 0.04:
                # 柔预载 eq0*0.95 (~0.0115)，避免 P->D 放刹首帧直接顶破静摩擦引发 +8 m/s² 瞬冲
                pedal.throttle = _uphill_eq0(pedal.slope_sin, pedal.scene_thr_scale) * 0.95
                pedal.stall_sec = 0.0
        else:
            vc.gear = GearMode.DRIVE
            vc.throttle = 0.0
            vc.brake = BRAKE_HOLD_SLOPE if is_slope else BRAKE_HOLD_FLAT
            vc.steering = pedal.steer
            return vc

    # 泊车场景自动交由统一后轴泊车控制器接管（非泊车场景或远距接近段返回 None，零影响）
    park_vc = park_ctrl.step(msg, static_data, pos, yaw, dt, pedal, calc_throttle_brake)
    if park_vc is not None:
        return park_vc

    obs_vels = estimate_obstacle_velocities(msg.obstacles, dt)

    route_path: list[Vector3] = []
    if r_idx_global is not None and dist2d(static_route[r_idx_global], pos) < 16.0:
        route_path = static_route[r_idx_global : min(len(static_route), r_idx_global + 70)]

    tl_positions = collect_tl_positions(msg)
    near_tl = any(math.hypot(tx - pos.x, ty - pos.y) < 60.0 for tx, ty in tl_positions)
    _, route_kappa = calc_curve_speed_limit(route_path if len(route_path) >= 3 else lookahead_path, TARGET_SPEED)
    ot_tgt, ot_cap, ego_lat = plan_overtake(msg, pos, yaw, route_path, obs_vels, static_data, route_kappa, dt, near_tl)
    use_ot = pedal.ot_active and len(route_path) >= 2 and not near_tl and abs(route_kappa) < 0.025

    active_plan = route_path if use_ot else lookahead_path
    blackbox.set_context(
        obs_vels=obs_vels, active_plan=active_plan, near_tl=near_tl,
        route_kappa=route_kappa, teleport=true_teleport, sub_changed=sub_changed,
    )
    target_speed, emergency, want_park, near_kappa, d_end, cone_shift, stop_dist = calc_target_speed(
        msg, pos, yaw, active_plan, obs_vels, dt,
        ot_corridor=(ego_lat, ot_tgt) if use_ot else None, ot_speed_cap=ot_cap,
        tl_positions=tl_positions,
    )
    inter_stop, inter_blinker, _ = eval_intersection(
        msg, pos, yaw, active_plan, static_route, obs_vels, static_data, tl_positions, dt, r_idx_global,
    )
    if inter_stop is not None and (stop_dist is None or inter_stop < stop_dist):
        stop_dist = inter_stop
        want_park = False  # 路口红灯/礼让绝不锁 P 挡，条件解除后立即平稳再起步
    if use_ot:
        pedal.edge_lat_shift = 0.0
        calc_lane_edge_guard_shift(pos, yaw, route_path, static_data, dt, enabled=False)
        vc.steering, cte = calc_steering_lateral(pos, yaw, speed, route_path, 0, near_kappa, dt, ot_tgt)
        vc.left_blinker_on = ot_tgt > ego_lat + 0.45
        vc.right_blinker_on = ot_tgt < ego_lat - 0.45
    else:
        edge_shift = calc_lane_edge_guard_shift(
            pos, yaw, lookahead_path, static_data, dt,
            enabled=(not near_tl and stop_dist is None and abs(cone_shift) < 0.05 and abs(near_kappa) < 0.24),
        )
        vc.steering, cte = calc_steering_lateral(pos, yaw, speed, msg.trajectory, idx_near, near_kappa, dt, cone_shift + edge_shift)
        vc.left_blinker_on = inter_blinker > 0
        vc.right_blinker_on = inter_blinker < 0
    if speed < -0.05:
        # D 挡上坡意外短暂倒溜时强制回正方向盘，杜绝前向 Pure Pursuit 正反馈把车头甩偏至满舵锁死
        vc.steering = pedal.steer = 0.0
    vc.throttle, vc.brake = calc_throttle_brake(speed, target_speed, dt, emergency, vc.steering, stop_dist)

    pedal.last_target_speed = 0.0 if pedal.stop_active else target_speed
    pedal.last_cte, pedal.last_d_end = cte, d_end

    # 终点驻停/紧急停止落入目标区内且停稳后锁 P 挡（未收到 P 回显前维持轻刹防坡道轮速震荡）
    if is_slope:
        nearly_stopped = speed <= 0.16 and pedal.pos_speed < 0.35
    else:
        nearly_stopped = (
            (abs(speed) < 0.14 and abs(pedal.pos_speed) < 0.18)
            or (abs(speed) < 0.25 and abs(pedal.pos_speed) < 0.04)
        )
    at_zone = stop_dist is not None and -0.40 <= stop_dist <= (0.22 if is_slope else 0.20)
    pedal.stop_hold_sec = (pedal.stop_hold_sec + dt) if (want_park and at_zone and nearly_stopped) else 0.0
    if want_park and at_zone and pedal.stop_hold_sec >= (0.06 if is_slope else 0.22):
        pedal.parked_lock = True
        pedal.slope_drive_hold_sec = 0.0
        if is_slope and pedal.in_high_gear:
            vc.throttle, vc.brake = _hold_brake(dt, speed)
            vc.gear = GearMode.DRIVE
        else:
            brk_p = 1.0 if msg.main_vehicle.gear == GearMode.PARKING else (BRAKE_HOLD_SLOPE if is_slope else BRAKE_HOLD_FLAT)
            vc.gear, vc.throttle, vc.brake = GearMode.PARKING, 0.0, brk_p
    else:
        vc.gear = GearMode.DRIVE
    return vc


def run_once(ep_idx: int):
    api = SceneAPI()
    try:
        print(f"\n[第 {ep_idx} 局] 等待客户端启动场景 (127.0.0.1:5061)...", flush=True)
        api.connect()
        static_data = api.get_scene_static_data()
        pedal.reset()
        park_ctrl.reset()
        blackbox.reset(ep_idx)
        frames, max_spd = 0, 0.0
        skip_done = not DEBUG_SKIP_TO
        last_skip_t = 0.0
        for msg, cam_frames in api.main_loop():
            frames += 1
            if frames == 1:
                st, p0, ep = msg.scene_status, msg.pose_gnss, msg.scene_status.end_point
                ep_str = f"({ep.x:.1f},{ep.y:.1f},{ep.z:.1f})" if ep else "None"
                dz_str = f"{ep.z - p0.pos_z:+.1f}m" if ep else "N/A"
                rn = len(static_data.route) if (static_data and static_data.route) else 0
                hdr = f"[第 {ep_idx} 局开始] sub='{st.sub_scene_name}' | limit={st.time_limit:.0f}s | traj={len(msg.trajectory)} route={rn} | end={ep_str} dz={dz_str}"
                print(hdr, flush=True)
                logger.info("%s", hdr)

            if not skip_done:
                sub_now = msg.scene_status.sub_scene_name or ""
                if DEBUG_SKIP_TO in sub_now:
                    skip_done = True
                    pedal.peak_raw_acc = 0.0  # 到达目标调试子关后清零峰值统计，仅看斜坡及后续表现
                    print(f"[DEBUG_SKIP] 已到达 '{sub_now}' (f={frames})，恢复正常控制！", flush=True)
                    logger.info("[DEBUG_SKIP] reached '%s' at f=%d", sub_now, frames)
                else:
                    now_t = time.monotonic()
                    if frames >= 4 and now_t - last_skip_t >= 0.85:
                        api.skip_level()
                        last_skip_t = now_t
                        print(f"[DEBUG_SKIP] 跳过 '{sub_now}' -> 目标 '{DEBUG_SKIP_TO}'...", flush=True)
                    vc_skip = VehicleControl()
                    vc_skip.gear, vc_skip.throttle, vc_skip.brake, vc_skip.steering = GearMode.DRIVE, 0.0, 0.02, 0.0
                    api.set_vehicle_control(vc_skip)
                    continue

            spd = msg.main_vehicle.speed
            max_spd = max(max_spd, spd)
            vc = get_vehicle_control_from_algorithm(msg, static_data)
            api.set_vehicle_control(vc)
            blackbox.observe(msg, static_data, pedal, park_ctrl, vc, cam_frames)

            in_shift = pedal.upshift_phase in ("HOLD", "WAIT", "PROBE") or pedal.shift_log_budget > 0
            in_brk = vc.brake >= 0.005 and frames % 5 == 1
            is_peak = abs(pedal.raw_acc) >= 3.2
            if frames % 15 == 1 or in_shift or in_brk or is_peak or (spd >= 8.0 and frames % 10 == 1):
                tag = f"[{pedal.upshift_phase}]" if in_shift else ("[PEAK]" if is_peak else ("[BRK]" if in_brk else ("[HI-V]" if spd >= 8.0 else "")))
                slp = math.degrees(math.asin(clamp(pedal.slope_sin, -0.99, 0.99)))
                pg = msg.pose_gnss
                if pedal.ot_lane_k > 0:
                    ot_s = f" ot=L{pedal.ot_lane_k}"
                elif pedal.ot_lane_k < 0:
                    ot_s = f" ot=R{-pedal.ot_lane_k}"
                elif pedal.ot_active:
                    ot_s = " ot=L0"
                else:
                    ot_s = ""
                tl_s = f" tl={pedal.last_tl_str}" if pedal.last_tl_str else ""
                int_s = f" int={pedal.last_inter_tag}" if pedal.last_inter_tag else ""
                pk_s = f" pk={park_ctrl.last_status}" if park_ctrl.active else ""
                line = (
                    f"  f={frames:4d} {tag:7s}| v={spd:5.2f}/{pedal.last_target_speed:4.1f} | "
                    f"thr={vc.throttle:.4f} brk={vc.brake:.3f} str={vc.steering:+.2f} | "
                    f"ra={pedal.raw_acc:+5.2f} a={pedal.meas_acc:+5.2f} | "
                    f"slp={slp:+4.1f} oy={pg.ori_y:+5.1f} cte={pedal.last_cte:+.2f} de={pedal.last_d_end:5.1f}{ot_s}{tl_s}{int_s}{pk_s} | {vc.gear.name}"
                )
                print(line, flush=True)
                logger.info("ep=%d %s", ep_idx, line.strip())
        summary = f"[第 {ep_idx} 局] 场景结束 (frames={frames}, max_v={max_spd:.2f} m/s, peak_|raw_a|={pedal.peak_raw_acc:.2f} m/s²)"
        print(summary, flush=True)
        logger.info("%s", summary)
    finally:
        for sock_name in ("_model_socket", "_streaming_socket"):
            try:
                getattr(api, sock_name).close()
            except Exception:
                pass


def main():
    ep = 1
    while True:
        try:
            run_once(ep)
            ep += 1
        except KeyboardInterrupt:
            print("\n已手动停止控制器。", flush=True)
            break
        except Exception as e:
            print(f"[第 {ep} 局] 连接断开 ({type(e).__name__})，自动重新监听下一局...", flush=True)
            time.sleep(0.3)
            ep += 1


if __name__ == "__main__":
    main()
