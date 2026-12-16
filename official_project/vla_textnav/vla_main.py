"""套二 VLA · 入口3：文本导航 2 档高速瘦身独立版（文本导航与规范停车任务专用）。

覆盖场景：文本导航与规范停车任务（一/二/三）。
严格物理隔离于套一基线 (main.py)、动态巡检封存版 (vla_dynamic_frozen/) 与纯静态巡检版 (vla_static/)，
仅共享只读视觉权重 models/，彻底移除巡检圆角跑道与阿克曼巡检 rollout 逻辑。
"""

from collections import deque
from dataclasses import dataclass
import heapq
import logging
import math
import os
import time

# 防止本机代理软件劫持 127.0.0.1:5061 / 5063 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from metacar import GearMode, SceneAPI, SceneStaticData, SimCarMsg, VehicleControl

from vla_vision import AsyncVisionWorker

# ==================== 文本导航 1/2 挡高速控车核心参数 ====================
V_CRUISE_MAX = 4.45           # 1 挡直道巡航上限 (m/s)
V_TEXT_HIGH_MAX = 7.50        # 2 挡直道巡航上限 (m/s，27.0 km/h，距 30 km/h 红线留足 3.0 km/h 余量)
V_TURN_MIN = 1.65             # 满舵最低过弯车速 (m/s)
V_ALIGN_MAX = 1.75            # 泊入空车位/末段对准车速上限 (m/s)
V_REVERSE = 1.15              # 脱困/微调倒车目标速 (m/s)

STATIC_START_THR = 0.0015     # 静摩擦起步起始油门
STATIC_PEAK_THR = 0.0115      # 平地破冰参考油门上限
STATIC_RAMP_RATE = 0.0019     # 静摩擦蓄力斜率 (/s)
BREAKAWAY_CUT_SEC = 0.34      # 破冰卸力上限时长 (s)
ROLLING_RESUME_THR = 0.0052   # 破冰卸力后接油记忆上限
STAGE1_MAX_THR = 0.019        # 1 挡油门上限
STAGE2_MAX_THR = 0.14         # 2 挡巡航油门上限（对齐套一 2140 分标定）
THR_RATE_STAGE2 = 0.064       # 2 挡推油斜率 (/s)
STAGE2_ACC_SOFT = 2.55        # 2 挡中高速加速软限幅 (m/s²)
STAGE2_ACC_CUT = 3.50         # 2 挡中高速单帧加速软降门槛 (m/s²)
UPSHIFT_TRIGGER_THR = 0.805   # 1->2 黄金脉冲触发油门
UPSHIFT_HOLD_SEC = 0.042      # 脉冲按住时长 (s)
UPSHIFT_WAIT_THR = 0.018      # 提前松油等待 2 挡结合微油门
UPSHIFT_WAIT_SEC = 0.48       # 等待 2 挡结合观察时长 (s)
SHIFT_CUT_SEC = 0.25          # 2 挡咬合后卸力时长 (s)
POST_SHIFT_RESUME_THR = 0.030 # 2 挡卸力结束接油值
LAUNCH_ACC_SOFT = 1.55        # 低速加速软限幅 (m/s²)
LAUNCH_ACC_CUT = 1.95         # 低速单帧加速软降门槛 (m/s²)
CRUISE_ACC_SOFT = 2.05        # 巡航加速软限幅 (m/s²)
CRUISE_ACC_CUT = 3.20         # 巡航单帧加速软降门槛 (m/s²)

# 物理闭环定点刹停与驻停
DECEL_TARGET = -1.75
DECEL_SOFT_LIMIT = -2.25
DECEL_HARD_CUT = -3.20
STOP_COMFORT_DEC = 0.85
STOP_MAX_DEC = 2.35
BRAKE_MAX_MOVE = 0.058
BRAKE_RATE_UP = 0.055
BRAKE_RATE_DOWN = 0.22
BRAKE_HOLD_FLAT = 0.022

# 转向标定
WHEELBASE = 2.85
STEER_K_FWD = 0.704
STEER_K_REV = 0.599
REV_POS_RATIO = 1.24
STEER_SLEW_RATE = 2.00
CURVE_A_LAT_MAX = 1.35
STEER_ALAT_ENVELOPE = 0.78

# 2D 占据栅格 A* 自由空间规划参数
GRID_RES_M = 1.0
BLDG_INFLATE_M = 2.65
BLDG_SOFT_MARGIN_M = 4.60
# =====================================================================

logging.basicConfig(
    filename="vla_autodrive.log",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    encoding="utf-8",
)
logger = logging.getLogger("vla_textnav")


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 <= x0:
        return y0
    return y0 + clamp((x - x0) / (x1 - x0), 0.0, 1.0) * (y1 - y0)


# ==================== 2D 占据栅格与 A* 自由空间规划 ====================
@dataclass
class RectObstacle:
    cx: float
    cy: float
    yaw: float
    hl: float   # 半长（沿 yaw 轴）
    hw: float   # 半宽（沿 yaw + 90° 轴）


def building_to_rect(b) -> RectObstacle:
    return RectObstacle(
        cx=float(b.pos_x),
        cy=float(b.pos_y),
        yaw=-math.radians(float(b.ori_z)),
        hl=0.5 * float(b.length),
        hw=0.5 * float(b.width),
    )


def rect_clearance(px: float, py: float, r: RectObstacle) -> float:
    """点到旋转矩形的外部有符号距离（内部为负）。"""
    dx, dy = px - r.cx, py - r.cy
    c, s = math.cos(r.yaw), math.sin(r.yaw)
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    qx = abs(lx) - r.hl
    qy = abs(ly) - r.hw
    if qx <= 0.0 and qy <= 0.0:
        return max(qx, qy)
    return math.hypot(max(0.0, qx), max(0.0, qy))


def point_min_clearance(px: float, py: float, rects: list[RectObstacle], circles: list[tuple[float, float, float]]) -> float:
    d = 999.0
    for r in rects:
        dr = rect_clearance(px, py, r)
        if dr < d:
            d = dr
    for cx, cy, rad in circles:
        dc = math.hypot(px - cx, py - cy) - rad
        if dc < d:
            d = dc
    return d


def _seg_clear(
    ax: float,
    ay: float,
    bx: float,
    by: float,
    rects: list[RectObstacle],
    circles: list[tuple[float, float, float]],
    margin: float,
) -> bool:
    dist = math.hypot(bx - ax, by - ay)
    steps = max(2, int(math.ceil(dist / 0.8)))
    for i in range(1, steps):
        t = i / steps
        if point_min_clearance(ax + t * (bx - ax), ay + t * (by - ay), rects, circles) < margin:
            return False
    return True


def resample_path(pts: list[tuple[float, float]], step: float = 1.0) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return list(pts)
    out = [pts[0]]
    acc = 0.0
    for i in range(1, len(pts)):
        ax, ay = pts[i - 1]
        bx, by = pts[i]
        seg = math.hypot(bx - ax, by - ay)
        if seg < 1e-4:
            continue
        pos = step - acc
        while pos <= seg:
            r = pos / seg
            out.append((ax + r * (bx - ax), ay + r * (by - ay)))
            pos += step
        acc = seg - (pos - step)
    if math.hypot(out[-1][0] - pts[-1][0], out[-1][1] - pts[-1][1]) > 0.2:
        out.append(pts[-1])
    return out


def plan_grid_path(
    start: tuple[float, float],
    goal: tuple[float, float],
    rects: list[RectObstacle],
    circles: list[tuple[float, float, float]] | None = None,
    inflate: float = BLDG_INFLATE_M,
    soft_margin: float = BLDG_SOFT_MARGIN_M,
    res: float = GRID_RES_M,
) -> list[tuple[float, float]]:
    """带墙面软排斥与拉直平滑的 2D 8 邻域 A* 自由空间规划。"""
    circles = circles or []
    xs = [start[0], goal[0]] + [r.cx - r.hl - r.hw for r in rects] + [r.cx + r.hl + r.hw for r in rects]
    ys = [start[1], goal[1]] + [r.cy - r.hl - r.hw for r in rects] + [r.cy + r.hl + r.hw for r in rects]
    min_x = math.floor(min(xs) - 22.0)
    max_x = math.ceil(max(xs) + 22.0)
    min_y = math.floor(min(ys) - 22.0)
    max_y = math.ceil(max(ys) + 22.0)
    nx = max(10, int(round((max_x - min_x) / res)) + 1)
    ny = max(10, int(round((max_y - min_y) / res)) + 1)

    def to_ij(pt: tuple[float, float]) -> tuple[int, int]:
        return (
            int(clamp(round((pt[0] - min_x) / res), 0, nx - 1)),
            int(clamp(round((pt[1] - min_y) / res), 0, ny - 1)),
        )

    def to_xy(ij: tuple[int, int]) -> tuple[float, float]:
        return (min_x + ij[0] * res, min_y + ij[1] * res)

    blocked = bytearray(nx * ny)
    soft_pen = [0.0] * (nx * ny)
    for j in range(ny):
        wy = min_y + j * res
        row_off = j * nx
        for i in range(nx):
            wx = min_x + i * res
            clr = point_min_clearance(wx, wy, rects, circles)
            if clr < inflate:
                blocked[row_off + i] = 1
            elif clr < soft_margin:
                soft_pen[row_off + i] = ((soft_margin - clr) / max(0.2, soft_margin - inflate)) * 1.4

    s_ij = to_ij(start)
    g_ij = to_ij(goal)

    def nearest_free(ij: tuple[int, int]) -> tuple[int, int]:
        if not blocked[ij[1] * nx + ij[0]]:
            return ij
        for rad in range(1, 14):
            best = None
            best_d = 1e9
            for dj in range(-rad, rad + 1):
                for di in range(-rad, rad + 1):
                    if max(abs(di), abs(dj)) != rad:
                        continue
                    ni, nj = ij[0] + di, ij[1] + dj
                    if 0 <= ni < nx and 0 <= nj < ny and not blocked[nj * nx + ni]:
                        d2 = di * di + dj * dj
                        if d2 < best_d:
                            best_d = d2
                            best = (ni, nj)
            if best is not None:
                return best
        return ij

    s_free = nearest_free(s_ij)
    g_free = nearest_free(g_ij)
    blocked[s_free[1] * nx + s_free[0]] = 0
    blocked[g_free[1] * nx + g_free[0]] = 0

    dirs = (
        (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
        (1, 1, 1.4142), (1, -1, 1.4142), (-1, 1, 1.4142), (-1, -1, 1.4142),
    )
    g_cost: dict[tuple[int, int], float] = {s_free: 0.0}
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    heap: list[tuple[float, tuple[int, int]]] = [
        (math.hypot(g_free[0] - s_free[0], g_free[1] - s_free[1]), s_free)
    ]
    found = False
    while heap:
        _, cur = heapq.heappop(heap)
        if cur == g_free:
            found = True
            break
        cur_g = g_cost[cur]
        ci, cj = cur
        for di, dj, step_c in dirs:
            ni, nj = ci + di, cj + dj
            if not (0 <= ni < nx and 0 <= nj < ny):
                continue
            idx = nj * nx + ni
            if blocked[idx]:
                continue
            if di != 0 and dj != 0 and (blocked[cj * nx + ni] or blocked[nj * nx + ci]):
                continue
            ng = cur_g + step_c + soft_pen[idx]
            nxt = (ni, nj)
            if ng < g_cost.get(nxt, 1e18):
                g_cost[nxt] = ng
                parent[nxt] = cur
                h = math.hypot(g_free[0] - ni, g_free[1] - nj)
                heapq.heappush(heap, (ng + h, nxt))

    if not found:
        return resample_path([start, goal], step=1.0)

    raw_pts = []
    cur = g_free
    while cur != s_free:
        raw_pts.append(to_xy(cur))
        cur = parent[cur]
    raw_pts.append(to_xy(s_free))
    raw_pts.reverse()

    simp = [raw_pts[0]]
    anchor = 0
    while anchor < len(raw_pts) - 1:
        far = len(raw_pts) - 1
        while far > anchor + 1:
            if _seg_clear(
                raw_pts[anchor][0], raw_pts[anchor][1],
                raw_pts[far][0], raw_pts[far][1],
                rects, circles, inflate + 0.35,
            ):
                break
            far -= 1
        simp.append(raw_pts[far])
        anchor = far

    if math.hypot(simp[0][0] - start[0], simp[0][1] - start[1]) > 0.3:
        simp.insert(0, start)
    if math.hypot(simp[-1][0] - goal[0], simp[-1][1] - goal[1]) > 0.3:
        simp.append(goal)

    pts = simp
    for _ in range(2):
        if len(pts) < 3:
            break
        nxt = [pts[0]]
        for i in range(1, len(pts) - 1):
            p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
            qa = (0.25 * p0[0] + 0.75 * p1[0], 0.25 * p0[1] + 0.75 * p1[1])
            qb = (0.75 * p1[0] + 0.25 * p2[0], 0.75 * p1[1] + 0.25 * p2[1])
            if _seg_clear(qa[0], qa[1], qb[0], qb[1], rects, circles, inflate + 0.15):
                nxt.append(qa)
                nxt.append(qb)
            else:
                nxt.append(p1)
        nxt.append(pts[-1])
        pts = nxt
    return resample_path(pts, step=1.0)


# ==================== 文本导航 1/2 挡高速底盘控制器 ====================
class VLAChassis:
    """文本导航专用底盘：1->2 黄金脉冲升挡、<=27km/h 零漂移巡航、弯道提前压速、闭环定点刹停与真倒车。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.last_t: float | None = None
        self.last_speed = 0.0
        self.raw_acc = 0.0
        self.meas_acc = 0.0
        self.peak_raw_acc = 0.0
        self.pos_hist: deque[tuple[float, float, float]] = deque(maxlen=20)
        self.pos_speed = 0.0
        self.vel_y = 0.0
        self.lat_speed = 0.0
        self.peak_lat_speed = 0.0

        self.throttle = 0.0
        self.brake = 0.0
        self.steer = 0.0
        self.broke_static = False
        self.break_calibrated = False
        self.calib_break_thr = STATIC_PEAK_THR
        self.rev_break_thr = 0.0
        self.scene_thr_scale = 0.65
        self.cut_timer = 0.0
        self.acc_cut_timer = 0.0
        self.acc_hold_timer = 0.0
        self.brake_cut_timer = 0.0
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.last_gear = GearMode.DRIVE
        self.stop_active = False
        self.still_sec = 0.0
        self.frame_idx = 0

        # 2 挡高速状态机
        self.high_gear_enabled = False
        self.in_high_gear = False
        self.high_gear_wall_sec = 0.0
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        self.upshift_retries = 0
        self.at_1st_top_sec = 0.0
        self.relaunch_armed = False

    def update_kinematics(self, msg: SimCarMsg) -> tuple[float, float, float, float, float, float]:
        pg = msg.pose_gnss
        x, y = float(pg.pos_x), float(pg.pos_y)
        yaw = wrap_pi(-math.radians(float(pg.ori_z)))
        speed = float(msg.main_vehicle.speed)
        now_t = float(msg.scene_status.used_time)
        vy_raw = float(getattr(pg, "vel_y", 0.0) or 0.0)
        self.vel_y = vy_raw
        self.lat_speed = abs(vy_raw)
        if self.lat_speed > self.peak_lat_speed:
            self.peak_lat_speed = self.lat_speed

        if self.last_t is None or now_t < self.last_t - 0.5:
            dt = 0.033
            real_dt = 0.0
        else:
            real_dt = now_t - self.last_t
            dt = clamp(real_dt, 0.01, 0.15) if real_dt > 1e-4 else 0.033

        if 0.015 <= real_dt <= 0.50:
            self.raw_acc = (speed - self.last_speed) / real_dt
            self.meas_acc = 0.50 * self.meas_acc + 0.50 * self.raw_acc
            if abs(self.raw_acc) > self.peak_raw_acc:
                self.peak_raw_acc = abs(self.raw_acc)
        else:
            self.raw_acc = 0.0
            self.meas_acc *= 0.7

        self.last_t = now_t
        self.last_speed = speed

        self.pos_hist.append((now_t, x, y))
        self.pos_speed = abs(speed)
        while len(self.pos_hist) >= 2 and (now_t - self.pos_hist[0][0]) > 0.30:
            self.pos_hist.popleft()
        if len(self.pos_hist) >= 2:
            dt_w = now_t - self.pos_hist[0][0]
            if dt_w >= 0.18:
                self.pos_speed = math.hypot(x - self.pos_hist[0][1], y - self.pos_hist[0][2]) / dt_w

        if abs(speed) < 0.06 and self.pos_speed < 0.05 and self.lat_speed < 0.15:
            self.still_sec += dt
        else:
            self.still_sec = 0.0

        self.frame_idx += 1
        cur_gear = msg.main_vehicle.gear
        if cur_gear != self.last_gear:
            self.last_gear = cur_gear
            self.broke_static = False
            self.cut_timer = 0.0
            self.acc_cut_timer = 0.0
            self.acc_hold_timer = 0.0
            self.flat_stall_sec = 0.0
            self.flat_boost = 0.0
            self.in_high_gear = False
            self.high_gear_wall_sec = 0.0
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.at_1st_top_sec = 0.0
            self.relaunch_armed = False

        abs_v = abs(speed)
        is_rev_gear = cur_gear == GearMode.REVERSE
        if self.high_gear_enabled and cur_gear == GearMode.DRIVE:
            if self.in_high_gear and abs_v < 0.03 and self.brake >= 0.02:
                self.relaunch_armed = True
            if self.in_high_gear and self.relaunch_armed and speed >= 0.025 and self.throttle > 0.001:
                self.relaunch_armed = False
                self.cut_timer = 0.24
                if self.throttle <= 0.0135:
                    self.in_high_gear = False
                    self.broke_static = True
                    self.throttle = min(ROLLING_RESUME_THR, max(0.0020, self.throttle * 0.45))
                    logger.info("VLA_RELAUNCH_DOWNSHIFT_1ST thr=%.4f", self.throttle)
                else:
                    self.throttle *= 0.55

        if (not self.in_high_gear) and self.broke_static and abs_v < 0.015 and self.still_sec >= 0.40:
            self.broke_static = False
            self.flat_stall_sec = 0.0
        if (not self.in_high_gear) and (not self.broke_static) and abs_v >= 0.020 and self.throttle >= 0.0032 and self.brake <= 0.001:
            if self.frame_idx >= 5 and (abs_v >= 0.030 or self.pos_speed >= 0.015):
                self.broke_static = True
                break_thr = max(0.002, self.throttle)
                if is_rev_gear:
                    self.rev_break_thr = max(self.rev_break_thr, break_thr)
                    self.throttle = min(break_thr, max(0.0046, self.rev_break_thr * 0.86))
                elif self.high_gear_enabled and break_thr > 0.018:
                    self.in_high_gear = True
                    self.upshift_phase = "IDLE"
                    self.cut_timer = 0.22
                    self.throttle = max(0.014, break_thr * 0.60)
                    logger.info("VLA_BREAKAWAY_DETECT_2ND break_thr=%.4f", break_thr)
                else:
                    if not self.break_calibrated and break_thr >= 0.0038:
                        self.break_calibrated = True
                        self.calib_break_thr = break_thr
                        self.scene_thr_scale = clamp(break_thr / 0.0112, 0.48, 1.05)
                        logger.info(
                            "VLA_AUTO_CALIB break_thr=%.4f -> scene_thr_scale=%.2f",
                            self.calib_break_thr, self.scene_thr_scale,
                        )
                    base_cut = lerp(self.scene_thr_scale, 0.50, 0.90, BREAKAWAY_CUT_SEC, 0.22)
                    self.cut_timer = lerp(abs(self.steer), 0.40, 0.90, base_cut, 0.05)
                    resume_ratio = lerp(abs(self.steer), 0.40, 0.90, 0.52, 0.80)
                    resume_cap = lerp(abs(self.steer), 0.40, 0.90, ROLLING_RESUME_THR, 0.0068)
                    self.throttle = min(resume_cap, max(0.0020, break_thr * resume_ratio))

        if self.high_gear_enabled and cur_gear == GearMode.DRIVE:
            if not self.in_high_gear:
                caught_ramp = self.upshift_phase == "RAMP" and (
                    (self.throttle >= 0.72 and speed >= 5.15)
                    or (self.throttle >= 0.15 and speed >= 5.02)
                )
                caught_wait = self.upshift_phase == "WAIT" and (
                    speed >= 5.15
                    or (self.upshift_timer >= 0.20 and (speed >= 4.95 or (speed >= 4.86 and self.raw_acc > 0.8)))
                )
                caught_probe = self.upshift_phase == "PROBE" and speed >= 4.95
                # 屏蔽 ROUND_RESTART 复位首秒 Unity 瞬移速度尖峰
                caught_idle = (
                    self.upshift_phase == "IDLE"
                    and speed >= 5.60
                    and self.pos_speed >= 5.00
                    and self.frame_idx >= 12
                    and now_t >= 1.2
                )
                if caught_idle or caught_ramp or caught_wait or caught_probe:
                    from_phase = self.upshift_phase
                    self.in_high_gear = True
                    self.high_gear_wall_sec = 0.0
                    self.upshift_timer = 0.0
                    self.upshift_retries = 0
                    self.upshift_phase = "IDLE"
                    if from_phase == "PROBE" and self.raw_acc < 2.0:
                        self.throttle = max(POST_SHIFT_RESUME_THR, self.throttle)
                    else:
                        self.cut_timer = SHIFT_CUT_SEC
                        self.throttle = POST_SHIFT_RESUME_THR
                    logger.info("VLA_UPSHIFT_LOCKED v=%.2f raw_a=%+.2f from=%s", speed, self.raw_acc, from_phase)
            elif 4.70 <= speed <= 4.92 and self.throttle >= 0.07 and self.meas_acc <= 0.10:
                self.high_gear_wall_sec += dt
                if self.high_gear_wall_sec >= 0.40:
                    self.in_high_gear = False
                    self.high_gear_wall_sec = 0.0
                    self.upshift_timer = 0.0
                    self.upshift_phase = "IDLE"
                    logger.info("VLA_HIGH_GEAR_WALL_FALLBACK v=%.2f", speed)
            else:
                self.high_gear_wall_sec = 0.0

            if (not self.in_high_gear) and 4.65 <= speed <= 5.05 and self.raw_acc <= 0.25:
                self.at_1st_top_sec += dt
            elif speed < 4.40:
                self.at_1st_top_sec = 0.0

        self.cut_timer = max(0.0, self.cut_timer - dt)
        self.acc_cut_timer = max(0.0, self.acc_cut_timer - dt)
        self.acc_hold_timer = max(0.0, self.acc_hold_timer - dt)
        self.brake_cut_timer = max(0.0, self.brake_cut_timer - dt)
        return x, y, yaw, speed, dt, now_t

    def _steer_limit_for_speed(self, abs_v: float) -> float:
        k_max = STEER_ALAT_ENVELOPE / max(abs_v * abs_v, 1.0)
        return clamp(math.atan(k_max * WHEELBASE) / STEER_K_FWD, 0.28, 1.0)

    def _slew_steer(self, target_steer: float, dt: float, abs_v: float = 0.0) -> float:
        rate = lerp(abs_v, 1.0, 3.2, STEER_SLEW_RATE, 0.95)
        lim = rate * dt
        self.steer = clamp(self.steer + clamp(target_steer - self.steer, -lim, lim), -1.0, 1.0)
        return self.steer

    def _steer_from_kappa(self, kappa: float, is_rev: bool) -> float:
        if not is_rev:
            return clamp(-math.atan(kappa * WHEELBASE) / STEER_K_FWD, -1.0, 1.0)
        k_eff = kappa * REV_POS_RATIO if kappa < 0.0 else kappa
        return clamp(-math.atan(k_eff * WHEELBASE) / STEER_K_REV, -1.0, 1.0)

    def hold_drive(self, dt: float, steer_target: float | None = 0.0) -> VehicleControl:
        self.throttle = 0.0
        self.stop_active = False
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        abs_v = abs(self.last_speed)
        if abs_v > 0.35:
            _, brk = self._step_brake_move(abs_v, 0.0, dt)
            st_tgt = self.steer if steer_target is None else steer_target
            return VehicleControl(
                gear=GearMode.DRIVE,
                throttle=0.0,
                brake=brk,
                steering=self._slew_steer(st_tgt, dt, abs_v),
            )
        self.brake = BRAKE_HOLD_FLAT
        return VehicleControl(
            gear=GearMode.DRIVE,
            throttle=0.0,
            brake=BRAKE_HOLD_FLAT,
            steering=self._slew_steer(0.0 if steer_target is None else steer_target, dt),
        )

    def lock_parking(self, msg: SimCarMsg, dt: float) -> VehicleControl:
        """先稳停再切 P 挡，仅收到 gear==PARKING 真实回显后才下发 brake=1.0。"""
        self.throttle = 0.0
        self.stop_active = False
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        if msg.main_vehicle.gear == GearMode.PARKING:
            self.brake = 1.0
            return VehicleControl(gear=GearMode.PARKING, throttle=0.0, brake=1.0, steering=0.0)
        if self.still_sec >= 0.25:
            self.brake = BRAKE_HOLD_FLAT
            return VehicleControl(gear=GearMode.PARKING, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=0.0)
        return self.hold_drive(dt, steer_target=0.0)

    def _step_brake_move(self, abs_v: float, target_v: float, dt: float, a_req: float | None = None) -> tuple[float, float]:
        self.throttle = 0.0
        if abs_v <= 0.16 and target_v <= 0.05:
            self.brake = BRAKE_HOLD_FLAT
            return 0.0, self.brake
        if self.raw_acc < DECEL_HARD_CUT or (abs_v > 0.25 and abs(self.raw_acc) > 3.5):
            self.brake *= 0.45
            self.brake_cut_timer = 0.07
            return 0.0, 0.0
        if self.brake_cut_timer > 0.0:
            self.brake = max(0.0, self.brake - BRAKE_RATE_DOWN * 0.4 * dt)
            return 0.0, 0.0

        brk_scale = lerp(self.scene_thr_scale, 0.48, 0.95, 0.55, 1.0)
        brk_cap = BRAKE_MAX_MOVE * brk_scale
        if abs_v > 4.5:
            brk_cap = min(brk_cap, lerp(abs_v, 4.5, 7.5, brk_cap, 0.046))
        if abs_v < 0.55:
            brk_cap = min(brk_cap, lerp(abs_v, 0.18, 0.55, BRAKE_HOLD_FLAT, brk_cap))
        if a_req is not None:
            acc_err = self.meas_acc - clamp(a_req, -STOP_MAX_DEC, -0.50)
            if acc_err > 0.05:
                self.brake = min(brk_cap, self.brake + clamp(acc_err * 0.048, 0.003, 0.075) * dt)
            elif acc_err < -0.05:
                self.brake = max(0.0, self.brake + clamp(acc_err * 0.085, -0.22, -0.005) * dt)
            return 0.0, min(self.brake, brk_cap)

        overspeed = max(0.0, abs_v - target_v - 0.15)
        des_brk = min(brk_cap, overspeed * 0.024)
        if self.meas_acc < DECEL_SOFT_LIMIT:
            self.brake = max(0.0, self.brake - BRAKE_RATE_DOWN * dt)
        elif self.meas_acc < DECEL_TARGET:
            self.brake = max(0.0, self.brake - BRAKE_RATE_DOWN * 0.25 * dt)
        elif des_brk > self.brake:
            self.brake = min(des_brk, self.brake + BRAKE_RATE_UP * dt)
        else:
            self.brake = max(des_brk, self.brake - BRAKE_RATE_DOWN * dt)
        return 0.0, self.brake

    def _step_longitudinal(
        self,
        signed_speed: float,
        target_v: float,
        dt: float,
        stop_dist: float | None = None,
        is_rev: bool = False,
        allow_high_gear: bool = False,
    ) -> tuple[float, float]:
        """平地 1 挡 / 2 挡高速 / 倒挡统一纵向闭环。"""
        v_dir = (-signed_speed) if is_rev else signed_speed
        v_pos = max(0.0, v_dir)
        s_gain = self.scene_thr_scale
        if allow_high_gear and (not is_rev):
            self.high_gear_enabled = True

        # 1) 闭环定点刹停
        if stop_dist is not None:
            if stop_dist <= 0.12 or (stop_dist <= 0.24 and v_pos <= 0.20):
                self.stop_active = True
                self.upshift_phase = "IDLE"
                self.upshift_timer = 0.0
                if v_pos <= 0.18:
                    self.throttle = 0.0
                    self.brake = BRAKE_HOLD_FLAT
                    return 0.0, self.brake
                return self._step_brake_move(v_pos, 0.0, dt, a_req=-STOP_MAX_DEC)
            a_kin = -(v_pos * v_pos) / (2.0 * max(0.05, stop_dist - 0.12 * v_pos))
            if a_kin <= -STOP_COMFORT_DEC:
                self.stop_active = True
            elif self.stop_active and a_kin > -0.35 and stop_dist > 0.18:
                self.stop_active = False
                self.brake = 0.0
            if self.stop_active:
                self.upshift_phase = "IDLE"
                self.upshift_timer = 0.0
                if self.throttle > 0.003:
                    self.throttle = max(0.0, self.throttle - 1.2 * dt)
                    return self.throttle, 0.0
                return self._step_brake_move(v_pos, 0.0, dt, a_req=a_kin)

        if target_v <= 0.05:
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            return self._step_brake_move(v_pos, 0.0, dt)

        # 2) 超速温和减速（2 挡收紧回拉门槛至 -0.16 防漂向 30 km/h 红线）
        err = target_v - v_pos
        if err < (-0.16 if (self.in_high_gear and not is_rev) else -0.25):
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.throttle = max(0.0, self.throttle - 0.8 * dt)
            if self.throttle > 0.003:
                return self.throttle, 0.0
            return self._step_brake_move(v_pos, target_v, dt)

        # 3) 破冰卸力/加速度快门
        self.brake = max(0.0, self.brake - BRAKE_RATE_DOWN * dt)
        if self.brake > 0.004:
            self.throttle = 0.0
            return 0.0, self.brake
        self.brake = 0.0

        if self.cut_timer > 0.0 or self.acc_cut_timer > 0.0:
            return 0.0, 0.0

        # 3b) 1->2 黄金脉冲升挡状态机
        if self.high_gear_enabled and (not is_rev):
            if self.upshift_phase == "COOLDOWN":
                self.upshift_timer += dt
                if self.upshift_timer >= 2.0:
                    self.upshift_phase, self.upshift_timer = "IDLE", 0.0
            shift_safe = (
                allow_high_gear
                and (not self.in_high_gear)
                and abs(self.steer) <= 0.16
                and target_v >= 5.5
                and (stop_dist is None or stop_dist > 34.0)
            )
            if shift_safe and self.upshift_phase == "IDLE" and self.at_1st_top_sec >= 0.06:
                self.upshift_phase, self.upshift_timer = "RAMP", 0.0
                logger.info("VLA_UPSHIFT_START v=%.2f tgt=%.2f str=%+.2f", v_pos, target_v, self.steer)
            if self.upshift_phase in ("RAMP", "HOLD", "WAIT", "PROBE"):
                if (not allow_high_gear) or abs(self.steer) > 0.22 or target_v < 5.0 or (stop_dist is not None and stop_dist <= 28.0):
                    self.upshift_phase, self.upshift_timer = "IDLE", 0.0
                    self.throttle = min(self.throttle, STAGE1_MAX_THR)
                elif self.upshift_phase == "RAMP":
                    self.throttle = min(UPSHIFT_TRIGGER_THR, self.throttle + 3.0 * dt)
                    if self.throttle >= UPSHIFT_TRIGGER_THR - 1e-4:
                        self.throttle, self.upshift_phase, self.upshift_timer = UPSHIFT_TRIGGER_THR, "HOLD", 0.0
                    return self.throttle, 0.0
                elif self.upshift_phase == "HOLD":
                    self.upshift_timer += dt
                    hold_t = min(0.11, UPSHIFT_HOLD_SEC + 0.030 * min(self.upshift_retries, 2))
                    if self.upshift_timer >= hold_t:
                        self.upshift_phase, self.upshift_timer, self.throttle = "WAIT", 0.0, UPSHIFT_WAIT_THR
                    else:
                        self.throttle = UPSHIFT_TRIGGER_THR
                    return self.throttle, 0.0
                else:
                    self.upshift_timer += dt
                    if self.upshift_phase == "WAIT":
                        self.throttle = UPSHIFT_WAIT_THR
                        if self.upshift_timer >= UPSHIFT_WAIT_SEC:
                            self.upshift_phase, self.upshift_timer, self.throttle = "PROBE", 0.0, max(STAGE1_MAX_THR, UPSHIFT_WAIT_THR)
                    else:
                        if self.upshift_timer >= 1.0:
                            self.upshift_retries += 1
                            self.upshift_phase, self.upshift_timer, self.throttle = "COOLDOWN", 0.0, STAGE1_MAX_THR
                            logger.info("VLA_UPSHIFT_RETRY #%d v=%.2f", self.upshift_retries, v_pos)
                            return self.throttle, 0.0
                        self.throttle = min(0.045 if v_pos >= 4.75 else STAGE1_MAX_THR, self.throttle + THR_RATE_STAGE2 * dt)
                    return (0.0, 0.0) if self.raw_acc > STAGE2_ACC_CUT else (self.throttle, 0.0)

        dir_acc = (-self.meas_acc) if is_rev else self.meas_acc
        dir_raw = (-self.raw_acc) if is_rev else self.raw_acc
        floor_1st = lerp(s_gain, 0.50, 0.90, 0.0024, 0.0050)
        launch_soft = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_SOFT, 1.80)
        launch_cut = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_CUT, 2.20) if not is_rev else lerp(s_gain, 0.50, 0.90, 2.05, 2.60)

        # 4a) 2 挡高速巡航与低速重起步闭环
        if self.in_high_gear and (not is_rev):
            relaunch_low = v_pos < 1.8
            s2_top = lerp(s_gain, 0.50, 0.90, 0.095, STAGE2_MAX_THR)
            max_thr2 = lerp(v_pos, 4.8, 7.2, min(0.095, s2_top), s2_top)
            if self.throttle > max_thr2:
                self.throttle = max(max_thr2, self.throttle - 0.60 * dt)
            cruise_thr = lerp(s_gain, 0.50, 0.90, 0.018, 0.028)
            des_thr = clamp(cruise_thr + (err * 0.036 if err >= 0.0 else err * 0.18), 0.0, max_thr2)
            if self.relaunch_armed and v_pos < 0.03:
                self.throttle = max(self.throttle, STATIC_START_THR)
                rate_up = 0.009 if self.throttle < 0.014 else 0.025
            elif relaunch_low:
                rate_up = 0.028
            else:
                rate_up = THR_RATE_STAGE2
            soft_lim = launch_soft if relaunch_low else STAGE2_ACC_SOFT
            trim_floor = (0.004 * s_gain) if relaunch_low else POST_SHIFT_RESUME_THR
            trim_rate = (0.0045 * s_gain) if relaunch_low else 0.14
            if dir_acc > soft_lim:
                self.throttle = max(trim_floor, self.throttle - trim_rate * dt)
            elif self.acc_hold_timer > 0.0:
                self.throttle = min(self.throttle, des_thr)
            elif des_thr > self.throttle:
                self.throttle = min(des_thr, self.throttle + rate_up * dt)
            else:
                self.throttle = max(des_thr, self.throttle - 0.60 * dt)
            acc_cut = launch_cut if relaunch_low else STAGE2_ACC_CUT
            if dir_raw > 4.05 and v_pos > 0.08:
                self.throttle = max(trim_floor, self.throttle * 0.65)
                self.acc_cut_timer = 0.08
                return 0.0, 0.0
            if dir_raw > acc_cut and v_pos > 0.06:
                self.throttle = max(trim_floor, self.throttle * 0.78)
                self.acc_hold_timer = 0.12
            return self.throttle, 0.0

        # 4b) 1 挡 / 倒挡破冰与稳态巡航
        if not self.broke_static:
            if is_rev:
                start_thr = max(0.0022, self.calib_break_thr * 0.72, self.rev_break_thr * 0.84)
                des_thr = max(0.0145, self.calib_break_thr * 1.25)
                rate_up = 0.0065
            elif self.break_calibrated:
                start_thr = max(STATIC_START_THR, self.calib_break_thr * 0.72)
                des_thr = STATIC_PEAK_THR
                rate_up = 0.0052
            else:
                start_thr = STATIC_START_THR
                des_thr = STATIC_PEAK_THR
                rate_up = STATIC_RAMP_RATE
            self.throttle = max(self.throttle, start_thr)
            if self.high_gear_enabled and (not is_rev) and v_pos <= 0.02 and self.throttle >= STATIC_PEAK_THR - 0.0005:
                self.flat_stall_sec += dt
                if self.flat_stall_sec >= 0.65:
                    self.in_high_gear = True
                    self.broke_static = True
                    self.relaunch_armed = True
                    self.flat_stall_sec = 0.0
            else:
                self.flat_stall_sec = 0.0
        else:
            if err > 0.22 and dir_acc < 0.22 and dir_raw < 0.45 and self.acc_hold_timer <= 0.0:
                self.flat_stall_sec += dt
                if self.flat_stall_sec >= 0.25:
                    boost_cap = 0.0045 if is_rev else lerp(abs(self.steer), 0.35, 1.0, 0.0, 0.0048)
                    self.flat_boost = min(boost_cap, self.flat_boost + 0.0038 * dt)
            else:
                self.flat_stall_sec = 0.0
                if dir_acc > 0.85 or err < 0.05:
                    self.flat_boost = max(0.0, self.flat_boost - 0.012 * dt)

            if is_rev:
                base_roll = max(0.0042, self.calib_break_thr * 0.68, self.rev_break_thr * 0.78)
                cap = min(
                    0.0160,
                    max(base_roll + 0.0045, 0.0140 * lerp(s_gain, 0.50, 0.90, 0.78, 1.0)) + self.flat_boost,
                )
                des_thr = clamp(base_roll + max(0.0, err) * 0.0040 + self.flat_boost, base_roll, cap)
                rate_up = lerp(s_gain, 0.50, 0.90, 0.0042, 0.0065)
            else:
                steer_ff = (
                    lerp(abs(self.steer), 0.50, 0.95, 0.0, 0.0056 * s_gain)
                    if (abs(self.steer) > 0.50 and v_pos < 2.05 and err > 0.10 and dir_acc < 0.55)
                    else 0.0
                )
                if v_pos < 1.85:
                    cap_base = lerp(v_pos, 0.70, 1.85, 0.0086 * s_gain, 0.0132 * s_gain) + self.flat_boost + steer_ff
                else:
                    hi_thr_cap = lerp(s_gain, 0.50, 0.90, 0.0150, STAGE1_MAX_THR)
                    cap_base = lerp(v_pos, 1.85, 3.40, 0.0132 * s_gain, hi_thr_cap) + self.flat_boost + steer_ff
                s_mid = lerp(v_pos, 0.80, 3.60, s_gain, 1.0)
                base_cmd = (0.0086 + (err * 0.0024 if err >= 0.0 else err * 0.020)) * s_mid
                des_thr = min(
                    cap_base,
                    max(floor_1st if err < -0.05 else ROLLING_RESUME_THR * s_gain, base_cmd)
                    + self.flat_boost
                    + steer_ff,
                )
                r_low = lerp(s_gain, 0.50, 0.90, 0.0032, 0.0048)
                if steer_ff > 0.0:
                    r_low = max(r_low, 0.0082)
                rate_up = lerp(v_pos, 1.85, 2.85, r_low, 0.012)

        soft_lim = lerp(v_pos, 1.85, 3.0, launch_soft, CRUISE_ACC_SOFT)
        if dir_acc > soft_lim:
            self.throttle = max(floor_1st, self.throttle - 0.0045 * s_gain * dt)
            self.flat_boost = max(0.0, self.flat_boost - 0.012 * dt)
        elif self.acc_hold_timer > 0.0:
            self.throttle = min(self.throttle, des_thr)
        elif des_thr > self.throttle:
            self.throttle = min(des_thr, self.throttle + rate_up * dt)
        else:
            self.throttle = max(des_thr, self.throttle - 0.50 * dt)

        acc_cut = lerp(v_pos, 1.85, 3.0, launch_cut, CRUISE_ACC_CUT)
        if dir_raw > 3.10 and v_pos > 0.08:
            self.throttle = min(self.throttle * 0.65, ROLLING_RESUME_THR * 0.78)
            self.flat_boost *= 0.30
            self.acc_cut_timer = 0.08
            return 0.0, 0.0
        if dir_raw > acc_cut and v_pos > 0.06:
            self.throttle = max(floor_1st, self.throttle * 0.84)
            self.flat_boost *= 0.45
            self.acc_hold_timer = 0.14
        return self.throttle, 0.0

    def follow_path(
        self,
        msg: SimCarMsg,
        x: float,
        y: float,
        yaw: float,
        speed: float,
        dt: float,
        path: list[tuple[float, float]],
        v_max: float,
        stop_at_end: bool = True,
        tight_align: bool = False,
        v_ext_cap: float | None = None,
        stop_dist_override: float | None = None,
        allow_high_gear: bool = False,
    ) -> tuple[VehicleControl, float]:
        """纯追踪循迹 + 速度-舵角硬包络 + 弯道前瞻压速 + 闭环定点刹停，返回 (vc, remaining_dist)。"""
        if not path:
            return self.hold_drive(dt), 0.0

        near_i = min(range(len(path)), key=lambda i: (path[i][0] - x) ** 2 + (path[i][1] - y) ** 2)
        rem_dist = 0.0
        for i in range(near_i, len(path) - 1):
            rem_dist += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        direct_end = math.hypot(path[-1][0] - x, path[-1][1] - y)
        if near_i >= len(path) - 2:
            rem_dist = direct_end
            if len(path) >= 2:
                ex_t = path[-1][0] - path[-2][0]
                ey_t = path[-1][1] - path[-2][1]
                en = math.hypot(ex_t, ey_t)
                if en > 1e-4:
                    lon_rem = ((path[-1][0] - x) * ex_t + (path[-1][1] - y) * ey_t) / en
                    if lon_rem <= 0.05 and direct_end < 1.8:
                        rem_dist = 0.0

        abs_v = abs(speed)
        if allow_high_gear and (not tight_align):
            ld = clamp(2.9 + 0.65 * max(0.0, speed), 2.8, 9.0)
        else:
            ld = clamp((2.1 if tight_align else 2.9) + 0.55 * max(0.0, speed), 2.1 if tight_align else 2.8, 6.0)
        tgt_i = near_i
        acc_s = 0.0
        while tgt_i < len(path) - 1 and acc_s < ld:
            acc_s += math.hypot(path[tgt_i + 1][0] - path[tgt_i][0], path[tgt_i + 1][1] - path[tgt_i][1])
            tgt_i += 1
        tx, ty = path[tgt_i]

        dx, dy = tx - x, ty - y
        c, s = math.cos(yaw), math.sin(yaw)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        l_dist = max(0.8, math.hypot(lx, ly))
        alpha = math.atan2(ly, lx)
        sin_eff = (1.0 if ly >= 0.0 else -1.0) if (lx < 0.0 and abs(alpha) > 0.5 * math.pi) else math.sin(alpha)
        kappa = 2.0 * sin_eff / l_dist
        raw_steer = 0.0 if (stop_at_end and direct_end < 1.2) else self._steer_from_kappa(kappa, is_rev=False)
        if allow_high_gear and abs_v > 5.0:
            k_cap = STEER_ALAT_ENVELOPE / max(abs_v * abs_v, 1.0)
            max_str = clamp(math.atan(k_cap * WHEELBASE) / STEER_K_FWD, 0.16, 1.0)
        else:
            max_str = self._steer_limit_for_speed(abs_v)
        steer = self._slew_steer(clamp(raw_steer, -max_str, max_str), dt, abs_v)

        if allow_high_gear:
            v_curv = math.sqrt(CURVE_A_LAT_MAX / max(abs(kappa), 1e-4))
            s_scan_max = max(14.0, 5.5 + (abs_v * abs_v) / 1.8)
            s_scan = 0.0
            for i in range(near_i + 1, len(path) - 1):
                s_scan += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                if s_scan > s_scan_max:
                    break
                ax, ay = path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]
                bx, by = path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]
                la, lb = math.hypot(ax, ay), math.hypot(bx, by)
                if la > 0.2 and lb > 0.2:
                    dth = abs(wrap_pi(math.atan2(by, bx) - math.atan2(ay, ax)))
                    k_i = dth / max(0.5, 0.5 * (la + lb))
                    if k_i > 0.015:
                        v_c = math.sqrt(CURVE_A_LAT_MAX / k_i)
                        v_lim_i = math.sqrt(v_c * v_c + 2.0 * 0.95 * max(0.0, s_scan - 3.0))
                        if v_lim_i < v_curv:
                            v_curv = v_lim_i
        else:
            k_max = abs(kappa)
            s_scan = 0.0
            for i in range(near_i + 1, len(path) - 1):
                s_scan += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                if s_scan > 12.0:
                    break
                ax, ay = path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1]
                bx, by = path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]
                la, lb = math.hypot(ax, ay), math.hypot(bx, by)
                if la > 0.2 and lb > 0.2:
                    dth = abs(wrap_pi(math.atan2(by, bx) - math.atan2(ay, ax)))
                    k_max = max(k_max, dth / max(0.5, 0.5 * (la + lb)))
            v_curv = math.sqrt(CURVE_A_LAT_MAX / max(k_max, 1e-4))

        steer_demand = max(abs(steer), abs(raw_steer))
        v_steer_base = max(V_CRUISE_MAX, v_max) if allow_high_gear else V_CRUISE_MAX
        v_steer = max(V_TURN_MIN, v_steer_base * (1.0 - 0.68 * steer_demand))
        v_tgt = min(v_max, v_curv, v_steer)
        if abs(alpha) > 0.35:
            v_tgt = min(v_tgt, lerp(abs(alpha), 0.35, 1.10, 2.0, V_TURN_MIN))
        if stop_at_end and rem_dist < 4.5:
            v_tgt = min(v_tgt, lerp(rem_dist, 0.5, 4.5, 0.75, 2.2))
        if v_ext_cap is not None:
            v_tgt = min(v_tgt, max(0.0, v_ext_cap))

        if msg.main_vehicle.gear != GearMode.DRIVE:
            if self.still_sec >= 0.20:
                return VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer), rem_dist
            return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer), rem_dist

        eff_stop_dist: float | None = rem_dist if stop_at_end else None
        if stop_dist_override is not None:
            eff_stop_dist = stop_dist_override if eff_stop_dist is None else min(eff_stop_dist, stop_dist_override)

        thr, brk = self._step_longitudinal(
            speed, v_tgt, dt, stop_dist=eff_stop_dist, is_rev=False, allow_high_gear=allow_high_gear
        )
        return VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer), rem_dist

    def step_reverse(
        self,
        msg: SimCarMsg,
        dt: float,
        steer_cmd: float,
        target_v: float = V_REVERSE,
        stop_dist: float | None = None,
    ) -> VehicleControl:
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        steer = self._slew_steer(steer_cmd, dt)
        if msg.main_vehicle.gear != GearMode.REVERSE:
            self.throttle = 0.0
            if self.still_sec >= 0.22:
                return VehicleControl(gear=GearMode.REVERSE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer)
            _, brk = self._step_brake_move(abs(float(msg.main_vehicle.speed)), 0.0, dt)
            return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=steer)
        thr, brk = self._step_longitudinal(
            float(msg.main_vehicle.speed), target_v, dt, stop_dist=stop_dist, is_rev=True
        )
        return VehicleControl(gear=GearMode.REVERSE, throttle=thr, brake=brk, steering=steer)


# ==================== 场景识别与主运行循环 ====================
def detect_vla_task_kind(static_data: SceneStaticData) -> str:
    ext = static_data.vla_extension
    if ext is None:
        return "non_vla"
    if ext.buildings:
        return "text_nav"
    return "unsupported_patrol"


def run_episode(ep_idx: int, vision: AsyncVisionWorker):
    from vla_tasks import create_vla_task

    api = SceneAPI()
    chassis = VLAChassis()
    try:
        print(f"[VLA-TextNav 第 {ep_idx} 局] 等待连接仿真器 (127.0.0.1:5061)...", flush=True)
        api.connect()
        vision.reset_episode()
        static_data = api.get_scene_static_data()
        kind = detect_vla_task_kind(static_data)
        if kind != "text_nav":
            logger.warning("当前非文本导航场景 (kind=%s)，请改用 run_vla_static.bat 或 run_vla_dynamic.bat！", kind)
            print(f"[警告] 当前非文本导航场景 (kind={kind})，请改用 run_vla_static.bat 或 run_vla_dynamic.bat！", flush=True)
        task = create_vla_task(kind, static_data, vision)

        frame_idx = 0
        prev_t = -1.0
        last_log_t = -1.0
        max_v = 0.0
        tx_count = 0
        sub_name = ""

        for msg, cam_frames in api.main_loop():
            frame_idx += 1
            raw_now_t = float(msg.scene_status.used_time)
            if prev_t > 5.0 and raw_now_t < prev_t - 1.0:
                logger.warning("ROUND_RESTART detected: prev_t=%.2f -> now_t=%.2f", prev_t, raw_now_t)
                chassis.reset()
                vision.reset_episode()
                task.on_round_restart(msg)
                last_log_t = -1.0
                max_v = 0.0

            x, y, yaw, speed, dt, now_t = chassis.update_kinematics(msg)
            if chassis.frame_idx >= 8 or chassis.pos_speed >= 0.5 * abs(speed):
                max_v = max(max_v, abs(speed))
            if frame_idx == 1:
                sub_name = msg.scene_status.sub_scene_name or kind
                logger.info(
                    "=== VLA-TEXTNAV EP %d START kind=%s sub='%s' tlimit=%.1f spawn=(%.2f,%.2f) ori_z=%.1f ===",
                    ep_idx, kind, sub_name, msg.scene_status.time_limit, x, y, msg.pose_gnss.ori_z,
                )
                print(
                    f"[VLA-TextNav 第 {ep_idx} 局已连接] kind={kind} sub='{sub_name}' "
                    f"spawn=({x:.1f},{y:.1f}) tlimit={msg.scene_status.time_limit:.0f}s",
                    flush=True,
                )
            prev_t = now_t

            cam_imgs = {cf.id: cf.frame for cf in (cam_frames or [])}
            cam_infos = {c.id: c for c in (msg.sensor.ego_rgb_cams or [])}

            vc, vla_ext = task.step(msg, cam_imgs, cam_infos, chassis, x, y, yaw, speed, dt, now_t)
            if vla_ext is not None:
                tx_count += 1
                logger.info("VLA_TX t=%.2f phase=%s payload=%s", now_t, task.phase, vla_ext.model_dump(by_alias=True, exclude_none=True))
            api.set_vehicle_control(vc, vla_extension=vla_ext)

            if abs(chassis.raw_acc) >= 3.2:
                logger.warning(
                    "PEAK_ACC t=%6.2f ph=%-12s v=%5.2f vy=%+5.2f raw_a=%+5.2f dt=%.3f g=%s thr=%.4f brk=%.3f str=%+.2f",
                    now_t, task.phase, speed, chassis.vel_y, chassis.raw_acc, dt,
                    vc.gear.name[0], vc.throttle, vc.brake, vc.steering,
                )
            if now_t - last_log_t >= 0.5 or frame_idx <= 3:
                last_log_t = now_t
                hg_tag = (
                    f" hg={int(chassis.in_high_gear)}"
                    + (f"[{chassis.upshift_phase}]" if chassis.upshift_phase != "IDLE" else "")
                    if chassis.high_gear_enabled
                    else ""
                )
                logger.info(
                    "t=%6.2f ph=%-12s pos=(%6.2f,%6.2f) yaw=%6.1f v=%5.2f vy=%+5.2f a=%+5.2f raw_a=%+5.2f "
                    "g=%s thr=%.4f brk=%.3f str=%+.2f%s",
                    now_t, task.phase, x, y, math.degrees(yaw), speed, chassis.vel_y, chassis.meas_acc, chassis.raw_acc,
                    vc.gear.name[0], vc.throttle, vc.brake, vc.steering, hg_tag,
                )

        logger.info(
            "=== VLA-TEXTNAV EP %d END kind=%s frames=%d max_v=%.2f peak_|vy|=%.2f peak_|raw_a|=%.2f tx=%d final_phase=%s ===",
            ep_idx, kind, frame_idx, max_v, chassis.peak_lat_speed, chassis.peak_raw_acc, tx_count, task.phase,
        )
        print(
            f"[VLA-TextNav 第 {ep_idx} 局结束] frames={frame_idx} max_v={max_v:.2f}m/s "
            f"peak_|raw_a|={chassis.peak_raw_acc:.2f}m/s² tx={tx_count} phase={task.phase}",
            flush=True,
        )
    finally:
        for sock in (getattr(api, "_model_socket", None), getattr(api, "_streaming_socket", None)):
            try:
                if sock is not None:
                    sock.close()
            except Exception:
                pass


def main():
    print("=" * 64, flush=True)
    print("  AIC 套二 VLA · 入口3：文本导航 2 档高速瘦身独立版 (vla_textnav/)", flush=True)
    print("  覆盖：文本导航与规范停车任务（<=27km/h 遇障退速 / 精准泊车）", flush=True)
    print("  后台正在预热 vla_det.onnx + YOLOX-Nano + RapidOCR...", flush=True)
    print("=" * 64, flush=True)
    vision = AsyncVisionWorker()
    ep = 1
    try:
        while True:
            try:
                run_episode(ep, vision)
            except Exception as exc:
                logger.exception("VLA-TextNav EP %d error", ep)
                print(f"[VLA-TextNav 第 {ep} 局异常断开] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(0.5)
            ep += 1
    except KeyboardInterrupt:
        print("\n[VLA-TextNav] 收到退出指令，正在关闭...", flush=True)
    finally:
        vision.stop()


if __name__ == "__main__":
    main()
