"""套二 VLA · 入口2：纯静态巡检瘦身独立版（无移动 SUV 场景专用）。

覆盖场景：停车区违规检测任务（一/二）、功能区合规检测任务（一/二）。
严格物理隔离于套一基线 (main.py)、高分动态封存版 (vla_dynamic_frozen/) 与文本导航版 (vla_textnav/)，
仅共享只读视觉权重 models/vla_det.onnx，彻底移除 2 挡高速、文本导航与移动车博弈逻辑。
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
from metacar.models import RegionType

from vla_vision import AsyncVisionWorker

# ==================== 纯静态巡检控车核心参数（1 挡稳态 + 闭环制动） ====================
V_CRUISE_MAX = 4.45           # 1 挡直道巡航上限 (m/s，1 挡极速 4.78 m/s)
V_TURN_MIN = 1.65             # 满舵最低过弯车速 (m/s，1.65²/3.6=0.756 < 0.78 守住侧滑包络)
V_REVERSE = 1.15              # 脱困倒车目标速 (m/s)

STATIC_START_THR = 0.0015     # 静摩擦起步起始油门
STATIC_PEAK_THR = 0.0115      # 平地破冰参考油门上限
STATIC_RAMP_RATE = 0.0019     # 静摩擦蓄力斜率 (/s，杜绝单帧弹射 +6.1 m/s²)
BREAKAWAY_CUT_SEC = 0.34      # 破冰卸力上限时长 (s，按 scene_thr_scale 在 0.22~0.34s 线性插值)
ROLLING_RESUME_THR = 0.0052   # 破冰卸力后接油记忆上限（严禁清零 self.throttle，防滑停死循环）
STAGE1_MAX_THR = 0.019        # 1 挡油门上限
LAUNCH_ACC_SOFT = 1.55        # 低速加速软限幅 (m/s²)
LAUNCH_ACC_CUT = 1.95         # 低速单帧加速软降门槛 (m/s²)
CRUISE_ACC_SOFT = 2.05        # 巡航加速软限幅 (m/s²)
CRUISE_ACC_CUT = 3.20         # 巡航单帧加速软降门槛 (m/s²)

# 物理闭环定点刹停与驻停（避开 DRIVE brk>=0.075 引发 ±6~7.7 m/s² 轮速抖动）
DECEL_TARGET = -1.75          # 常规舒适减速度上限 (m/s²)
DECEL_SOFT_LIMIT = -2.25      # 常规刹车回退门槛 (m/s²)
DECEL_HARD_CUT = -3.20        # 单帧急减快门 (m/s²)
STOP_COMFORT_DEC = 0.85       # 定点刹停启动舒适减速度 (m/s²)
STOP_MAX_DEC = 2.35           # 定点刹停最大目标减速度 (m/s²)
BRAKE_MAX_MOVE = 0.058        # 行驶制动上限（按动力组缩放）
BRAKE_RATE_UP = 0.055         # 加刹斜率 (/s)
BRAKE_RATE_DOWN = 0.22        # 松刹斜率 (/s)
BRAKE_HOLD_FLAT = 0.022       # 平地 DRIVE 驻停轻刹（防轮速震荡）

# 转向标定（实车标定的前进/倒车转向增益）
WHEELBASE = 2.85
STEER_K_FWD = 0.704
STEER_K_REV = 0.599
REV_POS_RATIO = 1.24
STEER_SLEW_RATE = 2.00        # 低速方向盘变化率 (/s，随车速线性收窄防中速猛打搓胎)
CURVE_A_LAT_MAX = 1.35        # 弯道侧向加速度上限 (m/s²)
STEER_ALAT_ENVELOPE = 0.78    # 转向执行器速度耦合硬包络 (m/s²)

GRID_RES_M = 1.0              # 追车 A* 栅格分辨率 (m)
# ======================================================================================

logging.basicConfig(
    filename="vla_autodrive.log",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    encoding="utf-8",
)
logger = logging.getLogger("vla_static")


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 <= x0:
        return y0
    return y0 + clamp((x - x0) / (x1 - x0), 0.0, 1.0) * (y1 - y0)


# ==================== 2D 占据栅格、A* 与圆角矩形跑道几何 ====================
@dataclass
class RectObstacle:
    cx: float
    cy: float
    yaw: float
    hl: float   # 半长（沿 yaw 轴）
    hw: float   # 半宽（沿 yaw + 90° 轴）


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
    inflate: float = 2.10,
    soft_margin: float = 3.60,
    res: float = GRID_RES_M,
) -> list[tuple[float, float]]:
    """带障碍软排斥与拉直平滑的 2D 8 邻域 A* 追车路径规划。"""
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


def build_rounded_rect_loop(
    rect: RectObstacle,
    inset_x: float,
    inset_y: float,
    corner_r: float,
    step: float = 1.0,
) -> list[tuple[float, float]]:
    """生成位于区域内缩边界上的光滑圆角矩形闭合跑道（逆时针 CCW，曲率处处满足最小转弯半径）。"""
    hx = max(4.0, rect.hl - inset_x)
    hy = max(4.0, rect.hw - inset_y)
    rc = max(1.0, min(corner_r, 0.62 * hx, 0.62 * hy))
    ix, iy = hx - rc, hy - rc
    corners = (
        (ix, -iy, -0.5 * math.pi, 0.0),
        (ix, iy, 0.0, 0.5 * math.pi),
        (-ix, iy, 0.5 * math.pi, math.pi),
        (-ix, -iy, math.pi, 1.5 * math.pi),
    )
    local_pts: list[tuple[float, float]] = []
    arc_n = max(4, int(math.ceil(0.5 * math.pi * rc / max(0.5, step))))
    for cx_c, cy_c, a0, a1 in corners:
        for k in range(arc_n + 1):
            ang = a0 + (a1 - a0) * (k / arc_n)
            local_pts.append((cx_c + rc * math.cos(ang), cy_c + rc * math.sin(ang)))
    local_pts.append(local_pts[0])
    dense = resample_path(local_pts, step=step)
    if len(dense) > 2 and math.hypot(dense[-1][0] - dense[0][0], dense[-1][1] - dense[0][1]) < 0.5 * step:
        dense.pop()
    c, s = math.cos(rect.yaw), math.sin(rect.yaw)
    return [(rect.cx + lx * c - ly * s, rect.cy + lx * s + ly * c) for lx, ly in dense]


def append_smooth_centerline(
    rect: RectObstacle,
    loop_pts: list[tuple[float, float]],
    inset_x: float,
    inset_y: float,
    corner_r: float,
    step: float = 1.0,
) -> list[tuple[float, float]]:
    """在大尺寸巡检环跑道末尾接出 C1 连续圆弧切入场心中线，覆盖中央盲区且零原地掉头。"""
    n = len(loop_pts)
    if n < 12:
        return list(loop_pts)
    hx = max(4.0, rect.hl - inset_x)
    hy = max(4.0, rect.hw - inset_y)
    rc = max(1.0, min(corner_r, 0.62 * hx, 0.62 * hy))
    c, s = math.cos(rect.yaw), math.sin(rect.yaw)

    def to_local(pt: tuple[float, float]) -> tuple[float, float]:
        dx, dy = pt[0] - rect.cx, pt[1] - rect.cy
        return dx * c + dy * s, -dx * s + dy * c

    def to_world(lx: float, ly: float) -> tuple[float, float]:
        return rect.cx + lx * c - ly * s, rect.cy + lx * s + ly * c

    tail_local: list[tuple[float, float]] = [to_local(p) for p in loop_pts]
    arc_spec = None
    for k in range(n):
        p0 = to_local(loop_pts[k])
        p1 = to_local(loop_pts[(k + 1) % n])
        ds = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if ds < 1e-4:
            continue
        tx, ty = (p1[0] - p0[0]) / ds, (p1[1] - p0[1]) / ds
        lx, ly = p0
        tail_local.append(p0)
        if abs(lx + hx) < 0.8 and ty > 0.7 and abs(ly + rc) < 1.0:
            arc_spec = (-hx + rc, -rc, math.pi, 0.5 * math.pi, (+hx - 2.5, 0.0))
        elif abs(lx + hx) < 0.8 and ty < -0.7 and abs(ly - rc) < 1.0:
            arc_spec = (-hx + rc, +rc, math.pi, 1.5 * math.pi, (+hx - 2.5, 0.0))
        elif abs(lx - hx) < 0.8 and ty > 0.7 and abs(ly + rc) < 1.0:
            arc_spec = (+hx - rc, -rc, 0.0, 0.5 * math.pi, (-hx + 2.5, 0.0))
        elif abs(lx - hx) < 0.8 and ty < -0.7 and abs(ly - rc) < 1.0:
            arc_spec = (+hx - rc, +rc, 0.0, -0.5 * math.pi, (-hx + 2.5, 0.0))
        elif abs(ly + hy) < 0.8 and tx > 0.7 and abs(lx + rc) < 1.0:
            arc_spec = (-rc, -hy + rc, -0.5 * math.pi, 0.0, (0.0, +hy - 2.5))
        elif abs(ly + hy) < 0.8 and tx < -0.7 and abs(lx - rc) < 1.0:
            arc_spec = (+rc, -hy + rc, -0.5 * math.pi, -math.pi, (0.0, +hy - 2.5))
        elif abs(ly - hy) < 0.8 and tx > 0.7 and abs(lx + rc) < 1.0:
            arc_spec = (-rc, +hy - rc, 0.5 * math.pi, 0.0, (0.0, -hy + 2.5))
        elif abs(ly - hy) < 0.8 and tx < -0.7 and abs(lx - rc) < 1.0:
            arc_spec = (+rc, +hy - rc, 0.5 * math.pi, math.pi, (0.0, -hy + 2.5))
        if arc_spec is not None:
            break

    if arc_spec is None:
        return list(loop_pts)

    acx, acy, a0, a1, end_pt = arc_spec
    arc_n = max(6, int(math.ceil(0.5 * math.pi * rc / max(0.5, step))))
    for m in range(1, arc_n + 1):
        ang = a0 + (a1 - a0) * (m / arc_n)
        tail_local.append((acx + rc * math.cos(ang), acy + rc * math.sin(ang)))
    tail_local.append(end_pt)
    dense = resample_path(tail_local, step=step)
    return [to_world(lx, ly) for lx, ly in dense]


# ==================== 纯静态巡检 1 挡底盘控制器 ====================
class VLAChassis:
    """1 挡自适应双动力破冰、闭环定点刹停、满舵限速、真倒车与纯静态阿克曼圆弧避障。"""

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
        self.scene_thr_scale = 0.65   # 首次破冰前偏保守，自动标定后贴合真实动力组 (0.48~1.05)
        self.cut_timer = 0.0
        self.acc_cut_timer = 0.0
        self.acc_hold_timer = 0.0
        self.brake_cut_timer = 0.0
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.last_rollout_k = 0.0
        self.avoid_side_lock = 0
        self.avoid_lock_timer = 0.0
        self.last_gear = GearMode.DRIVE
        self.stop_active = False
        self.still_sec = 0.0
        self.frame_idx = 0

    def update_kinematics(self, msg: SimCarMsg) -> tuple[float, float, float, float, float, float]:
        """更新真实 dt、加速度估计与位姿，返回 (x, y, yaw, speed, dt, now_t)。"""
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

        # 0.25 s 世界位置窗口真值静速（免疫 Unity 静止轮速底噪尖峰）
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

        # 1 挡/倒挡破冰与 AUTO_CALIB
        abs_v = abs(speed)
        is_rev_gear = cur_gear == GearMode.REVERSE
        if self.broke_static and abs_v < 0.015 and self.still_sec >= 0.40:
            self.broke_static = False
            self.flat_stall_sec = 0.0
        if (not self.broke_static) and abs_v >= 0.020 and self.throttle >= 0.0032 and self.brake <= 0.001:
            if self.frame_idx >= 5 and (abs_v >= 0.030 or self.pos_speed >= 0.015):
                self.broke_static = True
                break_thr = max(0.002, self.throttle)
                if is_rev_gear:
                    self.rev_break_thr = max(self.rev_break_thr, break_thr)
                    self.throttle = min(break_thr, max(0.0046, self.rev_break_thr * 0.86))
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

        self.cut_timer = max(0.0, self.cut_timer - dt)
        self.acc_cut_timer = max(0.0, self.acc_cut_timer - dt)
        self.acc_hold_timer = max(0.0, self.acc_hold_timer - dt)
        self.brake_cut_timer = max(0.0, self.brake_cut_timer - dt)
        self.avoid_lock_timer = max(0.0, self.avoid_lock_timer - dt)
        if self.avoid_lock_timer <= 0.0:
            self.avoid_side_lock = 0
        return x, y, yaw, speed, dt, now_t

    def _steer_limit_for_speed(self, abs_v: float) -> float:
        """基于侧向加速度包络限制高速最大舵角，消除 v>2.2m/s 满舵搓胎急减。"""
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
        """平地 DRIVE 驻停（静止用 brk=0.022 防轮速震荡；行进中走平顺减速防阶跃急减）。"""
        self.throttle = 0.0
        self.stop_active = False
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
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

    def _step_brake_move(self, abs_v: float, target_v: float, dt: float, a_req: float | None = None) -> tuple[float, float]:
        """平顺制动（避免单帧阶跃导致 |a|>5 m/s²）。"""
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
    ) -> tuple[float, float]:
        """平地 1 挡 / 倒挡纵向闭环（signed_speed 沿期望行驶方向为正）。"""
        v_dir = (-signed_speed) if is_rev else signed_speed
        v_pos = max(0.0, v_dir)
        s_gain = self.scene_thr_scale

        # 1) 闭环定点刹停
        if stop_dist is not None:
            if stop_dist <= 0.12 or (stop_dist <= 0.24 and v_pos <= 0.20):
                self.stop_active = True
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
                if self.throttle > 0.003:
                    self.throttle = max(0.0, self.throttle - 1.2 * dt)
                    return self.throttle, 0.0
                return self._step_brake_move(v_pos, 0.0, dt, a_req=a_kin)

        if target_v <= 0.05:
            return self._step_brake_move(v_pos, 0.0, dt)

        # 2) 超速温和减速
        err = target_v - v_pos
        if err < -0.25:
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

        dir_acc = (-self.meas_acc) if is_rev else self.meas_acc
        dir_raw = (-self.raw_acc) if is_rev else self.raw_acc
        floor_1st = lerp(s_gain, 0.50, 0.90, 0.0024, 0.0050)
        launch_soft = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_SOFT, 1.80)
        launch_cut = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_CUT, 2.20) if not is_rev else lerp(s_gain, 0.50, 0.90, 2.05, 2.60)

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
    ) -> tuple[VehicleControl, float]:
        """纯追踪低速循迹（供功能区入口读规则牌缓行靠近使用）。"""
        if not path:
            return self.hold_drive(dt), 0.0

        near_i = min(range(len(path)), key=lambda i: (path[i][0] - x) ** 2 + (path[i][1] - y) ** 2)
        rem_dist = 0.0
        for i in range(near_i, len(path) - 1):
            rem_dist += math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1])
        direct_end = math.hypot(path[-1][0] - x, path[-1][1] - y)
        if near_i >= len(path) - 2:
            rem_dist = direct_end

        abs_v = abs(speed)
        ld = clamp(2.9 + 0.55 * max(0.0, speed), 2.8, 6.0)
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
        max_str = self._steer_limit_for_speed(abs_v)
        steer = self._slew_steer(clamp(raw_steer, -max_str, max_str), dt, abs_v)

        v_curv = math.sqrt(CURVE_A_LAT_MAX / max(abs(kappa), 1e-4))
        v_steer = max(V_TURN_MIN, V_CRUISE_MAX * (1.0 - 0.68 * max(abs(steer), abs(raw_steer))))
        v_tgt = min(v_max, v_curv, v_steer)
        if abs(alpha) > 0.35:
            v_tgt = min(v_tgt, lerp(abs(alpha), 0.35, 1.10, 2.0, V_TURN_MIN))
        if stop_at_end and rem_dist < 4.5:
            v_tgt = min(v_tgt, lerp(rem_dist, 0.5, 4.5, 0.75, 2.2))

        if msg.main_vehicle.gear != GearMode.DRIVE:
            if self.still_sec >= 0.20:
                return VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer), rem_dist
            return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer), rem_dist

        thr, brk = self._step_longitudinal(
            speed, v_tgt, dt, stop_dist=(rem_dist if stop_at_end else None), is_rev=False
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
        """规范倒车控制（先停稳等待 REVERSE 真实回显，再正目标速低速倒车）。"""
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

    def follow_rollout(
        self,
        msg: SimCarMsg,
        x: float,
        y: float,
        yaw: float,
        speed: float,
        dt: float,
        goal_xy: tuple[float, float],
        goal_yaw: float | None,
        avoid_rects: list[RectObstacle],
        static_cars: list[tuple[float, float, float]],
        v_max: float,
        stop_at_goal: bool = False,
        bounds_rect: RectObstacle | None = None,
        zone_rect: RectObstacle | None = None,
    ) -> tuple[VehicleControl, dict]:
        """纯静态阿克曼前向圆弧采样局部规划器（R_min=3.6m，2-disk 车身包络，零移动车幻影干扰）。"""
        gx, gy = goal_xy
        dist_goal = math.hypot(gx - x, gy - y)
        abs_v = abs(speed)
        ego_fx, ego_fy = math.cos(yaw), math.sin(yaw)
        lon_g = (gx - x) * ego_fx + (gy - y) * ego_fy
        ang_g = abs(wrap_pi(math.atan2(gy - y, gx - x) - yaw)) if dist_goal > 0.2 else 0.0
        goal_in_front = lon_g > 0.2 and ang_g < 0.85

        s_hor = clamp(5.2 + 1.45 * max(0.0, speed), 5.2, 12.0)
        if stop_at_goal and goal_in_front:
            s_hor = min(s_hor, max(2.4, dist_goal))
        n_steps = 10
        ds = s_hor / n_steps
        ego_disk_r = 1.15
        k_cands = (0.0, 0.04, -0.04, 0.09, -0.09, 0.145, -0.145, 0.20, -0.20, 0.245, -0.245, 0.278, -0.278)
        min_req_free = min(s_hor, 3.6)
        straight_clr = 99.0

        goal_wall_d = -rect_clearance(gx, gy, bounds_rect) if bounds_rect is not None else 99.0
        goal_zone_clr = rect_clearance(gx, gy, zone_rect) if (bounds_rect is None and zone_rect is not None) else 99.0
        ego_zone_clr = (
            max(rect_clearance(x, y, zone_rect), rect_clearance(x + 1.45 * ego_fx, y + 1.45 * ego_fy, zone_rect))
            if (bounds_rect is None and zone_rect is not None)
            else -99.0
        )
        start_bd_wds = (
            (
                -rect_clearance(x, y, bounds_rect),
                -rect_clearance(x + 1.45 * ego_fx, y + 1.45 * ego_fy, bounds_rect),
            )
            if bounds_rect is not None
            else None
        )

        best_feasible = None   # (cost, k, eff_clr)
        best_fallback = None   # (fb_key, free_dist, k, min_clr)

        for k in k_cands:
            ax, ay, ayaw = x, y, yaw
            min_clr = 99.0
            min_wall_d = 99.0
            free_dist = s_hor
            collided = False

            for step_i in range(1, n_steps + 1):
                mid_yaw = ayaw + 0.5 * k * ds
                nx = ax + ds * math.cos(mid_yaw)
                ny = ay + ds * math.sin(mid_yaw)
                nyaw = wrap_pi(ayaw + k * ds)

                ca, sa = math.cos(nyaw), math.sin(nyaw)
                disks = ((nx, ny), (nx + 1.45 * ca, ny + 1.45 * sa))
                step_clr = 99.0
                step_wall_d = 99.0

                for disk_i, (px, py) in enumerate(disks):
                    if bounds_rect is not None:
                        wd = -rect_clearance(px, py, bounds_rect)
                        if wd < step_wall_d:
                            step_wall_d = wd
                        d_b = wd - ego_disk_r
                        if start_bd_wds is not None and start_bd_wds[disk_i] < ego_disk_r + 0.05 and wd > start_bd_wds[disk_i] + 0.02:
                            d_b = max(d_b, 0.05)
                        if d_b < step_clr:
                            step_clr = d_b
                    for r in avoid_rects:
                        d_r = rect_clearance(px, py, r) - ego_disk_r
                        if d_r < step_clr:
                            step_clr = d_r
                    for cx_o, cy_o, crad in static_cars:
                        d_c = math.hypot(px - cx_o, py - cy_o) - (crad + ego_disk_r)
                        if d_c < step_clr:
                            step_clr = d_c

                if step_clr < 0.0:
                    collided = True
                    free_dist = (step_i - 1) * ds
                    if step_i == 1:
                        min_clr = step_clr
                    break

                if step_clr < min_clr:
                    min_clr = step_clr
                if step_wall_d < min_wall_d:
                    min_wall_d = step_wall_d
                ax, ay, ayaw = nx, ny, nyaw

            if k == 0.0:
                straight_clr = min_clr

            fb_key = (free_dist, min_clr, -abs(k - self.last_rollout_k))
            if best_fallback is None or fb_key > best_fallback[0]:
                best_fallback = (fb_key, free_dist, k, min_clr)

            if free_dist < min_req_free:
                continue

            d_end = math.hypot(gx - ax, gy - ay)
            to_g = math.atan2(gy - ay, gx - ax) if d_end > 0.6 else (goal_yaw if goal_yaw is not None else ayaw)
            h_err = abs(wrap_pi(ayaw - to_g))
            yaw_align = abs(wrap_pi(ayaw - goal_yaw)) if (goal_yaw is not None and d_end < 4.5) else 0.0
            clr_pen = 2.8 * (1.35 - min_clr) ** 2 if min_clr < 1.35 else 0.0
            short_pen = 1.15 * (s_hor - free_dist) if collided else 0.0
            wall_pen = (
                0.45 * (5.5 - min_wall_d) ** 2
                if (bounds_rect is not None and goal_wall_d >= 4.5 and min_wall_d < 5.5)
                else 0.0
            )
            end_zone_clr = (
                max(
                    rect_clearance(ax, ay, zone_rect),
                    rect_clearance(ax + 1.45 * math.cos(ayaw), ay + 1.45 * math.sin(ayaw), zone_rect),
                )
                if (bounds_rect is None and zone_rect is not None)
                else -99.0
            )
            zone_thresh = max(-1.2, ego_zone_clr - 0.15)
            zone_out_pen = (
                3.2 * (end_zone_clr - zone_thresh) ** 2
                if (bounds_rect is None and zone_rect is not None and goal_zone_clr <= -1.0 and end_zone_clr > zone_thresh)
                else 0.0
            )
            wrong_way_pen = 2.4 * max(0.0, h_err - 1.35) if dist_goal > 2.8 else 0.0
            use_hyst = ang_g < 1.10 and self.avoid_lock_timer > 0.0 and self.avoid_side_lock != 0
            hyst_pen = 2.4 if (use_hyst and k * self.avoid_side_lock < -0.02) else 0.0
            smooth_pen = 0.65 * abs(k) + 2.2 * abs(k - self.last_rollout_k)
            cost = (
                1.0 * d_end + 1.85 * h_err + 0.55 * yaw_align
                + clr_pen + short_pen + wall_pen + zone_out_pen + wrong_way_pen + hyst_pen + smooth_pen
            )
            eff_clr = min(min_clr, max(0.05, 0.25 * (free_dist - min_req_free))) if collided else min_clr
            if best_feasible is None or cost < best_feasible[0]:
                best_feasible = (cost, k, eff_clr)

        if msg.main_vehicle.gear != GearMode.DRIVE:
            steer_hold = self._slew_steer(0.0, dt, abs_v)
            if self.still_sec >= 0.20:
                vc = VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer_hold)
            else:
                vc = VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer_hold)
            return vc, {"static_blocked": False, "min_clr": 99.0, "best_k": 0.0, "rem_dist": dist_goal}

        if best_feasible is not None:
            _, best_k, min_clr = best_feasible
            self.last_rollout_k = best_k
            if ang_g < 1.10 and straight_clr < 1.15 and abs(best_k) >= 0.08:
                self.avoid_side_lock = 1 if best_k > 0.0 else -1
                self.avoid_lock_timer = 1.2
            elif ang_g >= 1.10 or (min_clr >= 1.35 and abs(best_k) <= 0.04):
                self.avoid_lock_timer = min(self.avoid_lock_timer, 0.2)

            raw_steer = 0.0 if (stop_at_goal and goal_in_front and dist_goal < 1.2) else self._steer_from_kappa(best_k, is_rev=False)
            max_str = self._steer_limit_for_speed(abs_v)
            steer = self._slew_steer(clamp(raw_steer, -max_str, max_str), dt, abs_v)

            a_lat_lim = min(CURVE_A_LAT_MAX, 1.28 * STEER_ALAT_ENVELOPE)
            v_curv = math.sqrt(a_lat_lim / max(abs(best_k), 1e-4))
            steer_demand = max(abs(steer), abs(raw_steer))
            v_steer = max(V_TURN_MIN, V_CRUISE_MAX * (1.0 - 0.58 * steer_demand))
            v_clr = lerp(min_clr, 0.0, 1.10, 1.25, min(v_max, 2.95)) if min_clr < 1.10 else v_max
            v_tgt = min(v_max, v_curv, v_steer, v_clr)
            if self.lat_speed > 0.55 and abs(steer) > 0.18:
                v_tgt = min(v_tgt, lerp(self.lat_speed, 0.55, 1.05, min(v_max, 2.80), V_TURN_MIN))

            stop_d: float | None = dist_goal if (stop_at_goal and goal_in_front) else None
            if stop_at_goal and goal_in_front and dist_goal < 4.5:
                v_tgt = min(v_tgt, lerp(dist_goal, 0.5, 4.5, 0.75, 2.2))

            thr, brk = self._step_longitudinal(speed, v_tgt, dt, stop_dist=stop_d, is_rev=False)
            vc = VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)
            return vc, {"static_blocked": False, "min_clr": min_clr, "best_k": best_k, "rem_dist": dist_goal}

        # 全部前向圆弧均在 <3.6m 受阻：平顺刹停并通知任务层触发脱困倒车
        assert best_fallback is not None
        _, best_free, fb_k, fb_clr = best_fallback
        raw_steer = self._steer_from_kappa(fb_k, is_rev=False)
        max_str = self._steer_limit_for_speed(abs_v)
        steer = self._slew_steer(clamp(raw_steer, -max_str, max_str), dt, abs_v)
        thr, brk = self._step_longitudinal(speed, 0.0, dt, stop_dist=max(0.05, best_free - 0.6), is_rev=False)
        vc = VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)
        return vc, {
            "static_blocked": abs_v <= 0.28,
            "min_clr": fb_clr,
            "best_k": fb_k,
            "rem_dist": dist_goal,
        }


# ==================== 场景自动分流与主运行循环 ====================
def detect_vla_task_kind(static_data: SceneStaticData) -> str:
    """依据 static_data.vla_extension 结构识别纯静态巡检任务类型。"""
    ext = static_data.vla_extension
    if ext is None:
        return "non_vla"
    if ext.buildings:
        return "unsupported_text_nav"
    rtypes = {r.type for r in (ext.regions or [])}
    if RegionType.RESTRICTED_PARKING in rtypes:
        return "parking_violation"
    if RegionType.FUNCTION_ZONE in rtypes:
        return "function_zone"
    return "unknown_vla"


def run_episode(ep_idx: int, vision: AsyncVisionWorker):
    from vla_tasks import create_vla_task

    api = SceneAPI()
    chassis = VLAChassis()
    try:
        print(f"[VLA-Static 第 {ep_idx} 局] 等待连接仿真器 (127.0.0.1:5061)...", flush=True)
        api.connect()
        vision.reset_episode()
        static_data = api.get_scene_static_data()
        kind = detect_vla_task_kind(static_data)
        if kind == "unsupported_text_nav":
            logger.warning("当前为文本导航场景，请改用 run_vla_textnav.bat 启动！")
            print("[警告] 当前为文本导航场景，请改用 run_vla_textnav.bat！", flush=True)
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
                    "=== VLA-STATIC EP %d START kind=%s sub='%s' tlimit=%.1f spawn=(%.2f,%.2f) ori_z=%.1f ===",
                    ep_idx, kind, sub_name, msg.scene_status.time_limit, x, y, msg.pose_gnss.ori_z,
                )
                print(
                    f"[VLA-Static 第 {ep_idx} 局已连接] kind={kind} sub='{sub_name}' "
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
                logger.info(
                    "t=%6.2f ph=%-12s pos=(%6.2f,%6.2f) yaw=%6.1f v=%5.2f vy=%+5.2f a=%+5.2f raw_a=%+5.2f "
                    "g=%s thr=%.4f brk=%.3f str=%+.2f",
                    now_t, task.phase, x, y, math.degrees(yaw), speed, chassis.vel_y, chassis.meas_acc, chassis.raw_acc,
                    vc.gear.name[0], vc.throttle, vc.brake, vc.steering,
                )

        logger.info(
            "=== VLA-STATIC EP %d END kind=%s frames=%d max_v=%.2f peak_|vy|=%.2f peak_|raw_a|=%.2f tx=%d final_phase=%s ===",
            ep_idx, kind, frame_idx, max_v, chassis.peak_lat_speed, chassis.peak_raw_acc, tx_count, task.phase,
        )
        print(
            f"[VLA-Static 第 {ep_idx} 局结束] frames={frame_idx} max_v={max_v:.2f}m/s "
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
    print("  AIC 套二 VLA · 入口2：纯静态巡检瘦身独立版 (vla_static/)", flush=True)
    print("  覆盖：停车区违规检测（一/二）、功能区合规检测（一/二）", flush=True)
    print("  后台正在预热 vla_det.onnx + RapidOCR...", flush=True)
    print("=" * 64, flush=True)
    vision = AsyncVisionWorker()
    ep = 1
    try:
        while True:
            try:
                run_episode(ep, vision)
            except Exception as exc:
                logger.exception("VLA-Static EP %d error", ep)
                print(f"[VLA-Static 第 {ep} 局异常断开] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(0.5)
            ep += 1
    except KeyboardInterrupt:
        print("\n[VLA-Static] 收到退出指令，正在关闭...", flush=True)
    finally:
        vision.stop()


if __name__ == "__main__":
    main()
