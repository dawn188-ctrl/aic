"""套二 VLA 独立主控入口：低速平顺底盘 + 2D 占据栅格 A* 寻路 + 三类 VLA 任务分发。

严格与套一 (main.py / parking.py / blackbox.py) 物理隔离，仅处理 VLA 场景。
"""

from collections import deque
from dataclasses import dataclass
import argparse
import heapq
import logging
import math
import os
import time

# 防止本机代理软件劫持 127.0.0.1:5061 / 5063 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from metacar import GearMode, SceneAPI, SceneStaticData, SimCarMsg, VehicleControl, VLAExtensionOutput
from metacar.models import RegionType

from vla_vision import AsyncVisionWorker

# ==================== VLA 控车核心可调参数（集中管理） ====================
# 1) 1 挡低速平顺起步与限幅（严格对齐套一 main.py 2140 分已验证的破冰/接油/限幅架构）
V_CRUISE_MAX = 4.45           # 1 挡直道巡航上限 (m/s，1 挡极速 4.78 m/s，巡检类场景守 1 挡稳态)
V_TEXT_HIGH_MAX = 7.50        # 文本导航 2 挡直道巡航上限 (m/s，27.0 km/h，距 30 km/h 红线留足 3.0 km/h 余量)
V_TURN_MIN = 1.65             # 满舵最低过弯车速 (m/s，1.65²/3.6=0.756 < 0.78 守住侧滑包络)
V_ALIGN_MAX = 1.75            # 泊入空车位/末段对准车速上限 (m/s)
V_REVERSE = 1.15              # 脱困/微调倒车目标速 (m/s)

STATIC_START_THR = 0.0015     # 静摩擦起步起始油门（对齐 main.py）
STATIC_PEAK_THR = 0.0115      # 平地破冰参考油门上限（对齐 main.py）
STATIC_RAMP_RATE = 0.0019     # 静摩擦蓄力斜率 (/s，减小破冰点前步进过冲，杜绝单帧弹射 +6.1 m/s²)
BREAKAWAY_CUT_SEC = 0.34      # 破冰卸力上限时长 (s，按 scene_thr_scale 在 0.22~0.34s 线性插值)
ROLLING_RESUME_THR = 0.0052   # 破冰卸力后接油记忆上限（严禁清零 self.throttle，防滑停死循环）
STAGE1_MAX_THR = 0.019        # 1 挡油门上限（对齐 main.py）
STAGE2_MAX_THR = 0.14         # 2 挡巡航油门上限（仅 allow_high_gear=True 启用，对齐 main.py 2140 分标定）
THR_RATE_STAGE2 = 0.064       # 2 挡推油斜率 (/s)
STAGE2_ACC_SOFT = 2.55        # 2 挡中高速加速软限幅 (m/s²)
STAGE2_ACC_CUT = 3.50         # 2 挡中高速单帧加速软降门槛 (m/s²)
UPSHIFT_TRIGGER_THR = 0.805   # 1->2 黄金脉冲触发油门（对齐 main.py）
UPSHIFT_HOLD_SEC = 0.042      # 脉冲按住时长 (s，适配 ~14-15 Hz 主循环确保完整发出脉冲帧)
UPSHIFT_WAIT_THR = 0.018      # 提前松油等待 2 挡结合微油门
UPSHIFT_WAIT_SEC = 0.48       # 等待 2 挡结合观察时长 (s)
SHIFT_CUT_SEC = 0.25          # 2 挡咬合后卸力时长 (s)
POST_SHIFT_RESUME_THR = 0.030 # 2 挡卸力结束接油值
LAUNCH_ACC_SOFT = 1.55        # 低速加速软限幅 (m/s²)
LAUNCH_ACC_CUT = 1.95         # 低速单帧加速软降门槛 (m/s²，平滑降油不做阶跃脉冲)
CRUISE_ACC_SOFT = 2.05        # 巡航加速软限幅 (m/s²)
CRUISE_ACC_CUT = 3.20         # 巡航单帧加速软降门槛 (m/s²)

# 2) 物理闭环定点刹停与驻停（避开 DRIVE brk>=0.075 引发 ±6~7.7 m/s² 轮速抖动）
DECEL_TARGET = -1.75          # 常规舒适减速度上限 (m/s²)
DECEL_SOFT_LIMIT = -2.25      # 常规刹车回退门槛 (m/s²)
DECEL_HARD_CUT = -3.20        # 单帧急减快门 (m/s²)
STOP_COMFORT_DEC = 0.85       # 定点刹停启动舒适减速度 (m/s²)
STOP_MAX_DEC = 2.35           # 定点刹停最大目标减速度 (m/s²)
BRAKE_MAX_MOVE = 0.058        # 行驶制动上限（按动力组缩放）
BRAKE_RATE_UP = 0.055         # 加刹斜率 (/s)
BRAKE_RATE_DOWN = 0.22        # 松刹斜率 (/s)
BRAKE_HOLD_FLAT = 0.022       # 平地 DRIVE 驻停轻刹（防轮速震荡）

# 3) 转向标定（复用已实车标定的前进/倒车转向增益）
WHEELBASE = 2.85
STEER_K_FWD = 0.704
STEER_K_REV = 0.599
REV_POS_RATIO = 1.24
STEER_SLEW_RATE = 2.00        # 低速方向盘变化率 (/s，随车速线性收窄防中速猛打搓胎)
CURVE_A_LAT_MAX = 1.35        # 弯道侧向加速度上限 (m/s²，确保 90° 弯主动压速)
STEER_ALAT_ENVELOPE = 0.78    # 转向执行器速度耦合硬包络 (m/s²，严防 v=1.5~2.2m/s 满舵搓胎急减 -4.8m/s²)

# 4) 2D 占据栅格 A* 自由空间规划参数
GRID_RES_M = 1.0              # 栅格分辨率 (m)
BLDG_INFLATE_M = 2.65         # 建筑碰撞膨胀半径 (m，自动封死 2.6 m 窄楼缝，畅通 13~18 m 主干道)
BLDG_SOFT_MARGIN_M = 4.60     # 墙面软排斥带 (m，使路线居中通行不擦楼角)
# ======================================================================

logging.basicConfig(
    filename="vla_autodrive.log",
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
    encoding="utf-8",
)
logger = logging.getLogger("vla_autodrive")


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
    # 计算地图包围盒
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

    # 预计算占用与软代价（仅在包围盒内做一次，200x120 网格 < 15 ms）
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

    # 8 邻域 A*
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
            # 防止斜穿对角尖角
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

    # 视线拉直（保底留出 inflate + 0.35 m 裕量）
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

    # 首尾平滑接回精确 start / goal
    if math.hypot(simp[0][0] - start[0], simp[0][1] - start[1]) > 0.3:
        simp.insert(0, start)
    if math.hypot(simp[-1][0] - goal[0], simp[-1][1] - goal[1]) > 0.3:
        simp.append(goal)

    # 2 轮避碰校验 Chaikin 圆角平滑，将 90° 折线转为连续弧线降低满舵需求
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
    # 4 个圆角弧心与起止角 (CCW：右下→右上→左上→左下)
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
    # 闭合后再均匀重采样，去除重合末点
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

    # 沿环跑完 1 整圈后，顺行至首个直边中线切入点，以 R=rc 圆弧平滑转入中心直道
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


# ==================== VLA 平顺低速底盘控制器 ====================
class VLAChassis:
    """复用实车验证的 Unity 物理规律：自适应双动力破冰、闭环定点刹停、满舵限速与真倒车。"""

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
        self.scene_thr_scale = 0.65   # 首次破冰前偏保守，自动标定后贴合真实组别 (0.48~1.05)
        self.cut_timer = 0.0
        self.acc_cut_timer = 0.0
        self.acc_hold_timer = 0.0
        self.brake_cut_timer = 0.0
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.last_rollout_k = 0.0
        self.avoid_side_lock = 0
        self.avoid_lock_timer = 0.0
        self.evade_side_lock = 0
        self.evade_lock_timer = 0.0
        self.last_gear = GearMode.DRIVE
        self.stop_active = False
        self.gear_wait_sec = 0.0
        self.still_sec = 0.0
        self.frame_idx = 0
        # 2 挡高速状态机（仅 allow_high_gear=True 的文本导航启用，巡检类场景全程保持关闭零影响）
        self.high_gear_enabled = False
        self.in_high_gear = False
        self.high_gear_wall_sec = 0.0
        self.upshift_phase = "IDLE"
        self.upshift_timer = 0.0
        self.upshift_retries = 0
        self.at_1st_top_sec = 0.0
        self.relaunch_armed = False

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
            self.in_high_gear = False
            self.high_gear_wall_sec = 0.0
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.at_1st_top_sec = 0.0
            self.relaunch_armed = False

        # 破冰与 AUTO_CALIB：前进挡复用 main.py 卸力接油；倒挡对齐 parking.py 不断油防反复失速
        abs_v = abs(speed)
        is_rev_gear = cur_gear == GearMode.REVERSE
        if self.high_gear_enabled and cur_gear == GearMode.DRIVE:
            # 2 挡停稳后重起步柔和破冰并自动辨识仿真端是否退回 1 挡（对齐 main.py L233-244）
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
                    # 升挡中途刹停但实车仍驻留 2 挡：高油门破冰时自动切回 2 挡防二次爆冲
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
                    # 大舵角起步搓胎阻力远高于直行：随 |steer| 收短卸力时长并提高接油比例，防满舵起步滑停循环
                    self.cut_timer = lerp(abs(self.steer), 0.40, 0.90, base_cut, 0.05)
                    resume_ratio = lerp(abs(self.steer), 0.40, 0.90, 0.52, 0.80)
                    resume_cap = lerp(abs(self.steer), 0.40, 0.90, ROLLING_RESUME_THR, 0.0068)
                    self.throttle = min(resume_cap, max(0.0020, break_thr * resume_ratio))

        # 1->2 挡咬合与回落判定（仅 allow_high_gear 激活的文本导航执行，对齐 main.py L273-309）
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
                # 屏蔽 ROUND_RESTART 复位首秒 Unity 瞬移速度尖峰（要求持续行驶且世界位姿真值速度同步 >=5.0）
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
        self.avoid_lock_timer = max(0.0, self.avoid_lock_timer - dt)
        if self.avoid_lock_timer <= 0.0:
            self.avoid_side_lock = 0
        self.evade_lock_timer = max(0.0, self.evade_lock_timer - dt)
        if self.evade_lock_timer <= 0.0:
            self.evade_side_lock = 0
        return x, y, yaw, speed, dt, now_t

    def is_being_pushed(self, speed: float | None = None) -> bool:
        """零延迟外部侧撞/顶推判据：融合车体系瞬时横向速度 |pose_gnss.vel_y| 与世界位姿差速。"""
        abs_v = abs(self.last_speed if speed is None else speed)
        return (
            (self.pos_speed - abs_v) >= 1.20
            or (self.lat_speed >= 0.85 and abs_v < 2.2)
            or self.lat_speed >= 1.35
        )

    def _steer_limit_for_speed(self, abs_v: float) -> float:
        """基于侧向加速度包络限制高速最大舵角，彻底消除 v>2.2m/s 满舵搓胎急减。"""
        k_max = STEER_ALAT_ENVELOPE / max(abs_v * abs_v, 1.0)
        return clamp(math.atan(k_max * WHEELBASE) / STEER_K_FWD, 0.28, 1.0)

    def _slew_steer(self, target_steer: float, dt: float, abs_v: float = 0.0, urgent: bool = False) -> float:
        rate = 2.85 if urgent else lerp(abs_v, 1.0, 3.2, STEER_SLEW_RATE, 0.95)
        lim = rate * dt
        self.steer = clamp(self.steer + clamp(target_steer - self.steer, -lim, lim), -1.0, 1.0)
        return self.steer

    def _steer_from_kappa(self, kappa: float, is_rev: bool) -> float:
        if not is_rev:
            return clamp(-math.atan(kappa * WHEELBASE) / STEER_K_FWD, -1.0, 1.0)
        k_eff = kappa * REV_POS_RATIO if kappa < 0.0 else kappa
        return clamp(-math.atan(k_eff * WHEELBASE) / STEER_K_REV, -1.0, 1.0)

    def hold_drive(self, dt: float, steer_target: float | None = 0.0) -> VehicleControl:
        """平地 DRIVE 驻停（静止用 brk=0.022 防轮速震荡；行进中切换阶段走平顺减速防阶跃急减）。"""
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
        """平顺制动（严格避免单帧阶跃导致 |a|>5 m/s²）。"""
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
        # 高速段 (v>4.5) 限制刹车上限防单帧重刹触碰 -5 m/s²；低速末端 (v<0.55) 平滑收口至驻停值 0.022
        if abs_v > 4.5:
            brk_cap = min(brk_cap, lerp(abs_v, 4.5, 7.5, brk_cap, 0.046))
        if abs_v < 0.55:
            brk_cap = min(brk_cap, lerp(abs_v, 0.18, 0.55, BRAKE_HOLD_FLAT, brk_cap))
        if a_req is not None:
            # 闭环定点减速度追踪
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
        """平地 1 挡/2 挡（硬开关隔离）/倒挡统一纵向闭环（signed_speed 沿期望行驶方向为正）。"""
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

        # 2) 超速温和减速（2 挡高速段收紧超速回拉门槛至 -0.16 防漂向 30 km/h 红线）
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
            # 严格对齐 main.py L1628：卸力期仅输出 (0,0)，绝不覆盖 self.throttle 接油记忆！
            return 0.0, 0.0

        # 3b) 1->2 黄金脉冲升挡状态机（严格隔离：仅 allow_high_gear=True 且长直道无近停点时触发，对齐 main.py L1656-1691）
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

        # 带方向加速度估计（倒车时速度更负代表加速）
        dir_acc = (-self.meas_acc) if is_rev else self.meas_acc
        dir_raw = (-self.raw_acc) if is_rev else self.raw_acc
        floor_1st = lerp(s_gain, 0.50, 0.90, 0.0024, 0.0050)
        launch_soft = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_SOFT, 1.80)
        launch_cut = lerp(s_gain, 0.50, 0.90, LAUNCH_ACC_CUT, 2.20) if not is_rev else lerp(s_gain, 0.50, 0.90, 2.05, 2.60)

        # 4a) 2 挡高速巡航与低速重起步闭环（仅 in_high_gear=True 且前进挡进入，对齐 main.py L1787-1845）
        if self.in_high_gear and (not is_rev):
            relaunch_low = v_pos < 1.8
            s2_top = lerp(s_gain, 0.50, 0.90, 0.095, STAGE2_MAX_THR)
            max_thr2 = lerp(v_pos, 4.8, 7.2, min(0.095, s2_top), s2_top)
            if self.throttle > max_thr2:
                self.throttle = max(max_thr2, self.throttle - 0.60 * dt)
            # 2 挡稳态油门随动力组缩放，且超目标时线性减至 0（消除轻动力组 0.032 底托把车速推漂到 7.72+）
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

        if not self.broke_static:
            if is_rev:
                start_thr = max(0.0022, self.calib_break_thr * 0.72, self.rev_break_thr * 0.84)
                des_thr = max(0.0145, self.calib_break_thr * 1.25)
                rate_up = 0.0065
            elif self.break_calibrated:
                # 倒车/驻停后再次起步适度加快爬坡，仍低于破冰阈值 28% 防瞬间弹射超限
                start_thr = max(STATIC_START_THR, self.calib_break_thr * 0.72)
                des_thr = STATIC_PEAK_THR
                rate_up = 0.0052
            else:
                start_thr = STATIC_START_THR
                des_thr = STATIC_PEAK_THR
                rate_up = STATIC_RAMP_RATE
            self.throttle = max(self.throttle, start_thr)
            if self.high_gear_enabled and (not is_rev) and v_pos <= 0.02 and self.throttle >= STATIC_PEAK_THR - 0.0005:
                # 若实车停稳后仍滞留 2 挡但软件判为 1 挡，满 1 挡破冰上限试探 0.65s 仍不动则平稳切回 2 挡柔和重起步
                self.flat_stall_sec += dt
                if self.flat_stall_sec >= 0.65:
                    self.in_high_gear = True
                    self.broke_static = True
                    self.relaunch_armed = True
                    self.flat_stall_sec = 0.0
            else:
                self.flat_stall_sec = 0.0
        else:
            # 满舵搓胎/倒车滚阻防失速慢积分补偿（直行 |steer|<=0.35 恒为 0，杜绝 0.63 动力组直行抬油弹射 +4.8 m/s²）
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
                # 大舵角过弯/满舵侧逃主动给搓胎前馈（扩展至 v<2.05m/s，消除满舵避撞掉速至 0.2m/s 趴窝）
                steer_ff = (
                    lerp(abs(self.steer), 0.50, 0.95, 0.0, 0.0056 * s_gain)
                    if (abs(self.steer) > 0.50 and v_pos < 2.05 and err > 0.10 and dir_acc < 0.55)
                    else 0.0
                )
                # 极低速 (<0.70m/s) 保守压住离合脉冲，起速后按动力组平滑抬升油门上限，支持 14~15 km/h 平顺直道提速且守住 |a|<5 红线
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
            # 软降冷却期仅保持当前温和油门不继续上爬，杜绝 0->0.0068 阶跃扭矩脉冲
            self.throttle = min(self.throttle, des_thr)
        elif des_thr > self.throttle:
            self.throttle = min(des_thr, self.throttle + rate_up * dt)
        else:
            self.throttle = max(des_thr, self.throttle - 0.50 * dt)

        acc_cut = lerp(v_pos, 1.85, 3.0, launch_cut, CRUISE_ACC_CUT)
        if dir_raw > 3.10 and v_pos > 0.08:
            # 极端突冲紧急短卸力，并压低复油记忆防止二次跳变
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
        """纯追踪循迹 + 速度-舵角硬包络 + 弯道/邻近障碍前瞻压速 + 闭环定点刹停，返回 (vc, remaining_dist)。"""
        if not path:
            return self.hold_drive(dt), 0.0

        # 找最近路径点及剩余弧长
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

        # 纯追踪前瞻点（2 挡高速段平滑放大前瞻至 9m 防蛇形，低速/巡检保持原 6m）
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

        # 转车体右手系 (x 前, y 左)
        dx, dy = tx - x, ty - y
        c, s = math.cos(yaw), math.sin(yaw)
        lx = dx * c + dy * s
        ly = -dx * s + dy * c
        l_dist = max(0.8, math.hypot(lx, ly))
        alpha = math.atan2(ly, lx)
        # 消除纯追踪 180° 奇异点（绕行重规划掉头时 sin(pi)=0 会误直行撞回围挡）
        if lx < 0.0 and abs(alpha) > 0.5 * math.pi:
            turn_sign = 1.0 if (ly >= 0.0) else -1.0
            sin_eff = turn_sign
        else:
            sin_eff = math.sin(alpha)
        kappa = 2.0 * sin_eff / l_dist
        raw_steer = 0.0 if (stop_at_end and direct_end < 1.2) else self._steer_from_kappa(kappa, is_rev=False)
        # 车速耦合舵角硬包络：先限舵再降速，2 挡高速 (>5m/s) 进一步收紧至 <=0.16 防高速甩尾
        if allow_high_gear and abs_v > 5.0:
            k_cap = STEER_ALAT_ENVELOPE / max(abs_v * abs_v, 1.0)
            max_str = clamp(math.atan(k_cap * WHEELBASE) / STEER_K_FWD, 0.16, 1.0)
        else:
            max_str = self._steer_limit_for_speed(abs_v)
        capped_steer = clamp(raw_steer, -max_str, max_str)
        steer = self._slew_steer(capped_steer, dt, abs_v)

        # 弯道曲率前瞻限速：2 挡高速按实车温和制动能力 (~0.95 m/s²) 前瞻 14~37 m 提前平滑减至弯速防入弯冲偏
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

        # 切回 DRIVE 前确保车已停稳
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
        """规范倒车控制（先停稳等待 REVERSE 真实回显，再正目标速低速倒车）。"""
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
        moving_cars: list[tuple[float, float, float, float, float]],
        v_max: float,
        stop_at_goal: bool = False,
        bounds_rect: RectObstacle | None = None,
        zone_rect: RectObstacle | None = None,
    ) -> tuple[VehicleControl, dict]:
        """阿克曼运动学前向圆弧采样局部规划器（R_min=3.6m，2-disk 车身包络，零 180° 奇异点）。

        每帧向前采样 13 条真实可执行圆弧并结合静态车与移动车未来轨迹打分：
        - 选定无碰弧线净距 >= 1.1 m 时全速果断通行（彻底消灭空地犹豫点刹）；
        - 仅当全部前向弧均受阻时才平顺刹停并礼让移动车或触发单次短距倒车。
        """
        gx, gy = goal_xy
        dist_goal = math.hypot(gx - x, gy - y)
        abs_v = abs(speed)
        lon_g = (gx - x) * math.cos(yaw) + (gy - y) * math.sin(yaw)
        ang_g = abs(wrap_pi(math.atan2(gy - y, gx - x) - yaw)) if dist_goal > 0.2 else 0.0
        goal_in_front = lon_g > 0.2 and ang_g < 0.85
        # 速度联动前瞻安全距（适配 14~15 km/h 直道巡航制动与动态车预留）
        s_hor = clamp(5.2 + 1.45 * max(0.0, speed), 5.2, 12.0)
        if stop_at_goal and goal_in_front:
            s_hor = min(s_hor, max(2.4, dist_goal))
        n_steps = 10
        ds = s_hor / n_steps
        ego_disk_r = 1.15
        # 13 条可执行曲率 (R_min = 3.60 m，匹配 WHEELBASE=2.85 / STEER_K_FWD=0.704)
        k_cands = (0.0, 0.04, -0.04, 0.09, -0.09, 0.145, -0.145, 0.20, -0.20, 0.245, -0.245, 0.278, -0.278)
        min_req_free = min(s_hor, 3.6)
        mov_soft_d = 2.00 + 0.35 * abs_v
        mov_yield_d = 0.85 + 0.18 * abs_v
        straight_clr = 99.0

        goal_wall_d = -rect_clearance(gx, gy, bounds_rect) if bounds_rect is not None else 99.0
        goal_zone_clr = rect_clearance(gx, gy, zone_rect) if (bounds_rect is None and zone_rect is not None) else 99.0
        ego_fx, ego_fy = math.cos(yaw), math.sin(yaw)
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

        def _beam_clearance(
            px: float,
            py: float,
            horizon_s: float = 4.5,
            oncoming_only_ref: tuple[float, float] | None = None,
            evade_only: bool = False,
            front_only: bool = False,
        ) -> float:
            """点到逼近移动车扫掠走廊的最小净距（evade_only=True 计迎面对冲车与后方同向追近快车，排除横向切入车）。"""
            best_bc = 99.0
            rx, ry = (px, py) if oncoming_only_ref is None else oncoming_only_ref
            for ox, oy, vx, vy, mrad in moving_cars:
                v2 = vx * vx + vy * vy
                if v2 < 0.81:
                    continue
                v_m = math.sqrt(v2)
                cos_r = (ego_fx * vx + ego_fy * vy) / v_m
                lon_r = (ox - rx) * ego_fx + (oy - ry) * ego_fy
                if front_only and lon_r <= 0.5:
                    continue
                if evade_only:
                    is_head_on = cos_r < -0.50
                    closing_v = v_m * cos_r - abs_v
                    is_rear_same = (lon_r < -0.3) and (cos_r > 0.52)
                    d_ref_now = math.hypot(ox - rx, oy - ry)
                    ttc_r = (max(0.0, -lon_r - 2.5) / max(0.2, closing_v)) if closing_v > 0.2 else 99.0
                    is_rear_fast = (
                        is_rear_same
                        and (v_m >= 3.4 or closing_v >= 1.25)
                        and (closing_v >= 0.70)
                        and d_ref_now <= 22.0
                        and (ttc_r <= 4.2 or (d_ref_now <= 9.0 and closing_v >= 0.85))
                    )
                    # 自车中心已在对方扫掠带核心 (<2.35m) 或正处于侧逃锁定期内旋转离轨时，持续归类为侧逃目标（防转过60°误切刹停）；
                    # 但同向后方跟车必须满足 is_rear_fast，禁止因同车道 d_ref<2.35 对低速/同速后车误触发惊慌侧逃
                    t_ref = clamp(((rx - ox) * vx + (ry - oy) * vy) / v2, -0.4, horizon_s)
                    d_ref = math.hypot(rx - (ox + vx * t_ref), ry - (oy + vy * t_ref))
                    in_core_or_evading = (not is_rear_same) and ((d_ref < 2.35) or (self.evade_lock_timer > 0.0 and cos_r < 0.25))
                    if not (is_head_on or is_rear_fast or in_core_or_evading):
                        continue
                if (rx - ox) * vx + (ry - oy) * vy <= 0.0:
                    continue
                t_p = clamp(((px - ox) * vx + (py - oy) * vy) / v2, -0.4, horizon_s)
                bc = math.hypot(px - (ox + vx * t_p), py - (oy + vy * t_p)) - (mrad + ego_disk_r)
                if bc < best_bc:
                    best_bc = bc
            return best_bc

        # 区分三类动态威胁：1) 迎面对冲车（满舵侧逃）；2) 后方快速追近车（严禁刹停/倒车，加速侧让离轨）；3) 横向/斜向切入车（平顺礼让刹停）
        ego_beam_clr = _beam_clearance(x, y, horizon_s=4.5, evade_only=True)
        ego_front_beam_clr = _beam_clearance(x, y, horizon_s=3.4, front_only=True)
        crossing_yield = False
        ego_rear_threat = False
        evade_rev_steer = 0.0
        min_threat_bc = 99.0
        for ox, oy, vx, vy, mrad in moving_cars:
            v_mag = math.hypot(vx, vy)
            if v_mag < 0.90:
                continue
            d_now = math.hypot(ox - x, oy - y)
            cos_rel = (ego_fx * vx + ego_fy * vy) / v_mag
            lon_obs = (ox - x) * ego_fx + (oy - y) * ego_fy
            closing_v = v_mag * cos_rel - abs_v
            # 仅当后方同向车（航向夹角 <58°）显著快于自车且具备真实追近 TTC 威胁时激活后追侧让，避免把斜向横切车误归为后追而取消路口礼让
            is_rear_chaser = (lon_obs < -0.3) and (cos_rel > 0.52) and (v_mag >= 3.4 or closing_v >= 1.25) and (closing_v >= 0.70)
            closing = (x - ox) * vx + (y - oy) * vy > 0.0
            ttc_r = (max(0.0, -lon_obs - 2.5) / max(0.2, closing_v)) if closing_v > 0.2 else 99.0
            if is_rear_chaser and closing and d_now <= 22.0 and (ttc_r <= 4.2 or (d_now <= 9.0 and closing_v >= 0.85)):
                t_r = clamp(((x - ox) * vx + (y - oy) * vy) / (v_mag * v_mag), 0.0, 4.5)
                if math.hypot(x - (ox + vx * t_r), y - (oy + vy * t_r)) - (mrad + ego_disk_r) < 1.65:
                    ego_rear_threat = True
            # 仅对位于前方的逼近威胁车记录背离倒车舵向，严禁向后方追近车倒车
            if closing and lon_obs > 0.5 and d_now <= 12.0:
                t_hit = clamp(((x - ox) * vx + (y - oy) * vy) / (v_mag * v_mag), 0.0, 3.4)
                bc_i = math.hypot(x - (ox + vx * t_hit), y - (oy + vy * t_hit)) - (mrad + ego_disk_r)
                if bc_i < min_threat_bc:
                    min_threat_bc = bc_i
                    # 车体横向分量决定威胁在自车左侧还是右侧，倒车时向背离侧甩尾离开走廊
                    lat_obs = -(ox - x) * ego_fy + (oy - y) * ego_fx
                    evade_rev_steer = 0.85 if lat_obs >= 0.0 else -0.85
            # 横向/斜向穿行车（排除后方追近车，且仅当自车当前位姿在走廊外安全可停时提前礼让，绝不在对方车头前原地刹停等撞）
            t_cur_m = clamp(((x - ox) * vx + (y - oy) * vy) / (v_mag * v_mag), -0.4, 4.0)
            d_perp_ego = math.hypot(x - (ox + vx * t_cur_m), y - (oy + vy * t_cur_m))
            safe_to_stop_here = (d_perp_ego >= 2.40) and not (self.evade_lock_timer > 0.0 and (d_perp_ego - (mrad + ego_disk_r)) < 0.80)
            if cos_rel >= -0.50 and (not is_rear_chaser) and safe_to_stop_here and d_now <= 21.0:
                lon_yield_hi = max(6.8, 3.2 + 1.40 * abs_v)
                for t_c in (0.0, 0.4, 0.9, 1.5, 2.2, 2.8, 3.5):
                    fx_c = ox + vx * t_c - x
                    fy_c = oy + vy * t_c - y
                    lon_c = fx_c * ego_fx + fy_c * ego_fy
                    lat_c = -fx_c * ego_fy + fy_c * ego_fx
                    if -0.5 <= lon_c <= lon_yield_hi and abs(lat_c) <= (mrad + ego_disk_r + 0.65):
                        crossing_yield = True
                        break
        best_feasible = None   # (cost, k, min_clr, min_mov_clr, free_dist, end_beam_clr, evade_beam_clr)
        best_fallback = None   # (fb_key, free_dist, k, min_clr, hit_by_mov, end_beam_clr, static_free)
        in_evade_beam = (not crossing_yield) and (ego_beam_clr < (1.65 if ego_rear_threat else 1.35))
        # 后追侧逃期自车主动维持 >=2.65m/s 加速离轨，预测步时与之对齐避免低估自车前移把内侧安全逃生弧误判碰撞
        v_pred = max(2.65 if ego_rear_threat else 1.6, abs_v)

        for k in k_cands:
            ax, ay, ayaw = x, y, yaw
            stat_ax, stat_ay = x, y
            ev_short_ax, ev_short_ay = x, y
            ev_peak_bc = -99.0
            ev_min_bc = 99.0
            min_clr = 99.0
            min_mov_clr = 99.0
            min_wall_d = 99.0
            free_dist = s_hor
            static_free = s_hor
            hit_by_mov = False
            collided = False
            static_collided = False

            for step_i in range(1, n_steps + 1):
                # 中点积分精确递推恒定曲率弧线
                mid_yaw = ayaw + 0.5 * k * ds
                nx = ax + ds * math.cos(mid_yaw)
                ny = ay + ds * math.sin(mid_yaw)
                nyaw = wrap_pi(ayaw + k * ds)

                # 2-disk 车身包络（几何中心 + 车头前悬 +1.45 m）
                ca, sa = math.cos(nyaw), math.sin(nyaw)
                disks = ((nx, ny), (nx + 1.45 * ca, ny + 1.45 * sa))
                step_clr = 99.0
                step_static_clr = 99.0
                step_mov_clr = 99.0
                step_wall_d = 99.0
                t_k = (step_i * ds) / v_pred

                for disk_i, (px, py) in enumerate(disks):
                    if bounds_rect is not None:
                        wd = -rect_clearance(px, py, bounds_rect)
                        if wd < step_wall_d:
                            step_wall_d = wd
                        d_b = wd - ego_disk_r
                        # 自车若已被外力顶出/贴紧边界，放行严格增大内向净距的回归弧线，杜绝出界永久死锁
                        if start_bd_wds is not None and start_bd_wds[disk_i] < ego_disk_r + 0.05 and wd > start_bd_wds[disk_i] + 0.02:
                            d_b = max(d_b, 0.05)
                        if d_b < step_clr:
                            step_clr = d_b
                        if d_b < step_static_clr:
                            step_static_clr = d_b
                    for r in avoid_rects:
                        d_r = rect_clearance(px, py, r) - ego_disk_r
                        if d_r < step_clr:
                            step_clr = d_r
                        if d_r < step_static_clr:
                            step_static_clr = d_r
                    for cx_o, cy_o, crad in static_cars:
                        d_c = math.hypot(px - cx_o, py - cy_o) - (crad + ego_disk_r)
                        if d_c < step_clr:
                            step_clr = d_c
                        if d_c < step_static_clr:
                            step_static_clr = d_c
                    for ox, oy, vx, vy, mrad in moving_cars:
                        # 对移动车叠加速估不确定度窗口 (t_k±0.40s)，防止单目测速误差引起抢行擦碰
                        for t_eval in (max(0.0, t_k - 0.35), t_k, t_k + 0.40):
                            d_m = math.hypot(px - (ox + vx * t_eval), py - (oy + vy * t_eval)) - (mrad + ego_disk_r)
                            if d_m < step_mov_clr:
                                step_mov_clr = d_m
                            if d_m < step_clr:
                                step_clr = d_m

                if step_static_clr < 0.0 and not static_collided:
                    static_collided = True
                    static_free = (step_i - 1) * ds

                if not static_collided:
                    stat_ax, stat_ay = nx, ny
                    s_cur = step_i * ds
                    if s_cur <= 2.2 or step_i == 1:
                        ev_short_ax, ev_short_ay = nx, ny
                    if in_evade_beam and s_cur <= 3.8:
                        bc_s = _beam_clearance(nx, ny, horizon_s=4.5, oncoming_only_ref=(x, y), evade_only=True)
                        if bc_s > ev_peak_bc:
                            ev_peak_bc = bc_s
                        if bc_s < ev_min_bc:
                            ev_min_bc = bc_s

                if step_clr < 0.0 and not collided:
                    # 仅保留碰撞前安全前缀的 min_clr，防止远端触碰把顺路弧线罚爆反而反向拐向边界墙
                    collided = True
                    free_dist = (step_i - 1) * ds
                    hit_by_mov = step_mov_clr <= step_clr + 0.05
                    if step_i == 1:
                        min_clr = step_clr
                        min_mov_clr = min(min_mov_clr, step_mov_clr)
                    if (not in_evade_beam) or static_collided:
                        break

                if not collided:
                    if step_clr < min_clr:
                        min_clr = step_clr
                    if step_mov_clr < min_mov_clr:
                        min_mov_clr = step_mov_clr
                    if step_wall_d < min_wall_d:
                        min_wall_d = step_wall_d
                ax, ay, ayaw = nx, ny, nyaw
                if static_collided:
                    break

            if k == 0.0:
                straight_clr = min_clr

            # 侧逃走廊脱出度严格在短时窗口 (s<=3.8m) 评估，并惩罚先横穿对方车头中线再绕出的危险弧线
            short_beam_clr = _beam_clearance(ev_short_ax, ev_short_ay, horizon_s=4.5, oncoming_only_ref=(x, y), evade_only=True)
            end_beam_clr = ev_peak_bc if (in_evade_beam and ev_peak_bc > -90.0) else _beam_clearance(stat_ax, stat_ay, horizon_s=4.5, oncoming_only_ref=(x, y), evade_only=True)
            ev_dip = max(0.0, ego_beam_clr - ev_min_bc) if (in_evade_beam and ev_min_bc < 90.0) else 0.0
            evade_beam_clr = 0.50 * short_beam_clr + 0.50 * end_beam_clr - 1.5 * ev_dip
            start_wall_d = start_bd_wds[0] if start_bd_wds is not None else 99.0
            end_wall_d = -rect_clearance(stat_ax, stat_ay, bounds_rect) if bounds_rect is not None else 99.0
            inward_ev_bonus = (
                0.35 * (end_wall_d - start_wall_d)
                if (ego_rear_threat and bounds_rect is not None and start_wall_d < 12.0)
                else 0.0
            )
            keep_ev_side = (
                1
                if (in_evade_beam and self.evade_lock_timer > 0.0 and self.evade_side_lock != 0 and k * self.evade_side_lock >= 0.0)
                else 0
            )
            if in_evade_beam:
                fb_key = (
                    1 if static_free >= 2.3 else 0,
                    keep_ev_side if static_free >= 2.3 else 0,
                    evade_beam_clr + inward_ev_bonus,
                    free_dist,
                    -abs(k - self.last_rollout_k),
                )
            else:
                fb_key = (0, 0, free_dist, min_clr, -abs(k - self.last_rollout_k))
            if best_fallback is None or fb_key > best_fallback[0]:
                best_fallback = (fb_key, free_dist, k, min_clr, hit_by_mov, end_beam_clr, static_free)

            if free_dist < min_req_free:
                continue

            d_end = math.hypot(gx - stat_ax, gy - stat_ay)
            to_g = math.atan2(gy - stat_ay, gx - stat_ax) if d_end > 0.6 else (goal_yaw if goal_yaw is not None else ayaw)
            h_err = abs(wrap_pi(ayaw - to_g))
            yaw_align = abs(wrap_pi(ayaw - goal_yaw)) if (goal_yaw is not None and d_end < 4.5) else 0.0
            clr_pen = 2.8 * (1.35 - min_clr) ** 2 if min_clr < 1.35 else 0.0
            short_pen = 1.15 * (s_hor - free_dist) if collided else 0.0
            # 当目标位于区域内侧时，对逼近外边界 5.5m 内的弧线施加柔斥力，引导遇障向场地开阔内侧绕行而非拐进死角
            wall_pen = (
                0.45 * (5.5 - min_wall_d) ** 2
                if (bounds_rect is not None and goal_wall_d >= 4.5 and min_wall_d < 5.5)
                else 0.0
            )
            # 有围墙区遭遇后方追近快车时，适度引导向开阔内场躲让（同时保持权重低于走廊斥力，避免内侧受阻时退回直行）
            rear_out_pen = (
                (6.0 * max(0.0, start_wall_d - end_wall_d) - 2.5 * min(4.5, max(0.0, end_wall_d - start_wall_d)))
                if (ego_rear_threat and bounds_rect is not None and start_wall_d < 12.0)
                else 0.0
            )
            # 无硬围墙区域（如停车区）目标在区内时，对车头逼近/越出区界的弧线施加柔和向内引导（与 wall_pen 对称），防止受后车软斥力外拐冲进外圈车流
            end_zone_clr = (
                max(
                    rect_clearance(stat_ax, stat_ay, zone_rect),
                    rect_clearance(stat_ax + 1.45 * math.cos(ayaw), stat_ay + 1.45 * math.sin(ayaw), zone_rect),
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
            wrong_way_pen = 2.4 * max(0.0, h_err - 1.35) if (dist_goal > 2.8 and not in_evade_beam) else 0.0
            mov_pen = 2.5 * (mov_soft_d - min_mov_clr) ** 2 if min_mov_clr < mov_soft_d else 0.0
            # 迎面/后方追近车扫掠走廊斥力：侧逃期内持续最大化横向逃逸速率，配独立侧逃方向锁防左右横跳
            beam_pen = (
                (14.0 * (2.8 - evade_beam_clr) ** 2 if evade_beam_clr < 2.8 else 0.0)
                + (4.5 * max(0.0, 4.5 - evade_beam_clr) if in_evade_beam else 0.0)
                + 12.0 * ev_dip
            )
            evade_flip_pen = (
                4.5
                if (in_evade_beam and self.evade_lock_timer > 0.0 and self.evade_side_lock != 0 and k * self.evade_side_lock < -0.02)
                else 0.0
            )
            # 静态绕行方向滞回锁：仅在目标大致位于前方且无走廊侧逃时生效，防止锁死在移动车航线上
            use_hyst = ang_g < 1.10 and (not in_evade_beam) and self.avoid_lock_timer > 0.0 and self.avoid_side_lock != 0
            hyst_pen = 2.4 if (use_hyst and k * self.avoid_side_lock < -0.02) else 0.0
            smooth_pen = 0.65 * abs(k) + 2.2 * abs(k - self.last_rollout_k)
            cost = (
                1.0 * d_end + 1.85 * h_err + 0.55 * yaw_align
                + clr_pen + short_pen + wall_pen + rear_out_pen + zone_out_pen + wrong_way_pen + mov_pen + beam_pen + evade_flip_pen + hyst_pen + smooth_pen
            )
            eff_clr = min(min_clr, max(0.05, 0.25 * (free_dist - min_req_free))) if collided else min_clr
            if best_feasible is None or cost < best_feasible[0]:
                best_feasible = (cost, k, eff_clr, min_mov_clr, free_dist, end_beam_clr, evade_beam_clr)

        # 切回 DRIVE 前确保停稳
        if msg.main_vehicle.gear != GearMode.DRIVE:
            steer_hold = self._slew_steer(0.0, dt, abs_v)
            if self.still_sec >= 0.20:
                vc = VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer_hold)
            else:
                vc = VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer_hold)
            return vc, {"static_blocked": False, "moving_yield": False, "rear_threat": False, "min_clr": 99.0, "best_k": 0.0, "rem_dist": dist_goal}

        if best_feasible is not None:
            _, best_k, min_clr, min_mov_clr, _, end_beam_clr, best_ev_beam = best_feasible
            self.last_rollout_k = best_k
            if ang_g < 1.10 and straight_clr < 1.15 and abs(best_k) >= 0.08 and not in_evade_beam:
                self.avoid_side_lock = 1 if best_k > 0.0 else -1
                self.avoid_lock_timer = 1.2
            elif ang_g >= 1.10 or (min_clr >= 1.35 and abs(best_k) <= 0.04):
                self.avoid_lock_timer = min(self.avoid_lock_timer, 0.2)
            raw_steer = 0.0 if (stop_at_goal and goal_in_front and dist_goal < 1.2) else self._steer_from_kappa(best_k, is_rev=False)
            evading_beam = in_evade_beam and (
                end_beam_clr > ego_beam_clr + (0.30 if ego_rear_threat else 0.45)
                or best_ev_beam > ego_beam_clr + (0.25 if ego_rear_threat else 0.40)
            )
            if evading_beam and abs(best_k) >= 0.10:
                self.evade_side_lock = 1 if best_k > 0.0 else -1
                self.evade_lock_timer = 1.4
            # 侧逃期间平滑维持大舵角包络；后方追近快车限舵 <=0.74 防满舵搓胎掉速至 1.2m/s 被追尾
            ev_cap_hi = lerp(abs_v, 1.50, 3.40, 0.74, 0.56) if ego_rear_threat else lerp(abs_v, 2.55, 3.40, 0.95, 0.60)
            ev_str_lim = max(self._steer_limit_for_speed(abs_v), ev_cap_hi)
            max_str = ev_str_lim if evading_beam else self._steer_limit_for_speed(abs_v)
            steer = self._slew_steer(
                clamp(raw_steer, -max_str, max_str), dt,
                min(abs_v, 1.0) if evading_beam else abs_v, urgent=evading_beam,
            )

            # 弯道目标速与转向执行器侧向加速度包络匹配：配合大圆角顺滑过弯保持 ~2.4~2.8 m/s，并由 |vel_y| 侧滑闭环守底
            a_lat_lim = CURVE_A_LAT_MAX if (evading_beam or ego_rear_threat) else min(CURVE_A_LAT_MAX, 1.28 * STEER_ALAT_ENVELOPE)
            v_curv = math.sqrt(a_lat_lim / max(abs(best_k), 1e-4))
            steer_demand = max(abs(steer), abs(raw_steer))
            v_steer = max(V_TURN_MIN, V_CRUISE_MAX * (1.0 - 0.58 * steer_demand))
            v_clr = lerp(min_clr, 0.0, 1.10, 1.25, min(v_max, 2.95)) if min_clr < 1.10 else v_max
            v_tgt = min(v_max, v_curv, v_steer, v_clr)
            if (not evading_beam) and (not ego_rear_threat) and self.lat_speed > 0.55 and abs(steer) > 0.18:
                v_tgt = min(v_tgt, lerp(self.lat_speed, 0.55, 1.05, min(v_max, 2.80), V_TURN_MIN))

            moving_yield = False
            stop_d: float | None = dist_goal if (stop_at_goal and goal_in_front) else None
            if crossing_yield:
                moving_yield = True
                v_tgt = 0.0
                stop_d = 0.25 if stop_d is None else min(stop_d, 0.25)
            elif evading_beam:
                moving_yield = True
                v_tgt = min(v_max, max(v_tgt, 2.75 if ego_rear_threat else 2.45))
                stop_d = None
            elif ego_rear_threat and min_clr >= 0.0:
                # 后方快车逼近且前向静态净空时严禁减速点刹，维持巡航速顺畅滑离对方车道
                moving_yield = True
                v_tgt = min(v_max, max(v_tgt, 2.75))
                stop_d = None
            elif min_mov_clr < mov_yield_d and (not ego_rear_threat):
                moving_yield = True
                v_tgt = min(v_tgt, lerp(min_mov_clr, 0.0, mov_yield_d, 0.0, 1.4))
                if min_mov_clr < 0.30 + 0.08 * abs_v:
                    sd_m = max(0.15, min_mov_clr + 0.8)
                    stop_d = sd_m if stop_d is None else min(stop_d, sd_m)
            if stop_at_goal and goal_in_front and dist_goal < 4.5 and (not evading_beam) and (not ego_rear_threat):
                v_tgt = min(v_tgt, lerp(dist_goal, 0.5, 4.5, 0.75, 2.2))

            thr, brk = self._step_longitudinal(speed, v_tgt, dt, stop_dist=stop_d, is_rev=False)
            vc = VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)
            return vc, {
                "static_blocked": False,
                "moving_yield": moving_yield,
                "moving_evade_rev": False,
                "rear_threat": ego_rear_threat,
                "evade_rev_steer": evade_rev_steer,
                "min_clr": min_clr,
                "best_k": best_k,
                "rem_dist": dist_goal,
            }

        # 全部前向圆弧均在 <3.6m 受阻：若正处迎面/后方追近车轨道且存在>=2.0~2.3m静态无碰侧逃口，满舵果断侧逃
        assert best_fallback is not None
        _, best_free, fb_k, fb_clr, fb_mov, fb_beam_clr, fb_static_free = best_fallback
        raw_steer = self._steer_from_kappa(fb_k, is_rev=False)
        evade_fb = in_evade_beam and (
            (fb_beam_clr > ego_beam_clr + 0.45 and fb_static_free >= 2.3)
            or (ego_rear_threat and fb_static_free >= 2.0 and fb_beam_clr >= ego_beam_clr - 0.15)
        )
        if evade_fb and abs(fb_k) >= 0.10:
            self.evade_side_lock = 1 if fb_k > 0.0 else -1
            self.evade_lock_timer = 1.4
        ev_fb_hi = lerp(abs_v, 1.50, 3.40, 0.74, 0.56) if ego_rear_threat else lerp(abs_v, 2.55, 3.40, 0.95, 0.60)
        ev_fb_lim = max(self._steer_limit_for_speed(abs_v), ev_fb_hi)
        max_str = ev_fb_lim if evade_fb else self._steer_limit_for_speed(abs_v)
        steer = self._slew_steer(
            clamp(raw_steer, -max_str, max_str), dt,
            min(abs_v, 1.0) if evade_fb else abs_v, urgent=evade_fb,
        )
        if evade_fb:
            thr, brk = self._step_longitudinal(speed, min(2.35 if ego_rear_threat else 2.25, v_max), dt, stop_dist=None, is_rev=False)
            vc = VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)
            return vc, {
                "static_blocked": False,
                "moving_yield": True,
                "moving_evade_rev": False,
                "rear_threat": ego_rear_threat,
                "evade_rev_steer": evade_rev_steer,
                "min_clr": fb_clr,
                "best_k": fb_k,
                "rem_dist": dist_goal,
            }
        # 前向全部受阻且仅有前方移动 SUV 正直冲自车（绝不向后方追近车倒车）：通知任务层评估弯弧安全短退
        moving_evade_rev = (not ego_rear_threat) and (ego_front_beam_clr < 0.45) and (min_threat_bc < 0.45) and (abs_v <= 0.55)
        thr, brk = self._step_longitudinal(speed, 0.0, dt, stop_dist=max(0.05, best_free - 0.6), is_rev=False)
        vc = VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)
        return vc, {
            "static_blocked": (not fb_mov) and (not crossing_yield) and (not moving_evade_rev) and (not ego_rear_threat) and abs_v <= 0.28,
            "moving_yield": fb_mov or crossing_yield or moving_evade_rev or ego_rear_threat,
            "moving_evade_rev": moving_evade_rev,
            "rear_threat": ego_rear_threat,
            "evade_rev_steer": evade_rev_steer,
            "min_clr": fb_clr,
            "best_k": fb_k,
            "rem_dist": dist_goal,
        }


# ==================== 场景自动分流与主运行循环 ====================
def detect_vla_task_kind(static_data: SceneStaticData) -> str:
    """严格依据 static_data.vla_extension 结构分流，不依赖场景名硬编码。"""
    ext = static_data.vla_extension
    if ext is None:
        return "non_vla"
    if ext.buildings:
        return "text_nav"
    rtypes = {r.type for r in (ext.regions or [])}
    if RegionType.RESTRICTED_PARKING in rtypes:
        return "parking_violation"
    if RegionType.FUNCTION_ZONE in rtypes:
        return "function_zone"
    return "unknown_vla"


def run_episode(ep_idx: int, vision: AsyncVisionWorker, profile: str = "auto"):
    from vla_tasks import create_vla_task

    api = SceneAPI()
    chassis = VLAChassis()
    try:
        print(f"[VLA 第 {ep_idx} 局 | profile={profile}] 等待连接仿真器 (127.0.0.1:5061)...", flush=True)
        api.connect()
        vision.reset_episode()
        static_data = api.get_scene_static_data()
        kind = detect_vla_task_kind(static_data)
        task = create_vla_task(kind, static_data, vision, profile=profile)

        frame_idx = 0
        prev_t = -1.0
        last_log_t = -1.0
        max_v = 0.0
        tx_count = 0
        sub_name = ""

        for msg, cam_frames in api.main_loop():
            frame_idx += 1
            raw_now_t = float(msg.scene_status.used_time)
            # 先于 update_kinematics 检测平台 100s 自动重开 (t 回跳)，彻底清零底盘、日志时钟与瞬移脏速度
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
                    "=== VLA EP %d START kind=%s profile=%s sub='%s' tlimit=%.1f spawn=(%.2f,%.2f) ori_z=%.1f ===",
                    ep_idx, kind, profile, sub_name, msg.scene_status.time_limit, x, y, msg.pose_gnss.ori_z,
                )
                print(
                    f"[VLA 第 {ep_idx} 局已连接] kind={kind} profile={profile} sub='{sub_name}' "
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
            "=== VLA EP %d END kind=%s frames=%d max_v=%.2f peak_|vy|=%.2f peak_|raw_a|=%.2f tx=%d final_phase=%s ===",
            ep_idx, kind, frame_idx, max_v, chassis.peak_lat_speed, chassis.peak_raw_acc, tx_count, task.phase,
        )
        print(
            f"[VLA 第 {ep_idx} 局结束] frames={frame_idx} max_v={max_v:.2f}m/s "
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
    ap = argparse.ArgumentParser(description="AIC Set-2 VLA Controller")
    ap.add_argument(
        "--profile",
        choices=("auto", "static", "textnav"),
        default="auto",
        help="运行模式：static=纯静态巡检(无移动SUV), textnav=文本导航2档高速, auto=自动兼容",
    )
    args = ap.parse_args()
    titles = {
        "static": "AIC 套二 VLA · 入口2：纯静态巡检版 (无移动 SUV / 零假移动 / 防死锁)",
        "textnav": "AIC 套二 VLA · 入口3：文本导航 2 档高速版 (<=27km/h 遇障退速)",
        "auto": "AIC 套二 VLA 独立控制器 (自动兼容模式，不侵入套一 main.py)",
    }
    print("=" * 64, flush=True)
    print(f"  {titles[args.profile]}", flush=True)
    print("  后台正在预热 vla_det.onnx + RapidOCR...", flush=True)
    print("=" * 64, flush=True)
    vision = AsyncVisionWorker()
    ep = 1
    try:
        while True:
            try:
                run_episode(ep, vision, profile=args.profile)
            except Exception as exc:
                logger.exception("VLA EP %d error", ep)
                print(f"[VLA 第 {ep} 局异常断开] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(0.5)
            ep += 1
    except KeyboardInterrupt:
        print("\n[VLA] 收到退出指令，正在关闭...", flush=True)
    finally:
        vision.stop()


if __name__ == "__main__":
    main()
