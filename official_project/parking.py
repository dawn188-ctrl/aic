"""通用后轴几何泊车模块：统一覆盖垂直、平行、异形与斜坡泊车（无场景名/坐标硬编码）。"""

import logging
import math

from metacar import GearMode, SceneStaticData, SimCarMsg, Vector3, VehicleControl
from metacar.models import LineType, ObstacleType

logger = logging.getLogger("autodrive")

# ==================== 泊车核心可调参数（集中管理） ====================
PARK_REAR_OFFSET = 1.35       # 后轴到车身几何中心偏移 (m)
PARK_WHEELBASE = 2.85         # 等效轴距 (m)
PARK_STEER_K_FWD = 0.704      # 前进等效转向角增益 (rad/单位舵量)
PARK_STEER_K_REV = 0.599      # 倒车等效转向角增益 (rad/单位舵量)
PARK_REV_POS_RATIO = 1.24     # 倒车正舵转弯半径放大比（仅逆算补偿一次）
PARK_R_MIN = 5.35             # 保守统一规划半径 (m，覆盖倒车正舵极限)

PARK_HANDOFF_DIST = 65.0      # 泊车控制器接管距车位门限 (m，远距由主控高速循迹巡航)
PARK_APPROACH_V_HIGH = 11.5   # 连续场景 2 挡远距接近准备位巡航速 (m/s)
PARK_APPROACH_V_FLAT = 5.2    # 平地 1 挡接近准备位巡航速 (m/s)
PARK_APPROACH_V_SLOPE = 4.2   # 坡道接近准备位巡航速 (m/s)
PARK_MANEUVER_V_MAX = 1.35    # 泊车机动最高车速 (m/s)
PARK_MANEUVER_V_MIN = 0.32    # 泊车末端收口车速 (m/s)
PARK_BRAKE_FLAT_HOLD = 0.022  # 平地轻刹驻停（避开 Unity 轮速正负震荡）
PARK_BRAKE_SLOPE_HOLD = 0.45  # 坡道制动过渡值（随后锁 P 挡）
PARK_MID_MARGIN = 0.28        # 双黄中线规划安全裕量 (m)
PARK_OBS_MARGIN = 0.14        # 邻车规划安全裕量 (m)
PARK_SIDE_MARGIN = 0.05       # 道路边线规划安全裕量 (m)
PARK_SOL_MARGIN = 0.12        # 单实线规划安全裕量 (m)
# ======================================================================


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _lerp(x: float, x0: float, x1: float, y0: float, y1: float) -> float:
    if x1 <= x0:
        return y0
    return y0 + _clamp((x - x0) / (x1 - x0), 0.0, 1.0) * (y1 - y0)


def park_steer_from_kappa(kappa: float, is_rev: bool) -> float:
    """统一曲率->SDK 舵量映射（前进/倒车极性均为 -1，倒车正舵仅此处补偿 1.24 倍）。"""
    if not is_rev:
        return _clamp(-math.atan(kappa * PARK_WHEELBASE) / PARK_STEER_K_FWD, -1.0, 1.0)
    k_eff = kappa * PARK_REV_POS_RATIO if kappa < 0.0 else kappa
    return _clamp(-math.atan(k_eff * PARK_WHEELBASE) / PARK_STEER_K_REV, -1.0, 1.0)


def _obb_corners(cx: float, cy: float, yaw: float, hl: float, hw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + dl * c - dw * s, cy + dl * s + dw * c)
        for dl, dw in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))
    ]


def _pt_seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = _clamp(((px - ax) * vx + (py - ay) * vy) / l2, 0.0, 1.0)
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _seg_intersect(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float], d: tuple[float, float]) -> bool:
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)


def _poly_seg_dist(poly: list[tuple[float, float]], ax: float, ay: float, bx: float, by: float) -> float:
    for i in range(4):
        if _seg_intersect(poly[i], poly[(i + 1) & 3], (ax, ay), (bx, by)):
            return 0.0
    d = min(_pt_seg_dist(p[0], p[1], ax, ay, bx, by) for p in poly)
    for qx, qy in ((ax, ay), (bx, by)):
        for i in range(4):
            p1, p2 = poly[i], poly[(i + 1) & 3]
            d = min(d, _pt_seg_dist(qx, qy, p1[0], p1[1], p2[0], p2[1]))
    return d


def _obb_dist(p1: list[tuple[float, float]], p2: list[tuple[float, float]]) -> float:
    separated = False
    for poly in (p1, p2):
        for i in range(2):
            dx, dy = poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1]
            ln = math.hypot(dx, dy)
            if ln < 1e-9:
                continue
            ax, ay = -dy / ln, dx / ln
            pr1 = [p[0] * ax + p[1] * ay for p in p1]
            pr2 = [p[0] * ax + p[1] * ay for p in p2]
            if max(pr1) < min(pr2) or max(pr2) < min(pr1):
                separated = True
                break
        if separated:
            break
    if not separated:
        return 0.0
    d = 999.0
    for i in range(4):
        a, b = p1[i], p1[(i + 1) & 3]
        for q in p2:
            d = min(d, _pt_seg_dist(q[0], q[1], a[0], a[1], b[0], b[1]))
    for i in range(4):
        a, b = p2[i], p2[(i + 1) & 3]
        for q in p1:
            d = min(d, _pt_seg_dist(q[0], q[1], a[0], a[1], b[0], b[1]))
    return d


def _merge_border_segments(raw_segs: list[tuple[int, float, float, float, float]]) -> list[tuple[int, float, float, float, float]]:
    """按投影区间合并同类型共线边线（兼容双向重叠道路，绝不坍缩为零长线段）。"""
    merged: list[tuple[int, float, float, float, float]] = []
    for bt, ax, ay, bx, by in raw_segs:
        ln = math.hypot(bx - ax, by - ay)
        if ln < 0.05:
            continue
        dx, dy = (bx - ax) / ln, (by - ay) / ln
        attached = False
        for i, (mbt, x1, y1, x2, y2) in enumerate(merged):
            if mbt != bt:
                continue
            mln = math.hypot(x2 - x1, y2 - y1)
            mdx, mdy = (x2 - x1) / mln, (y2 - y1) / mln
            if abs(dx * mdx + dy * mdy) < 0.9985:
                continue
            # 检查垂距与投影区间是否重叠或相邻 (<0.25 m)
            perp_a = abs(-(ax - x1) * mdy + (ay - y1) * mdx)
            perp_b = abs(-(bx - x1) * mdy + (by - y1) * mdx)
            if max(perp_a, perp_b) > 0.12:
                continue
            ta = (ax - x1) * mdx + (ay - y1) * mdy
            tb = (bx - x1) * mdx + (by - y1) * mdy
            lo_n, hi_n = (ta, tb) if ta <= tb else (tb, ta)
            if hi_n < -0.25 or lo_n > mln + 0.25:
                continue
            lo = min(0.0, lo_n)
            hi = max(mln, hi_n)
            merged[i] = (mbt, x1 + lo * mdx, y1 + lo * mdy, x1 + hi * mdx, y1 + hi * mdy)
            attached = True
            break
        if not attached:
            merged.append((bt, ax, ay, bx, by))
    return merged


def _sample_arc_segment(
    rx: float, ry: float, yaw: float, length: float, kappa: float, step: float = 0.15
) -> tuple[list[tuple[float, float, float, float, float]], tuple[float, float, float]]:
    """沿常曲率弧段离散采样：(rx, ry, yaw, kappa, s_rem_to_end)。"""
    n = max(1, int(math.ceil(abs(length) / step)))
    ds = length / n
    total = abs(length)
    pts = [(rx, ry, yaw, kappa, total)]
    for k in range(1, n + 1):
        if abs(kappa) < 1e-6:
            rx += ds * math.cos(yaw)
            ry += ds * math.sin(yaw)
        else:
            dy = ds * kappa
            rx += (math.sin(yaw + dy) - math.sin(yaw)) / kappa
            ry += (-math.cos(yaw + dy) + math.cos(yaw)) / kappa
            yaw = _wrap_pi(yaw + dy)
        pts.append((rx, ry, yaw, kappa, max(0.0, total - k * abs(ds))))
    return pts, (rx, ry, yaw)


class ParkingController:
    """通用后轴泊车控制器：几何建模 + SAT 规划 + 方向感知 Stanley + 平/坡道换挡锁 P。"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.active = False
        self.phase = "IDLE"  # IDLE, APPROACH, STOP_CUSPS, P_LOCK, GEAR_WAIT, EXECUTE, TRIM_CHECK, PARKED
        self.scene: dict | None = None
        self.goal_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)  # rear-axle (rx, ry, yaw)
        self.goal_center: tuple[float, float] = (0.0, 0.0)
        self.stage_pose: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.approach_pts: list[tuple[float, float, float]] = []
        self.segments: list[tuple[float, float]] = []  # list of (signed_len, kappa)
        self.seg_idx = 0
        self.seg_pts: list[tuple[float, float, float, float, float]] = []
        self.pt_idx = 0

        self.target_gear = GearMode.DRIVE
        self.next_init_steer = 0.0
        self.stop_timer = 0.0
        self.p_hold_timer = 0.0
        self.gear_wait_timer = 0.0
        self.steer_flip_timer = 0.0
        self.trim_count = 0
        self.park_elapsed = 0.0
        self.rev_broke_static = False
        self.rev_break_thr = 0.0
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0
        self.man_thr = 0.0
        self.man_brk = 0.0
        self.man_cut_timer = 0.0
        self.prev_v_mag = 0.0
        self.man_raw_acc = 0.0
        self.man_meas_acc = 0.0
        self.up_stall_sec = 0.0
        self.up_boost = 0.0
        self.app_stopping = False
        self.app_rechecked = False
        self.last_status = ""

    def _find_slot_road_dir(
        self, sx: float, sy: float, pos: Vector3, yaw: float, static_data: SceneStaticData | None,
    ) -> tuple[float, float, float]:
        """优先从距车位最近的同向道路提取主车道方向，回退至自车附近道路与当前航向。"""
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        rfx, rfy, road_yaw = cos_y, sin_y, yaw
        if static_data and static_data.roads:
            best_d = 14.0
            found = False
            for r in static_data.roads:
                dx, dy = r.end_pos.x - r.begin_pos.x, r.end_pos.y - r.begin_pos.y
                rn = math.hypot(dx, dy)
                if rn < 2.0 or (dx * cos_y + dy * sin_y) / rn < 0.55:
                    continue
                for lane in r.lanes:
                    for pt in lane.path_points:
                        d = math.hypot(pt.x - sx, pt.y - sy)
                        if d < best_d:
                            best_d, found = d, True
                            rfx, rfy = dx / rn, dy / rn
                            road_yaw = math.atan2(rfy, rfx)
            if not found:
                best_d = 12.0
                for r in static_data.roads:
                    dx, dy = r.end_pos.x - r.begin_pos.x, r.end_pos.y - r.begin_pos.y
                    rn = math.hypot(dx, dy)
                    if rn < 2.0 or (dx * cos_y + dy * sin_y) / rn < 0.65:
                        continue
                    for lane in r.lanes:
                        for pt in lane.path_points:
                            d = math.hypot(pt.x - pos.x, pt.y - pos.y)
                            if d < best_d:
                                best_d = d
                                rfx, rfy = dx / rn, dy / rn
                                road_yaw = math.atan2(rfy, rfx)
        return rfx, rfy, road_yaw

    def detect_parking_slot(
        self, msg: SimCarMsg, pos: Vector3 | None = None,
        yaw: float = 0.0, static_data: SceneStaticData | None = None,
    ):
        slots = [o for o in msg.obstacles if o.type == ObstacleType.PARKING_SLOT]
        if not slots:
            return None
        sub = msg.scene_status.sub_scene_name or ""
        ep = msg.scene_status.end_point
        chosen = None
        if "泊车" in sub:
            if ep is not None:
                chosen = min(slots, key=lambda s: math.hypot(s.pos_x - ep.x, s.pos_y - ep.y))
            else:
                chosen = slots[0]
        elif ep is not None:
            best = min(slots, key=lambda s: math.hypot(s.pos_x - ep.x, s.pos_y - ep.y))
            if math.hypot(best.pos_x - ep.x, best.pos_y - ep.y) < 3.5:
                chosen = best
        if chosen is not None and pos is not None:
            d_slot = math.hypot(chosen.pos_x - pos.x, chosen.pos_y - pos.y)
            if d_slot > PARK_HANDOFF_DIST:
                return None
            # 若车位前仍有弯道/急弯折线（如连续场景 5 距车位 25 m 处 S 弯），延迟至驶入车位直道对齐后再接管
            rfx, rfy, road_yaw = self._find_slot_road_dir(chosen.pos_x, chosen.pos_y, pos, yaw, static_data)
            lon_s = (chosen.pos_x - pos.x) * rfx + (chosen.pos_y - pos.y) * rfy
            lat_s = abs(-(chosen.pos_x - pos.x) * rfy + (chosen.pos_y - pos.y) * rfx)
            if math.cos(yaw - road_yaw) < 0.94 or lon_s < -2.0 or lat_s > 10.5:
                return None
            if d_slot > 18.0 and static_data and static_data.route and len(static_data.route) >= 6:
                route = static_data.route
                ri_p = min(range(len(route)), key=lambda i: math.hypot(route[i].x - pos.x, route[i].y - pos.y))
                ri_s = min(range(len(route)), key=lambda i: math.hypot(route[i].x - chosen.pos_x, route[i].y - chosen.pos_y))
                if ri_p < ri_s:
                    # 仅检测自车至车位前约 8 m 处的进场段是否存在 >16° 折角/弯道
                    j_end = ri_s
                    while j_end > ri_p and math.hypot(route[j_end].x - chosen.pos_x, route[j_end].y - chosen.pos_y) < 8.5:
                        j_end -= 1
                    prev_p = route[ri_p]
                    for j in range(ri_p + 1, j_end + 1):
                        cur_p = route[j]
                        if math.hypot(cur_p.x - prev_p.x, cur_p.y - prev_p.y) < 2.2:
                            continue
                        seg_yaw = math.atan2(cur_p.y - prev_p.y, cur_p.x - prev_p.x)
                        if abs(_wrap_pi(seg_yaw - road_yaw)) > math.radians(16.0):
                            return None
                        prev_p = cur_p
        return chosen

    def _build_scene(self, msg: SimCarMsg, slot, static_data: SceneStaticData | None, pos: Vector3, yaw: float) -> dict:
        ego_l = msg.main_vehicle.length if msg.main_vehicle.length > 1.0 else 4.814
        ego_w = msg.main_vehicle.width if msg.main_vehicle.width > 1.0 else 2.180
        hl, hw = 0.5 * ego_l, 0.5 * ego_w
        sx, sy = slot.pos_x, slot.pos_y
        syaw_raw = -math.radians(slot.ori_z)
        sl_hl = 0.5 * (slot.length if slot.length > 1.0 else 5.5)
        sl_hw = 0.5 * (slot.width if slot.width > 1.0 else 2.5)

        # 用主车道方向与车位相对位置确定顺行方向、车位侧向与车位出口朝向
        rfx, rfy, road_yaw = self._find_slot_road_dir(sx, sy, pos, yaw, static_data)

        slot_lat = -(sx - pos.x) * rfy + (sy - pos.y) * rfx
        side_sign = -1.0 if slot_lat < 0.0 else 1.0  # -1=右侧车位, +1=左侧车位
        out_x, out_y = -side_sign * (-rfy), -side_sign * rfx  # 车位指向行车道

        cands = [syaw_raw, _wrap_pi(syaw_raw + math.pi)]
        is_parallel = abs(math.cos(syaw_raw) * rfx + math.sin(syaw_raw) * rfy) > 0.70
        if is_parallel:
            goal_yaw = max(cands, key=lambda a: math.cos(a) * rfx + math.sin(a) * rfy)
        else:
            goal_yaw = max(cands, key=lambda a: math.cos(a) * out_x + math.sin(a) * out_y)

        cars = []
        for o in msg.obstacles:
            if o.type in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.SPECIAL_VEHICLE):
                if math.hypot(o.pos_x - sx, o.pos_y - sy) < 30.0:
                    oy = -math.radians(o.ori_z)
                    ol = o.length if o.length > 0.5 else 4.0
                    ow = o.width if o.width > 0.5 else 1.8
                    cars.append((o.pos_x, o.pos_y, _obb_corners(o.pos_x, o.pos_y, oy, 0.5 * ol, 0.5 * ow)))

        raw_walls: list[tuple[int, float, float, float, float]] = []
        seen = set()
        if static_data and static_data.roads:
            for r in static_data.roads:
                for lane in r.lanes:
                    for b in (lane.left_border, lane.right_border):
                        if b.type not in (LineType.MIDDLE_LINE, LineType.SIDE_LINE, LineType.SOLID_LINE):
                            continue
                        bt = int(b.type.value)
                        pts = b.path_points
                        for i in range(len(pts) - 1):
                            p1, p2 = pts[i], pts[i + 1]
                            if min(math.hypot(p1.x - sx, p1.y - sy), math.hypot(p2.x - sx, p2.y - sy)) < 32.0:
                                key = (bt, round(p1.x, 1), round(p1.y, 1), round(p2.x, 1), round(p2.y, 1))
                                if key not in seen:
                                    seen.add(key)
                                    raw_walls.append((bt, p1.x, p1.y, p2.x, p2.y))
        walls = _merge_border_segments(raw_walls)
        return {
            "hl": hl, "hw": hw, "sx": sx, "sy": sy, "sl_hl": sl_hl, "sl_hw": sl_hw,
            "road_yaw": road_yaw, "rfx": rfx, "rfy": rfy, "side_sign": side_sign,
            "out_x": out_x, "out_y": out_y, "goal_yaw": goal_yaw, "is_parallel": is_parallel,
            "cars": cars, "walls": walls,
        }

    def _eval_body(self, rx: float, ry: float, yaw: float, sc: dict) -> tuple[float, float, float, float]:
        cx, cy = rx + PARK_REAR_OFFSET * math.cos(yaw), ry + PARK_REAR_OFFSET * math.sin(yaw)
        poly = _obb_corners(cx, cy, yaw, sc["hl"], sc["hw"])
        min_obs = 99.0
        for ox, oy, cpoly in sc["cars"]:
            if abs(cx - ox) > 8.5 or abs(cy - oy) > 8.5:
                continue
            min_obs = min(min_obs, _obb_dist(poly, cpoly))
            if min_obs <= 0.0:
                return 0.0, 0.0, 0.0, 0.0
        min_mid = min_side = min_sol = 99.0
        for bt, ax, ay, bx, by in sc["walls"]:
            if (ax < cx - 5.2 and bx < cx - 5.2) or (ax > cx + 5.2 and bx > cx + 5.2):
                continue
            if (ay < cy - 5.2 and by < cy - 5.2) or (ay > cy + 5.2 and by > cy + 5.2):
                continue
            d = _poly_seg_dist(poly, ax, ay, bx, by)
            if bt == 1:
                min_mid = min(min_mid, d)
            elif bt == 2:
                min_side = min(min_side, d)
            else:
                min_sol = min(min_sol, d)
        return min_obs, min_mid, min_side, min_sol

    def _check_segments(
        self, segs: list[tuple[float, float]], start_pose: tuple[float, float, float], sc: dict,
        step: float = 0.25, margins: tuple[float, float, float, float] | None = None,
    ) -> tuple[tuple[float, float, float, float] | None, tuple[float, float, float]]:
        m_obs, m_mid, m_side, m_sol = margins or (PARK_OBS_MARGIN, PARK_MID_MARGIN, PARK_SIDE_MARGIN, PARK_SOL_MARGIN)
        rx, ry, yaw = start_pose
        mo = mm = ms = msl = 99.0
        for length, kappa in segs:
            pts, (rx, ry, yaw) = _sample_arc_segment(rx, ry, yaw, length, kappa, step)
            for px, py, pyaw, _, _ in pts:
                o, m, s, sl = self._eval_body(px, py, pyaw, sc)
                mo, mm, ms, msl = min(mo, o), min(mm, m), min(ms, s), min(msl, sl)
                if o < m_obs or m < m_mid or s < m_side or sl < m_sol:
                    return None, (rx, ry, yaw)
        return (mo, mm, ms, msl), (rx, ry, yaw)

    def _choose_goal_in_slot(self, sc: dict) -> tuple[float, float, float, float]:
        """在车位框内搜索零压边线、高净距的合规终姿（自动解决异形车位背侧紧贴边线）。"""
        cs, sn = math.cos(sc["goal_yaw"]), math.sin(sc["goal_yaw"])
        best = None
        for dl in (0.0, 0.10, 0.20, 0.26, -0.10, -0.20):
            for dw in (0.0, 0.05, -0.05, 0.08, -0.08):
                if abs(dl) + sc["hl"] > sc["sl_hl"] - 0.04 or abs(dw) + sc["hw"] > sc["sl_hw"] - 0.04:
                    continue
                gx = sc["sx"] + dl * cs - dw * sn
                gy = sc["sy"] + dl * sn + dw * cs
                rx, ry = gx - PARK_REAR_OFFSET * cs, gy - PARK_REAR_OFFSET * sn
                o, m, s, sl = self._eval_body(rx, ry, sc["goal_yaw"], sc)
                if o < 0.10 or m < 0.24 or s < 0.04 or sl < 0.10:
                    continue
                score = min(o, m, s * 3.0, sl) - 0.25 * math.hypot(dl, dw)
                if best is None or score > best[0]:
                    best = (score, gx, gy, rx, ry)
        if best is not None:
            return best[1], best[2], best[3], best[4]
        gx, gy = sc["sx"], sc["sy"]
        return gx, gy, gx - PARK_REAR_OFFSET * cs, gy - PARK_REAR_OFFSET * sn

    def _plan_maneuver(self, sc: dict, grx: float, gry: float) -> tuple[tuple[float, float, float], list[tuple[float, float]]]:
        """从终姿逆推搜索满足全车身 SAT 与双黄线裕量的最优准备位与机动弧段。"""
        gyaw = sc["goal_yaw"]
        ryaw = sc["road_yaw"]
        rfx, rfy = sc["rfx"], sc["rfy"]
        ox, oy = sc["out_x"], sc["out_y"]

        def run_search(margins):
            m_obs, m_mid, m_side, m_sol = margins
            best = None
            if not sc["is_parallel"]:
                dth = _wrap_pi(ryaw - gyaw)
                for R in (PARK_R_MIN, 5.65, 6.10, 6.70):
                    for d_out in (0.6, 1.0, 1.4, 1.8, 2.2, 2.6, 3.0):
                        _, p1 = _sample_arc_segment(grx, gry, gyaw, d_out, 0.0, 1.0)
                        arc_len = abs(dth) * R
                        k_fwd = math.copysign(1.0 / R, dth)
                        _, p2 = _sample_arc_segment(p1[0], p1[1], p1[2], arc_len, k_fwd, 1.0)
                        o0, m0, s0, sl0 = self._eval_body(p2[0], p2[1], p2[2], sc)
                        if o0 < m_obs or m0 < m_mid or s0 < m_side or sl0 < m_sol:
                            continue
                        segs = [(-arc_len, k_fwd), (-d_out, 0.0)]
                        res_c, _ = self._check_segments(segs, p2, sc, step=0.75, margins=margins)
                        if res_c is None:
                            continue
                        val_c = min(res_c[0], res_c[1], res_c[2] * 2.0) - 0.02 * (arc_len + d_out)
                        if best is not None and val_c <= best[0] - 0.05:
                            continue
                        res, _ = self._check_segments(segs, p2, sc, step=0.22, margins=margins)
                        if res is None:
                            continue
                        mo, mm, ms, _ = res
                        val = min(mo, mm, ms * 2.0) - 0.02 * (arc_len + d_out)
                        if best is None or val > best[0]:
                            best = (val, p2, segs, res)
            else:
                # 平行/斜坡 S 形倒车（+ 可选短距向前拉正）
                k_sign = sc["side_sign"]
                for dw_stage in (3.0, 3.4, 3.8, 4.2):
                    for R in (PARK_R_MIN, 5.80, 6.40):
                        for d_mid in (0.0, 0.7):
                            lo, hi = 0.05, 1.15
                            for _ in range(20):
                                mid = 0.5 * (lo + hi)
                                if 2.0 * R * (1.0 - math.cos(mid)) + d_mid * math.sin(mid) < dw_stage:
                                    lo = mid
                                else:
                                    hi = mid
                            phi = 0.5 * (lo + hi)
                            if abs(2.0 * R * (1.0 - math.cos(phi)) + d_mid * math.sin(phi) - dw_stage) > 0.02:
                                continue
                            dl_s = 2.0 * R * math.sin(phi) + d_mid * math.cos(phi)
                            k1 = k_sign / R
                            for pull_up in (0.0, 0.8, 1.3):
                                trx, try_ = grx - pull_up * rfx, gry - pull_up * rfy
                                p2 = (trx + dl_s * rfx + dw_stage * ox, try_ + dl_s * rfy + dw_stage * oy, ryaw)
                                o0, m0, s0, sl0 = self._eval_body(p2[0], p2[1], p2[2], sc)
                                if o0 < m_obs or m0 < m_mid or s0 < m_side or sl0 < m_sol:
                                    continue
                                segs = [(-R * phi, k1)]
                                if d_mid > 0.01:
                                    segs.append((-d_mid, 0.0))
                                segs.append((-R * phi, -k1))
                                if pull_up > 0.01:
                                    segs.append((pull_up, 0.0))
                                val_est = min(o0, m0, s0 * 2.0) - (0.55 if pull_up > 0.01 else 0.0) - 0.015 * dl_s
                                if best is not None and val_est <= best[0] - 0.05:
                                    continue
                                res_c, _ = self._check_segments(segs, p2, sc, step=0.90, margins=margins)
                                if res_c is None:
                                    continue
                                val_c = min(res_c[0], res_c[1], res_c[2] * 2.0) - (0.55 if pull_up > 0.01 else 0.0) - 0.015 * dl_s
                                if best is not None and val_c <= best[0] - 0.03:
                                    continue
                                res, end_p = self._check_segments(segs, p2, sc, step=0.25, margins=margins)
                                if res is None or math.hypot(end_p[0] - grx, end_p[1] - gry) > 0.06:
                                    continue
                                mo, mm, ms, _ = res
                                val = min(mo, mm, ms * 2.0) - (0.55 if pull_up > 0.01 else 0.0) - 0.015 * dl_s
                                if best is None or val > best[0]:
                                    best = (val, p2, segs, res)
            return best

        chosen = run_search((PARK_OBS_MARGIN, PARK_MID_MARGIN, PARK_SIDE_MARGIN, PARK_SOL_MARGIN))
        if chosen is None:
            chosen = run_search((0.08, 0.16, 0.02, 0.08))
        if chosen is not None:
            _, p2, segs, res = chosen
            logger.info(
                "PARK_PLAN parallel=%s goal=(%.2f,%.2f,%.1fd) stage=(%.2f,%.2f) segs=%s clear=(obs=%.2f,mid=%.2f,side=%.2f)",
                sc["is_parallel"], self.goal_center[0], self.goal_center[1], math.degrees(gyaw),
                p2[0], p2[1], [(round(l, 2), round(k, 3)) for l, k in segs], res[0], res[1], res[2],
            )
            return p2, segs
        # 兜底：平行单步短弧
        p2 = (grx + 6.5 * rfx + 3.2 * ox, gry + 6.5 * rfy + 3.2 * oy, ryaw)
        return p2, [(-4.2, sc["side_sign"] / PARK_R_MIN), (-4.2, -sc["side_sign"] / PARK_R_MIN)]

    def _build_approach_path(self, rx0: float, ry0: float, sc: dict, stage_pose: tuple[float, float, float]) -> list[tuple[float, float, float]]:
        """构造顺行接近准备位的平滑路径：前段余弦平滑并线，末段 >=6 m 直线对齐 road_yaw。"""
        rfx, rfy = sc["rfx"], sc["rfy"]
        lx, ly = -rfy, rfx  # 左法向
        srx, sry, syaw = stage_pose
        ds_tot = (srx - rx0) * rfx + (sry - ry0) * rfy
        dlat_tot = (srx - rx0) * lx + (sry - ry0) * ly
        if ds_tot < 2.0:
            return [(rx0, ry0, syaw), (srx, sry, syaw)]
        straight_tail = min(max(6.5, ds_tot * 0.25), max(2.0, ds_tot - 4.0))
        blend_len = max(1.0, ds_tot - straight_tail)
        pts: list[tuple[float, float, float]] = []
        n = max(12, int(math.ceil(ds_tot / 0.15)))
        for k in range(n + 1):
            s = ds_tot * k / n
            if s <= blend_len:
                u = s / blend_len
                lat = dlat_tot * 0.5 * (1.0 - math.cos(math.pi * u))
                dlat_ds = dlat_tot * 0.5 * (math.pi / blend_len) * math.sin(math.pi * u)
            else:
                lat = dlat_tot
                dlat_ds = 0.0
            px = rx0 + s * rfx + lat * lx
            py = ry0 + s * rfy + lat * ly
            pyaw = _wrap_pi(syaw + math.atan(dlat_ds))
            pts.append((px, py, pyaw))
        return pts

    def _load_segment(self, idx: int, start_pose: tuple[float, float, float]):
        self.seg_idx = idx
        length, kappa = self.segments[idx]
        self.seg_pts, _ = _sample_arc_segment(start_pose[0], start_pose[1], start_pose[2], length, kappa, step=0.15)
        self.pt_idx = 0
        is_rev = length < 0.0
        self.target_gear = GearMode.REVERSE if is_rev else GearMode.DRIVE
        self.next_init_steer = park_steer_from_kappa(kappa, is_rev)
        self.rev_broke_static = False
        self.rev_break_thr = 0.0
        self.flat_stall_sec = 0.0
        self.flat_boost = 0.0

    def _all_corners_in_slot(self, pos: Vector3, yaw: float) -> tuple[bool, float, float, float]:
        sc = self.scene
        cs, sn = math.cos(sc["goal_yaw"]), math.sin(sc["goal_yaw"])
        corners = _obb_corners(pos.x, pos.y, yaw, sc["hl"], sc["hw"])
        max_l = max_w = 0.0
        for cx, cy in corners:
            dx, dy = cx - sc["sx"], cy - sc["sy"]
            max_l = max(max_l, abs(dx * cs + dy * sn))
            max_w = max(max_w, abs(-dx * sn + dy * cs))
        # 容差：四角入框，同时检查纵向/横向/航向偏差
        in_box = max_l <= sc["sl_hl"] - 0.01 and max_w <= sc["sl_hw"] - 0.01
        dx0, dy0 = pos.x - self.goal_center[0], pos.y - self.goal_center[1]
        lon_err = dx0 * cs + dy0 * sn
        lat_err = -dx0 * sn + dy0 * cs
        yaw_err = _wrap_pi(yaw - sc["goal_yaw"])
        return in_box, lon_err, lat_err, yaw_err

    def _track_rear_axle(
        self, rx: float, ry: float, yaw: float, speed_mag: float, is_rev: bool,
        pts: list[tuple[float, float, float, float, float]], dt: float, prev_steer: float,
    ) -> tuple[float, float]:
        """方向感知后轴 Stanley + 曲率前馈（仅限当前同向段内前瞻，绝不跨换向尖点）。"""
        n = len(pts)
        # 在当前索引附近局部前进检索最近点
        lo = max(0, self.pt_idx - 4)
        hi = min(n, self.pt_idx + 28)
        best_i, best_d = self.pt_idx, 999.0
        for i in range(lo, hi):
            d = math.hypot(pts[i][0] - rx, pts[i][1] - ry)
            if d < best_d:
                best_d, best_i = d, i
        self.pt_idx = best_i

        if not is_rev and speed_mag > 4.5:
            lh = _lerp(speed_mag, 4.5, 11.5, 0.50, 3.80)
        else:
            lh = _clamp(speed_mag * (0.15 if is_rev else 0.18), 0.15, 0.50)
        lh_steps = max(0, int(round(lh / 0.15)))
        ref_i = min(n - 1, best_i + lh_steps)
        rx_r, ry_r, yaw_r, k_ff, _ = pts[ref_i]

        tx, ty = math.cos(yaw_r), math.sin(yaw_r)
        e_lat = -(rx - rx_r) * ty + (ry - ry_r) * tx
        e_yaw = _wrap_pi(yaw - yaw_r)
        v_eff = max(0.75, speed_mag)
        if not is_rev:
            g_s = _lerp(speed_mag, 4.5, 11.5, 1.0, 0.40) if speed_mag > 4.5 else 1.0
            k_cmd = k_ff - (1.35 * g_s) * e_yaw - (0.95 * g_s) * math.atan2(e_lat, v_eff)
        else:
            # 倒车 Hurwitz 稳定极性：e_yaw>0 -> +k，e_lat>0 -> -k
            k_cmd = k_ff + 1.45 * e_yaw - 1.05 * math.atan2(e_lat, v_eff)
        raw_st = park_steer_from_kappa(k_cmd, is_rev)
        if not is_rev and speed_mag > 4.5:
            st_lim = _clamp(2.45 / max(speed_mag, 1.0), 0.17, 1.0)
            raw_st = _clamp(raw_st, -st_lim, st_lim)
        max_ds = 3.2 * dt
        st = _clamp(raw_st, prev_steer - max_ds, prev_steer + max_ds)

        # 计算沿终段切向剩余有符号距离（末端连续投影防 0.15 m 离散台阶导致坡道往复抖动）
        ex, ey, eyaw, _, _ = pts[-1]
        dir_s = -1.0 if is_rev else 1.0
        s_to_end = ((ex - rx) * math.cos(eyaw) + (ey - ry) * math.sin(eyaw)) * dir_s
        s_rem = s_to_end if (best_i >= n - 12 or pts[best_i][4] < 1.8) else pts[best_i][4]
        return st, s_rem

    def _maneuver_longitudinal(
        self, speed: float, pos_speed: float, target_v: float, is_rev: bool,
        slope_sin: float, signed_raw_acc: float, signed_meas_acc: float,
        s_gain: float, calib_break: float, dt: float,
    ) -> tuple[float, float]:
        """泊车低速精细纵控：支持平地柔和破冰、上坡防溜连续给油、下坡倒车控刹与全段 |a|<5 防护。"""
        self.man_cut_timer = max(0.0, self.man_cut_timer - dt)
        # 有效坡度与有符号前进速度/加速度（正值表示沿当前目标挡位方向前进，负值表示溜车）
        eff_slope = -slope_sin if is_rev else slope_sin
        v_mag = abs(speed)
        v_fwd = (-speed) if is_rev else speed
        v_pos_fwd = (-pos_speed) if is_rev else pos_speed
        fwd_raw_acc = (-signed_raw_acc) if is_rev else signed_raw_acc
        fwd_meas_acc = (-signed_meas_acc) if is_rev else signed_meas_acc
        raw_acc = self.man_raw_acc
        meas_acc = self.man_meas_acc
        rollback = eff_slope > 0.04 and (v_fwd < -0.02 or v_pos_fwd < -0.02)

        if target_v <= 0.05:
            self.man_thr = 0.0
            is_slp = abs(slope_sin) > 0.05
            if is_slp:
                # 坡道在 D/R 挡内严禁高刹(>=0.14 触发轮速 ±5..13 m/s² 震荡)；上坡借重力自然刹停，下坡轻刹 <=0.105 后速切 P_LOCK
                if eff_slope > 0.04:
                    cap_b = 0.015 if v_fwd > 0.10 else 0.095
                    self.man_brk = min(cap_b, self.man_brk + 0.16 * dt) if self.man_brk < cap_b else max(cap_b, self.man_brk - 0.25 * dt)
                elif v_mag > 0.06:
                    if raw_acc < -3.0:
                        self.man_brk *= 0.55
                    elif meas_acc < -2.0:
                        self.man_brk = max(0.04, self.man_brk - 0.16 * dt)
                    else:
                        self.man_brk = min(0.105, self.man_brk + 0.14 * dt)
                else:
                    self.man_brk = min(0.095, self.man_brk + 0.18 * dt) if self.man_brk < 0.095 else max(0.095, self.man_brk - 0.25 * dt)
            else:
                tgt_b = 0.036 if v_mag > 0.06 else PARK_BRAKE_FLAT_HOLD
                self.man_brk = min(tgt_b, self.man_brk + 0.14 * dt) if self.man_brk < tgt_b else max(tgt_b, self.man_brk - 0.30 * dt)
            return 0.0, self.man_brk

        # 1) 明显下坡（如斜坡泊车倒车）：重力自带牵引，满舵慢爬时微补油助脱阻，超速则柔和点刹控速
        if eff_slope < -0.05:
            if v_mag < 0.38 and target_v > 0.45:
                self.man_brk = max(0.0, self.man_brk - 0.30 * dt)
                nudge_cap = _clamp(calib_break * 0.65, 0.0042, 0.0068)
                self.man_thr = min(nudge_cap, self.man_thr + 0.007 * dt)
                return self.man_thr, 0.0
            self.man_thr = max(0.0, self.man_thr - 0.04 * dt) if v_mag < 0.50 else 0.0
            if self.man_thr > 0.001:
                self.man_brk = 0.0
                return self.man_thr, 0.0
            if raw_acc < -3.2:
                self.man_brk *= 0.50
                return 0.0, 0.0
            over = v_mag - target_v
            if over > 0.02 or v_mag > target_v - 0.08:
                des_b = _clamp(0.032 + (-eff_slope) * 0.16 + max(0.0, over) * 0.055, 0.020, 0.11)
                if meas_acc < -1.8:
                    self.man_brk = max(0.015, self.man_brk - 0.18 * dt)
                elif des_b > self.man_brk:
                    self.man_brk = min(des_b, self.man_brk + 0.16 * dt)
                else:
                    self.man_brk = max(des_b, self.man_brk - 0.24 * dt)
            else:
                self.man_brk = max(0.0, self.man_brk - 0.30 * dt)
            return 0.0, self.man_brk

        # 2) 明显上坡低速推进（如斜坡泊车 EXD2 拉正）：严禁归零断油，精确守住 0.0115..0.0128 甜点带防超 5 m/s²
        if eff_slope > 0.04:
            self.man_brk = 0.0
            base_up = (0.0066 + eff_slope * 0.033) * s_gain
            hold_floor = base_up * 0.99
            if v_fwd > target_v + 0.22:
                self.man_thr = max(base_up * 0.90, self.man_thr - 0.04 * dt)
                return self.man_thr, 0.0
            # 等待超过 0.55 s（避开 Unity 0.40 s 扭矩建立滞后）仍未起步才缓慢追加 up_boost，防首帧误顶高油门
            if v_fwd < 0.05 or rollback:
                self.up_stall_sec += dt
                if self.up_stall_sec >= 0.55:
                    self.up_boost = min(0.0045, self.up_boost + 0.0032 * dt)
            else:
                self.up_stall_sec = 0.0
                if v_fwd > 0.25 and fwd_meas_acc > 0.6:
                    self.up_boost = max(0.0, self.up_boost - 0.005 * dt)
            self.man_thr = max(self.man_thr, base_up * 1.00)
            err_fwd = target_v - v_fwd
            des_thr = _clamp(
                base_up * 1.01 + max(0.0, err_fwd) * 0.0006 + self.up_boost,
                hold_floor, base_up + 0.0007 + self.up_boost,
            )
            rate_up = 0.0055 if rollback else 0.0022
            # 仅在真正向前运动(v_fwd>0.10)且前向加速度偏大时温和回调至 hold_floor，绝不断油至 0
            if v_fwd > 0.10 and fwd_raw_acc > 2.2:
                self.man_thr = max(hold_floor, self.man_thr * 0.95)
            elif v_fwd > 0.10 and fwd_meas_acc > 1.45:
                self.man_thr = max(hold_floor, self.man_thr - 0.006 * dt)
            elif des_thr > self.man_thr:
                self.man_thr = min(des_thr, self.man_thr + rate_up * dt)
            else:
                self.man_thr = max(des_thr, self.man_thr - 0.03 * dt)
            return self.man_thr, 0.0

        # 3) 平地低速推进
        if self.man_cut_timer > 0.0:
            self.man_brk = 0.0
            return 0.0, 0.0

        # 超速柔和减速
        if v_fwd > target_v + 0.18:
            self.man_thr = max(0.0, self.man_thr - 0.30 * dt)
            if self.man_thr > 0.002:
                return self.man_thr, 0.0
            self.man_thr = 0.0
            brk_cap = 0.040 if abs(slope_sin) < 0.04 else 0.105
            if meas_acc < -1.8 or raw_acc < -3.0:
                self.man_brk = max(0.0, self.man_brk - 0.20 * dt)
            else:
                self.man_brk = min(brk_cap, self.man_brk + 0.06 * dt)
            return 0.0, self.man_brk

        self.man_brk = 0.0
        if v_mag < 0.005 and self.man_cut_timer <= 0.0:
            self.rev_broke_static = False
        if not self.rev_broke_static and v_mag >= 0.020 and self.man_thr >= 0.002:
            self.rev_broke_static = True
            if is_rev:
                # 满舵倒车滚阻远高于直线破冰：基于本次实际破冰油门仅微调 12%，杜绝 B 组场景被腰斩至 0.0042 反复失速
                self.rev_break_thr = max(self.rev_break_thr, self.man_thr)
                self.man_thr = min(self.man_thr, max(0.0048, self.rev_break_thr * 0.88))
            else:
                self.man_cut_timer = 0.14
                self.man_thr = min(0.0058, max(0.0034, calib_break * 0.58))
                return 0.0, 0.0

        err = target_v - v_mag
        if not self.rev_broke_static:
            self.flat_stall_sec = 0.0
            pre_thr = max(0.0022, calib_break * 0.72, self.rev_break_thr * 0.85) if is_rev else max(0.0022, calib_break * 0.65)
            self.man_thr = max(self.man_thr, pre_thr)
            des_thr = max(0.0145, calib_break * 1.25) if is_rev else max(0.0115, calib_break * 1.10)
            rate_up = 0.0095 if is_rev else 0.0070
        else:
            if err > 0.18 and meas_acc < 0.22 and fwd_raw_acc < 0.45:
                self.flat_stall_sec += dt
                if self.flat_stall_sec >= 0.25:
                    self.flat_boost = min(0.0065, self.flat_boost + 0.0055 * dt)
            else:
                self.flat_stall_sec = 0.0
                if meas_acc > 0.90 or err < 0.05:
                    self.flat_boost = max(0.0, self.flat_boost - 0.012 * dt)
            if is_rev:
                base_roll = max(0.0042, calib_break * 0.68, self.rev_break_thr * 0.78)
                cap = min(0.0165, max(base_roll + 0.0045, 0.0145 * _lerp(s_gain, 0.50, 0.90, 0.78, 1.0)) + self.flat_boost)
                des_thr = _clamp(base_roll + max(0.0, err) * 0.0042 + self.flat_boost, base_roll, cap)
                rate_up = _lerp(s_gain, 0.50, 0.90, 0.0045, 0.0070)
            else:
                base_roll = max(0.0038, calib_break * 0.56)
                cap = min(0.0130, 0.0088 * s_gain + self.flat_boost)
                des_thr = _clamp(base_roll + max(0.0, err) * 0.0028 + self.flat_boost, base_roll, cap)
                rate_up = _lerp(s_gain, 0.50, 0.90, 0.0024, 0.0038)
        soft_lim = _lerp(s_gain, 0.50, 0.90, 1.35, 1.80)
        if meas_acc > soft_lim:
            self.man_thr = max(max(0.0036, calib_break * 0.52), self.man_thr - 0.006 * dt)
            self.flat_boost = max(0.0, self.flat_boost - 0.015 * dt)
        elif des_thr > self.man_thr:
            self.man_thr = min(des_thr, self.man_thr + rate_up * dt)
        else:
            self.man_thr = max(des_thr, self.man_thr - 0.06 * dt)

        acc_cut = _lerp(s_gain, 0.50, 0.90, 1.85, 2.05) if not is_rev else _lerp(s_gain, 0.50, 0.90, 2.05, 2.65)
        if fwd_raw_acc > acc_cut and v_fwd > 0.05:
            self.man_thr *= 0.80
            self.flat_boost *= 0.50
            self.man_cut_timer = 0.06
            return 0.0, 0.0
        return self.man_thr, 0.0

    def step(
        self, msg: SimCarMsg, static_data: SceneStaticData | None,
        pos: Vector3, yaw: float, dt: float, pedal, calc_throttle_brake_fn,
    ) -> VehicleControl | None:
        """若当前为泊车场景且进入接管距离内则接管控制并返回 VehicleControl，否则返回 None。"""
        slot = self.detect_parking_slot(msg, None if self.active else pos, yaw, static_data)
        if not self.active:
            if slot is None:
                return None
            self.active = True
            sc = self._build_scene(msg, slot, static_data, pos, yaw)
            self.scene = sc
            gx, gy, grx, gry = self._choose_goal_in_slot(sc)
            self.goal_center = (gx, gy)
            self.goal_pose = (grx, gry, sc["goal_yaw"])
            self.stage_pose, self.segments = self._plan_maneuver(sc, grx, gry)
            rx0 = pos.x - PARK_REAR_OFFSET * math.cos(yaw)
            ry0 = pos.y - PARK_REAR_OFFSET * math.sin(yaw)
            self.approach_pts = self._build_approach_path(rx0, ry0, sc, self.stage_pose)
            self.phase = "APPROACH"
            self.park_elapsed = 0.0
            self.app_rechecked = False

        self.park_elapsed += dt
        vc = VehicleControl()
        sc = self.scene
        speed = msg.main_vehicle.speed
        v_mag = abs(speed)
        self.man_raw_acc = (v_mag - self.prev_v_mag) / max(dt, 0.026)
        self.man_meas_acc = 0.6 * self.man_meas_acc + 0.4 * self.man_raw_acc
        self.prev_v_mag = v_mag
        rx = pos.x - PARK_REAR_OFFSET * math.cos(yaw)
        ry = pos.y - PARK_REAR_OFFSET * math.sin(yaw)
        is_slope = abs(pedal.slope_sin) > 0.05

        # 接近总时限且车已基本在框内 -> 立刻锁 P 保 5s 完赛
        t_lim = msg.scene_status.time_limit if msg.scene_status.time_limit > 10.0 else 60.0
        if self.phase != "PARKED" and self.park_elapsed >= t_lim - 6.5:
            if math.hypot(pos.x - sc["sx"], pos.y - sc["sy"]) < 1.2:
                self.phase = "PARKED"

        # ---------- 状态 1：PARKED（入框锁 P 驻停 5s+；未收到 P 回显前维持轻刹防平地/坡道轮速震荡） ----------
        if self.phase == "PARKED":
            self.last_status = "PARKED"
            pedal.last_target_speed = 0.0
            brk_p = 1.0 if msg.main_vehicle.gear == GearMode.PARKING else (0.09 if is_slope else PARK_BRAKE_FLAT_HOLD)
            vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.PARKING, 0.0, brk_p, 0.0
            return vc

        # ---------- 状态 2：APPROACH（顺行沿本侧车道驶抵准备位并稳停） ----------
        if self.phase == "APPROACH":
            self.last_status = "APP"
            pts_app = [(p[0], p[1], p[2], 0.0, 0.0) for p in self.approach_pts]
            acc = 0.0
            for k in range(len(pts_app) - 1, -1, -1):
                if k < len(pts_app) - 1:
                    acc += math.hypot(pts_app[k + 1][0] - pts_app[k][0], pts_app[k + 1][1] - pts_app[k][1])
                p = pts_app[k]
                pts_app[k] = (p[0], p[1], p[2], 0.0, acc)
            st, s_rem = self._track_rear_axle(rx, ry, yaw, v_mag, False, pts_app, dt, pedal.steer)
            # 若远距接管后驶近车位(<=38 m)才刷出邻车，自动刷新场景并重规划一次
            if not self.app_rechecked and s_rem <= 38.0 and slot is not None:
                self.app_rechecked = True
                near_cars = [
                    o for o in msg.obstacles
                    if o.type in (ObstacleType.CAR, ObstacleType.TRUCK, ObstacleType.BUS, ObstacleType.SPECIAL_VEHICLE)
                    and math.hypot(o.pos_x - sc["sx"], o.pos_y - sc["sy"]) < 30.0
                ]
                if len(near_cars) > len(sc["cars"]):
                    sc = self._build_scene(msg, slot, static_data, pos, yaw)
                    self.scene = sc
                    gx, gy, grx, gry = self._choose_goal_in_slot(sc)
                    self.goal_center = (gx, gy)
                    self.goal_pose = (grx, gry, sc["goal_yaw"])
                    self.stage_pose, self.segments = self._plan_maneuver(sc, grx, gry)
                    self.approach_pts = self._build_approach_path(rx, ry, sc, self.stage_pose)
                    self.pt_idx = 0
            pedal.steer = st
            if is_slope:
                v_app = PARK_APPROACH_V_SLOPE
            elif pedal.in_high_gear:
                v_app = PARK_APPROACH_V_HIGH
            else:
                v_app = PARK_APPROACH_V_FLAT
            # 坡道上坡自带 ~1.5 m/s² 滑行减速度：仅进入自然滑行刹停距后才切入停准；近停借重力自然滑至 v<=0.10 再锁 P 止溜
            if is_slope and s_rem <= 0.70 and (v_mag <= 0.28 or speed <= 0.05):
                if v_mag <= 0.10 or speed <= 0.05:
                    self.stop_timer = 0.0
                    self._load_segment(0, self.stage_pose)
                    self.man_thr = 0.0
                    self.man_brk = 0.065
                    self.phase = "P_LOCK"
                    self.p_hold_timer = self.gear_wait_timer = 0.0
                    vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.PARKING, 0.0, 0.075, st
                else:
                    # 仍在 0.10..0.28 m/s 滑行：保持 D 挡极轻刹(0.015)约 0.1 s 借上坡重力顺滑归零，严禁高速猛砸 P 挡
                    pedal.throttle = 0.0
                    pedal.brake = 0.015
                    vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.DRIVE, 0.0, 0.015, st
                pedal.last_target_speed = 0.0
                pedal.last_d_end = s_rem
                return vc
            if is_slope and pedal.slope_sin > 0.05:
                a_coast = max(1.15, 9.81 * pedal.slope_sin * 0.88)
                s_coast = (v_mag * v_mag) / (2.0 * a_coast) + 0.10
                if s_rem <= s_coast:
                    self.app_stopping = True
                stop_arg = max(0.0, s_rem) if self.app_stopping else None
            else:
                stop_arg = max(0.0, s_rem)
            thr, brk = calc_throttle_brake_fn(speed, v_app, dt, False, st, stop_arg)
            vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.DRIVE, thr, brk, st
            vc.right_blinker_on = sc["side_sign"] < 0.0
            vc.left_blinker_on = sc["side_sign"] > 0.0
            pedal.last_target_speed = 0.0 if pedal.stop_active else v_app
            pedal.last_d_end = s_rem

            stopped = (v_mag <= 0.18 and abs(pedal.pos_speed) <= 0.14) if is_slope else (v_mag <= 0.08 and abs(pedal.pos_speed) <= 0.07)
            if (s_rem <= (0.70 if is_slope else 0.25)) and stopped:
                self.stop_timer += dt
                if self.stop_timer >= (0.04 if is_slope else 0.14):
                    self.stop_timer = 0.0
                    self._load_segment(0, self.stage_pose)
                    self.man_thr = 0.0
                    self.man_brk = min(brk, 0.09) if is_slope else brk
                    self.phase = "P_LOCK" if is_slope else "GEAR_WAIT"
                    self.p_hold_timer = self.gear_wait_timer = 0.0
            else:
                self.stop_timer = 0.0
            return vc

        # ---------- 状态 3：STOP_CUSPS（同向换向尖点前刹停） ----------
        if self.phase == "STOP_CUSPS":
            self.last_status = "STP"
            cur_is_rev = msg.main_vehicle.gear == GearMode.REVERSE
            thr, brk = self._maneuver_longitudinal(
                speed, pedal.pos_speed, 0.0, cur_is_rev,
                pedal.slope_sin, pedal.raw_acc, pedal.meas_acc, pedal.scene_thr_scale, pedal.calib_break_thr, dt,
            )
            vc.gear = msg.main_vehicle.gear if msg.main_vehicle.gear in (GearMode.DRIVE, GearMode.REVERSE) else self.target_gear
            vc.throttle, vc.brake, vc.steering = thr, brk, pedal.steer
            pedal.last_target_speed = 0.0
            eff_slp_cur = (-pedal.slope_sin) if cur_is_rev else pedal.slope_sin
            if is_slope and eff_slp_cur > 0.04:
                # 上坡借重力刹停：车速降至 <=0.12 或即将过零立刻进入检查/锁 P，杜绝停后再溜车
                stopped = (v_mag <= 0.12) or (speed <= 0.02 and not cur_is_rev)
                need_t = 0.03
            elif is_slope:
                stopped = v_mag <= 0.10 and abs(pedal.pos_speed) <= 0.08
                need_t = 0.08
            else:
                stopped = v_mag <= 0.07 and abs(pedal.pos_speed) <= 0.06
                need_t = 0.14
            if stopped:
                self.stop_timer += dt
                if self.stop_timer >= need_t:
                    self.stop_timer = 0.0
                    if self.seg_idx + 1 < len(self.segments):
                        self._load_segment(self.seg_idx + 1, self.seg_pts[-1][:3])
                        # 坡道任何停稳转向/换挡均先锁 P 原地预打舵，彻底消除 R/D 挡高刹轮速震荡
                        self.phase = "P_LOCK" if is_slope else "GEAR_WAIT"
                        self.p_hold_timer = self.gear_wait_timer = 0.0
                    else:
                        self.phase = "TRIM_CHECK"
            else:
                self.stop_timer = 0.0
            return vc

        # ---------- 状态 4：P_LOCK（真坡锁 P 止溜 + 在 P 挡内安全原地预打方向盘 + 0.25 s 静止窗） ----------
        if self.phase == "P_LOCK":
            self.last_status = "PLK"
            in_p = msg.main_vehicle.gear == GearMode.PARKING
            if in_p:
                max_ds = 3.6 * dt
                pedal.steer = _clamp(self.next_init_steer, pedal.steer - max_ds, pedal.steer + max_ds)
            brk_p = 1.0 if in_p else 0.085
            vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.PARKING, 0.0, brk_p, pedal.steer
            pedal.last_target_speed = 0.0
            if in_p and abs(pedal.pos_speed) <= 0.03:
                self.p_hold_timer += dt
                steer_ok = abs(pedal.steer - self.next_init_steer) < 0.08 or self.p_hold_timer >= 0.85
                if self.p_hold_timer >= 0.25 and steer_ok:
                    self.phase = "GEAR_WAIT"
                    self.gear_wait_timer = 0.0
            else:
                self.p_hold_timer = 0.0
            return vc

        # ---------- 状态 5：GEAR_WAIT（等待目标挡位回显；坡道用 0.095 既稳住 10.5° 坡又避开 >=0.14 轮速震荡） ----------
        if self.phase == "GEAR_WAIT":
            self.last_status = "GWT"
            self.gear_wait_timer += dt
            max_ds = 3.6 * dt
            pedal.steer = _clamp(self.next_init_steer, pedal.steer - max_ds, pedal.steer + max_ds)
            hold_b = 0.095 if is_slope else PARK_BRAKE_FLAT_HOLD
            vc.gear, vc.throttle, vc.brake, vc.steering = self.target_gear, 0.0, hold_b, pedal.steer
            pedal.last_target_speed = 0.0
            gear_ok = msg.main_vehicle.gear == self.target_gear or self.gear_wait_timer >= 0.65
            steer_ok = abs(pedal.steer - self.next_init_steer) < 0.08 or self.gear_wait_timer >= 0.65
            if gear_ok and steer_ok:
                eff_next = (-pedal.slope_sin) if (self.target_gear == GearMode.REVERSE) else pedal.slope_sin
                self.up_stall_sec = 0.0
                self.up_boost = 0.0
                self.rev_broke_static = False
                self.phase = "EXECUTE"
                if eff_next > 0.04:
                    # 上坡发车首帧无缝预载保坡油门并立即松刹，彻底消除切挡空窗溜车
                    base_up = (0.0066 + eff_next * 0.033) * pedal.scene_thr_scale
                    self.man_thr = base_up * 1.02
                    self.man_brk = 0.0
                    vc.throttle, vc.brake = self.man_thr, 0.0
                else:
                    self.man_thr = 0.0
                    self.man_brk = 0.0
            return vc

        # ---------- 状态 6：EXECUTE（闭环后轴追踪当前同向弧段） ----------
        if self.phase == "EXECUTE":
            is_rev = self.target_gear == GearMode.REVERSE
            self.last_status = f"EX{'R' if is_rev else 'D'}{self.seg_idx}"
            st, s_rem = self._track_rear_axle(rx, ry, yaw, v_mag, is_rev, self.seg_pts, dt, pedal.steer)
            pedal.steer = st

            # 检测下一段是否需要停稳（换向或 S 弯大幅反打舵）
            need_stop_at_end = True
            if self.seg_idx + 1 < len(self.segments):
                cur_len, cur_k = self.segments[self.seg_idx]
                nxt_len, nxt_k = self.segments[self.seg_idx + 1]
                same_dir = (cur_len < 0.0) == (nxt_len < 0.0)
                if same_dir and abs(nxt_k - cur_k) < 0.22:
                    need_stop_at_end = False

            eff_slp = (-pedal.slope_sin) if is_rev else pedal.slope_sin
            if need_stop_at_end:
                v_tgt = _clamp(math.sqrt(2.0 * 0.50 * max(0.0, s_rem)), PARK_MANEUVER_V_MIN, PARK_MANEUVER_V_MAX)
                s_stop_trig = 0.16 if (is_slope and eff_slp > 0.04) else 0.10
                if s_rem <= s_stop_trig:
                    self.phase = "STOP_CUSPS"
                    self.stop_timer = 0.0
                    v_tgt = 0.0
            else:
                v_tgt = PARK_MANEUVER_V_MAX
                # 即将由大曲率弧段无停顿切入直段（如 EXR0->EXR1）：提前降至 0.65 m/s 让方向盘从容回正，避免斜冲入库
                if self.seg_idx + 1 < len(self.segments) and abs(self.segments[self.seg_idx + 1][1] - self.segments[self.seg_idx][1]) > 0.10:
                    v_tgt = min(v_tgt, _lerp(s_rem, 0.15, 1.80, 0.65, PARK_MANEUVER_V_MAX))
                if s_rem <= 0.15:
                    self._load_segment(self.seg_idx + 1, self.seg_pts[-1][:3])

            # 实时安全护盾：若当前车身距邻车或中线极近则压低车速（上坡拉正远离后车时不误压限速）
            o_now, m_now, s_now, _ = self._eval_body(rx, ry, yaw, sc)
            if (min(o_now, m_now) < 0.22 or s_now < 0.03) and not (eff_slp > 0.04):
                v_tgt = min(v_tgt, 0.55)

            thr, brk = self._maneuver_longitudinal(
                speed, pedal.pos_speed, v_tgt, is_rev, pedal.slope_sin,
                pedal.raw_acc, pedal.meas_acc, pedal.scene_thr_scale, pedal.calib_break_thr, dt,
            )
            vc.gear, vc.throttle, vc.brake, vc.steering = self.target_gear, thr, brk, st
            vc.right_blinker_on = sc["side_sign"] < 0.0
            vc.left_blinker_on = sc["side_sign"] > 0.0
            pedal.last_target_speed = v_tgt
            pedal.last_d_end = s_rem
            return vc

        # ---------- 状态 7：TRIM_CHECK（核对四角入框，必要时短距纠偏，合格即锁 P 驻停 5s） ----------
        if self.phase == "TRIM_CHECK":
            in_box, lon_err, lat_err, yaw_err = self._all_corners_in_slot(pos, yaw)
            o_now, m_now, s_now, _ = self._eval_body(rx, ry, yaw, sc)
            logger.info(
                "PARK_CHECK trim=%d in_box=%s lon=%+.2f lat=%+.2f yaw=%+.1fd clear=(obs=%.2f,mid=%.2f,side=%.2f)",
                self.trim_count, in_box, lon_err, lat_err, math.degrees(yaw_err), o_now, m_now, s_now,
            )
            if (in_box and s_now >= 0.02 and o_now >= 0.05) or self.trim_count >= 2:
                self.phase = "PARKED"
                brk_p = 1.0 if msg.main_vehicle.gear == GearMode.PARKING else (0.085 if is_slope else PARK_BRAKE_FLAT_HOLD)
                vc.gear, vc.throttle, vc.brake, vc.steering = GearMode.PARKING, 0.0, brk_p, 0.0
                return vc

            # 仅剩纯纵向小偏差（航向与横向已入框）-> 直接短距直线微调
            self.trim_count += 1
            if abs(yaw_err) < math.radians(2.8) and abs(lat_err) < 0.10 and abs(lon_err) > 0.05:
                nudge = -lon_err  # lon_err>0 表示偏前，需倒车 (-lon_err)
                self.segments = [(nudge, 0.0)]
                self._load_segment(0, (rx, ry, yaw))
            else:
                # 精确纠偏规划：修正曲率极性(dyaw = ds*k -> k = -yaw_err/s)并支持 S 弧同时消除横向与航向偏差，经 SAT 避碰校核
                grx, gry, gyaw = self.goal_pose
                cg, sg = math.cos(gyaw), math.sin(gyaw)
                lat_r = -(rx - grx) * sg + (ry - gry) * cg
                k_lim = 1.0 / PARK_R_MIN
                cand_list: list[list[tuple[float, float]]] = []
                if not sc["is_parallel"]:
                    for s_out in (2.0, 2.6, 3.2, 3.8):
                        # 方案 A：S 弧拉出（基于后轴偏差 lat_r 同时纠偏横向与航向）+ 直线精准倒回终姿
                        h = 0.5 * s_out
                        ka = _clamp(-(lat_r + 1.5 * h * yaw_err) / (h * h), -k_lim, k_lim)
                        kb = _clamp(-yaw_err / h - ka, -k_lim, k_lim)
                        _, p_m = _sample_arc_segment(rx, ry, yaw, h, ka, 0.5)
                        _, p_e = _sample_arc_segment(p_m[0], p_m[1], p_m[2], h, kb, 0.5)
                        s_back = (p_e[0] - grx) * cg + (p_e[1] - gry) * sg
                        if 0.6 <= s_back <= 5.2:
                            cand_list.append([(h, ka), (h, kb), (-s_back, 0.0)])
                        # 方案 B：单弧拉正航向 + 直线精准倒回
                        k1 = _clamp(-yaw_err / s_out, -k_lim, k_lim)
                        _, p_b = _sample_arc_segment(rx, ry, yaw, s_out, k1, 0.5)
                        sb2 = (p_b[0] - grx) * cg + (p_b[1] - gry) * sg
                        if 0.6 <= sb2 <= 5.2:
                            cand_list.append([(s_out, k1), (-sb2, 0.0)])
                else:
                    sgn = -1.0 if lon_err > 0.0 else 1.0
                    for d_out in (1.2, 1.8, 2.4):
                        s_out = sgn * d_out
                        h_s = 0.5 * s_out
                        ka = _clamp(-(lat_r + 1.5 * h_s * yaw_err) / (h_s * h_s), -k_lim, k_lim)
                        kb = _clamp(-yaw_err / h_s - ka, -k_lim, k_lim)
                        _, p_m = _sample_arc_segment(rx, ry, yaw, h_s, ka, 0.5)
                        _, p_e = _sample_arc_segment(p_m[0], p_m[1], p_m[2], h_s, kb, 0.5)
                        s_back = -((p_e[0] - grx) * cg + (p_e[1] - gry) * sg)
                        if 0.4 <= abs(s_back) <= 3.5:
                            cand_list.append([(h_s, ka), (h_s, kb), (s_back, 0.0)])
                        k1 = _clamp(-yaw_err / s_out, -k_lim, k_lim)
                        _, p_b = _sample_arc_segment(rx, ry, yaw, s_out, k1, 0.5)
                        sb2 = -((p_b[0] - grx) * cg + (p_b[1] - gry) * sg)
                        if 0.4 <= abs(sb2) <= 3.5:
                            cand_list.append([(s_out, k1), (sb2, 0.0)])

                best_trim = None
                for margins in ((0.10, 0.18, 0.02, 0.08), (0.04, 0.08, 0.005, 0.04)):
                    for segs in cand_list:
                        res, ep_t = self._check_segments(segs, (rx, ry, yaw), sc, step=0.25, margins=margins)
                        if res is None:
                            continue
                        ex_c = ep_t[0] + PARK_REAR_OFFSET * math.cos(ep_t[2])
                        ey_c = ep_t[1] + PARK_REAR_OFFSET * math.sin(ep_t[2])
                        ib, elon, elat, eyaw = self._all_corners_in_slot(Vector3(ex_c, ey_c, 0.0), ep_t[2])
                        err_cost = math.hypot(elon, elat * 2.5) + abs(eyaw) * 4.0
                        k_max = max(abs(k) for _, k in segs)
                        score = (2.0 if ib else 0.0) + min(res[0], res[1], res[2] * 3.0) - err_cost * 3.0 - k_max * 0.5 - 0.03 * len(segs)
                        if best_trim is None or score > best_trim[0]:
                            best_trim = (score, segs)
                    if best_trim is not None:
                        break
                if best_trim is not None:
                    self.segments = best_trim[1]
                else:
                    pull = 1.6 if not sc["is_parallel"] else (-1.2 if lon_err > 0.0 else 1.2)
                    k_corr = _clamp(-yaw_err / pull, -k_lim, k_lim)
                    self.segments = [(pull, k_corr), (-pull - lon_err, 0.0)]
                self._load_segment(0, (rx, ry, yaw))
            self.phase = "P_LOCK" if is_slope else "GEAR_WAIT"
            self.p_hold_timer = self.gear_wait_timer = 0.0
            vc.gear = GearMode.PARKING if is_slope else self.target_gear
            vc.throttle, vc.brake, vc.steering = 0.0, (0.085 if is_slope else PARK_BRAKE_FLAT_HOLD), pedal.steer
            return vc

        return None
