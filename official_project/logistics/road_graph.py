"""Generalized directed road/lane graph built solely from public static scene data.

Zero map-specific coordinates or lane IDs:
- Reads roads, lane borders (MIDDLE_LINE / SOLID_LINE / SIDE_LINE / DASH_LINE),
  stop lines, traffic_sign_type (speed-limit zones), junction_arms, and
  traffic_signal_approaches dynamically.
- Models static objects with oriented bounding boxes (OBB) instead of coarse
  circles so longitudinal guardrails do not block opposite lanes.
- Allows lateral cone bypasses ONLY across legal DASH_LINE or same-direction
  adjacent lanes (never crossing yellow MIDDLE_LINE or outer road edges).
- Isolates roundabout ring/entry lanes and separates strongly-connected
  `live_lanes` from `feeder_only_lanes` so Patrol vehicles never enter mutex zones.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field
from heapq import heappop, heappush
import math
from typing import Any, Iterable, Iterator

Point2 = tuple[float, float]

# LineType constants matching metacar.LineType
LINE_NONE = 0
LINE_MIDDLE = 1       # Yellow solid centerline (-50/0.1s)
LINE_SIDE = 2         # Road edge (-50/0.1s)
LINE_SOLID = 3        # Solid boundary line
LINE_STOP = 4
LINE_ZEBRA = 5
LINE_DASH = 6         # Dashed line (legal to cross for bypass)

BYPASS_FLAT_M = 2.4   # Full lateral clearance plateau around single cone
BYPASS_RAMP_M = 12.0  # Smooth S-curve transition (R_min ~ 10.1 m > Cargo 9.64 m physical limit)

# Physical Unity 3D collider floors (static_data under-reports Cargo 1.88x4.67 vs actual 2.45x5.20 m).
CARGO_MIN_WIDTH_M = 2.50
CARGO_MIN_LENGTH_M = 5.25
PATROL_MIN_WIDTH_M = 2.00
PATROL_MIN_LENGTH_M = 4.90


def effective_vehicle_dims(info: dict[str, Any]) -> tuple[float, float]:
    """Return conservative physical (length_m, width_m) accounting for Unity collider margins."""
    is_cargo = str(info.get("role", "")).lower() == "cargo"
    raw_l = float(info.get("length_m", 4.7) or 4.7)
    raw_w = float(info.get("width_m", 1.9) or 1.9)
    if is_cargo:
        return max(raw_l, CARGO_MIN_LENGTH_M), max(raw_w, CARGO_MIN_WIDTH_M)
    return max(raw_l, PATROL_MIN_LENGTH_M), max(raw_w, PATROL_MIN_WIDTH_M)

_LINE_NAME_MAP = {
    "NONE": LINE_NONE,
    "MIDDLE_LINE": LINE_MIDDLE,
    "SIDE_LINE": LINE_SIDE,
    "SOLID_LINE": LINE_SOLID,
    "STOP_LINE": LINE_STOP,
    "ZEBRA_CROSSING": LINE_ZEBRA,
    "DASH_LINE": LINE_DASH,
}


def xy(pt: Any) -> Point2:
    if isinstance(pt, dict):
        return float(pt["x"]), float(pt["y"])
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        return float(pt[0]), float(pt[1])
    return float(pt.x), float(pt.y)


def sub(a: Point2, b: Point2) -> Point2:
    return a[0] - b[0], a[1] - b[1]


def dot(a: Point2, b: Point2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def cross2(a: Point2, b: Point2) -> float:
    return a[0] * b[1] - a[1] * b[0]


def perp_left(u: Point2) -> Point2:
    return -u[1], u[0]


def mix(a: Point2, b: Point2, t: float) -> Point2:
    return a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])


def move(p: Point2, u: Point2, d: float) -> Point2:
    return p[0] + u[0] * d, p[1] + u[1] * d


def unit(a: Point2, b: Point2) -> Point2:
    dx, dy = b[0] - a[0], b[1] - a[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0
    return dx / d, dy / d


def parse_line_type(val: Any) -> int:
    if isinstance(val, int):
        return val
    if hasattr(val, "value"):
        return int(val.value)
    if isinstance(val, str):
        up = val.strip().upper()
        if up.isdigit():
            return int(up)
        return _LINE_NAME_MAP.get(up, LINE_NONE)
    return LINE_NONE


def parse_has_speed_sign(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, int):
        return val != 0
    if hasattr(val, "value"):
        return int(val.value) != 0
    if isinstance(val, str):
        s = val.strip().upper()
        return s not in ("", "0", "NO_SIGN", "NONE")
    return False


def resample_polyline(points: list[Point2], step: float = 0.8) -> list[Point2]:
    if len(points) < 2:
        return list(points)
    out = [points[0]]
    for a, b in zip(points, points[1:]):
        d = math.dist(a, b)
        if d < 1e-4:
            continue
        n = max(1, math.ceil(d / step))
        for i in range(1, n + 1):
            out.append(mix(a, b, i / n))
    return out


def cumulative_lengths(points: list[Point2]) -> list[float]:
    s = [0.0]
    for a, b in zip(points, points[1:]):
        s.append(s[-1] + math.dist(a, b))
    return s


def nearest_index(points: list[Point2], p: Point2) -> int:
    return min(range(len(points)), key=lambda i: math.dist(points[i], p))


def obb_clearance(p: Point2, center: Point2, yaw: float, half_l: float, half_w: float) -> float:
    """Euclidean distance from point p to an oriented box (0.0 if inside)."""
    dx, dy = p[0] - center[0], p[1] - center[1]
    ca, sa = math.cos(yaw), math.sin(yaw)
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca
    ox = max(0.0, abs(lx) - half_l)
    oy = max(0.0, abs(ly) - half_w)
    return math.hypot(ox, oy)


@dataclass(frozen=True)
class StaticObstacle:
    obj_id: str
    category: str
    pos: Point2
    yaw: float
    length_m: float
    width_m: float

    @property
    def half_l(self) -> float:
        return max(0.25, self.length_m * 0.5)

    @property
    def half_w(self) -> float:
        return max(0.25, self.width_m * 0.5)

    def clearance(self, p: Point2) -> float:
        return obb_clearance(p, self.pos, self.yaw, self.half_l, self.half_w)


@dataclass
class LaneMeta:
    lane_id: str
    road_id: str
    width: float
    left_border: int
    right_border: int
    left_lane_id: str
    right_lane_id: str
    is_speed_limit: bool
    pts: list[Point2]
    s: list[float]
    base_cost: float
    stop_idx: int | None = None
    stop_line: tuple[Point2, Point2] | None = None
    is_lit_right: bool = False


@dataclass
class PlannedPath:
    points: list[Point2]
    lanes: list[str]
    speed_flags: list[bool]
    bypass_flags: list[bool]
    stops: list[tuple[float, str]]  # (arc_length_s, road_id)
    cost: float
    terminal_ext: bool = False
    s: list[float] = field(init=False)
    index: int = field(default=0, init=False)
    speeds: list[float] = field(default_factory=list, init=False)
    profile_key: tuple[float, int] = field(default=(-1.0, -1), init=False)

    def __post_init__(self) -> None:
        self.s = cumulative_lengths(self.points)

    def locate(self, p: Point2) -> int:
        i = self.index
        lo = max(0, i - 4)
        hi = min(len(self.points), i + 40)
        best = min(range(lo, hi), key=lambda j: math.dist(self.points[j], p))
        # If local window drifted far, verify globally so recovery works cleanly.
        if math.dist(self.points[best], p) > 4.5:
            best = nearest_index(self.points, p)
        self.index = best
        return best

    def remaining_length(self) -> float:
        if not self.s:
            return 0.0
        return max(0.0, self.s[-1] - self.s[min(self.index, len(self.s) - 1)])


class RoadGraph:
    """Dynamic lane-level topology, static obstacle map, and router."""

    CELL_SIZE = 8.0

    def __init__(self, static_data: dict[str, Any], intersection_center: Point2 | None = None) -> None:
        self.center = intersection_center
        self.arms: list[dict[str, Any]] = list(static_data.get("junction_arms") or [])
        self.lit_roads: set[str] = {
            str(a["road_id"]) for a in (static_data.get("traffic_signal_approaches") or [])
        }
        self.entry_lanes: set[str] = {str(a["inbound_lane_id"]) for a in self.arms}
        self.exit_lanes: set[str] = {str(a["exit_lane_id"]) for a in self.arms}

        vehicles = static_data.get("vehicles") or []
        dims = [effective_vehicle_dims(v) for v in vehicles]
        self.max_vehicle_length = max((d[0] for d in dims), default=PATROL_MIN_LENGTH_M)
        self.max_vehicle_width = max((d[1] for d in dims), default=PATROL_MIN_WIDTH_M)
        # Safe lateral clearance from cone center to vehicle center: half_car + max_cone_half (1.20) + 0.45 margin.
        self.cone_clearance = self.max_vehicle_width * 0.5 + 1.20 + 0.45

        self.lanes: dict[str, LaneMeta] = {}
        self.road_lanes: dict[str, list[str]] = defaultdict(list)
        self.next_lanes: dict[str, list[str]] = defaultdict(list)
        self.prev_lanes: dict[str, list[str]] = defaultdict(list)
        self.lane_change_edges: set[tuple[str, str]] = set()
        self.short_turn_arcs: dict[tuple[str, str], dict[str, Any]] = {}
        self._crossing_cache: dict[tuple[str, str, int], tuple[list[Point2], list[str], list[bool], list[bool]] | None] = {}
        self.grid: dict[tuple[int, int], list[tuple[str, int, Point2]]] = defaultdict(list)
        self.road_stop_lines: dict[str, tuple[Point2, Point2]] = {}

        self.ring_lanes: set[str] = set()
        self.static_closed: set[str] = set()
        self.forbidden_lanes: set[str] = set()
        self.closed_roads: set[str] = set()
        self.avoid_cones: dict[str, list[tuple[StaticObstacle, Point2, int]]] = defaultdict(list)
        self.inlane_shifts: dict[str, list[tuple[StaticObstacle, Point2, float]]] = defaultdict(list)
        self.version: int = 0

        self.static_objects: list[StaticObstacle] = []
        self.cones: list[StaticObstacle] = []
        self.fences: list[StaticObstacle] = []
        self.paired_cone_centers: list[Point2] = []

        self._parse_static_objects(static_data.get("static_objects") or [])
        self._build_lanes(static_data.get("roads") or [])
        self._connect_lanes(static_data.get("roads") or [])
        self._identify_ring_lanes()
        self._apply_static_obstacles()
        self._connect_lane_changes()
        self._connect_short_turn_lanes()
        self.live_lanes: set[str] = set()
        self.core_live: set[str] = set()
        self.feeder_only_lanes: set[str] = set()
        self.survey_points: dict[tuple[str, int], Point2] = {}
        self.survey_dirs: dict[tuple[str, int], Point2] = {}
        self.survey_cell: dict[tuple[str, int], int] = {}
        self.cell_points: dict[int, Point2] = {}
        self.lane_vis_cells: dict[str, frozenset[int]] = {}
        self.survey_prefix_vis: dict[tuple[str, int], frozenset[int]] = {}
        self.survey_neighbors_60: dict[int, frozenset[int]] = {}
        self.cell_interiority: dict[int, float] = {}
        self.lane_interiority: dict[str, float] = {}
        self.spoke_survey_points: dict[tuple[str, int], Point2] = {}
        self.refresh_topology()

    @property
    def closed_lanes(self) -> set[str]:
        return self.static_closed | self.forbidden_lanes

    def _cell(self, p: Point2) -> tuple[int, int]:
        return int(math.floor(p[0] / self.CELL_SIZE)), int(math.floor(p[1] / self.CELL_SIZE))

    def nearby(self, p: Point2, radius: float) -> Iterator[tuple[str, int, Point2]]:
        cx, cy = self._cell(p)
        n = math.ceil(radius / self.CELL_SIZE)
        for ix in range(cx - n, cx + n + 1):
            for iy in range(cy - n, cy + n + 1):
                for lid, idx, q in self.grid.get((ix, iy), ()):
                    if math.dist(p, q) <= radius:
                        yield lid, idx, q

    def _parse_static_objects(self, raw_objects: list[dict[str, Any]]) -> None:
        for o in raw_objects:
            pos_raw = o.get("position")
            if not pos_raw:
                continue
            ori_raw = o.get("orientation_degrees") or {}
            oz = float(ori_raw.get("z", 0.0)) if isinstance(ori_raw, dict) else 0.0
            so = StaticObstacle(
                obj_id=str(o.get("id", "")),
                category=str(o.get("category", "")).lower(),
                pos=xy(pos_raw),
                yaw=-math.radians(oz),
                length_m=float(o.get("length_m", 1.0) or 1.0),
                width_m=float(o.get("width_m", 1.0) or 1.0),
            )
            self.static_objects.append(so)
            if so.category == "cone":
                self.cones.append(so)
            elif so.category == "fence":
                self.fences.append(so)

    def _build_lanes(self, raw_roads: list[dict[str, Any]]) -> None:
        for r in raw_roads:
            rid = str(r["id"])
            is_sl = parse_has_speed_sign(r.get("traffic_sign_type"))
            raw_stop = r.get("stop_line") or []
            stop_seg: tuple[Point2, Point2] | None = None
            if len(raw_stop) >= 2:
                stop_seg = (xy(raw_stop[0]), xy(raw_stop[-1]))
                self.road_stop_lines[rid] = stop_seg

            for ln in r.get("lanes") or []:
                lid = str(ln["id"])
                raw_pts = [xy(p) for p in (ln.get("path_points") or [])]
                pts = resample_polyline(raw_pts, step=0.8)
                if len(pts) < 2:
                    continue
                s = cumulative_lengths(pts)
                lb = parse_line_type((ln.get("left_border") or {}).get("type"))
                rb = parse_line_type((ln.get("right_border") or {}).get("type"))
                stop_idx: int | None = None
                base_cost = s[-1]
                if stop_seg is not None:
                    mid = mix(stop_seg[0], stop_seg[1], 0.5)
                    stop_idx = nearest_index(pts, mid)
                elif rid in self.lit_roads:
                    stop_idx = len(pts) - 1
                is_lit_right = False
                if rid in self.lit_roads:
                    # Mild baseline tie-breaker for blind explore; point-to-point transit adds full wait via avoid_lights.
                    base_cost += 12.0
                    u0 = unit(pts[0], pts[min(3, len(pts) - 1)])
                    u1 = unit(pts[max(0, len(pts) - 4)], pts[-1])
                    is_lit_right = math.atan2(cross2(u0, u1), max(-1.0, min(1.0, dot(u0, u1)))) < -0.45
                if is_sl:
                    # Slight time-equivalent weight for 15 km/h segments.
                    base_cost += 0.25 * s[-1]

                meta = LaneMeta(
                    lane_id=lid,
                    road_id=rid,
                    width=float(ln.get("width", 3.5) or 3.5),
                    left_border=lb,
                    right_border=rb,
                    left_lane_id=str(ln.get("left_lane_id", "-1")),
                    right_lane_id=str(ln.get("right_lane_id", "-1")),
                    is_speed_limit=is_sl,
                    pts=pts,
                    s=s,
                    base_cost=base_cost,
                    stop_idx=stop_idx,
                    stop_line=stop_seg,
                    is_lit_right=is_lit_right,
                )
                self.lanes[lid] = meta
                self.road_lanes[rid].append(lid)
                for idx, pt in enumerate(pts):
                    self.grid[self._cell(pt)].append((lid, idx, pt))
                if self.center is not None and any(math.dist(pt, self.center) < 8.5 for pt in pts):
                    self.ring_lanes.add(lid)

    def _connect_lanes(self, raw_roads: list[dict[str, Any]]) -> None:
        succ_map = {str(r["id"]): [str(x) for x in (r.get("successor_ids") or [])] for r in raw_roads}
        for lid, meta in self.lanes.items():
            end_pt = meta.pts[-1]
            is_entry = lid in self.entry_lanes
            for succ_rid in succ_map.get(meta.road_id, ()):
                for next_lid in self.road_lanes.get(succ_rid, ()):
                    gap = math.dist(end_pt, self.lanes[next_lid].pts[0])
                    if gap < 0.45 or (gap < 3.0 and (is_entry or next_lid in self.exit_lanes)):
                        self.next_lanes[lid].append(next_lid)
                        self.prev_lanes[next_lid].append(lid)

    def _identify_ring_lanes(self) -> None:
        # Roundabout ring roads are direct successors of entry_lanes (and predecessors of exit_lanes).
        for el in self.entry_lanes:
            for nl in self.next_lanes.get(el, ()):
                for sib in self.road_lanes.get(self.lanes[nl].road_id, ()):
                    self.ring_lanes.add(sib)
        for ex in self.exit_lanes:
            for pl in self.prev_lanes.get(ex, ()):
                for sib in self.road_lanes.get(self.lanes[pl].road_id, ()):
                    self.ring_lanes.add(sib)
        # Never accidentally include entry/exit arms themselves inside ring_lanes.
        self.ring_lanes -= self.entry_lanes
        self.ring_lanes -= self.exit_lanes

    def _lane_tangent(self, meta: LaneMeta, idx: int) -> Point2:
        pts = meta.pts
        return unit(pts[max(0, idx - 1)], pts[min(len(pts) - 1, idx + 1)])

    def _apply_static_obstacles(self) -> None:
        half_car = self.max_vehicle_width * 0.5
        # Identify paired closure cones (two cones < 4.5 m apart spanning both lanes).
        cone_positions = [c.pos for c in self.cones]
        paired_ids: set[str] = set()
        for c in self.cones:
            if any(0.1 < math.dist(c.pos, q) < 4.5 for q in cone_positions):
                paired_ids.add(c.obj_id)
                self.paired_cone_centers.append(c.pos)

        for so in self.static_objects:
            search_r = math.hypot(so.half_l, so.half_w) + half_car + 1.2
            hit_lanes: set[str] = set()
            for lid, _, pt in self.nearby(so.pos, search_r):
                if so.clearance(pt) < half_car + 0.40:
                    hit_lanes.add(lid)
            if not hit_lanes:
                continue

            if so.category != "cone" or so.obj_id in paired_ids:
                # Non-cone hard obstacles (fence, guardrail) or paired closure cones close only OBB-intersected lanes.
                self.static_closed.update(hit_lanes)
                continue

            # Single cone: check whether a LEGAL lateral bypass exists (never cross MIDDLE_LINE or road edge).
            for lid in hit_lanes:
                meta = self.lanes[lid]
                idx = nearest_index(meta.pts, so.pos)
                u = self._lane_tangent(meta, idx)
                n_left = perp_left(u)

                legal_sides: list[int] = []
                for side in (1, -1):
                    border = meta.left_border if side == 1 else meta.right_border
                    adj_same = meta.left_lane_id if side == 1 else meta.right_lane_id
                    # Yellow double solid (MIDDLE_LINE), road edge (SIDE_LINE), or outer SOLID_LINE are strictly forbidden.
                    if border in (LINE_MIDDLE, LINE_SIDE, LINE_SOLID) and adj_same in ("", "-1"):
                        continue
                    # Verify real parallel road surface exists over [-8, +8] m around the cone.
                    support = 0
                    for along_off in (-7.0, 0.0, 7.0):
                        probe = move(move(so.pos, n_left, side * 3.5), u, along_off)
                        if any(
                            j != lid
                            and abs(dot(u, self._lane_tangent(self.lanes[j], tj))) > 0.90
                            for j, tj, _ in self.nearby(probe, 1.35)
                        ):
                            support += 1
                    if support < 2:
                        continue
                    # Verify the exact raised-cosine bypass envelope stays clear of ALL static obstacles.
                    delta_shift = dot(sub(so.pos, meta.pts[idx]), n_left) + side * self.cone_clearance
                    envelope_clear = True
                    for along_off in (-12.0, -10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
                        t_env = min(1.0, max(0.0, (abs(along_off) - BYPASS_FLAT_M) / BYPASS_RAMP_M))
                        shift_env = delta_shift * 0.5 * (1.0 + math.cos(math.pi * t_env))
                        probe = move(move(meta.pts[idx], u, along_off), n_left, shift_env)
                        if any(
                            so2.clearance(probe) < (half_car + 0.30 if so2.obj_id == so.obj_id else half_car + 0.35)
                            for so2 in self.static_objects
                        ):
                            envelope_clear = False
                            break
                    if envelope_clear:
                        legal_sides.append(side)

                if not legal_sides:
                    # Before closing lane, check whether an offset cone allows legal in-lane lateral shift
                    # using the smallest shift that preserves cone clearance (maximizing outer-border margin).
                    lat = dot(sub(so.pos, meta.pts[idx]), n_left)
                    max_inlane = meta.width * 0.5 - half_car - 0.12
                    inlane_ok = False
                    if abs(lat) > 0.25 and max_inlane > 0.10:
                        side_away = -1 if lat > 0.0 else 1
                        chosen_mag: float | None = None
                        cand_mags = [m for m in (0.15, 0.25, 0.35, 0.42, 0.48, 0.54, 0.60, 0.65) if m < max_inlane - 0.01]
                        cand_mags.append(max_inlane)
                        for mag in cand_mags:
                            shift_try = side_away * mag
                            ok_mag = True
                            for along_off in (-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0):
                                t_env = min(1.0, max(0.0, (abs(along_off) - BYPASS_FLAT_M) / BYPASS_RAMP_M))
                                s_env = shift_try * 0.5 * (1.0 + math.cos(math.pi * t_env))
                                probe = move(move(meta.pts[idx], u, along_off), n_left, s_env)
                                if any(
                                    so2.clearance(probe) < (half_car + 0.24 if so2.obj_id == so.obj_id else half_car + 0.30)
                                    for so2 in self.static_objects
                                ):
                                    ok_mag = False
                                    break
                            if ok_mag:
                                chosen_mag = min(max_inlane, mag + 0.06)
                                break
                        if chosen_mag is not None:
                            inlane_ok = True
                            self.inlane_shifts[lid].append((so, n_left, side_away * chosen_mag))
                            meta.base_cost += 25.0
                    if not inlane_ok:
                        self.static_closed.add(lid)
                        if all(math.dist(so.pos, q) > 12.0 for q in self.paired_cone_centers):
                            self.paired_cone_centers.append(so.pos)
                else:
                    # Prefer side with more support & smaller required lateral shift.
                    def _side_score(s_dir: int) -> tuple[int, float]:
                        supp = sum(
                            1
                            for t_off in (-8.0, -4.0, 0.0, 4.0, 8.0)
                            if any(
                                j != lid
                                for j, _, _ in self.nearby(
                                    move(move(so.pos, n_left, s_dir * 3.5), u, t_off), 1.25
                                )
                            )
                        )
                        shift_mag = abs(dot(sub(so.pos, meta.pts[idx]), n_left) + s_dir * self.cone_clearance)
                        return (-supp, shift_mag)

                    best_side = min(legal_sides, key=_side_score)
                    self.avoid_cones[lid].append((so, n_left, best_side))
                    meta.base_cost += 20.0

    def _connect_lane_changes(self) -> None:
        """Add legal same-direction LINE_DASH lane-change edges on long straight multi-lane corridors."""
        half_car = self.max_vehicle_width * 0.5
        for lid, meta in self.lanes.items():
            if (
                lid in self.ring_lanes
                or lid in self.entry_lanes
                or lid in self.static_closed
                or meta.s[-1] < 25.0
                or len(meta.pts) < 10
            ):
                continue
            t0 = unit(meta.pts[0], meta.pts[min(3, len(meta.pts) - 1)])
            t1 = unit(meta.pts[max(0, len(meta.pts) - 4)], meta.pts[-1])
            if dot(t0, t1) < 0.98:
                continue
            for border, adj in ((meta.left_border, meta.left_lane_id), (meta.right_border, meta.right_lane_id)):
                if border != LINE_DASH or adj in ("", "-1") or adj == lid or adj not in self.lanes:
                    continue
                if adj in self.ring_lanes or adj in self.entry_lanes or adj in self.static_closed:
                    continue
                if adj in self.next_lanes[lid]:
                    continue
                am = self.lanes[adj]
                if am.s[-1] < 25.0 or len(am.pts) < 10:
                    continue
                a0 = unit(am.pts[0], am.pts[min(3, len(am.pts) - 1)])
                a1 = unit(am.pts[max(0, len(am.pts) - 4)], am.pts[-1])
                if dot(a0, a1) < 0.98 or dot(t0, a0) < 0.98:
                    continue
                # Verify corridor midpoint strip is clear of all static obstacles.
                corridor_clear = True
                for frac in (0.25, 0.4, 0.5, 0.6, 0.75):
                    pa = meta.pts[min(len(meta.pts) - 1, int(frac * (len(meta.pts) - 1)))]
                    pb = am.pts[min(len(am.pts) - 1, int(frac * (len(am.pts) - 1)))]
                    pm = mix(pa, pb, 0.5)
                    if any(so.clearance(pm) < half_car + 0.45 for so in self.static_objects):
                        corridor_clear = False
                        break
                if not corridor_clear:
                    continue
                self.next_lanes[lid].append(adj)
                self.prev_lanes[adj].append(lid)
                self.lane_change_edges.add((lid, adj))

    def _same_dir_dash_siblings(self, lid: str) -> list[str]:
        """Return non-closed same-direction LINE_DASH sibling lanes of lid."""
        meta = self.lanes[lid]
        u0 = unit(meta.pts[0], meta.pts[-1])
        out: list[str] = []
        for border, adj in ((meta.left_border, meta.left_lane_id), (meta.right_border, meta.right_lane_id)):
            if border != LINE_DASH or adj in ("", "-1") or adj == lid or adj not in self.lanes:
                continue
            if adj in self.static_closed or adj in self.ring_lanes or adj in self.entry_lanes:
                continue
            am = self.lanes[adj]
            if dot(u0, unit(am.pts[0], am.pts[-1])) > 0.95:
                out.append(adj)
        return out

    def _verify_short_turn_obb(
        self,
        arc_pts: list[Point2],
        r_arc: float,
        car_l: float,
        car_w: float,
        min_r_req: float,
    ) -> tuple[bool, float, frozenset[str]]:
        """Verify circular-arc transition keeps all 4 vehicle OBB corners inside legal road union & clear of obstacles."""
        if r_arc < min_r_req or len(arc_pts) < 4:
            return False, -1.0, frozenset()
        min_margin = math.inf
        touched: set[str] = set()
        for i, p in enumerate(arc_pts):
            u = unit(arc_pts[max(0, i - 1)], arc_pts[min(len(arc_pts) - 1, i + 1)])
            if u == (0.0, 0.0):
                continue
            n_l = perp_left(u)
            corners = (
                move(move(p, u, -car_l * 0.5), n_l, -car_w * 0.5),
                move(move(p, u, -car_l * 0.5), n_l, car_w * 0.5),
                move(move(p, u, car_l * 0.5), n_l, -car_w * 0.5),
                move(move(p, u, car_l * 0.5), n_l, car_w * 0.5),
            )
            # Check clearance against ALL static obstacles (cones, fences, guardrails).
            for so in self.static_objects:
                if math.dist(p, so.pos) < 12.0:
                    if so.clearance(p) < car_w * 0.5 + 0.30 or any(so.clearance(c) < 0.30 for c in corners):
                        return False, -1.0, frozenset()
            # Track lanes whose centerlines we traverse so dynamic closures invalidate this edge immediately.
            for lid, idx, q in self.nearby(p, 2.2):
                if lid not in self.ring_lanes and dot(u, self._lane_tangent(self.lanes[lid], idx)) > 0.35:
                    touched.add(lid)
            # Every vehicle corner must lie strictly inside some open non-opposing lane (margin >= +0.18 m).
            # Excludes opposing lanes (dot < -0.15), so double-yellow & exterior solid edges are never breached!
            for c in corners:
                best_m = -999.0
                for lid, idx, q in self.nearby(c, 4.2):
                    if lid in self.static_closed or lid in self.ring_lanes or lid in self.entry_lanes:
                        continue
                    m = self.lanes[lid]
                    um = self._lane_tangent(m, idx)
                    if dot(u, um) < -0.15:
                        continue
                    if idx == 0 and dot(sub(c, m.pts[0]), self._lane_tangent(m, 0)) < -0.20:
                        continue
                    if idx == len(m.pts) - 1 and dot(sub(c, m.pts[-1]), self._lane_tangent(m, len(m.pts) - 1)) > 0.20:
                        continue
                    lat = abs(dot(sub(c, q), perp_left(um)))
                    mg = m.width * 0.5 - lat
                    if mg > best_m:
                        best_m = mg
                if best_m < 0.18:
                    return False, best_m, frozenset()
                if best_m < min_margin:
                    min_margin = best_m
        return True, min_margin, frozenset(touched)

    def _build_turn_arc_geom(
        self,
        from_lid: str,
        to_lid: str,
        via_turn: str,
        *,
        r_override: float | None = None,
        anchor_start_at_from_end: bool = False,
        anchor_end_at_to_start: bool = False,
    ) -> dict[str, Any] | None:
        """Construct & OBB-verify a smooth C1 circular-arc transition bridging a short widening/merging turn pocket."""
        mf, mt, me = self.lanes[from_lid], self.lanes[via_turn], self.lanes[to_lid]
        t_in = unit(mf.pts[max(0, len(mf.pts) - 4)], mf.pts[-1])
        t_out = unit(me.pts[0], me.pts[min(4, len(me.pts) - 1)])
        cr = cross2(t_in, t_out)
        if abs(cr) < 0.50:
            return None
        turn_ang = math.atan2(abs(cr), max(-1.0, min(1.0, dot(t_in, t_out))))
        if not (0.60 <= turn_ang <= 2.30):
            return None
        tan_half = math.tan(turn_ang * 0.5)
        ref_in = mf.pts[-1] if anchor_start_at_from_end else mf.pts[0]
        ref_out = me.pts[0] if anchor_end_at_to_start else me.pts[-1]
        diff = sub(ref_out, ref_in)
        a_len = cross2(diff, t_out) / cr
        vertex = move(ref_in, t_in, a_len)

        if r_override is not None:
            r_arc = r_override
            leg = r_arc * tan_half
        elif anchor_end_at_to_start:
            leg = dot(sub(me.pts[0], vertex), t_out)
            r_arc = leg / tan_half
        elif anchor_start_at_from_end:
            leg = dot(sub(vertex, mf.pts[-1]), t_in)
            r_arc = leg / tan_half
        else:
            return None

        if leg <= 3.0 or r_arc < 6.1:
            return None
        p_start = move(vertex, t_in, -leg)
        p_end = move(vertex, t_out, leg)
        # Verify p_start lies within from_lid and p_end lies within to_lid (no upstream solid-border encroachment!).
        s_start_f = dot(sub(p_start, mf.pts[0]), unit(mf.pts[0], mf.pts[-1]))
        s_end_t = dot(sub(p_end, me.pts[0]), unit(me.pts[0], me.pts[-1]))
        if not (-0.35 <= s_start_f <= mf.s[-1] + 0.35):
            return None
        if not (-0.35 <= s_end_t <= me.s[-1] + 0.35):
            return None
        s_start_clamped = max(0.0, min(mf.s[-1], s_start_f))
        end_idx_t = nearest_index(me.pts, p_end)

        sign = 1.0 if cr > 0.0 else -1.0
        n_in = perp_left(t_in) if sign > 0.0 else (-perp_left(t_in)[0], -perp_left(t_in)[1])
        center = move(p_start, n_in, r_arc)
        ang0 = math.atan2(p_start[1] - center[1], p_start[0] - center[0])
        n_steps = max(10, int(round(r_arc * turn_ang / 0.8)))
        arc_pts = [
            (
                center[0] + r_arc * math.cos(ang0 + sign * turn_ang * (k / n_steps)),
                center[1] + r_arc * math.sin(ang0 + sign * turn_ang * (k / n_steps)),
            )
            for k in range(n_steps + 1)
        ]

        # Validate OBB for fleet max vehicle dims (Cargo) first; if too tight for Cargo, check Patrol-only.
        ok_max, mg_max, touched_max = self._verify_short_turn_obb(
            arc_pts, r_arc, self.max_vehicle_length, self.max_vehicle_width, 9.6 if self.max_vehicle_width >= 2.4 else 6.1
        )
        if ok_max:
            min_r_limit = r_arc
            mg_ok, touched = mg_max, touched_max
        elif self.max_vehicle_width >= 2.4:
            ok_pat, mg_pat, touched_pat = self._verify_short_turn_obb(
                arc_pts, r_arc, PATROL_MIN_LENGTH_M, PATROL_MIN_WIDTH_M, 6.1
            )
            if not ok_pat:
                return None
            # Patrol-only short turn: cap min_r_limit < 9.6 so Cargo trucks never select this edge!
            min_r_limit = min(r_arc, 9.0)
            mg_ok, touched = mg_pat, touched_pat
        else:
            return None

        arc_s = cumulative_lengths(arc_pts)
        stop_local_idx: int | None = None
        if mt.stop_line is not None:
            mid_sl = mix(mt.stop_line[0], mt.stop_line[1], 0.5)
            stop_local_idx = nearest_index(arc_pts, mid_sl)
        return {
            "arc_pts": arc_pts,
            "start_s": s_start_clamped,
            "end_idx": end_idx_t,
            "r_arc": min_r_limit,
            "arc_len": arc_s[-1],
            "via_turn": via_turn,
            "via_lanes": frozenset(touched | {from_lid, to_lid, via_turn}),
            "stop_road_id": mt.road_id if (mt.stop_line is not None or mt.road_id in self.lit_roads) else None,
            "stop_line": mt.stop_line,
            "stop_local_idx": stop_local_idx,
            "min_margin": mg_ok,
        }

    def _connect_short_turn_lanes(self) -> None:
        """Connect short widening/merging turn pockets via OBB-verified C1 circular arcs (zero lane-ID hardcoding)."""
        closed = self.static_closed
        orphan_preds = {
            lid
            for lid, m in self.lanes.items()
            if lid not in closed
            and lid not in self.ring_lanes
            and lid not in self.entry_lanes
            and m.s[-1] < 25.0
            and not any(p not in closed for p in self.prev_lanes.get(lid, ()))
        }
        orphan_succs = {
            lid
            for lid, m in self.lanes.items()
            if lid not in closed
            and lid not in self.ring_lanes
            and lid not in self.entry_lanes
            and m.s[-1] < 25.0
            and not any(s not in closed for s in self.next_lanes.get(lid, ()))
        }

        def _register(from_l: str, to_l: str, info: dict[str, Any], extra_via: set[str]) -> None:
            info["via_lanes"] = info["via_lanes"] | frozenset(extra_via)
            prev_info = self.short_turn_arcs.get((from_l, to_l))
            if prev_info is not None and prev_info["min_margin"] >= info["min_margin"]:
                return
            self.short_turn_arcs[(from_l, to_l)] = info
            if to_l not in self.next_lanes[from_l]:
                self.next_lanes[from_l].append(to_l)
            if from_l not in self.prev_lanes[to_l]:
                self.prev_lanes[to_l].append(from_l)

        # Case 1 (Widening Turn-In) & Case 3 (Combined Widening + Turn + Merging)
        for orph in sorted(orphan_preds):
            sibs_in = [
                sb for sb in self._same_dir_dash_siblings(orph)
                if any(p not in closed for p in self.prev_lanes.get(sb, ()))
            ]
            for sib in sibs_in:
                u_sib = unit(self.lanes[sib].pts[0], self.lanes[sib].pts[-1])
                for turn in self.next_lanes.get(orph, ()):
                    if turn in closed or turn in self.ring_lanes or turn in self.entry_lanes:
                        continue
                    mt = self.lanes[turn]
                    u_te = unit(mt.pts[max(0, len(mt.pts) - 4)], mt.pts[-1])
                    if abs(cross2(u_sib, u_te)) < 0.50:
                        continue
                    for ex in self.next_lanes.get(turn, ()):
                        if ex in closed or ex in self.ring_lanes or ex in self.entry_lanes:
                            continue
                        if ex not in orphan_succs:
                            geom = self._build_turn_arc_geom(
                                sib, ex, turn, anchor_end_at_to_start=True
                            )
                            if geom is not None:
                                _register(sib, ex, geom, {orph})
                        else:
                            # Case 3: both approach & exit are short pockets -> pick radius maximizing OBB margin!
                            sibs_out = [
                                sb for sb in self._same_dir_dash_siblings(ex)
                                if any(s not in closed for s in self.next_lanes.get(sb, ()))
                            ]
                            for sib_out in sibs_out:
                                best_g: dict[str, Any] | None = None
                                for r_try in (13.5, 15.0, 16.5, 18.0):
                                    g_try = self._build_turn_arc_geom(
                                        sib, sib_out, turn, r_override=r_try
                                    )
                                    if g_try is not None and (best_g is None or g_try["min_margin"] > best_g["min_margin"]):
                                        best_g = g_try
                                if best_g is not None:
                                    _register(sib, sib_out, best_g, {orph, ex})

        # Case 2 (Merging Turn-Out: normal approach -> turn -> short orphan_succ | sib_out)
        for orph_out in sorted(orphan_succs):
            sibs_out = [
                sb for sb in self._same_dir_dash_siblings(orph_out)
                if any(s not in closed for s in self.next_lanes.get(sb, ()))
            ]
            for sib_out in sibs_out:
                u_so = unit(self.lanes[sib_out].pts[0], self.lanes[sib_out].pts[-1])
                for turn in self.prev_lanes.get(orph_out, ()):
                    if turn in closed or turn in self.ring_lanes or turn in self.entry_lanes:
                        continue
                    mt = self.lanes[turn]
                    u_ts = unit(mt.pts[0], mt.pts[min(4, len(mt.pts) - 1)])
                    if abs(cross2(u_ts, u_so)) < 0.50:
                        continue
                    for in_l in self.prev_lanes.get(turn, ()):
                        if in_l in closed or in_l in orphan_preds or in_l in self.ring_lanes or in_l in self.entry_lanes:
                            continue
                        geom = self._build_turn_arc_geom(
                            in_l, sib_out, turn, anchor_start_at_from_end=True
                        )
                        if geom is not None:
                            _register(in_l, sib_out, geom, {orph_out})

    def _edge_is_open(self, u: str, v: str, closed: set[str]) -> bool:
        st = self.short_turn_arcs.get((u, v))
        if st is not None and (st["via_lanes"] & closed):
            return False
        return v not in closed

    def refresh_topology(self) -> None:
        """Compute strongly-continuable live_lanes and roundabout-only feeder_only_lanes."""
        closed = self.closed_lanes
        live = set(self.lanes) - closed - self.entry_lanes - self.ring_lanes
        while True:
            keep = {k for k in live if any(j in live and self._edge_is_open(k, j, closed) for j in self.next_lanes.get(k, ()))}
            if keep == live:
                break
            live = keep
        self.live_lanes = live

        # Identify lanes whose forward reachability (without crossing ring) terminates solely at entry_lanes.
        non_live = set(self.lanes) - live - closed - self.ring_lanes
        feeds_entry: set[str] = set(self.entry_lanes)
        q: deque[str] = deque(self.entry_lanes)
        while q:
            cur = q.popleft()
            for p in self.prev_lanes.get(cur, ()):
                if p in non_live and p not in feeds_entry:
                    feeds_entry.add(p)
                    q.append(p)
        self.feeder_only_lanes = feeds_entry - self.entry_lanes

        # Identify lanes reachable only by exiting the roundabout (cannot be explored before crossing).
        exit_only: set[str] = set()
        for _ in range(8):
            added = {
                k for k in live - exit_only
                if self.prev_lanes.get(k)
                and all(p in self.exit_lanes or p in exit_only or p in closed for p in self.prev_lanes[k])
            }
            if not added:
                break
            exit_only.update(added)

        # Compute the main mutually-reachable (strongly connected) core of live_lanes so survey_points
        # NEVER land on unreachable spawn bays, berth stubs, or exit-only lanes (which steal spacing from reachable lanes!).
        core_live: set[str] = set()
        rem_nodes = set(live - exit_only)
        while rem_nodes:
            seed_l = next(iter(rem_nodes))
            fwd_set = {seed_l}
            qf: deque[str] = deque([seed_l])
            while qf:
                cur_n = qf.popleft()
                for nxt_n in self.next_lanes.get(cur_n, ()):
                    if nxt_n in live and nxt_n not in fwd_set:
                        fwd_set.add(nxt_n)
                        qf.append(nxt_n)
            bwd_set = {seed_l}
            qb: deque[str] = deque([seed_l])
            while qb:
                cur_n = qb.popleft()
                for prv_n in self.prev_lanes.get(cur_n, ()):
                    if prv_n in fwd_set and prv_n not in bwd_set:
                        bwd_set.add(prv_n)
                        qb.append(prv_n)
            rem_nodes -= bwd_set
            if len(bwd_set) > len(core_live):
                core_live = bwd_set
        self.core_live = core_live
        survey_pool = core_live if core_live else (live - exit_only)

        # Build direction-aware coverage waypoints strictly across mutually-reachable core_live lanes.
        # Same-direction duplicates within 20 m are suppressed; opposite directions share the same spatial
        # obs_cell (so either direction marks OBSERVED) while remaining distinct directed approach targets!
        self.survey_points.clear()
        self.survey_dirs.clear()
        self.survey_cell.clear()
        self.cell_points.clear()
        for lid in sorted(survey_pool):
            meta = self.lanes[lid]
            if meta.s[-1] < 16.0:
                continue
            step_idx = max(1, int(24.0 / 0.8))
            for idx in range(0, len(meta.pts), step_idx):
                pt = meta.pts[idx]
                u_tan = self._lane_tangent(meta, idx)
                same_dir_dup = any(
                    math.dist(pt, ex_pt) <= 20.0 and dot(u_tan, self.survey_dirs[ex_k]) > 0.5
                    for ex_k, ex_pt in self.survey_points.items()
                )
                if not same_dir_dup:
                    key = (lid, idx)
                    cid = next(
                        (c_id for c_id, c_pt in self.cell_points.items() if math.dist(pt, c_pt) <= 20.0),
                        None,
                    )
                    if cid is None:
                        cid = len(self.cell_points)
                        self.cell_points[cid] = pt
                    self.survey_points[key] = pt
                    self.survey_dirs[key] = u_tan
                    self.survey_cell[key] = cid

        # Precompute spatial cell neighborhoods (< 60 m), rotation-invariant interiority, and 26.5 m vis footprints.
        self.survey_neighbors_60 = {
            cid: frozenset(cid2 for cid2, pt2 in self.cell_points.items() if math.dist(pt, pt2) < 60.0)
            for cid, pt in self.cell_points.items()
        }
        # Exact rigid-motion-invariant interiority: largest empty angular sector gap + 95 m neighbor density.
        # Outer boundary walls have a ~180 deg empty half-plane (score ~0.25); interior arteries score ~0.85.
        n95_map: dict[int, int] = {}
        ang_cov_map: dict[int, float] = {}
        for cid, pt in self.cell_points.items():
            angs: list[float] = []
            n95 = 0
            for cid2, pt2 in self.cell_points.items():
                if cid2 == cid:
                    continue
                dx, dy = pt2[0] - pt[0], pt2[1] - pt[1]
                d_c = math.hypot(dx, dy)
                if d_c < 95.0:
                    n95 += 1
                if 15.0 < d_c < 130.0:
                    angs.append(math.atan2(dy, dx))
            n95_map[cid] = n95
            if len(angs) < 2:
                ang_cov_map[cid] = 0.0
            else:
                angs.sort()
                max_gap = max(
                    max((angs[i + 1] - angs[i] for i in range(len(angs) - 1)), default=0.0),
                    angs[0] + 2.0 * math.pi - angs[-1],
                )
                ang_cov_map[cid] = max(0.0, min(1.0, (math.pi - max_gap) / (0.60 * math.pi)))
        vals95 = sorted(n95_map.values())
        p80_n95 = float(vals95[int(0.80 * (len(vals95) - 1))]) if vals95 else 1.0
        self.cell_interiority = {
            cid: 0.70 * ang_cov_map[cid] + 0.30 * min(1.0, n95_map[cid] / max(1.0, p80_n95))
            for cid in self.cell_points
        }
        cell_grid: dict[tuple[int, int], list[tuple[int, Point2]]] = defaultdict(list)
        for cid, pt in self.cell_points.items():
            cell_grid[(int(math.floor(pt[0] / 28.0)), int(math.floor(pt[1] / 28.0)))].append((cid, pt))
        vis_map: dict[str, frozenset[int]] = {}
        for lid, meta in self.lanes.items():
            pts_l = meta.pts
            sample_pts = pts_l[:: max(1, int(10.0 / 0.8))]
            if sample_pts[-1] != pts_l[-1]:
                sample_pts = list(sample_pts) + [pts_l[-1]]
            seen_c: set[int] = set()
            for sp in sample_pts:
                gx, gy = int(math.floor(sp[0] / 28.0)), int(math.floor(sp[1] / 28.0))
                for dx_g in (-1, 0, 1):
                    for dy_g in (-1, 0, 1):
                        for cid, cpt in cell_grid.get((gx + dx_g, gy + dy_g), ()):
                            if cid not in seen_c and math.dist(sp, cpt) < 26.5:
                                seen_c.add(cid)
            vis_map[lid] = frozenset(seen_c)
        self.lane_vis_cells = vis_map
        self.lane_interiority = {
            lid: (
                sum(self.cell_interiority.get(c, 0.0) for c in cset) / len(cset)
                if cset
                else 0.5
            )
            for lid, cset in vis_map.items()
        }
        # Exact partial-lane visibility up to idx for each survey waypoint (avoids phantom gain past goal idx!).
        prefix_vis: dict[tuple[str, int], frozenset[int]] = {}
        for key, pt_k in self.survey_points.items():
            lid_k, idx_k = key
            pts_k = self.lanes[lid_k].pts[: idx_k + 1]
            sample_k = pts_k[:: max(1, int(10.0 / 0.8))]
            if not sample_k or sample_k[-1] != pt_k:
                sample_k = list(sample_k) + [pt_k]
            seen_k: set[int] = set()
            for sp in sample_k:
                gx, gy = int(math.floor(sp[0] / 28.0)), int(math.floor(sp[1] / 28.0))
                for dx_g in (-1, 0, 1):
                    for dy_g in (-1, 0, 1):
                        for cid, cpt in cell_grid.get((gx + dx_g, gy + dy_g), ()):
                            if cid not in seen_k and math.dist(sp, cpt) < 26.5:
                                seen_k.add(cid)
            prefix_vis[key] = frozenset(seen_k)
        self.survey_prefix_vis = prefix_vis

        # Build ONE deepest spoke_survey_point per blind feeder chain (> 26 m from all live survey_points).
        # Driving to the deepest safe point automatically sweeps the entire spoke in a single pass (zero double-reverse!).
        self.spoke_survey_points.clear()
        entry_stops = self.entry_stop_points()
        entry_pts = [
            pt
            for el in self.entry_lanes
            if el in self.lanes
            for pt in (self.lanes[el].pts[0], self.lanes[el].pts[-1])
        ]
        reachable_live_pts = [pt for lid in survey_pool for pt in self.lanes[lid].pts[::4]]
        spoke_cands: list[tuple[float, str]] = []
        for lid in self.feeder_only_lanes:
            if lid in closed or lid in self.entry_lanes or lid in self.ring_lanes:
                continue
            meta = self.lanes[lid]
            mid = meta.pts[len(meta.pts) // 2]
            min_sp = min((math.dist(mid, sp) for sp in self.survey_points.values()), default=math.inf)
            if min_sp > 26.0:
                spoke_cands.append((min_sp, lid))
        spoke_cands.sort(key=lambda item: (-item[0], item[1]))
        covered_feeder_chains: set[str] = set()
        for _, lid in spoke_cands:
            if lid in covered_feeder_chains:
                continue
            meta = self.lanes[lid]
            for idx in range(len(meta.pts) - 1, -1, -1):
                pt = meta.pts[idx]
                if entry_stops and min(math.dist(pt, es) for es in entry_stops) < 18.5:
                    continue
                if entry_pts and min(math.dist(pt, ep) for ep in entry_pts) < 4.0:
                    continue
                if reachable_live_pts and min(math.dist(pt, lp) for lp in reachable_live_pts) < 8.0:
                    continue
                if all(math.dist(pt, ex) > 24.0 for ex in self.spoke_survey_points.values()) and (
                    not self.survey_points or all(math.dist(pt, sp) > 20.0 for sp in self.survey_points.values())
                ):
                    self.spoke_survey_points[(lid, idx)] = pt
                    # Mark upstream feeder_only_lanes along this spoke covered (entering lid sweeps them all).
                    q_up: deque[str] = deque([lid])
                    covered_feeder_chains.add(lid)
                    while q_up:
                        cur_f = q_up.popleft()
                        for pl in self.prev_lanes.get(cur_f, ()):
                            if pl in self.feeder_only_lanes and pl not in covered_feeder_chains:
                                covered_feeder_chains.add(pl)
                                q_up.append(pl)
                    break

    def close_roads_and_lanes(self, road_ids: Iterable[Any], lane_ids: Iterable[Any]) -> bool:
        r_set = {str(x) for x in (road_ids or ()) if str(x)}
        l_set = {str(x) for x in (lane_ids or ()) if str(x)}
        new_lanes = set(l_set)
        for rid in r_set:
            new_lanes.update(self.road_lanes.get(rid, ()))
        if not (r_set - self.closed_roads) and not (new_lanes - self.forbidden_lanes):
            return False
        self.version += 1
        self.closed_roads.update(r_set)
        self.forbidden_lanes.update(new_lanes)
        self.refresh_topology()
        return True

    def snap(
        self,
        p: Point2,
        yaw: float,
        *,
        max_radius: float = 5.0,
        min_cos: float = 0.35,
        prefer_open: bool = True,
    ) -> tuple[str, int] | None:
        u = math.cos(yaw), math.sin(yaw)
        closed = self.closed_lanes
        best: tuple[float, float, str, int] | None = None
        for lid, idx, q in self.nearby(p, max_radius):
            meta = self.lanes[lid]
            match = dot(u, self._lane_tangent(meta, idx))
            if match < min_cos:
                continue
            pen = 0.0
            if prefer_open and (lid in closed or lid in self.ring_lanes):
                pen += 6.0
            # At junction-fork ties, prefer pre-split / straight lanes over curving turn connectors
            # within the first 2.5 m so dense turn-connector sampling never hijacks a straight vehicle.
            open_deg = sum(1 for nl in self.next_lanes.get(lid, ()) if nl not in closed and nl not in self.ring_lanes)
            pen -= 0.05 * min(3, open_deg)
            if open_deg == 0 and lid not in self.live_lanes and lid not in self.entry_lanes:
                pen += 0.50
            pts = meta.pts
            if (
                meta.s[idx] < 2.5
                and len(pts) >= 4
                and dot(self._lane_tangent(meta, 0), self._lane_tangent(meta, len(pts) - 1)) < 0.85
            ):
                pen += 0.10
            dist_v = math.dist(p, q)
            base_ang_pen = 4.0 * (1.0 - match) + pen
            # Exact lower-bound pruning (resampled segment <= 0.9 m => dist_seg >= dist_v - 1.0).
            if best is not None and dist_v - 1.0 + base_ang_pen > best[0]:
                continue
            # Continuous point-to-segment distance removes discrete vertex-spacing bias at junction forks.
            dist_seg = dist_v
            for j0, j1 in ((idx - 1, idx), (idx, idx + 1)):
                if 0 <= j0 and j1 < len(pts):
                    a, b = pts[j0], pts[j1]
                    abx, aby = b[0] - a[0], b[1] - a[1]
                    ab2 = abx * abx + aby * aby
                    if ab2 > 1e-9:
                        t_proj = max(0.0, min(1.0, ((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / ab2))
                        d_s = math.hypot(p[0] - (a[0] + t_proj * abx), p[1] - (a[1] + t_proj * aby))
                        if d_s < dist_seg:
                            dist_seg = d_s
            score = dist_seg + base_ang_pen
            if best is None or (score, dist_v) < (best[0], best[1]):
                best = (score, dist_v, lid, idx)
        if best is not None:
            return best[2], best[3]
        # Wide fallback for recovery if car drifted slightly past 5 m.
        if max_radius < 12.0:
            return self.snap(p, yaw, max_radius=12.0, min_cos=0.10, prefer_open=prefer_open)
        return None

    def tree(
        self,
        p: Point2,
        yaw: float,
        *,
        allow_entry: bool = True,
        allow_feeder: bool = True,
        exclude: set[str] | None = None,
        start: tuple[str, int] | None = None,
        avoid_lights: bool = False,
        min_turn_radius: float = 0.0,
    ) -> tuple[tuple[str, int], dict[str, float], dict[str, str]] | None:
        st = start if start is not None else self.snap(p, yaw)
        if st is None:
            return None
        s_lid, s_idx = st
        if s_lid in self.forbidden_lanes or s_lid in self.ring_lanes:
            return None
        if not allow_entry and s_lid in self.entry_lanes:
            return None

        closed = self.closed_lanes
        excl = exclude or set()
        cost: dict[str, float] = {s_lid: -self.lanes[s_lid].s[s_idx]}
        prev: dict[str, str] = {}
        heap: list[tuple[float, str]] = [(cost[s_lid], s_lid)]

        while heap:
            d, lid = heappop(heap)
            if d > cost[lid]:
                continue
            # Never expand THROUGH an entry arm; entry_lanes are terminal destinations only.
            if lid in self.entry_lanes:
                continue
            meta_lid = self.lanes[lid]
            lane_c = meta_lid.base_cost
            if avoid_lights and meta_lid.road_id in self.lit_roads:
                # Point-to-point expected red-light wait (~11 s straight = +55 m total, ~19 s right turn = +95 m total).
                lane_c += 83.0 if meta_lid.is_lit_right else 43.0
            prev_lid = prev.get(lid)
            prev_was_lc = prev_lid is not None and (prev_lid, lid) in self.lane_change_edges
            for nxt in self.next_lanes.get(lid, ()):
                if nxt in closed or nxt in self.ring_lanes or nxt in excl:
                    continue
                if not allow_entry and nxt in self.entry_lanes:
                    continue
                if not allow_feeder and nxt in self.feeder_only_lanes and s_lid not in self.feeder_only_lanes:
                    continue
                if (lid, nxt) in self.lane_change_edges:
                    if prev_was_lc:
                        continue
                    if lid == s_lid and (self.lanes[lid].s[-1] - self.lanes[lid].s[s_idx]) < 14.0:
                        continue
                    nd = d + 18.0
                elif (lid, nxt) in self.short_turn_arcs:
                    st_info = self.short_turn_arcs[(lid, nxt)]
                    if st_info["via_lanes"] & (closed | excl):
                        continue
                    if min_turn_radius > 0.0 and st_info["r_arc"] < min_turn_radius:
                        continue
                    if lid == s_lid and self.lanes[lid].s[s_idx] > st_info["start_s"] + 0.5:
                        continue
                    tm = self.lanes[st_info["via_turn"]]
                    turn_c = st_info["start_s"] + st_info["arc_len"] - self.lanes[nxt].s[st_info["end_idx"]]
                    if tm.road_id in self.lit_roads:
                        turn_c += 12.0
                        if avoid_lights:
                            turn_c += 83.0 if tm.is_lit_right else 43.0
                    if tm.is_speed_limit:
                        turn_c += 0.25 * st_info["arc_len"]
                    nd = d + max(2.0, turn_c)
                else:
                    nd = d + lane_c
                if nd < cost.get(nxt, math.inf):
                    cost[nxt] = nd
                    prev[nxt] = lid
                    heappush(heap, (nd, nxt))
        return st, cost, prev

    def _compute_stop_s(
        self,
        points: list[Point2],
        s: list[float],
        approx_idx: int,
        stop_line: tuple[Point2, Point2] | None,
    ) -> float:
        if stop_line is None or len(points) < 2:
            return s[min(approx_idx, len(s) - 1)]
        a_pt, b_pt = stop_line
        normal = perp_left(unit(a_pt, b_pt))
        lo = max(1, approx_idx - 24)
        hi = min(len(points), approx_idx + 25)
        for i in range(lo, hi):
            da = dot(sub(points[i - 1], a_pt), normal)
            db = dot(sub(points[i], a_pt), normal)
            if da * db <= 0.0 and abs(da - db) > 1e-4:
                frac = abs(da / (da - db))
                return s[i - 1] + (s[i] - s[i - 1]) * frac
        return s[min(approx_idx, len(s) - 1)]

    def build_path(
        self,
        chain: list[str],
        start_idx: int,
        end_idx: int,
        cost: float,
        *,
        terminal_target: Point2 | None = None,
        mark_terminal_ext: bool = True,
        min_turn_radius: float = 0.0,
    ) -> PlannedPath | None:
        points: list[Point2] = []
        lanes_out: list[str] = []
        speed_flags: list[bool] = []
        raw_stops: list[tuple[int, str, tuple[Point2, Point2] | None]] = []

        next_lo_override: int | None = None
        for step_n, lid in enumerate(chain):
            meta = self.lanes[lid]
            if next_lo_override is not None:
                lo = next_lo_override
                next_lo_override = None
            else:
                lo = start_idx if step_n == 0 else 0
            hi = end_idx + 1 if step_n == len(chain) - 1 else len(meta.pts)
            if lo >= hi:
                continue

            # Smooth OBB-verified C1 circular-arc transition across short widening/merging turn pocket.
            if step_n + 1 < len(chain) and (lid, chain[step_n + 1]) in self.short_turn_arcs:
                nxt_lid = chain[step_n + 1]
                st_info = self.short_turn_arcs[(lid, nxt_lid)]
                via_lid = st_info["via_turn"]
                via_meta = self.lanes[via_lid]
                start_s_cut = st_info["start_s"]
                for j_a in range(lo, len(meta.pts)):
                    if meta.s[j_a] >= start_s_cut - 0.15:
                        break
                    pt = meta.pts[j_a]
                    if points and math.dist(points[-1], pt) < 0.05:
                        if meta.is_speed_limit:
                            speed_flags[-1] = True
                        continue
                    points.append(pt)
                    lanes_out.append(lid)
                    speed_flags.append(meta.is_speed_limit)
                arc_start_idx = len(points)
                for pt in st_info["arc_pts"]:
                    if points and math.dist(points[-1], pt) < 0.05:
                        if via_meta.is_speed_limit:
                            speed_flags[-1] = True
                        continue
                    points.append(pt)
                    lanes_out.append(via_lid)
                    speed_flags.append(via_meta.is_speed_limit)
                if st_info["stop_road_id"] is not None:
                    loc_i = st_info["stop_local_idx"] if st_info["stop_local_idx"] is not None else len(st_info["arc_pts"]) // 2
                    raw_stops.append((min(len(points) - 1, arc_start_idx + loc_i), st_info["stop_road_id"], st_info["stop_line"]))
                next_lo_override = st_info["end_idx"] + 1
                continue

            # Smooth raised-cosine S-curve across legal same-direction LINE_DASH lane change.
            if step_n + 1 < len(chain) and (lid, chain[step_n + 1]) in self.lane_change_edges:
                nxt_lid = chain[step_n + 1]
                nxt_meta = self.lanes[nxt_lid]
                nxt_hi = end_idx if step_n + 1 == len(chain) - 1 else len(nxt_meta.pts) - 1
                end_proj_a = nearest_index(meta.pts, nxt_meta.pts[nxt_hi]) if step_n + 1 == len(chain) - 1 else len(meta.pts) - 1
                end_proj_a = max(lo + 1, min(len(meta.pts) - 1, end_proj_a))
                avail_m = max(0.0, meta.s[end_proj_a] - meta.s[lo])
                lc_len = min(22.0, max(12.0, avail_m - 4.0))
                lc_start_s = meta.s[lo] + max(0.0, (avail_m - lc_len) * 0.35)
                lc_end_s = min(meta.s[end_proj_a], lc_start_s + lc_len)
                u_a = unit(meta.pts[0], meta.pts[-1])
                u_b = unit(nxt_meta.pts[0], nxt_meta.pts[-1])
                for j_a in range(lo, end_proj_a + 1):
                    if meta.s[j_a] >= lc_start_s:
                        break
                    pt = meta.pts[j_a]
                    if points and math.dist(points[-1], pt) < 0.05:
                        continue
                    points.append(pt)
                    lanes_out.append(lid)
                    speed_flags.append(meta.is_speed_limit)
                n_lc = max(8, int(round(max(6.0, lc_end_s - lc_start_s) / 0.8)))
                pb_last = nxt_meta.pts[min(nxt_hi, len(nxt_meta.pts) - 1)]
                for k_lc in range(n_lc + 1):
                    frac = k_lc / n_lc
                    st_a = lc_start_s + frac * max(0.0, lc_end_s - lc_start_s)
                    pa = move(meta.pts[0], u_a, min(meta.s[-1], st_a))
                    proj_b = max(0.0, min(nxt_meta.s[-1], dot(sub(pa, nxt_meta.pts[0]), u_b)))
                    pb = move(nxt_meta.pts[0], u_b, proj_b)
                    pb_last = pb
                    alpha = 0.5 * (1.0 - math.cos(math.pi * frac))
                    pt = mix(pa, pb, alpha)
                    if points and math.dist(points[-1], pt) < 0.05:
                        continue
                    points.append(pt)
                    lanes_out.append(lid if frac < 0.5 else nxt_lid)
                    speed_flags.append(meta.is_speed_limit or nxt_meta.is_speed_limit)
                next_lo_override = min(nxt_hi + 1, nearest_index(nxt_meta.pts, pb_last) + 1)
                continue

            if meta.stop_idx is not None and lo <= meta.stop_idx < hi:
                raw_stops.append((len(points) + meta.stop_idx - lo, meta.road_id, meta.stop_line))
            for pt in meta.pts[lo:hi]:
                if points and math.dist(points[-1], pt) < 0.05:
                    if meta.is_speed_limit:
                        speed_flags[-1] = True
                    continue
                points.append(pt)
                lanes_out.append(lid)
                speed_flags.append(meta.is_speed_limit)

        if not points:
            return None

        # Append smooth off-road terminal extension, LINE_DASH spoke nudge, or legal in-lane lateral offset.
        has_ext = False
        if terminal_target is not None and math.dist(points[-1], terminal_target) > 0.15:
            last_lid = lanes_out[-1]
            last_sl = speed_flags[-1]
            u_end = unit(points[max(0, len(points) - 4)], points[-1]) if len(points) >= 2 else (1.0, 0.0)
            rel_t = sub(terminal_target, points[-1])
            lon_t = dot(rel_t, u_end)
            lat_t = dot(rel_t, perp_left(u_end))
            # Smooth raised-cosine lateral ramp along the lane tail (zero sharp 90-deg stub!).
            if abs(lat_t) > 0.15 and abs(lon_t) < 2.0 and len(points) >= 6:
                s_pre = cumulative_lengths(points)
                n_l = perp_left(u_end)
                ramp_m = min(12.0, max(5.0, s_pre[-1] * 0.6))
                s_end = s_pre[-1]
                for k_n in range(len(points)):
                    ds_back = s_end - s_pre[k_n]
                    if ds_back < ramp_m:
                        frac = 1.0 - ds_back / ramp_m
                        off = lat_t * 0.5 * (1.0 - math.cos(math.pi * frac))
                        points[k_n] = move(points[k_n], n_l, off)
                has_ext = bool(mark_terminal_ext)
            elif math.dist(points[-1], terminal_target) > 0.8:
                ext_pts = resample_polyline([points[-1], terminal_target], step=0.8)[1:]
                for pt in ext_pts:
                    points.append(pt)
                    lanes_out.append(last_lid)
                    speed_flags.append(last_sl)
                has_ext = bool(mark_terminal_ext)

        # Apply smooth raised-cosine cone bypass offsets (wide ramp so steering tracks with < 0.1 m lag).
        s = cumulative_lengths(points)
        offsets: list[Point2] = [(0.0, 0.0)] * len(points)
        bypass_flags = [False] * len(points)

        seen_cones: set[str] = set()
        for lid in chain:
            for so, n_left, side in self.avoid_cones.get(lid, ()):
                if so.obj_id in seen_cones:
                    continue
                seen_cones.add(so.obj_id)
                ci = nearest_index(points, so.pos)
                if math.dist(points[ci], so.pos) > self.cone_clearance + 0.5:
                    continue
                delta = dot(sub(so.pos, points[ci]), n_left) + side * self.cone_clearance
                half_win = BYPASS_FLAT_M + BYPASS_RAMP_M
                for j in range(len(points)):
                    ds = abs(s[j] - s[ci])
                    if ds <= half_win:
                        bypass_flags[j] = True
                    t = min(1.0, max(0.0, (ds - BYPASS_FLAT_M) / BYPASS_RAMP_M))
                    shift = delta * 0.5 * (1.0 + math.cos(math.pi * t))
                    if abs(shift) > math.hypot(*offsets[j]):
                        offsets[j] = move((0.0, 0.0), n_left, shift)

            for so, n_left, shift_inlane in self.inlane_shifts.get(lid, ()):
                if so.obj_id in seen_cones:
                    continue
                seen_cones.add(so.obj_id)
                ci = nearest_index(points, so.pos)
                if math.dist(points[ci], so.pos) > self.cone_clearance + 0.5:
                    continue
                half_win = BYPASS_FLAT_M + BYPASS_RAMP_M
                for j in range(len(points)):
                    ds = abs(s[j] - s[ci])
                    if ds <= half_win:
                        bypass_flags[j] = True
                    t = min(1.0, max(0.0, (ds - BYPASS_FLAT_M) / BYPASS_RAMP_M))
                    shift = shift_inlane * 0.5 * (1.0 + math.cos(math.pi * t))
                    if abs(shift) > math.hypot(*offsets[j]):
                        offsets[j] = move((0.0, 0.0), n_left, shift)

        for i, (dx, dy) in enumerate(offsets):
            if dx or dy:
                points[i] = (points[i][0] + dx, points[i][1] + dy)

        # Exact C1-tangent circular-arc filleting on tight inner corners (R < min_turn_radius) for Cargo (9.6 m) & Patrol (6.1 m).
        # Runs AFTER cone bypass offsets and checks full clearance against ALL static obstacles (incl. cones),
        # so a tight turn exiting into a cone bypass lands directly on the bypassed lane line!
        if min_turn_radius > 5.5 and len(points) > 12:
            points, lanes_out, speed_flags, bypass_flags = self._fillet_tight_corners(
                points, lanes_out, speed_flags, bypass_flags, min_turn_radius
            )

        s_final = cumulative_lengths(points)
        stops_out: list[tuple[float, str]] = []
        for approx_idx, rid, seg in raw_stops:
            if seg is not None:
                mid_seg = mix(seg[0], seg[1], 0.5)
                approx_idx = nearest_index(points, mid_seg)
            stop_s = self._compute_stop_s(points, s_final, approx_idx, seg)
            stops_out.append((stop_s, rid))

        # Preserve a stop line right past the path end if truncated just before intersection.
        last_meta = self.lanes[lanes_out[-1]]
        if (
            last_meta.stop_line is not None
            and not any(r == last_meta.road_id for _, r in stops_out)
            and len(points) >= 2
        ):
            seg_a, seg_b = last_meta.stop_line
            normal = perp_left(unit(seg_a, seg_b))
            fwd = unit(points[max(0, len(points) - 6)], points[-1])
            denom = dot(fwd, normal)
            if abs(denom) > 0.25:
                d_ahead = dot(sub(seg_a, points[-1]), normal) / denom
                if 0.0 <= d_ahead < 5.0:
                    stops_out.append((s_final[-1] + d_ahead, last_meta.road_id))

        return PlannedPath(
            points=points,
            lanes=lanes_out,
            speed_flags=speed_flags,
            bypass_flags=bypass_flags,
            stops=stops_out,
            cost=cost,
            terminal_ext=has_ext,
        )

    def _fillet_tight_corners(
        self,
        points: list[Point2],
        lanes_out: list[str],
        speed_flags: list[bool],
        bypass_flags: list[bool],
        min_turn_radius: float,
    ) -> tuple[list[Point2], list[str], list[bool], list[bool]]:
        """Replace tight corners (R < min_turn_radius) with exact C1-tangent circular arcs."""
        n = len(points)
        s = cumulative_lengths(points)
        inv_r = 1.0 / min_turn_radius
        tight_spans: list[list[int]] = []
        ia, ib = 0, 0
        for i in range(1, n - 1):
            while ia < i and s[i] - s[ia] > 2.2:
                ia += 1
            while ib < n - 1 and s[ib] - s[i] < 2.0:
                ib += 1
            if ia < i < ib and s[i] - s[ia] >= 1.5 and s[ib] - s[i] >= 1.5:
                u_v = sub(points[i], points[ia])
                v_v = sub(points[ib], points[i])
                dn = math.hypot(*u_v) * math.hypot(*v_v) * math.dist(points[ia], points[ib])
                if dn > 1e-2 and abs(2.0 * cross2(u_v, v_v) / dn) > inv_r * 1.15:
                    if tight_spans and s[i] - s[tight_spans[-1][1]] < 6.0:
                        tight_spans[-1][1] = i
                    else:
                        tight_spans.append([i, i])
        if not tight_spans:
            return points, lanes_out, speed_flags, bypass_flags

        pts = list(points)
        lns = list(lanes_out)
        sfl = list(speed_flags)
        bfl = list(bypass_flags)
        half_car = self.max_vehicle_width * 0.5
        r_arc = min_turn_radius + 0.15

        for sp_a, sp_b in reversed(tight_spans):
            s_cur = cumulative_lengths(pts)
            ja = sp_a
            while ja > 2 and s_cur[sp_a] - s_cur[ja] < 2.5:
                ja -= 1
            jb = sp_b
            while jb < len(pts) - 3 and s_cur[jb] - s_cur[sp_b] < 2.5:
                jb += 1
            t_in = unit(pts[max(0, ja - 2)], pts[ja])
            t_out = unit(pts[jb], pts[min(len(pts) - 1, jb + 2)])
            cr = cross2(t_in, t_out)
            if abs(cr) < 0.35:
                continue
            turn_ang = math.atan2(abs(cr), max(-1.0, min(1.0, dot(t_in, t_out))))
            if not (0.4 <= turn_ang <= 2.5):
                continue
            # Skip Cargo turns whose existing curve radius is already >= 0.90 * min_turn_radius (e.g. R=10.2m right turns),
            # but NEVER skip non-circular tight apexes (e.g. R_apex=4.7m Bezier left turns lane 434/470 for Patrol!).
            tan_half = math.tan(turn_ang * 0.5)
            diff_raw = sub(pts[jb], pts[ja])
            a_raw = cross2(diff_raw, t_out) / cr
            b_raw = cross2(diff_raw, t_in) / cr
            if min_turn_radius > 7.5 and min(abs(a_raw), abs(b_raw)) / max(1e-3, tan_half) >= min_turn_radius * 0.90:
                continue

            sign = 1.0 if cr > 0.0 else -1.0
            n_in = perp_left(t_in) if sign > 0.0 else (-perp_left(t_in)[0], -perp_left(t_in)[1])
            n_in_out = (-n_in[0], -n_in[1])
            n_out = perp_left(t_out) if sign > 0.0 else (-perp_left(t_out)[0], -perp_left(t_out)[1])
            n_out_out = (-n_out[0], -n_out[1])

            def _outside_shift_mag(lane_slice: list[str]) -> float:
                best_sh = 0.0
                for cand_lid in lane_slice:
                    cm = self.lanes.get(cand_lid)
                    if cm is None:
                        continue
                    in_b = cm.left_border if sign > 0.0 else cm.right_border
                    out_b = cm.right_border if sign > 0.0 else cm.left_border
                    if in_b in (LINE_MIDDLE, LINE_SOLID) and out_b not in (LINE_MIDDLE, LINE_SOLID):
                        # Open junction flare (LINE_SIDE next to right-turn apron) or dashed adjacent lane gives room
                        # to clear LINE_MIDDLE even with real-Unity +0.20 m Cargo inner tracking lag (fixes 359s/380s).
                        if out_b == LINE_DASH:
                            best_sh = max(best_sh, 0.90)
                        else:
                            # Verify paved flare lane exists outside before using full 1.05 m shift (else keep 0.65 m).
                            mid_p = cm.pts[len(cm.pts) // 2]
                            u_cm = self._lane_tangent(cm, len(cm.pts) // 2)
                            n_out_cm = (-perp_left(u_cm)[0], -perp_left(u_cm)[1]) if sign > 0.0 else perp_left(u_cm)
                            probe_out = move(mid_p, n_out_cm, 2.2)
                            has_flare = any(jl != cand_lid for jl, _, _ in self.nearby(probe_out, 1.8))
                            best_sh = max(best_sh, 0.88 if has_flare else 0.65)
                return best_sh

            # When a large-R_min truck (> 7.5 m) makes a tight turn bordering double-yellow (LINE_MIDDLE) with an
            # open/dashed outside apron, offset outward so the arc clears LINE_MIDDLE; smaller Patrol cars (<= 7.5 m)
            # stay centered to protect outer LINE_SIDE clearance.
            shift_in = _outside_shift_mag(lns[max(0, sp_a - 14) : sp_a + 1]) if min_turn_radius > 7.5 else 0.0
            shift_out = _outside_shift_mag(lns[sp_b : min(len(lns), sp_b + 15)]) if min_turn_radius > 7.5 else 0.0

            p_in_ref = move(pts[ja], n_in_out, shift_in)
            p_out_ref = move(pts[jb], n_out_out, shift_out)
            diff = sub(p_out_ref, p_in_ref)
            a_len = cross2(diff, t_out) / cr
            vertex = move(p_in_ref, t_in, a_len)
            leg = r_arc * tan_half
            p_start = move(vertex, t_in, -leg)
            p_end = move(vertex, t_out, leg)

            i_lo = ja
            while i_lo > 1 and dot(sub(pts[i_lo], p_start), t_in) > -0.2:
                i_lo -= 1
            i_hi = jb
            while i_hi < len(pts) - 2 and dot(sub(pts[i_hi], p_end), t_out) < 0.2:
                i_hi += 1
            if i_lo < 1 or i_hi >= len(pts) - 1 or i_hi <= i_lo + 2:
                continue
            # Reject if corner is too close to path start/end so p_start/p_end would cause a 180-deg barb.
            if dot(sub(p_start, pts[i_lo]), t_in) < 0.0 or dot(sub(pts[i_hi], p_end), t_out) < 0.0:
                continue

            # Build smooth entry/exit lateral ramps only when >= 4.0 m of open straight exists (never leave a step cliff).
            ramp_in_lo = i_lo
            ramp_in_pts: list[Point2] = []
            if shift_in > 0.0:
                k_r = i_lo
                while k_r > 1 and s_cur[i_lo] - s_cur[k_r] < 7.2:
                    cm = self.lanes.get(lns[k_r])
                    out_b = (cm.right_border if sign > 0.0 else cm.left_border) if cm else LINE_SOLID
                    seg_u = unit(pts[k_r - 1], pts[k_r])
                    if out_b in (LINE_MIDDLE, LINE_SOLID) or dot(seg_u, t_in) < 0.96:
                        break
                    k_r -= 1
                if s_cur[i_lo] - s_cur[k_r] >= 4.0:
                    ramp_in_lo = k_r
                    span_in = s_cur[i_lo] - s_cur[ramp_in_lo]
                    for k_m in range(ramp_in_lo, i_lo + 1):
                        frac = min(1.0, max(0.0, (s_cur[k_m] - s_cur[ramp_in_lo]) / span_in))
                        off = shift_in * 0.5 * (1.0 - math.cos(math.pi * frac))
                        ramp_in_pts.append(move(pts[k_m], n_in_out, off))
                else:
                    shift_in = 0.0

            ramp_out_hi = i_hi
            ramp_out_pts: list[Point2] = []
            if shift_out > 0.0:
                k_r = i_hi
                while k_r < len(pts) - 2 and s_cur[k_r] - s_cur[i_hi] < 7.2:
                    cm = self.lanes.get(lns[k_r])
                    out_b = (cm.right_border if sign > 0.0 else cm.left_border) if cm else LINE_SOLID
                    seg_u = unit(pts[k_r], pts[k_r + 1])
                    if out_b in (LINE_MIDDLE, LINE_SOLID) or dot(seg_u, t_out) < 0.96:
                        break
                    k_r += 1
                if s_cur[k_r] - s_cur[i_hi] >= 4.0:
                    ramp_out_hi = k_r
                    span_out = s_cur[ramp_out_hi] - s_cur[i_hi]
                    for k_m in range(i_hi, ramp_out_hi + 1):
                        frac = min(1.0, max(0.0, (s_cur[k_m] - s_cur[i_hi]) / span_out))
                        off = shift_out * 0.5 * (1.0 + math.cos(math.pi * frac))
                        ramp_out_pts.append(move(pts[k_m], n_out_out, off))
                else:
                    shift_out = 0.0

            if (shift_in == 0.0 and ramp_in_pts) or (shift_out == 0.0 and ramp_out_pts):
                ramp_in_pts = []
                ramp_out_pts = []
            # Recompute arc cleanly if either shift was dropped due to insufficient ramp room.
            p_in_ref = move(pts[ja], n_in_out, shift_in)
            p_out_ref = move(pts[jb], n_out_out, shift_out)
            diff = sub(p_out_ref, p_in_ref)
            a_len = cross2(diff, t_out) / cr
            vertex = move(p_in_ref, t_in, a_len)
            p_start = move(vertex, t_in, -leg)
            p_end = move(vertex, t_out, leg)

            center = move(p_start, n_in, r_arc)
            ang0 = math.atan2(p_start[1] - center[1], p_start[0] - center[0])
            n_steps = max(6, int(round(r_arc * turn_ang / 0.8)))
            arc_pts = [
                (
                    center[0] + r_arc * math.cos(ang0 + sign * turn_ang * (k / n_steps)),
                    center[1] + r_arc * math.sin(ang0 + sign * turn_ang * (k / n_steps)),
                )
                for k in range(n_steps + 1)
            ]

            # Verify forward tangent continuity across spliced boundaries (zero foldback).
            prefix_splice = ramp_in_pts if ramp_in_pts else pts[max(0, i_lo - 1) : i_lo + 1]
            suffix_splice = ramp_out_pts if ramp_out_pts else pts[i_hi : min(len(pts), i_hi + 2)]
            splice_pts = prefix_splice + arc_pts + suffix_splice
            clean_splice: list[Point2] = []
            for sp in splice_pts:
                if not clean_splice or math.dist(clean_splice[-1], sp) >= 0.05:
                    clean_splice.append(sp)
            if len(clean_splice) >= 3 and any(
                dot(unit(clean_splice[k - 1], clean_splice[k]), unit(clean_splice[k], clean_splice[k + 1])) <= 0.3
                for k in range(1, len(clean_splice) - 1)
            ):
                continue
            # Keep original corner if any arc or ramp point encroaches on ANY static obstacle (incl. cones).
            if any(
                math.dist(q, so.pos) < 14.0 and so.clearance(q) < half_car + 0.35
                for q in clean_splice
                for so in self.static_objects
            ):
                continue
            mid_lid = lns[(sp_a + sp_b) // 2]
            mid_sl = any(sfl[k] for k in range(i_lo, i_hi + 1))
            mid_bp = any(bfl[k] for k in range(i_lo, i_hi + 1))
            if ramp_in_pts:
                pts = pts[:ramp_in_lo] + ramp_in_pts + arc_pts + (ramp_out_pts + pts[ramp_out_hi + 1 :] if ramp_out_pts else pts[i_hi:])
                lns = lns[:ramp_in_lo] + lns[ramp_in_lo : i_lo + 1] + [mid_lid] * len(arc_pts) + (lns[i_hi : ramp_out_hi + 1] + lns[ramp_out_hi + 1 :] if ramp_out_pts else lns[i_hi:])
                sfl = sfl[:ramp_in_lo] + sfl[ramp_in_lo : i_lo + 1] + [mid_sl] * len(arc_pts) + (sfl[i_hi : ramp_out_hi + 1] + sfl[ramp_out_hi + 1 :] if ramp_out_pts else sfl[i_hi:])
                bfl = bfl[:ramp_in_lo] + bfl[ramp_in_lo : i_lo + 1] + [mid_bp] * len(arc_pts) + (bfl[i_hi : ramp_out_hi + 1] + bfl[ramp_out_hi + 1 :] if ramp_out_pts else bfl[i_hi:])
            elif ramp_out_pts:
                pts = pts[: i_lo + 1] + arc_pts + ramp_out_pts + pts[ramp_out_hi + 1 :]
                lns = lns[: i_lo + 1] + [mid_lid] * len(arc_pts) + lns[i_hi : ramp_out_hi + 1] + lns[ramp_out_hi + 1 :]
                sfl = sfl[: i_lo + 1] + [mid_sl] * len(arc_pts) + sfl[i_hi : ramp_out_hi + 1] + sfl[ramp_out_hi + 1 :]
                bfl = bfl[: i_lo + 1] + [mid_bp] * len(arc_pts) + bfl[i_hi : ramp_out_hi + 1] + bfl[ramp_out_hi + 1 :]
            else:
                pts = pts[: i_lo + 1] + arc_pts + pts[i_hi:]
                lns = lns[: i_lo + 1] + [mid_lid] * len(arc_pts) + lns[i_hi:]
                sfl = sfl[: i_lo + 1] + [mid_sl] * len(arc_pts) + sfl[i_hi:]
                bfl = bfl[: i_lo + 1] + [mid_bp] * len(arc_pts) + bfl[i_hi:]
        return pts, lns, sfl, bfl

    def route(
        self,
        tree_data: tuple[tuple[str, int], dict[str, float], dict[str, str]] | None,
        target: Point2,
        *,
        radius: float = 2.65,
        only_lane: str | None = None,
        require_live: bool = False,
        allow_entry_goal: bool = False,
        allow_terminal_ext: bool = False,
        ext_max_radius: float = 18.0,
        min_turn_radius: float = 0.0,
        vehicle_width: float = 0.0,
        audit: list[dict[str, Any]] | None = None,
    ) -> PlannedPath | None:
        if tree_data is None:
            return None
        (start_lid, start_idx), cost, prev = tree_data

        def _collect(search_r: float) -> list[tuple[float, str, int, float]]:
            opts: list[tuple[float, str, int, float]] = []
            for lid, idx, q in self.nearby(target, search_r):
                if lid not in cost:
                    continue
                if only_lane is not None and lid != only_lane:
                    continue
                if lid == start_lid and idx < start_idx:
                    continue
                if not allow_entry_goal and lid in self.entry_lanes and only_lane is None:
                    continue
                if require_live and lid not in self.live_lanes:
                    continue
                d_t = math.dist(q, target)
                opts.append((cost[lid] + self.lanes[lid].s[idx] + 4.0 * d_t, lid, idx, d_t))
            return opts

        # Candidate list: (score, lid, idx, dist_to_target, eff_goal_or_None, is_ext_flag)
        cands: list[tuple[float, str, int, float, Point2 | None, bool]] = [
            (c_i, lid_i, idx_i, dt_i, None, False) for (c_i, lid_i, idx_i, dt_i) in _collect(radius)
        ]

        # Legal IN-LANE lateral offset candidates (strictly inside lane borders -> zero line crossing!).
        if vehicle_width > 0.0 and radius <= 3.5:
            safe_r = min(radius - 0.15, 2.75)
            near_opts = _collect(radius + 1.65)
            # Keep closest point per lane to evaluate legal in-lane reach cleanly.
            by_lane: dict[str, tuple[float, str, int, float]] = {}
            for item in near_opts:
                if item[3] <= radius:
                    continue
                prev_it = by_lane.get(item[1])
                if prev_it is None or item[3] < prev_it[3]:
                    by_lane[item[1]] = item
            for lid, (_, _, idx, d_raw) in by_lane.items():
                meta = self.lanes[lid]
                p0 = meta.pts[idx]
                u_tan = self._lane_tangent(meta, idx)
                rel = sub(target, p0)
                lon = dot(rel, u_tan)
                lat = dot(rel, perp_left(u_tan))
                max_shift = max(0.0, meta.width * 0.5 - vehicle_width * 0.5 - 0.15)
                if abs(lon) >= safe_r:
                    if audit is not None:
                        audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "lon_out_of_reach"})
                    continue
                need_lat = max(0.0, abs(lat) - math.sqrt(max(0.0, safe_r * safe_r - lon * lon)))
                if need_lat > max_shift:
                    if audit is not None:
                        audit.append(
                            {
                                "lane": lid,
                                "dist": round(d_raw, 2),
                                "need_lat": round(need_lat, 2),
                                "max_inlane": round(max_shift, 2),
                                "reject": "exceeds_legal_inlane_reach",
                            }
                        )
                    continue
                if lid == start_lid and (meta.s[idx] - meta.s[start_idx]) < 8.0:
                    if audit is not None:
                        audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "insufficient_inlane_ramp"})
                    continue
                side_sign = 1 if lat > 0.0 else -1
                eff_pt = move(p0, perp_left(u_tan), side_sign * need_lat)
                seg_pts = resample_polyline([p0, eff_pt], step=0.4)
                if any(
                    so.clearance(pt_s) < vehicle_width * 0.5 + 0.30
                    for pt_s in seg_pts
                    for so in self.static_objects
                    if math.dist(pt_s, so.pos) < 8.0
                ):
                    if audit is not None:
                        audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "static_obs_inlane"})
                    continue
                c_inlane = cost[lid] + meta.s[idx] + 4.0 * safe_r + 6.0
                cands.append((c_inlane, lid, idx, math.dist(eff_pt, target), eff_pt, False))
                if audit is not None:
                    audit.append({"lane": lid, "dist": round(math.dist(eff_pt, target), 2), "shift": round(need_lat, 2), "ok": "inlane_offset"})

        if allow_terminal_ext:
            # Allow routing to nearest reachable lane point and extending safely into off-road berth bay,
            # or smoothly nudging <= 1.65 m across LINE_DASH when opposing lane is unreachable (e.g. exit-only spoke).
            best_norm = min(cands)[0] if cands else math.inf
            ext_opts = _collect(ext_max_radius if not cands else 4.5)
            for item in ext_opts:
                item_cost, lid, idx, d_raw = item
                meta = self.lanes[lid]
                p0 = meta.pts[idx]
                eff_goal = target
                extra_pen = 0.0
                is_dead_end_tip = (idx >= len(meta.pts) - 2) and not self.next_lanes.get(lid)
                if not is_dead_end_tip:
                    u_tan = self._lane_tangent(meta, idx)
                    lat_to_t = dot(sub(target, p0), perp_left(u_tan))
                    if abs(lat_to_t) > meta.width * 0.5:
                        side_sign = 1 if lat_to_t > 0.0 else -1
                        border_side = meta.left_border if side_sign > 0 else meta.right_border
                        adj_same = meta.left_lane_id if side_sign > 0 else meta.right_lane_id
                        if border_side in (LINE_MIDDLE, LINE_SOLID):
                            if audit is not None:
                                audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "hard_border"})
                            continue
                        if adj_same in ("", "-1"):
                            opp_probe = move(p0, perp_left(u_tan), side_sign * meta.width)
                            opp_lanes = [
                                j
                                for j, tj, _ in self.nearby(opp_probe, 2.0)
                                if j != lid and dot(u_tan, self._lane_tangent(self.lanes[j], tj)) < -0.5
                            ]
                            if opp_lanes:
                                if border_side != LINE_DASH:
                                    if audit is not None:
                                        audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "non_dash_opposing"})
                                    continue
                                opp_reachable = any(j in cost or j in self.core_live for j in opp_lanes)
                                # Never cross into a reachable opposing lane (Unity renders double-yellow on 4-lane
                                # corridors like 257/259 even if static_data labels LINE_DASH); nudge ONLY for
                                # unreachable exit-only spokes (e.g. roundabout exit lane 184).
                                if opp_reachable:
                                    if audit is not None:
                                        audit.append({"lane": lid, "dist": round(d_raw, 2), "reject": "opposing_reachable_double_yellow"})
                                    continue
                                nudge_lat = max(0.0, abs(lat_to_t) - 2.15)
                                if nudge_lat > min(1.65, meta.width * 0.5):
                                    continue
                                # Need >= 6 m ahead on this lane from start for a smooth S-curve nudge.
                                if lid == start_lid and (meta.s[idx] - meta.s[start_idx]) < 6.0:
                                    continue
                                eff_goal = move(p0, perp_left(u_tan), side_sign * nudge_lat)
                                extra_pen = 0.0
                    elif cands:
                        continue
                elif cands:
                    continue
                # Reject extension if it passes near any static obstacle or closed lane.
                seg_pts = resample_polyline([p0, eff_goal], step=0.8)
                blocked = any(
                    so.clearance(pt) < self.max_vehicle_width * 0.5 + 0.30
                    for pt in seg_pts[1:]
                    for so in self.static_objects
                )
                if not blocked and item_cost + extra_pen < best_norm:
                    cands.append((item_cost + extra_pen, lid, idx, math.dist(eff_goal, target), eff_goal, True))

        if not cands:
            return None
        best_cost, end_lid, end_idx, _, ext_goal, is_ext = min(cands)
        chain = [end_lid]
        while chain[-1] != start_lid:
            chain.append(prev[chain[-1]])
        chain.reverse()
        return self.build_path(
            chain,
            start_idx,
            end_idx,
            best_cost,
            terminal_target=ext_goal,
            mark_terminal_ext=is_ext,
            min_turn_radius=min_turn_radius,
        )

    def scan_approach(
        self,
        tree_data: tuple[tuple[str, int], dict[str, float], dict[str, str]] | None,
        target: Point2,
        *,
        scan_dist: float = 9.75,
    ) -> PlannedPath | None:
        """Approach a roadblock located on a static-closed road while staying clear of all obstacles."""
        if tree_data is None:
            return None
        _, cost, _ = tree_data
        candidates: list[PlannedPath] = []
        # Prefer open predecessor lanes that already get within scan_dist (never enter a soon-to-close road).
        for lid in self.static_closed - self.forbidden_lanes:
            meta = self.lanes[lid]
            for pred_lid in self.prev_lanes.get(lid, ()):
                if pred_lid not in cost:
                    continue
                p_open = self.route(tree_data, target, radius=scan_dist, only_lane=pred_lid)
                if p_open is not None:
                    candidates.append(p_open)
        if candidates:
            return min(candidates, key=lambda r: r.cost)

        # Fallback: near-side segment of static_closed (non-forbidden) lane staying >= 4.2 m from all obstacles.
        for lid in self.static_closed - self.forbidden_lanes:
            meta = self.lanes[lid]
            end_i = next((i for i, q in enumerate(meta.pts) if math.dist(q, target) <= scan_dist), None)
            if end_i is None:
                continue
            if any(
                so.clearance(q) < 4.2
                for q in meta.pts[: end_i + 1]
                for so in self.static_objects
            ):
                continue
            for pred_lid in self.prev_lanes.get(lid, ()):
                if pred_lid not in cost:
                    continue
                prefix = self.route(tree_data, self.lanes[pred_lid].pts[-1], radius=0.6, only_lane=pred_lid)
                if prefix is None:
                    continue
                pts = prefix.points + meta.pts[: end_i + 1]
                lids = prefix.lanes + [lid] * (end_i + 1)
                sflags = prefix.speed_flags + [meta.is_speed_limit] * (end_i + 1)
                bflags = prefix.bypass_flags + [False] * (end_i + 1)
                candidates.append(
                    PlannedPath(
                        points=pts,
                        lanes=lids,
                        speed_flags=sflags,
                        bypass_flags=bflags,
                        stops=list(prefix.stops),
                        cost=prefix.cost + meta.s[end_i],
                    )
                )
        return min(candidates, key=lambda r: r.cost, default=None)

    def entry_route(
        self,
        tree_data: tuple[tuple[str, int], dict[str, float], dict[str, str]] | None,
        arm: dict[str, Any],
        vehicle_length: float,
        *,
        min_turn_radius: float = 0.0,
    ) -> PlannedPath | None:
        lid = str(arm["inbound_lane_id"])
        if lid not in self.lanes:
            return None
        meta = self.lanes[lid]
        raw_stop = arm.get("stop_line") or []
        if len(raw_stop) >= 2:
            stop_pt = mix(xy(raw_stop[0]), xy(raw_stop[-1]), 0.5)
        else:
            stop_pt = meta.pts[-1]
        fwd = unit(meta.pts[0], meta.pts[-1])
        goal = move(stop_pt, fwd, -(vehicle_length * 0.5 + 1.0))
        return self.route(
            tree_data,
            goal,
            radius=1.5,
            only_lane=lid,
            allow_entry_goal=True,
            min_turn_radius=min_turn_radius,
        )

    def crossing_path(self, arm: dict[str, Any]) -> PlannedPath | None:
        """Shortest outer-ring path connecting an inbound arm to its designated opposite exit arm."""
        in_lid = str(arm["inbound_lane_id"])
        ex_lid = str(arm["exit_lane_id"])
        if in_lid not in self.lanes or ex_lid not in self.lanes:
            return None
        ck = (in_lid, ex_lid, self.version)
        if ck in self._crossing_cache:
            cached = self._crossing_cache[ck]
            if cached is None:
                return None
            ps_c, lids_c, sf_c, bf_c = cached
            return PlannedPath(
                points=list(ps_c),
                lanes=list(lids_c),
                speed_flags=list(sf_c),
                bypass_flags=list(bf_c),
                stops=[],
                cost=0.0,
            )
        closed = self.closed_lanes
        q: deque[list[str]] = deque([[in_lid]])
        while q:
            chain = q.popleft()
            cur = chain[-1]
            if cur == ex_lid:
                raw = self.build_path(chain, 0, len(self.lanes[ex_lid].pts) - 1, 0.0)
                if raw is None:
                    self._crossing_cache[ck] = None
                    return None
                # Gently smooth arm/ring transitions while preserving arm endpoints and ring safety.
                ps = resample_polyline(raw.points, step=0.8)
                for _ in range(12):
                    ps = (
                        [ps[0]]
                        + [mix(ps[i], mix(ps[i - 1], ps[i + 1], 0.5), 0.65) for i in range(1, len(ps) - 1)]
                        + [ps[-1]]
                    )
                lids = [raw.lanes[nearest_index(raw.points, pt)] for pt in ps]
                sflags = [self.lanes[lid].is_speed_limit for lid in lids]
                bflags = [False] * len(ps)
                self._crossing_cache[ck] = (ps, lids, sflags, bflags)
                return PlannedPath(
                    points=list(ps),
                    lanes=list(lids),
                    speed_flags=list(sflags),
                    bypass_flags=list(bflags),
                    stops=[],
                    cost=0.0,
                )
            for nxt in self.next_lanes.get(cur, ()):
                if nxt not in chain and nxt not in closed and (nxt == ex_lid or nxt in self.ring_lanes):
                    q.append(chain + [nxt])
        self._crossing_cache[ck] = None
        return None

    def barricade_probe_points(self) -> list[Point2]:
        """Generic probe points near fences or paired closure cones to discover unrevealed roadblocks."""
        probes: list[Point2] = []
        anchors = [f.pos for f in self.fences] + self.paired_cone_centers
        if not anchors:
            return probes
        for anchor in anchors:
            # Find open live lane endpoints nearest to the barricade (approach side).
            best: tuple[float, Point2] | None = None
            for lid in self.live_lanes:
                meta = self.lanes[lid]
                for pt in (meta.pts[0], meta.pts[-1]):
                    d = math.dist(pt, anchor)
                    if 6.0 <= d <= 45.0:
                        if best is None or d < best[0]:
                            best = (d, pt)
            if best is not None and all(math.dist(best[1], p) > 12.0 for p in probes):
                probes.append(best[1])
        return probes

    def entry_stop_points(self) -> list[Point2]:
        stops: list[Point2] = []
        for arm in self.arms:
            el = str(arm.get("inbound_lane_id", ""))
            raw_sl = arm.get("stop_line") or []
            if len(raw_sl) >= 2:
                stops.append(mix(xy(raw_sl[0]), xy(raw_sl[-1]), 0.5))
            elif el in self.lanes:
                stops.append(self.lanes[el].pts[-1])
        return stops

    def feeder_reverse_path(self, p: Point2, yaw: float) -> PlannedPath | None:
        """Build straight reverse exit path along feeder_only_lanes back to a live_lane."""
        snap = self.snap(p, yaw, max_radius=5.0, prefer_open=False)
        if snap is None:
            return None
        cur_lid, cur_idx = snap
        if cur_lid in self.live_lanes or cur_lid in self.entry_lanes or cur_lid in self.ring_lanes:
            return None

        cur_meta = self.lanes[cur_lid]
        rev_pts: list[Point2] = list(reversed(cur_meta.pts[: cur_idx + 1]))
        rev_lanes: list[str] = [cur_lid] * len(rev_pts)
        rev_sf: list[bool] = [cur_meta.is_speed_limit] * len(rev_pts)
        visited = {cur_lid}
        lit_gate_road: str | None = None

        while cur_lid not in self.live_lanes:
            m = self.lanes[cur_lid]
            tan = unit(m.pts[0], m.pts[min(len(m.pts) - 1, 3)])
            preds = [
                pl for pl in self.prev_lanes.get(cur_lid, ())
                if pl not in visited and pl not in self.closed_lanes
            ]
            if not preds:
                break
            best_p = max(
                preds,
                key=lambda pl: dot(
                    tan,
                    unit(self.lanes[pl].pts[max(0, len(self.lanes[pl].pts) - 4)], self.lanes[pl].pts[-1]),
                ),
            )
            pm = self.lanes[best_p]
            p_tan = unit(pm.pts[max(0, len(pm.pts) - 4)], pm.pts[-1])
            if dot(tan, p_tan) < 0.85:
                break
            visited.add(best_p)
            cur_lid = best_p
            if cur_lid in self.live_lanes:
                stop_cut = max(0, len(pm.pts) - 6)
                if pm.stop_idx is not None:
                    stop_cut = min(stop_cut, max(0, pm.stop_idx - 6))
                seg = list(reversed(pm.pts[stop_cut:]))
                rev_pts.extend(seg)
                rev_lanes.extend([cur_lid] * len(seg))
                rev_sf.extend([pm.is_speed_limit] * len(seg))
                if pm.stop_line is not None or pm.road_id in self.lit_roads:
                    lit_gate_road = pm.road_id
                break
            seg = list(reversed(pm.pts))
            rev_pts.extend(seg)
            rev_lanes.extend([cur_lid] * len(seg))
            rev_sf.extend([pm.is_speed_limit] * len(seg))

        if cur_lid not in self.live_lanes or len(rev_pts) < 2:
            return None

        dedup_pts: list[Point2] = []
        dedup_lanes: list[str] = []
        dedup_sf: list[bool] = []
        for pt, lid, sf in zip(rev_pts, rev_lanes, rev_sf):
            if dedup_pts and math.dist(dedup_pts[-1], pt) < 0.05:
                continue
            dedup_pts.append(pt)
            dedup_lanes.append(lid)
            dedup_sf.append(sf)
        if len(dedup_pts) < 2:
            return None

        # If starting slightly offset laterally from centerline (e.g. after a LINE_DASH spoke nudge),
        # blend smoothly back onto centerline over the first 8 m of reverse travel.
        if math.dist(p, dedup_pts[0]) > 0.20:
            s_bl = cumulative_lengths(dedup_pts)
            off_v = sub(p, dedup_pts[0])
            for k_b in range(len(dedup_pts)):
                if s_bl[k_b] >= 8.0:
                    break
                w_b = 0.5 * (1.0 + math.cos(math.pi * (s_bl[k_b] / 8.0)))
                dedup_pts[k_b] = (dedup_pts[k_b][0] + off_v[0] * w_b, dedup_pts[k_b][1] + off_v[1] * w_b)

        stops_out: list[tuple[float, str]] = []
        if lit_gate_road is not None:
            s_dedup = cumulative_lengths(dedup_pts)
            live_edge_idx = next(
                (i for i, lid in enumerate(dedup_lanes) if lid in self.live_lanes),
                len(dedup_pts) - 1,
            )
            inter_len = self.lanes[dedup_lanes[max(0, live_edge_idx - 1)]].s[-1] if live_edge_idx > 0 else 0.0
            gate_s = max(0.0, s_dedup[live_edge_idx] - inter_len)
            stops_out.append((gate_s, lit_gate_road))

        return PlannedPath(
            points=dedup_pts,
            lanes=dedup_lanes,
            speed_flags=dedup_sf,
            bypass_flags=[False] * len(dedup_pts),
            stops=stops_out,
            cost=cumulative_lengths(dedup_pts)[-1],
        )
