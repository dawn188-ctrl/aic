"""Generalized multi-vehicle task state machine and cost-matrix dispatcher.

Zero hardcoded coordinates, vehicle counts, or training-map sector guesses:
- Discovers signals, intersection mutex, checkpoints, roadblocks, and berths
  dynamically from public API objects & local observations.
- Uses pure-Python Kuhn-Munkres (Hungarian) min-cost assignment over real
  shortest-path routing costs with strict role permission masks.
- Enforces all zero-score invariants:
  * Patrol vehicles NEVER enter roundabout entry/ring lanes or explore feeder-only lanes.
  * Cargo vehicles request roundabout entry only when owner == "" and stopped before stop line.
  * Closed roads published by roadblock scan trigger immediate graph update and global replan.
- Recovers automatically from off-path drift or unreachable goals without paralysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from heapq import heappop, heappush
from itertools import permutations
import math
import re
from typing import Any, Callable

from controller import (
    STEER_RATE_LIMIT,
    ControlOutput,
    DynamicObstacle,
    ObstacleTracker,
    VehicleDynamicsTracker,
    VehicleState,
    clamp,
    compute_control,
)
from road_graph import (
    PlannedPath,
    Point2,
    RoadGraph,
    dot,
    move,
    perp_left,
    sub,
    unit,
    xy,
)

BIG_COST = 1e8

_BERTH_TYPES = frozenset(
    {"destination", "berth", "parking", "parking_slot", "delivery", "dock", "slot"}
)
_KEY_LABEL_SKIP = frozenset({"key", "code", "hint", "signal", "verify", "submit", "id", "token"})
_KEY_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,}")


def extract_key_candidates(hint: str) -> list[str]:
    """Extract ordered submit_key candidates from raw hint text without hardcoding seed keys."""
    raw = str(hint or "").strip()
    if not raw:
        return []
    extracted: list[str] = []

    def _add(val: str) -> None:
        v = val.strip(" \t\r\n\"'`[](){}【】（）<>.,;，。；")
        if v and v not in extracted:
            extracted.append(v)

    # 1. Explicit delimiter value (e.g. '现场铭牌 Key: ABC-123', '验证码：7392', 'key=A1B2').
    for sep in ("：", ":", "=", "为", "是"):
        if sep in raw:
            tail = raw.rsplit(sep, 1)[-1].strip()
            if tail:
                first_tok = tail.split()[0]
                _add(first_tok)
                if tail != first_tok:
                    _add(tail)

    # 2. Alphanumeric code tokens (prioritize tokens containing digits or uppercase/separators).
    toks = [t for t in _KEY_TOKEN_RE.findall(raw) if t.lower() not in _KEY_LABEL_SKIP]
    toks.sort(key=lambda t: (not any(ch.isdigit() for ch in t), not any(ch in "-_" for ch in t), -len(t)))
    for t in toks:
        _add(t)

    # 3. If hint is already a bare ASCII token (no whitespace/colons/CJK), try raw first; else raw last.
    is_bare = (
        not any(ch.isspace() for ch in raw)
        and all(sep not in raw for sep in ("：", ":", "="))
        and all(ord(ch) < 128 for ch in raw)
    )
    ordered = [raw] + [x for x in extracted if x != raw] if is_bare else extracted + ([raw] if raw not in extracted else [])
    return ordered


def obj_kind(o: dict[str, Any]) -> str:
    return str(o.get("object_type", "")).strip().lower()


def is_precise(o: dict[str, Any]) -> bool:
    return (
        int(o.get("information_level_index") or 0) >= 3
        or str(o.get("information_level") or "").lower() in ("lv3", "exact", "precise")
    )


def obj_position(o: dict[str, Any]) -> Point2 | None:
    if o.get("position") is not None:
        return xy(o["position"])
    unc = o.get("uncertainty_region") or {}
    if unc.get("shape") and unc.get("center") is not None:
        return xy(unc["center"])
    return None


def is_berth_object(o: dict[str, Any]) -> bool:
    return obj_kind(o) in _BERTH_TYPES or bool(o.get("parking_area_id"))


def hungarian_min_cost(cost: list[list[float]]) -> list[tuple[int, int]]:
    """Pure-Python Kuhn-Munkres assignment for rectangular R x C matrices (R, C <= 32).

    Returns list of (row, col) pairs with finite assigned cost (< BIG_COST * 0.5).
    """
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    if n_cols == 0:
        return []

    transposed = False
    if n_rows > n_cols:
        mat = [[cost[r][c] for r in range(n_rows)] for c in range(n_cols)]
        n_rows, n_cols = n_cols, n_rows
        transposed = True
    else:
        mat = [list(row) for row in cost]

    u = [0.0] * (n_rows + 1)
    v = [0.0] * (n_cols + 1)
    p = [0] * (n_cols + 1)
    way = [0] * (n_cols + 1)

    for i in range(1, n_rows + 1):
        p[0] = i
        j0 = 0
        minv = [math.inf] * (n_cols + 1)
        used = [False] * (n_cols + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = math.inf
            j1 = 0
            row_i0 = mat[i0 - 1]
            for j in range(1, n_cols + 1):
                if not used[j]:
                    cur = row_i0[j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(n_cols + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break

    pairs: list[tuple[int, int]] = []
    for j in range(1, n_cols + 1):
        if p[j] > 0:
            r, c = (j - 1, p[j] - 1) if transposed else (p[j] - 1, j - 1)
            if cost[r][c] < BIG_COST * 0.5:
                pairs.append((r, c))
    return pairs


@dataclass
class VehicleJob:
    name: str
    path: PlannedPath
    oid: str = ""
    arm: dict[str, Any] = field(default_factory=dict)
    target: Point2 | None = None
    priority: int = 0


@dataclass
class TaskSpec:
    name: str
    oid: str
    target: Point2 | None
    priority: int              # Higher priority -> stronger negative cost offset
    radius: float = 2.65
    eligible_roles: frozenset[str] = frozenset({"cargo", "patrol"})
    arm: dict[str, Any] = field(default_factory=dict)
    require_live: bool = False
    allow_terminal_ext: bool = False
    is_scan: bool = False
    exclude_vids: set[str] = field(default_factory=set)
    cargo_penalty: float = 0.0
    patrol_penalty: float = 0.0


class LogisticsFleet:
    """Generalized closed-loop multi-vehicle coordinator for FactoryWarehouse."""

    def __init__(
        self,
        task: dict[str, Any],
        static_data: dict[str, Any],
        *,
        cruise_mps: float = 5.5,
    ) -> None:
        if task.get("control_mode") not in ("multi_vehicle", None):
            raise ValueError(f"Unsupported control_mode: {task.get('control_mode')}")
        self.cruise_mps = float(cruise_mps)
        self.vehicle_info: dict[str, dict[str, Any]] = {
            str(v["vehicle_id"]): v for v in (static_data.get("vehicles") or [])
        }
        self.allowed_actions: set[str] = set(task.get("allowed_actions") or [])
        self.shared: dict[str, dict[str, Any]] = {
            str(o["object_id"]): dict(o) for o in (task.get("shared_task_objects") or [])
        }
        self.signals: list[str] = [oid for oid, o in self.shared.items() if obj_kind(o) == "signal"]
        self.gate_id: str | None = next(
            (oid for oid, o in self.shared.items() if obj_kind(o) == "intersection"), None
        )
        self.checkpoint_ids: list[str] = [
            oid for oid, o in self.shared.items() if obj_kind(o) == "checkpoint"
        ]
        gate_center = obj_position(self.shared[self.gate_id]) if self.gate_id else None
        self.graph = RoadGraph(static_data, intersection_center=gate_center)

        self.trackers: dict[str, VehicleDynamicsTracker] = {
            vid: VehicleDynamicsTracker(is_cargo=str(info.get("role", "")).lower() == "cargo")
            for vid, info in self.vehicle_info.items()
        }
        self.obs_tracker = ObstacleTracker()
        self.extra_speed_zones: list[tuple[Point2, float]] = []

        self.jobs: dict[str, VehicleJob] = {}
        self.last_outputs: dict[str, ControlOutput] = {}
        self.seen_objects: dict[str, dict[str, Any]] = {}
        self.retry_until: dict[tuple[str, str, str], float] = {}
        self.key_try_idx: dict[tuple[str, str], int] = {}

        self.passed_cargo: set[str] = set()
        self.delivered_cargo: set[str] = set()
        self.delivered_berths: set[str] = set()
        self.reported_tokens: set[tuple[str, str, str]] = set()
        self.reported_levels: set[tuple[str, str, int]] = set()
        self.scanned: bool = False
        self.checkpoints_done: set[str] = set()
        self.checkpoint_dwell: dict[str, tuple[str, float]] = {}  # check_id -> (vid, start_t)
        self.covered_survey: set[tuple[str, int]] = set()
        self.ever_covered_survey: set[tuple[str, int]] = set()
        self.ever_interacted_survey: set[tuple[str, int]] = set()
        self.cell_last_seen_t: dict[int, float] = {}
        self.reserved_cells: dict[int, tuple[str, float]] = {}  # obs_cell -> (vid, expire_t)
        self.covered_spoke: set[tuple[str, int]] = set()
        self.ever_covered_spoke: set[tuple[str, int]] = set()
        self.stuck_since: dict[str, float] = {}
        self.pin_stuck_since: dict[str, float] = {}
        self.wall_escape_until: dict[str, float] = {}
        self.detour_lane: dict[str, tuple[str, float]] = {}  # vid -> (lane_id, until_t)

        self.cars: dict[str, VehicleState] = {}
        self.last_lights: dict[str, dict[str, Any]] = {}
        self.owner: str = ""
        self.current_signal: str | None = None
        self.verified: int = 0
        self.prev_verified: int = 0
        self.total_sig: int = len(self.signals)
        self.scan_open: bool = False
        self.finished: bool = False
        self.stage_sig: tuple[Any, ...] | None = None
        self.next_plan_time: float = 0.0
        self.time: float = 0.0
        self.decision_log: list[dict[str, Any]] = []
        self.signal_milestones: dict[str, dict[str, float]] = {}
        self._last_detour_log: dict[tuple[str, str], float] = {}
        self.signal_owner: dict[str, str] = {}
        self.signal_handoff_until: dict[str, float] = {}

    def _record_decision(self, kind: str, **fields: Any) -> None:
        """Append compact event-driven decision record (drained by main.py or inspected in tests)."""
        rec = {"kind": kind, "t": round(self.time, 2), **fields}
        self.decision_log.append(rec)
        if len(self.decision_log) > 256:
            del self.decision_log[:-256]

    def drain_decisions(self) -> list[dict[str, Any]]:
        """Return and clear pending structured decision log records."""
        if not self.decision_log:
            return []
        out = list(self.decision_log)
        self.decision_log.clear()
        return out

    def _ask(
        self,
        interact_fn: Callable[[str, str, str, Any], bool],
        vid: str,
        oid: str,
        action: str,
        payload: dict[str, Any] | None = None,
    ) -> bool:
        if self.allowed_actions and action not in self.allowed_actions:
            return False
        key = (vid, oid, action)
        if self.retry_until.get(key, 0.0) > self.time:
            return False
        self.retry_until[key] = self.time + 0.75
        return bool(interact_fn(vid, oid, action, payload))

    def _merged_obj(self, oid: str) -> dict[str, Any]:
        """Merge authoritative server shared_task_objects metadata with local visible_objects position."""
        sn = self.seen_objects.get(oid) or {}
        sh = self.shared.get(oid) or {}
        merged = dict(sn)
        for k, v in sh.items():
            if v is not None and v != "":
                merged[k] = v
        return merged

    def _is_scan_candidate(self, o: dict[str, Any]) -> bool:
        oid = str(o.get("object_id", ""))
        k = obj_kind(o)
        if k == "roadblock":
            return True
        if k == "beacon" and oid not in self.signals and oid != self.gate_id and oid not in self.checkpoint_ids:
            return True
        return False

    def _path_hits_closed(self, path_obj: PlannedPath, *, allow_scan_terminal: bool = False) -> bool:
        """True if remaining waypoints enter any closed lane (scan may keep its non-forbidden static_closed terminal stub)."""
        rem = path_obj.lanes[path_obj.index :]
        if not rem:
            return False
        if allow_scan_terminal and path_obj.lanes:
            term_lid = path_obj.lanes[-1]
            if term_lid in self.graph.static_closed and term_lid not in self.graph.forbidden_lanes:
                return bool(self.graph.forbidden_lanes.intersection(rem)) or any(
                    ln in self.graph.static_closed and ln != term_lid for ln in rem
                )
        return bool(self.graph.closed_lanes.intersection(rem))

    def tick(
        self,
        states: list[dict[str, Any]],
        observations: dict[str, dict[str, Any]],
        task_state: dict[str, Any],
        now: float,
        interact_fn: Callable[[str, str, str, Any], bool],
    ) -> dict[str, ControlOutput]:
        dt = max(0.02, min(0.20, now - self.time if self.time > 0.0 else 0.067))
        self.time = now

        cars = {
            str(s["vehicle_id"]): VehicleState.from_sdk(s, self.vehicle_info[str(s["vehicle_id"])])
            for s in states
            if str(s["vehicle_id"]) in self.vehicle_info
        }
        self.cars = cars
        self.owner = str(task_state.get("intersection_owner") or "")

        # 1. Sync shared_task_objects and handle dynamic road closures.
        prev_map_ver = self.graph.version
        for o in task_state.get("shared_task_objects") or []:
            oid = str(o["object_id"])
            self.shared[oid] = dict(o)
            k = obj_kind(o)
            if k == "signal" and oid not in self.signals:
                self.signals.append(oid)
            elif k == "intersection" and self.gate_id is None:
                self.gate_id = oid
            elif k == "checkpoint" and oid not in self.checkpoint_ids:
                self.checkpoint_ids.append(oid)
            if k == "roadblock":
                r_ids = o.get("road_ids") or []
                l_ids = o.get("lane_ids") or []
                if r_ids or l_ids:
                    self.graph.close_roads_and_lanes(r_ids, l_ids)
                if str(o.get("state", "")).lower() in ("scanned", "completed", "verified", "blocked"):
                    if r_ids or l_ids or str(o.get("state", "")).lower() in ("scanned", "completed", "verified"):
                        self.scanned = True
            if is_berth_object(o) and str(o.get("state", "")).lower() in ("completed", "delivered"):
                self.delivered_berths.add(oid)

        verified = int(task_state.get("verified_signal_count") or 0)
        total_sig = int(task_state.get("total_signal_count") or len(self.signals))
        ready_sigs = [
            oid for oid in self.signals if str(self.shared.get(oid, {}).get("state", "")).lower() == "ready"
        ]
        if verified < total_sig:
            self.current_signal = (
                ready_sigs[0]
                if ready_sigs
                else (self.signals[verified] if verified < len(self.signals) else None)
            )
        else:
            self.current_signal = None

        self.verified = verified
        self.total_sig = total_sig
        phase_low = str(task_state.get("phase", "")).strip().lower()
        # Official rule: roadblock scan unlocks as soon as all signals are verified (live Unity sets phase="Scan"
        # even when task_state.roadblock_active remains False until scan!).
        self.scan_open = (
            (total_sig > 0 and verified >= total_sig)
            or bool(task_state.get("roadblock_active", False))
            or phase_low in ("scan", "roadblock", "crossing", "delivery", "deliver")
        )

        # Reset exploration memory when a newly unlocked signal wasn't already spotted while locked,
        # and drop stale explore jobs ONCE so vehicles immediately pivot to the newly prioritized frontier/spokes.
        if verified > self.prev_verified:
            if (
                self.current_signal
                and self.current_signal not in self.seen_objects
                and obj_position(self._merged_obj(self.current_signal)) is None
            ):
                self.covered_survey.clear()
                if g_sp := self.graph.spoke_survey_points:
                    if self.ever_covered_spoke.issuperset(g_sp):
                        self.covered_spoke.clear()
            for vid_e in [v for v, j in self.jobs.items() if j.name == "explore"]:
                self.jobs.pop(vid_e, None)
            self.prev_verified = verified

        # Update exploration footprints every frame (26.5 m OBSERVED; <= 2.95 m same-dir INTERACTION_REACHABLE).
        for key, pt in self.graph.survey_points.items():
            u_key = self.graph.survey_dirs.get(key)
            cid_k = self.graph.survey_cell.get(key)
            for c in cars.values():
                if c.disabled:
                    continue
                d_c = math.dist(c.pos, pt)
                if d_c < 26.5:
                    self.covered_survey.add(key)
                    self.ever_covered_survey.add(key)
                    if cid_k is not None:
                        self.cell_last_seen_t[cid_k] = now
                    if d_c <= 2.95 and (u_key is None or dot(c.heading, u_key) > 0.30):
                        self.ever_interacted_survey.add(key)
        for key, pt in self.graph.spoke_survey_points.items():
            if any(not c.disabled and math.dist(c.pos, pt) < 8.0 for c in cars.values()):
                self.covered_spoke.add(key)
                self.ever_covered_spoke.add(key)

        # 2. Track checkpoint O dwell (3 m radius for >= 0.5 s; hold to 0.9 s for margin).
        holding_vids: set[str] = set()
        for cid in self.checkpoint_ids:
            if cid in self.checkpoints_done:
                continue
            obj = self.shared.get(cid, {})
            if str(obj.get("state", "")).lower() in ("reached", "completed", "passed", "verified"):
                self.checkpoints_done.add(cid)
                self.checkpoint_dwell.pop(cid, None)
                continue
            cpos = obj_position(obj)
            if cpos is None:
                continue
            inside_vid = next(
                (vid for vid, c in cars.items() if not c.disabled and math.dist(c.pos, cpos) <= 2.75),
                None,
            )
            if inside_vid is None:
                self.checkpoint_dwell.pop(cid, None)
            else:
                prev_dwell = self.checkpoint_dwell.get(cid)
                if prev_dwell is None or prev_dwell[0] != inside_vid:
                    self.checkpoint_dwell[cid] = (inside_vid, now)
                holding_vids.add(inside_vid)
                if now - self.checkpoint_dwell[cid][1] >= 0.95:
                    self.checkpoints_done.add(cid)
                    self.checkpoint_dwell.pop(cid, None)
                    holding_vids.discard(inside_vid)

        # 3. Collect traffic lights, dynamic obstacles, speed signs, and execute immediate interactions.
        lights: dict[str, dict[str, Any]] = {}
        for vid, obs in observations.items():
            for ts in obs.get("traffic_signals") or []:
                lights[str(ts["road_id"])] = ts
        self.last_lights = lights
        for vid, obs in observations.items():
            car = cars.get(vid)
            if car is None:
                continue
            for vo in obs.get("visible_objects") or []:
                oid = str(vo.get("object_id", ""))
                if not oid:
                    continue
                if obj_position(vo) is not None and (
                    oid in self.shared or self._is_scan_candidate(vo) or is_berth_object(vo) or obj_kind(vo) == "signal"
                ):
                    self.seen_objects[oid] = dict(vo)
                if car.disabled:
                    continue

                dist_m = float(vo.get("distance_m", math.inf))
                # Track structured signal discovery / 3m-entry / key_visible milestones (zero extra cost).
                if oid in self.signals:
                    ms = self.signal_milestones.setdefault(oid, {})
                    if "first_seen" not in ms:
                        ms["first_seen"] = round(now, 2)
                        self._record_decision("signal_milestone", vid=vid, role="cargo" if car.is_cargo else "patrol", oid=oid, milestone="first_seen", dist_m=round(dist_m, 2))
                    if dist_m <= 3.0 and "first_3m" not in ms:
                        ms["first_3m"] = round(now, 2)
                        self._record_decision("signal_milestone", vid=vid, role="cargo" if car.is_cargo else "patrol", oid=oid, milestone="first_3m", dist_m=round(dist_m, 2))
                    if str(vo.get("state", "")).lower() == "key_visible" and "key_visible" not in ms:
                        ms["key_visible"] = round(now, 2)
                        self._record_decision("signal_milestone", vid=vid, role="cargo" if car.is_cargo else "patrol", oid=oid, milestone="key_visible", dist_m=round(dist_m, 2))
                # (a) Signal key submission (A -> B -> C strictly in order; rotate extracted key candidates on reject)
                if (
                    oid == self.current_signal
                    and str(vo.get("state", "")).lower() == "key_visible"
                    and vo.get("hint")
                    and dist_m <= 3.0
                ):
                    hint_str = str(vo["hint"])
                    cands = extract_key_candidates(hint_str)
                    if cands:
                        k_slot = (oid, hint_str)
                        k_idx = self.key_try_idx.get(k_slot, 0)
                        cand_key = cands[k_idx % len(cands)]
                        key_act = (vid, oid, "submit_key")
                        if self.retry_until.get(key_act, 0.0) <= self.time:
                            self.retry_until[key_act] = self.time + 0.40
                            if (not self.allowed_actions) or ("submit_key" in self.allowed_actions):
                                ok = bool(interact_fn(vid, oid, "submit_key", {"key": cand_key}))
                                if ok:
                                    ms_ok = self.signal_milestones.setdefault(oid, {})
                                    ms_ok["verified"] = round(now, 2)
                                    self._record_decision(
                                        "signal_milestone",
                                        vid=vid,
                                        role="cargo" if car.is_cargo else "patrol",
                                        oid=oid,
                                        milestone="verified",
                                        dist_m=round(dist_m, 2),
                                        milestones=dict(ms_ok),
                                    )
                                    self.next_plan_time = now
                                else:
                                    self.key_try_idx[k_slot] = k_idx + 1

                # (b) Roadblock scan (only after all signals verified and roadblock active)
                if self.scan_open and not self.scanned and self._is_scan_candidate(vo) and dist_m <= 10.0:
                    if self._ask(interact_fn, vid, oid, "scan"):
                        self.scanned = True
                        self.next_plan_time = now

                # (c) Observation token reporting (when supported by allowed_actions)
                token = str(vo.get("observation_token") or "")
                shared_o = self.shared.get(oid, {})
                lv_idx = int(shared_o.get("information_level_index") or 0)
                if (
                    token
                    and "report_observation" in self.allowed_actions
                    and not is_precise(shared_o)
                    and (vid, oid, token) not in self.reported_tokens
                ):
                    if self._ask(interact_fn, vid, oid, "report_observation", {"observation_token": token}):
                        self.reported_tokens.add((vid, oid, token))
                        self.reported_levels.add((vid, oid, lv_idx))
                        self.next_plan_time = now

        dyn_obstacles, new_signs = self.obs_tracker.update(observations, cars, now)
        for sp, cap in new_signs:
            if all(math.dist(sp, existing[0]) > 5.0 for existing in self.extra_speed_zones):
                self.extra_speed_zones.append((sp, cap))

        # 4. Handle stateful job transitions (roundabout request_entry / release, berth deliver, closure invalidation).
        map_changed = self.graph.version != prev_map_ver
        for vid, job in list(self.jobs.items()):
            car = cars.get(vid)
            if car is None or car.disabled:
                self.jobs.pop(vid, None)
                continue

            if job.name == "cross":
                ex_lid = str(job.arm["exit_lane_id"])
                ex_meta = self.graph.lanes[ex_lid]
                ex_fwd = unit(ex_meta.pts[0], ex_meta.pts[-1])
                ahead_ex = dot(sub(car.pos, ex_meta.pts[0]), ex_fwd)
                snap = self.graph.snap(car.pos, car.yaw, max_radius=3.5)
                if (
                    self.owner == vid
                    and car.is_cargo
                    and ahead_ex > car.length * 0.5 + 0.35
                    and snap is not None
                    and snap[0] == ex_lid
                    and self.gate_id is not None
                ):
                    if self._ask(interact_fn, vid, self.gate_id, "release"):
                        self.passed_cargo.add(vid)
                        self.jobs.pop(vid, None)
                        self.next_plan_time = now
                continue

            # Invalidate any job whose remaining path intersects newly closed lanes (allow scan's terminal static_closed stub).
            if map_changed and self._path_hits_closed(job.path, allow_scan_terminal=(job.name == "scan")):
                self.jobs.pop(vid, None)
                self.next_plan_time = now
                continue

            # Request roundabout entry when stopped cleanly at ANY assigned inbound arm (entry OR stage).
            if (
                job.name in ("entry", "stage")
                and car.is_cargo
                and self.scanned
                and self.owner == ""
                and self.gate_id is not None
                and abs(car.speed) < 0.12
            ):
                in_lid = str(job.arm["inbound_lane_id"])
                snap = self.graph.snap(car.pos, car.yaw, max_radius=3.0)
                if snap is not None and snap[0] == in_lid and math.dist(car.pos, job.path.points[-1]) < 1.5:
                    cross_path = self.graph.crossing_path(job.arm)
                    if cross_path is not None and self._ask(interact_fn, vid, self.gate_id, "request_entry"):
                        self.jobs[vid] = VehicleJob("cross", cross_path, self.gate_id, job.arm, priority=100)
                        self.next_plan_time = now
                        continue

            # Deliver berth once truck has passed roundabout, berth is precise, and truck stopped within 3 m.
            if (
                job.name == "deliver"
                and car.is_cargo
                and vid in self.passed_cargo
                and abs(car.speed) < 0.12
            ):
                b_obj = self._merged_obj(job.oid)
                b_pos = obj_position(b_obj)
                if is_precise(b_obj) and b_pos is not None and math.dist(car.pos, b_pos) < 2.90:
                    if self._ask(interact_fn, vid, job.oid, "deliver"):
                        self.delivered_cargo.add(vid)
                        self.delivered_berths.add(job.oid)
                        self.jobs.pop(vid, None)
                        self.next_plan_time = now

        # 5. Replan on stage change, timer, or whenever an active vehicle has no valid job.
        total_dest = int(task_state.get("total_destination_count") or 0)
        all_check_done = len(self.checkpoints_done) >= len(self.checkpoint_ids)
        self.finished = (
            total_dest > 0
            and len(self.delivered_cargo) >= total_dest
            and all_check_done
            and verified >= total_sig
        )

        stage_sig = (
            verified,
            self.scanned,
            tuple(sorted(self.checkpoints_done)),
            len(self.passed_cargo),
            len(self.delivered_cargo),
            self.graph.version,
            len(self.seen_objects),
        )
        if stage_sig != self.stage_sig:
            self.stage_sig = stage_sig
            self.next_plan_time = now

        if self.finished:
            self.jobs.clear()
        elif now >= self.next_plan_time or any(
            (not c.disabled and vid not in self.delivered_cargo and vid not in self.jobs)
            for vid, c in cars.items()
        ):
            self._replan()
            self.next_plan_time = now + 0.70

        # 6. Compute closed-loop per-vehicle controls with fleet-to-fleet conflict avoidance.
        outputs: dict[str, ControlOutput] = {}
        for vid, car in cars.items():
            job = self.jobs.get(vid)
            tracker = self.trackers[vid]

            # Safety guard: NEVER move into roundabout unless server confirms owner == vid and car is Cargo.
            # Allow wall_escape reverse even when job is None so an idle teammate yields to a blocked critical-path car!
            escaping_idle = (
                job is None
                and not car.disabled
                and vid not in holding_vids
                and vid not in self.delivered_cargo
                and self.wall_escape_until.get(vid, 0.0) > now
            )
            must_hold = (
                (job is None and not escaping_idle)
                or car.disabled
                or vid in holding_vids
                or (
                    job is not None
                    and job.name == "cross"
                    and (
                        self.owner != vid
                        or not car.is_cargo
                        or bool(self.graph.forbidden_lanes.intersection(job.path.lanes[job.path.index :]))
                    )
                )
            )
            if must_hold:
                self.pin_stuck_since.pop(vid, None)
                self.wall_escape_until.pop(vid, None)
                out = compute_control(
                    car,
                    None,
                    tracker,
                    lights,
                    [],
                    [],
                    dt,
                    cruise_mps=self.cruise_mps,
                )
                outputs[vid] = out
                continue

            # Assemble dynamic traffic = external dynamic obstacles + other fleet vehicles.
            traffic = list(dyn_obstacles)
            for ovid, other in cars.items():
                if ovid == vid:
                    continue
                # Critical-path priority inheritance (LaCAM-PC core idea): lower-priority explore cars yield wider/earlier
                # so signal/scan/cross vehicles glide through conflicts without unnecessary braking.
                j_pri = job.priority if job else -1
                o_job = self.jobs.get(ovid)
                o_pri = o_job.priority if o_job else -1
                if o_pri < j_pri and other.speed < 0.35 and math.dist(car.pos, other.pos) > 7.0:
                    continue
                ovel = move((0.0, 0.0), other.heading, other.speed)
                pri_pad_w = 0.35 if (o_pri >= j_pri + 15 and math.dist(car.pos, other.pos) < 24.0) else 0.0
                pri_pad_l = 1.80 if (o_pri >= j_pri + 15 and math.dist(car.pos, other.pos) < 24.0) else 0.0
                traffic.append(
                    DynamicObstacle(other.pos, ovel, other.width * 0.5 + pri_pad_w, other.length * 0.5 + pri_pad_l, "fleet")
                )

            # Wall-pinning / stuck reverse escape (2.5 s smooth GearMode.REVERSE, then replan).
            esc_until = self.wall_escape_until.get(vid, 0.0)
            if esc_until > now:
                a_meas = tracker.observe(car.speed, dt, yaw=car.yaw, reverse=True)
                rem_esc = esc_until - now
                rear_u = (-car.heading[0], -car.heading[1])
                rear_blocked = any(
                    so.clearance(move(car.pos, rear_u, car.length * 0.5 + d_chk)) < car.width * 0.5 + 0.25
                    for d_chk in (0.4, 1.2, 2.0)
                    for so in self.graph.static_objects
                    if math.dist(car.pos, so.pos) < 10.0
                ) or any(
                    abs(dot(sub(ob.pos, car.pos), perp_left(rear_u))) < car.width * 0.5 + ob.half_w + 0.45
                    and 0.0 < dot(sub(ob.pos, car.pos), rear_u) < car.length * 0.5 + ob.half_l + 2.2
                    for ob in traffic
                )
                v_esc = 0.0 if (rear_blocked or rem_esc <= 0.45) else 1.6
                if car.speed > 0.20:
                    thr, brk = tracker.compute_pedals(car.speed, 0.0, dt)
                    rev_flag = False
                    v_tgt_out = 0.0
                else:
                    thr, brk = tracker.compute_pedals(abs(car.speed), v_esc, dt)
                    rev_flag = True
                    v_tgt_out = -v_esc
                tracker.steering = clamp(
                    0.0, tracker.steering - STEER_RATE_LIMIT * dt, tracker.steering + STEER_RATE_LIMIT * dt
                )
                outputs[vid] = ControlOutput(
                    thr, brk, tracker.steering, v_tgt_out, "wall_escape", 0.0, False, a_meas, reverse=rev_flag
                )
                continue
            if vid in self.wall_escape_until:
                self.wall_escape_until.pop(vid, None)
                self.jobs.pop(vid, None)
                self.next_plan_time = now

            if job.name == "spoke_reverse":
                out = compute_control(
                    car,
                    job.path,
                    tracker,
                    lights,
                    traffic,
                    self.graph.static_objects,
                    dt,
                    cruise_mps=2.2,
                    extra_speed_zones=self.extra_speed_zones,
                    stop_margin_goal=0.25,
                    reverse=True,
                )
                outputs[vid] = out
                snap_rev = self.graph.snap(car.pos, car.yaw, max_radius=4.0, prefer_open=False)
                if (
                    out.off_path
                    or bool(self.graph.closed_lanes.intersection(job.path.lanes[job.path.index :]))
                    or (
                        (
                            job.path.remaining_length() < 1.5
                            or (
                                snap_rev is not None
                                and snap_rev[0] in self.graph.live_lanes
                                and job.path.remaining_length() < 5.0
                            )
                        )
                        and abs(car.speed) < 0.15
                    )
                ):
                    self.jobs.pop(vid, None)
                    self.next_plan_time = now
                continue

            # Path-aligned oncoming traffic yield before borrowing the opposite lane around a cone:
            # - checks upcoming [3..34 m] along planned path AND up to 16 m past path end into successor bypass lanes
            #   (catches explore goals ending 8 m before cone (68.3, 45.0) while turning on lane 441!)
            # - places yield stop >= car.length*0.5 + 1.2 m ahead (never skipped by controller) and 16.5 m before cone
            #   so the waiting vehicle stays 100% inside its own right lane before the 14.4 m bypass S-curve begins!
            extra_yields: list[DynamicObstacle] = []
            pts_p = job.path.points
            s_p = job.path.s
            idx_p = job.path.locate(car.pos) if pts_p else 0
            last_lids_next = (
                set(self.graph.next_lanes.get(job.path.lanes[-1], ()))
                if job.path.lanes
                else set()
            )
            u_end_p = unit(pts_p[max(0, len(pts_p) - 4)], pts_p[-1]) if len(pts_p) >= 2 else car.heading
            for cone in self.graph.cones:
                if math.dist(car.pos, cone.pos) > 42.0 or not pts_p:
                    continue
                best_ci = -1
                best_cd = 3.45
                s0_p = s_p[idx_p]
                for ci in range(idx_p, len(pts_p)):
                    ds_c = s_p[ci] - s0_p
                    if ds_c > 34.0:
                        break
                    if ds_c < 3.0:
                        continue
                    dc = math.dist(pts_p[ci], cone.pos)
                    if dc < best_cd:
                        best_cd = dc
                        best_ci = ci
                s_cone_est: float | None = None
                u_cone = u_end_p
                if best_ci >= 0:
                    u_cone = unit(pts_p[max(0, best_ci - 3)], pts_p[min(len(pts_p) - 1, best_ci + 3)])
                    if u_cone == (0.0, 0.0):
                        u_cone = car.heading
                    if job.path.bypass_flags[best_ci] or best_cd <= 1.85:
                        s_cone_est = s_p[best_ci]
                elif any(nl in self.graph.avoid_cones for nl in last_lids_next):
                    rel_end = sub(cone.pos, pts_p[-1])
                    lon_end = dot(rel_end, u_end_p)
                    lat_end = abs(dot(rel_end, perp_left(u_end_p)))
                    if 0.0 < lon_end < 16.0 and lat_end < 3.4 and (s_p[-1] - s0_p + lon_end) < 34.0:
                        s_cone_est = s_p[-1] + lon_end
                if s_cone_est is None:
                    continue
                # Only skip yield once ALREADY physically alongside the cone (<= 6.5 m, committed inside oncoming lane)!
                if job.path.bypass_flags[idx_p] and math.dist(car.pos, cone.pos) <= 6.5:
                    continue
                for ob in traffic:
                    ob_spd = math.hypot(*ob.vel)
                    if ob_spd < 0.35:
                        continue
                    if dot(ob.vel, u_cone) >= -0.45 * ob_spd:
                        continue
                    u_ob = (ob.vel[0] / ob_spd, ob.vel[1] / ob_spd)
                    rel_o = sub(cone.pos, ob.pos)
                    ahead_ob = dot(rel_o, u_ob)
                    lat_ob = abs(dot(rel_o, perp_left(u_ob)))
                    reach_win = max(36.0, ob_spd * 5.0 + 16.0)
                    if -5.0 < ahead_ob < reach_win and lat_ob < 6.0:
                        min_yield_s = s0_p + car.length * 0.5 + 1.8
                        target_yield_s = min(s_p[-1], max(min_yield_s, s_cone_est - 16.5))
                        j_y = idx_p
                        while j_y < len(pts_p) - 1 and s_p[j_y] < target_yield_s:
                            j_y += 1
                        extra_yields.append(DynamicObstacle(pts_p[j_y], (0.0, 0.0), 2.5, 1.0, "yield"))
                        break
            if extra_yields:
                traffic.extend(extra_yields)

            stop_margin = 0.40 if job.name in ("entry", "stage") else 0.25
            stop_goal = (job.name != "explore") or (job.path.remaining_length() < 1.5)
            out = compute_control(
                car,
                job.path,
                tracker,
                lights,
                traffic,
                self.graph.static_objects,
                dt,
                cruise_mps=self.cruise_mps,
                extra_speed_zones=self.extra_speed_zones,
                stop_margin_goal=stop_margin,
                stop_at_goal=stop_goal,
            )

            # Auto-recovery from off_path (NEVER stay frozen in off_path like old code!).
            if out.off_path and job.name != "cross":
                self.jobs.pop(vid, None)
                self.next_plan_time = now
            # Auto-recovery from reaching the end of an explore/probe/spoke path without finishing,
            # or early reverse once < 8 m of spoke survey point (full spoke already inside 30 m sensor) with no signal!
            elif job.name == "spoke_explore" and (
                (job.path.remaining_length() < 2.0 and abs(car.speed) < 0.25)
                or (
                    job.target is not None
                    and math.dist(car.pos, job.target) < 10.0
                    and not (
                        self.current_signal
                        and obj_position(self._merged_obj(self.current_signal)) is not None
                    )
                )
            ):
                for skey, spt in self.graph.spoke_survey_points.items():
                    if math.dist(car.pos, spt) < 10.0 or f"{skey[0]}:{skey[1]}" == job.oid:
                        self.covered_spoke.add(skey)
                        self.ever_covered_spoke.add(skey)
                self.jobs.pop(vid, None)
                self.next_plan_time = now
            elif job.name in ("explore", "probe") and job.path.remaining_length() < 3.0 and abs(car.speed) < 0.5:
                self.jobs.pop(vid, None)
                self.next_plan_time = now
            # Auto-recovery if a target job stopped past its path end while still outside interaction radius!
            elif (
                job.name in ("signal", "signal_pre", "deliver", "checkpoint", "scan")
                and job.target is not None
                and job.path.remaining_length() < 2.0
                and abs(car.speed) < 0.20
                and math.dist(car.pos, job.target) > (9.75 if job.name == "scan" else 2.95)
            ):
                self.jobs.pop(vid, None)
                self.next_plan_time = now
            # Auto-detour if blocked by persistent traffic (>12 s) or static_obs (>4 s) on a non-mutex job.
            elif out.reason in ("traffic", "static_obs") and abs(car.speed) < 0.12 and job.name not in ("cross", "entry", "stage"):
                since = self.stuck_since.setdefault(vid, now)
                # Detect nose-to-nose fleet deadlock (e.g. Patrol facing cone-bypassing Cargo): lower-tier car backs up!
                nose_yield = out.reason == "traffic" and any(
                    ovid != vid
                    and not other.disabled
                    and abs(other.speed) < 0.20
                    and math.dist(car.pos, other.pos) < 15.0
                    and dot(car.heading, other.heading) < -0.50
                    and ((not car.is_cargo and other.is_cargo) or (car.is_cargo == other.is_cargo and vid > ovid))
                    for ovid, other in self.cars.items()
                )
                # Priority inheritance deadlock breaker: if a stopped lower-priority/idle teammate blocks us for > 4.5 s,
                # push that teammate into wall_escape reverse so our critical-path vehicle passes cleanly!
                blocker_vid = next(
                    (
                        ovid
                        for ovid, other in self.cars.items()
                        if ovid != vid
                        and not other.disabled
                        and ovid not in self.delivered_cargo
                        and abs(other.speed) < 0.20
                        and math.dist(car.pos, other.pos) < 14.0
                        and (self.jobs.get(ovid) is None or self.jobs[ovid].priority < job.priority)
                    ),
                    None,
                )
                if out.reason == "traffic" and blocker_vid is not None and now - since > 4.5:
                    self.wall_escape_until[blocker_vid] = now + 2.5
                    self.detour_lane.pop(blocker_vid, None)
                    self.stuck_since.pop(vid, None)
                    continue
                wait_limit = 4.0 if out.reason == "static_obs" else (4.5 if nose_yield else 12.0)
                if now - since > wait_limit:
                    cur_lane = job.path.lanes[min(job.path.index, len(job.path.lanes) - 1)]
                    nxt_lane = next((ln for ln in job.path.lanes[job.path.index :] if ln != cur_lane), None)
                    # Only detour nxt_lane if cur_lane actually has an alternative exit (never seal a one-way street!).
                    if nxt_lane and len(self.graph.next_lanes.get(cur_lane, ())) > 1:
                        self.detour_lane[vid] = (nxt_lane, now + 20.0)
                    if out.reason == "static_obs":
                        self.wall_escape_until[vid] = now + 2.0
                    elif nose_yield:
                        self.wall_escape_until[vid] = now + 5.5
                    self.stuck_since.pop(vid, None)
                    self.jobs.pop(vid, None)
                    self.next_plan_time = now
            else:
                self.stuck_since.pop(vid, None)

            # Wall-pinning detection: positive throttle against unmapped curb/wall with zero motion for >= 2.5 s.
            if (
                job.name != "cross"
                and out.reason not in ("light", "traffic", "goal", "hold")
                and out.target_speed > 0.5
                and out.throttle > 0.15
                and abs(car.speed) < 0.10
            ):
                since_pin = self.pin_stuck_since.setdefault(vid, now)
                if now - since_pin >= 2.5:
                    self.wall_escape_until[vid] = now + 2.5
                    self.pin_stuck_since.pop(vid, None)
                    self.stuck_since.pop(vid, None)
            else:
                self.pin_stuck_since.pop(vid, None)

            outputs[vid] = out

        self.last_outputs = outputs
        return outputs

    def estimate_path_eta(
        self,
        path: PlannedPath,
        car: VehicleState,
        *,
        from_current: bool = False,
        dwell_s: float = 0.5,
    ) -> float:
        """Estimate time (seconds) to reach and confirm path goal using live lights & segment speeds."""
        if not path.points:
            return 999.0
        lo = min(path.index, len(path.points) - 1) if from_current else 0
        s_lo = path.s[lo]
        rem_len = max(0.0, path.s[-1] - s_lo)
        v_nom = min(self.cruise_mps, 7.6 if car.is_cargo else 7.8)
        # Approximate speed-zone & cone-bypass fractions along remaining path.
        n_rem = max(1, len(path.points) - lo)
        n_sl = sum(1 for f in path.speed_flags[lo:] if f)
        n_bp = sum(1 for f in path.bypass_flags[lo:] if f)
        frac_sl = n_sl / n_rem
        frac_bp = n_bp / n_rem
        frac_nom = max(0.0, 1.0 - frac_sl - frac_bp)
        t_drive = rem_len * (frac_nom / max(2.5, v_nom) + frac_sl / 3.6 + frac_bp / 2.5)
        # Add cornering / turn-deceleration time (~1.2 s per >= 50-deg corner over ~13 m chord span).
        pts_p = path.points
        n_pts = len(pts_p)
        t_turn = 0.0
        ti = lo + 8
        while ti + 8 < n_pts:
            u1 = unit(pts_p[ti - 8], pts_p[ti])
            u2 = unit(pts_p[ti], pts_p[ti + 8])
            if dot(u1, u2) < 0.65:
                t_turn += 1.2
                ti += 18
            else:
                ti += 4
        # Add realistic light waits (exact live phase for near lights, expected wait for distant lit junctions).
        t_light = 0.0
        lights = self.last_lights
        for stop_s, rid in path.stops:
            d_s = stop_s - s_lo
            if d_s < 0.0 or rid not in self.graph.lit_roads:
                continue
            l_meta = next((self.graph.lanes[l] for l in self.graph.road_lanes.get(rid, ()) if l in self.graph.lanes), None)
            is_right = bool(l_meta and l_meta.is_lit_right)
            if rid in lights and d_s < 110.0:
                lt = lights[rid]
                color = str(lt.get("color", "")).lower()
                rem_chg = float(lt.get("seconds_until_change", 10.0))
                t_arr = d_s / max(3.5, v_nom * 0.85)
                if color == "green":
                    if t_arr + 2.0 > rem_chg:
                        t_light += 14.0 if not is_right else 19.0
                else:
                    wait_now = max(0.0, rem_chg - t_arr)
                    t_light += wait_now if wait_now <= 25.0 else 15.0
            else:
                t_light += 16.0 if is_right else 10.5
        return t_drive + t_turn + t_light + dwell_s

    def _replan(self) -> None:
        cars = self.cars
        g = self.graph

        # Wraparound exploration coverage ONLY after ALL live cells AND ALL spokes have been visited at least once.
        all_live_ever_done = bool(g.cell_points) and {
            g.survey_cell[k] for k in self.ever_covered_survey if k in g.survey_cell
        }.issuperset(g.cell_points)
        all_spokes_ever_done = (not g.spoke_survey_points) or self.ever_covered_spoke.issuperset(g.spoke_survey_points)
        if all_live_ever_done and all_spokes_ever_done and self.covered_survey.issuperset(g.survey_points):
            self.covered_survey.clear()
            self.ever_covered_survey.clear()
            self.ever_interacted_survey.clear()
            self.cell_last_seen_t.clear()
            self.covered_spoke.clear()
            self.ever_covered_spoke.clear()

        old_jobs = self.jobs
        new_jobs: dict[str, VehicleJob] = {
            vid: j
            for vid, j in old_jobs.items()
            if j.name in ("cross", "spoke_reverse") and vid in cars and not cars[vid].disabled
        }
        free_vids = sorted(
            vid
            for vid, c in cars.items()
            if not c.disabled and vid not in self.delivered_cargo and vid not in new_jobs
        )
        if not free_vids:
            self.jobs = new_jobs
            return

        # Cache per-vehicle Dijkstra trees (separate safe tree for Patrol vs Cargo, and transit light-avoidance).
        trees: dict[tuple[str, bool, bool], Any] = {}

        def get_tree(vid: str, allow_feeder: bool, avoid_lights: bool = False) -> Any:
            key = (vid, allow_feeder, avoid_lights)
            if key not in trees:
                c = cars[vid]
                excl: set[str] = set()
                det = self.detour_lane.get(vid)
                if det and det[1] > self.time:
                    excl.add(det[0])
                trees[key] = g.tree(
                    c.pos,
                    c.yaw,
                    allow_entry=c.is_cargo,
                    allow_feeder=allow_feeder,
                    exclude=excl,
                    avoid_lights=avoid_lights,
                    min_turn_radius=9.6 if c.is_cargo else 6.1,
                )
            return trees[key]

        # Build prioritized task specs purely from API state & observations.
        tasks: list[TaskSpec] = []
        all_oids = list(dict.fromkeys([*self.shared.keys(), *self.seen_objects.keys()]))
        known_all = {oid: self._merged_obj(oid) for oid in all_oids}

        # 1. Active signal (highest priority) + pre-positioning on seen next signals.
        if self.current_signal:
            sig_obj = self._merged_obj(self.current_signal)
            sig_pos = obj_position(sig_obj)
            if sig_pos is not None:
                tasks.append(
                    TaskSpec(
                        name="signal",
                        oid=self.current_signal,
                        target=sig_pos,
                        priority=90,
                        radius=2.95,
                        allow_terminal_ext=True,
                    )
                )
            # Pre-position spare vehicles toward other already-seen locked signals ONLY once current signal is found.
            if sig_pos is not None:
                for sid in self.signals:
                    if sid == self.current_signal:
                        continue
                    so = self.seen_objects.get(sid) or self.shared.get(sid) or {}
                    if str(so.get("state", "")).lower() in ("verified", "completed"):
                        continue
                    spos = obj_position(so)
                    if spos is not None:
                        tasks.append(
                            TaskSpec(
                                name="signal_pre",
                                oid=sid,
                                target=spos,
                                priority=55,
                                radius=2.95,
                                allow_terminal_ext=True,
                            )
                        )

        # 2. Roadblock scan (or barricade probe once scan is open, or pre-position ONLY if final signal is already found).
        cur_sig_known = (
            self.current_signal is not None
            and obj_position(self._merged_obj(self.current_signal)) is not None
        )
        if not self.scanned and (
            self.scan_open
            or (self.signals and self.current_signal == self.signals[-1] and cur_sig_known and len(free_vids) >= 2)
        ):
            rb_found = False
            for oid, o in known_all.items():
                if self._is_scan_candidate(o):
                    rpos = obj_position(o)
                    if rpos is not None:
                        rb_found = True
                        tasks.append(
                            TaskSpec(
                                name="scan",
                                oid=oid,
                                target=rpos,
                                priority=85 if self.scan_open else 60,
                                radius=9.75,
                                is_scan=True,
                                cargo_penalty=20.0 if self.scan_open else 120.0,
                            )
                        )
                        break
            if not rb_found:
                for p_idx, probe_pt in enumerate(g.barricade_probe_points()[:2]):
                    tasks.append(
                        TaskSpec(
                            name="probe",
                            oid=f"probe_{p_idx}",
                            target=probe_pt,
                            priority=65 if self.scan_open else 45,
                            radius=3.5,
                            require_live=True,
                            cargo_penalty=20.0 if self.scan_open else 120.0,
                        )
                    )

        # 3. Checkpoint O (300 pts; defer for <=2-car fleets until signals found or car is < 120 m away).
        has_patrol = any(not cars[v].is_cargo for v in free_vids)
        for cid in self.checkpoint_ids:
            if cid in self.checkpoints_done:
                continue
            cpos = obj_position(self.shared.get(cid, {}))
            if cpos is not None:
                if len(free_vids) <= 2 and self.verified < self.total_sig and not cur_sig_known:
                    near_vids = {v for v in free_vids if math.dist(cars[v].pos, cpos) < 120.0}
                    if not near_vids:
                        continue
                    tasks.append(
                        TaskSpec(
                            name="checkpoint",
                            oid=cid,
                            target=cpos,
                            priority=70,
                            radius=2.65,
                            require_live=True,
                            exclude_vids=set(free_vids) - near_vids,
                            cargo_penalty=90.0 if has_patrol else 0.0,
                        )
                    )
                else:
                    prio_chk = 45 if (len(free_vids) <= 2 and self.verified < self.total_sig) else 70
                    tasks.append(
                        TaskSpec(
                            name="checkpoint",
                            oid=cid,
                            target=cpos,
                            priority=prio_chk,
                            radius=2.65,
                            require_live=True,
                            cargo_penalty=90.0 if has_patrol else 0.0,
                        )
                    )

        # 4. Berth delivery & observation convergence (after scan, or whenever known).
        for oid, o in known_all.items():
            if not is_berth_object(o) or oid in self.delivered_berths:
                continue
            if str(o.get("state", "")).lower() in ("completed", "delivered"):
                continue
            bpos = obj_position(o)
            if bpos is None:
                continue
            if is_precise(o) and o.get("position") is not None:
                tasks.append(
                    TaskSpec(
                        name="deliver",
                        oid=oid,
                        target=xy(o["position"]),
                        priority=95,
                        radius=2.65,
                        eligible_roles=frozenset({"cargo"}),
                        allow_terminal_ext=True,
                        exclude_vids=set(free_vids) - self.passed_cargo,
                    )
                )
            elif "report_observation" in self.allowed_actions:
                lv_idx = int(o.get("information_level_index") or 0)
                already = {v for (v, o2, lv) in self.reported_levels if o2 == oid and lv == lv_idx}
                n_slots = max(1, 2 - len(already))
                for slot_i in range(n_slots):
                    tasks.append(
                        TaskSpec(
                            name="observe",
                            oid=f"{oid}#obs{slot_i}",
                            target=bpos,
                            priority=75,
                            radius=22.0,
                            exclude_vids=already,
                            cargo_penalty=30000.0,
                        )
                    )

        # 5. Roundabout entry (1 active truck at a time) + parallel staging for other unpassed Cargo trucks.
        if self.gate_id and g.arms:
            unpassed = [v for v in free_vids if cars[v].is_cargo and v not in self.passed_cargo]
            want_entry = self.scanned and not self.owner and not any(j.name == "cross" for j in new_jobs.values())
            if want_entry and unpassed:
                tasks.append(
                    TaskSpec(
                        name="entry",
                        oid=self.gate_id,
                        target=None,
                        priority=88,
                        eligible_roles=frozenset({"cargo"}),
                        exclude_vids=set(self.passed_cargo),
                    )
                )
            if self.scan_open or self.scanned:
                stage_slots = max(0, min(len(unpassed) - (1 if want_entry else 0), len(g.arms) - (1 if want_entry else 0)))
                for idx_s in range(stage_slots):
                    tasks.append(
                        TaskSpec(
                            name="stage",
                            oid=f"{self.gate_id}_stage_{idx_s}",
                            target=None,
                            priority=50,
                            eligible_roles=frozenset({"cargo"}),
                            exclude_vids=set(self.passed_cargo),
                        )
                    )

        # Build V x T cost matrix & cached candidate paths (with ETA & audit metadata for dynamic handoff/logging).
        cand_paths: dict[tuple[str, int], tuple[PlannedPath, dict[str, Any]]] = {}
        cand_meta: dict[tuple[str, int], dict[str, Any]] = {}
        cost_matrix: list[list[float]] = []

        # Track arms already reserved by crossing jobs & known undelivered berth positions.
        used_arms = {j.arm.get("arm") for j in new_jobs.values() if j.arm}
        undeliv_berths: list[tuple[str, Point2]] = [
            (oid, bp)
            for oid, o in known_all.items()
            if is_berth_object(o)
            and oid not in self.delivered_berths
            and str(o.get("state", "")).lower() not in ("completed", "delivered")
            and (bp := obj_position(o)) is not None
        ]
        berth_pts = [bp for _, bp in undeliv_berths]

        # Joint makespan optimizer (min max(t_i)) for multi-Cargo roundabout order x berth assignment (v2/v3).
        makespan_first_entry: str | None = None
        makespan_berth: dict[str, str] = {}
        active_cargo = [v for v in free_vids if cars[v].is_cargo and v not in self.delivered_cargo]
        if self.scanned and 2 <= len(active_cargo) <= 3 and len(undeliv_berths) >= len(active_cargo):
            berth_slice = undeliv_berths[: len(active_cargo)]
            t_arm_map: dict[str, tuple[float, Point2]] = {}
            for cv in active_cargo:
                if cv in self.passed_cargo:
                    t_arm_map[cv] = (0.0, cars[cv].pos)
                else:
                    tr_c = get_tree(cv, allow_feeder=True, avoid_lights=True)
                    best_e: tuple[float, Point2] | None = None
                    for arm in g.arms:
                        p_e = g.entry_route(tr_c, arm, cars[cv].length)
                        ex_m = g.lanes.get(str(arm.get("exit_lane_id", "")))
                        if p_e is not None and ex_m is not None:
                            t_a = p_e.cost / 5.5
                            if best_e is None or t_a < best_e[0]:
                                best_e = (t_a, ex_m.pts[-1])
                    if best_e is not None:
                        t_arm_map[cv] = best_e
            if len(t_arm_map) == len(active_cargo):
                unpassed_c = [cv for cv in active_cargo if cv not in self.passed_cargo]
                best_ms: tuple[float, float, str | None, dict[str, str]] | None = None
                orders = list(permutations(unpassed_c)) if unpassed_c else [()]
                for ord_cross in orders:
                    t_rel: dict[str, float] = {cv: 0.0 for cv in active_cargo if cv in self.passed_cargo}
                    prev_rel = 0.0
                    for cv in ord_cross:
                        t_rel[cv] = max(t_arm_map[cv][0], prev_rel) + 12.0
                        prev_rel = t_rel[cv]
                    for b_perm in permutations(berth_slice):
                        fins: list[float] = []
                        b_assign: dict[str, str] = {}
                        for cv, (boid, bpos) in zip(active_cargo, b_perm):
                            b_assign[cv] = boid
                            t_post = math.dist(t_arm_map[cv][1], bpos) * 1.25 / 5.5
                            fins.append(t_rel[cv] + t_post)
                        key_ms = (max(fins), sum(fins))
                        if best_ms is None or key_ms < (best_ms[0], best_ms[1]):
                            best_ms = (key_ms[0], key_ms[1], ord_cross[0] if ord_cross else None, b_assign)
                if best_ms is not None:
                    makespan_first_entry = best_ms[2]
                    makespan_berth = best_ms[3]

        for vid in free_vids:
            car = cars[vid]
            role = "cargo" if car.is_cargo else "patrol"
            old = old_jobs.get(vid)
            row: list[float] = []
            for t_idx, ts in enumerate(tasks):
                if role not in ts.eligible_roles or vid in ts.exclude_vids:
                    row.append(BIG_COST)
                    continue

                path: PlannedPath | None = None
                arm_chosen: dict[str, Any] = {}
                route_audit: list[dict[str, Any]] = []
                is_reused = False

                # Reuse valid existing job path if target hasn't moved AND no extreme detour invites a better route.
                reuse_r = ts.radius if ts.name in ("signal", "signal_pre", "deliver", "checkpoint") else ts.radius + 0.5
                high_detour_old = (
                    old is not None
                    and ts.name in ("signal", "signal_pre", "scan")
                    and ts.target is not None
                    and old.path.remaining_length() > 220.0
                    and (
                        old.path.remaining_length() > max(240.0, 2.2 * math.dist(car.pos, ts.target))
                        if ts.name == "scan"
                        else math.dist(car.pos, ts.target) < 80.0
                    )
                )
                stalled_off_target = (
                    old is not None
                    and ts.target is not None
                    and old.path.remaining_length() < 2.0
                    and abs(car.speed) < 0.25
                    and math.dist(car.pos, ts.target) > reuse_r
                )
                if (
                    old is not None
                    and old.name == ts.name
                    and old.oid == ts.oid
                    and not high_detour_old
                    and not stalled_off_target
                    and not self._path_hits_closed(old.path, allow_scan_terminal=(ts.name == "scan"))
                    and (ts.target is None or math.dist(old.path.points[-1], ts.target) <= reuse_r)
                ):
                    path = old.path
                    arm_chosen = old.arm
                    is_reused = True
                elif ts.name in ("entry", "stage"):
                    tr = get_tree(vid, allow_feeder=True, avoid_lights=True)
                    best_arm_opt: tuple[float, PlannedPath, dict[str, Any]] | None = None
                    for arm in g.arms:
                        if ts.name == "stage" and arm.get("arm") in used_arms:
                            continue
                        p_ent = g.entry_route(
                            tr, arm, car.length, min_turn_radius=9.6 if car.is_cargo else 6.1
                        )
                        if p_ent is not None and g.crossing_path(arm) is not None:
                            ex_meta = g.lanes.get(str(arm.get("exit_lane_id", "")))
                            pref_bid = makespan_berth.get(vid)
                            pref_bpts = [bp for boid, bp in undeliv_berths if boid == pref_bid] or berth_pts
                            if ex_meta is not None and pref_bpts:
                                post_bias = 1.8 * min(math.dist(ex_meta.pts[-1], bp) for bp in pref_bpts)
                            else:
                                post_bias = 0.0 if arm.get("arm") in ("E", "W") else 25.0
                            sc = p_ent.cost + post_bias
                            if best_arm_opt is None or sc < best_arm_opt[0]:
                                best_arm_opt = (sc, p_ent, arm)
                    if best_arm_opt is not None:
                        _, path, arm_chosen = best_arm_opt
                else:
                    assert ts.target is not None
                    # 3-tier feeder-safe interaction-region routing: legal in-lane offset & direct lanes first!
                    tr_live = get_tree(vid, allow_feeder=False, avoid_lights=True)
                    r_fillet = 9.6 if car.is_cargo else 6.1
                    v_w = car.width if ts.name in ("signal", "signal_pre", "deliver", "checkpoint") else 0.0
                    path = g.route(
                        tr_live,
                        ts.target,
                        radius=ts.radius,
                        require_live=True,
                        allow_terminal_ext=False,
                        min_turn_radius=r_fillet,
                        vehicle_width=v_w,
                        audit=route_audit if ts.name in ("signal", "signal_pre") else None,
                    )
                    # High-detour anomaly check: compare with direct (avoid_lights=False) legal route by ETA!
                    d_eucl_t = math.dist(car.pos, ts.target)
                    if (
                        ts.name in ("signal", "signal_pre", "deliver")
                        and path is not None
                        and path.s[-1] > max(180.0, 4.5 * d_eucl_t)
                    ):
                        tr_dir = get_tree(vid, allow_feeder=False, avoid_lights=False)
                        p_dir = g.route(
                            tr_dir,
                            ts.target,
                            radius=ts.radius,
                            require_live=True,
                            allow_terminal_ext=False,
                            min_turn_radius=r_fillet,
                            vehicle_width=v_w,
                        )
                        if p_dir is not None and self.estimate_path_eta(p_dir, car) + 2.0 < self.estimate_path_eta(path, car):
                            path = p_dir
                    if path is None and not ts.require_live:
                        path = g.route(
                            tr_live,
                            ts.target,
                            radius=ts.radius,
                            require_live=False,
                            allow_terminal_ext=False,
                            min_turn_radius=r_fillet,
                            vehicle_width=v_w,
                        )
                    # High-detour anomaly check for scan (which lands on non-live predecessor lanes before closed roads).
                    if ts.is_scan and path is not None and path.s[-1] > 240.0:
                        tr_dir_sc = get_tree(vid, allow_feeder=False, avoid_lights=False)
                        p_dir_sc = g.route(
                            tr_dir_sc,
                            ts.target,
                            radius=ts.radius,
                            require_live=False,
                            allow_terminal_ext=False,
                            min_turn_radius=r_fillet,
                            vehicle_width=v_w,
                        )
                        if p_dir_sc is not None and self.estimate_path_eta(p_dir_sc, car) < self.estimate_path_eta(path, car):
                            path = p_dir_sc
                    if path is None and not ts.require_live:
                        entry_stops = g.entry_stop_points()
                        patrol_safe = (
                            ts.name in ("signal", "signal_pre")
                            and (not entry_stops or min(math.dist(ts.target, es) for es in entry_stops) >= 18.0)
                        )
                        if car.is_cargo or patrol_safe:
                            tr_all = get_tree(vid, allow_feeder=True, avoid_lights=True)
                            p_try = g.route(
                                tr_all,
                                ts.target,
                                radius=ts.radius,
                                require_live=False,
                                allow_terminal_ext=False,
                                min_turn_radius=r_fillet,
                                vehicle_width=v_w,
                            )
                            if p_try is not None and (
                                car.is_cargo
                                or (
                                    not g.entry_lanes.intersection(p_try.lanes)
                                    and not g.ring_lanes.intersection(p_try.lanes)
                                    and (
                                        not entry_stops
                                        or min(math.dist(p_try.points[-1], es) for es in entry_stops) >= 18.0
                                    )
                                )
                            ):
                                path = p_try
                    if ts.allow_terminal_ext and (
                        path is None or (ts.name in ("signal", "signal_pre") and path.cost > 260.0)
                    ):
                        p_alt = g.route(
                            tr_live,
                            ts.target,
                            radius=ts.radius,
                            require_live=True,
                            allow_terminal_ext=True,
                            min_turn_radius=r_fillet,
                            vehicle_width=v_w,
                        )
                        if p_alt is not None and (path is None or p_alt.cost < path.cost):
                            path = p_alt
                        if path is None and not ts.require_live:
                            path = g.route(
                                tr_live,
                                ts.target,
                                radius=ts.radius,
                                require_live=False,
                                allow_terminal_ext=True,
                                min_turn_radius=r_fillet,
                                vehicle_width=v_w,
                            )
                        if path is None and not ts.require_live:
                            entry_stops_ext = g.entry_stop_points()
                            patrol_ext_safe = (
                                ts.name in ("signal", "signal_pre")
                                and (
                                    not entry_stops_ext
                                    or min(math.dist(ts.target, es) for es in entry_stops_ext) >= 18.0
                                )
                            )
                            if car.is_cargo or patrol_ext_safe:
                                tr_all = get_tree(vid, allow_feeder=True, avoid_lights=True)
                                p_ext = g.route(
                                    tr_all,
                                    ts.target,
                                    radius=ts.radius,
                                    require_live=False,
                                    allow_terminal_ext=True,
                                    min_turn_radius=r_fillet,
                                    vehicle_width=v_w,
                                )
                                if p_ext is not None and (
                                    car.is_cargo
                                    or (
                                        not g.entry_lanes.intersection(p_ext.lanes)
                                        and not g.ring_lanes.intersection(p_ext.lanes)
                                        and (
                                            not entry_stops_ext
                                            or min(math.dist(p_ext.points[-1], es) for es in entry_stops_ext) >= 18.0
                                        )
                                    )
                                ):
                                    path = p_ext
                    if path is None and ts.is_scan:
                        tr_scan = get_tree(vid, allow_feeder=False, avoid_lights=True)
                        path = g.scan_approach(tr_scan, ts.target, scan_dist=9.75)
                        if path is not None and path.s[-1] > 240.0:
                            tr_scan_dir = get_tree(vid, allow_feeder=False, avoid_lights=False)
                            p_sd = g.scan_approach(tr_scan_dir, ts.target, scan_dist=9.75)
                            if p_sd is not None and self.estimate_path_eta(p_sd, car) < self.estimate_path_eta(path, car):
                                path = p_sd
                        if path is None:
                            path = g.route(
                                tr_scan,
                                ts.target,
                                radius=18.0,
                                require_live=True,
                                min_turn_radius=r_fillet,
                            )
                    # If high_detour_old triggered re-evaluation, keep old path unless new path saves > 60 m!
                    if (
                        high_detour_old
                        and old is not None
                        and not self._path_hits_closed(old.path, allow_scan_terminal=(ts.name == "scan"))
                        and math.dist(old.path.points[-1], ts.target) <= reuse_r
                        and (path is None or path.s[-1] + 60.0 >= old.path.remaining_length())
                    ):
                        path = old.path
                        arm_chosen = old.arm
                        is_reused = True

                if path is None:
                    row.append(BIG_COST)
                    continue

                cand_paths[(vid, t_idx)] = (path, arm_chosen)
                # Consistent ETA-based cost across BOTH incumbent & challengers (fixes remaining_length vs light-cost skew!).
                dwell_t = 1.5 if ts.name == "deliver" else 0.5
                eta_s = self.estimate_path_eta(path, car, from_current=is_reused, dwell_s=dwell_t)
                rem_len_m = path.remaining_length() if is_reused else path.s[-1]
                base_c = eta_s * 6.0
                if car.is_cargo:
                    base_c += ts.cargo_penalty
                else:
                    base_c += ts.patrol_penalty
                    # Discourage sending a Patrol car onto a one-way roundabout feeder if Cargo can take it.
                    if path.lanes and path.lanes[-1] in g.feeder_only_lanes:
                        base_c += 180.0
                same_mission = (
                    old is not None
                    and old.oid == ts.oid
                    and (
                        old.name == ts.name
                        or {old.name, ts.name} == {"signal", "signal_pre"}
                        or {old.name, ts.name} == {"entry", "stage"}
                    )
                )
                sticky_bonus = 0.0
                if same_mission:
                    # Dynamic ETA hysteresis: lock in near-confirmation cars (<=14 s) to prevent stealing,
                    # hold steady on normal legs (12 s), and TAPER DOWN on long detours (>45 s) so an incumbent
                    # stuck on a 70..120 s loop readily hands off or swaps with a better-positioned teammate!
                    if ts.name == "signal":
                        if eta_s <= 14.0:
                            hyst_s = 28.0
                        elif eta_s <= 45.0:
                            hyst_s = 16.0
                        else:
                            # Keep floor >= 13 s (> traffic-light phase noise) so signal doesn't ping-pong 4x on lights,
                            # while genuine cross-fleet swaps (> 25 s net ETA gain) still trigger immediately.
                            hyst_s = max(13.0, 16.0 - 0.08 * (eta_s - 45.0))
                        if self.time < self.signal_handoff_until.get(ts.oid, 0.0):
                            hyst_s += 12.0
                        sticky_bonus = hyst_s * 6.0
                    elif ts.name in ("checkpoint", "scan", "entry", "deliver"):
                        hyst_s = 18.0 if eta_s <= 14.0 else max(10.0, 15.0 - 0.08 * max(0.0, eta_s - 40.0))
                        sticky_bonus = hyst_s * 6.0
                    else:
                        sticky_bonus = 60.0
                    base_c -= sticky_bonus
                if ts.name == "entry" and makespan_first_entry == vid:
                    base_c -= 220.0
                if ts.name == "deliver" and makespan_berth.get(vid) == ts.oid:
                    base_c -= 320.0
                cand_meta[(vid, t_idx)] = {
                    "eta_s": round(eta_s, 2),
                    "len_m": round(rem_len_m, 1),
                    "sticky": round(sticky_bonus, 1),
                    "cost": round(base_c, 1),
                    "audit": route_audit[:6],
                }
                row.append(base_c - ts.priority * 1000.0)
            cost_matrix.append(row)

        # Guard: if scan is open (not yet scanned) and a Cargo truck is already scanning or beats EVERY Patrol on
        # scan ETA by > 12 s, release that Cargo truck's pre-scan stage slot so stage never steals an active scanner!
        if self.scan_open and not self.scanned and cost_matrix:
            scan_cols_o = [i for i, ts in enumerate(tasks) if ts.name == "scan"]
            stage_cols_o = [i for i, ts in enumerate(tasks) if ts.name == "stage"]
            if scan_cols_o and stage_cols_o:
                sc_c = scan_cols_o[0]
                best_p = min(
                    (cost_matrix[ri][sc_c] for ri, v in enumerate(free_vids) if not cars[v].is_cargo),
                    default=BIG_COST,
                )
                cargo_scans = [
                    (cost_matrix[ri][sc_c], ri, v)
                    for ri, v in enumerate(free_vids)
                    if cars[v].is_cargo and cost_matrix[ri][sc_c] < BIG_COST * 0.5
                ]
                if cargo_scans:
                    best_c, best_c_ri, best_c_vid = min(cargo_scans)
                    holding_scan = old_jobs.get(best_c_vid) is not None and old_jobs[best_c_vid].name == "scan"
                    if (holding_scan and best_p - best_c > -12.0) or (best_p - best_c > 72.0):
                        for st_c in stage_cols_o:
                            cost_matrix[best_c_ri][st_c] = BIG_COST
        if not self.scan_open and cost_matrix:
            sig_cols = [i for i, ts in enumerate(tasks) if ts.name == "signal"]
            scan_cols = [i for i, ts in enumerate(tasks) if ts.name == "scan"]
            if sig_cols and scan_cols and all(
                all(r[sc] >= BIG_COST * 0.5 for r in cost_matrix) for sc in sig_cols
            ):
                for r in cost_matrix:
                    for sc_col in scan_cols:
                        r[sc_col] = BIG_COST

        matched_vids: set[str] = set()
        for r_idx, c_idx in hungarian_min_cost(cost_matrix):
            vid = free_vids[r_idx]
            ts = tasks[c_idx]
            path, arm_chosen = cand_paths[(vid, c_idx)]
            old_j = old_jobs.get(vid)
            new_jobs[vid] = VehicleJob(
                name=ts.name,
                path=path,
                oid=ts.oid,
                arm=arm_chosen,
                target=ts.target,
                priority=ts.priority,
            )
            if arm_chosen:
                used_arms.add(arm_chosen.get("arm"))
            matched_vids.add(vid)
            if ts.name == "signal":
                prev_owner = self.signal_owner.get(ts.oid)
                if prev_owner is not None and prev_owner != vid:
                    self.signal_handoff_until[ts.oid] = self.time + 12.0
                self.signal_owner[ts.oid] = vid
            # Emit structured decision log on mission transition, handoff, or extreme detour anomaly.
            cm = cand_meta.get((vid, c_idx), {})
            d_eucl = math.dist(cars[vid].pos, ts.target) if ts.target is not None else 0.0
            detour_ratio = (cm.get("len_m", 0.0) / max(1.0, d_eucl)) if d_eucl > 1.0 else 1.0
            changed_job = (old_j is None) or (old_j.name != ts.name) or (old_j.oid != ts.oid)
            is_high_detour = (
                ts.name in ("signal", "signal_pre")
                and d_eucl < 45.0
                and cm.get("len_m", 0.0) > max(180.0, 4.5 * d_eucl)
            )
            det_key = (vid, ts.oid)
            log_detour = False
            if is_high_detour:
                prev_det_len = self._last_detour_log.get(det_key)
                cur_det_len = cm.get("len_m", 0.0)
                if prev_det_len is None or abs(cur_det_len - prev_det_len) > 80.0:
                    log_detour = True
                    self._last_detour_log[det_key] = cur_det_len
            elif det_key in self._last_detour_log and changed_job:
                self._last_detour_log.pop(det_key, None)
            if changed_job or log_detour:
                alt_cars = [
                    {
                        "vid": ov,
                        "eta_s": cand_meta[(ov, c_idx)]["eta_s"],
                        "len_m": cand_meta[(ov, c_idx)]["len_m"],
                        "sticky": cand_meta[(ov, c_idx)]["sticky"],
                    }
                    for ov in free_vids
                    if (ov, c_idx) in cand_meta
                ]
                self._record_decision(
                    "high_detour" if is_high_detour else "assign",
                    vid=vid,
                    role="cargo" if cars[vid].is_cargo else "patrol",
                    job=ts.name,
                    prev_job=f"{old_j.name}:{old_j.oid}" if old_j else "none",
                    oid=ts.oid,
                    cur_lane=path.lanes[min(path.index, len(path.lanes) - 1)] if path.lanes else "",
                    end_lane=path.lanes[-1] if path.lanes else "",
                    target=[round(ts.target[0], 1), round(ts.target[1], 1)] if ts.target else [],
                    plan_end=[round(path.points[-1][0], 1), round(path.points[-1][1], 1)] if path.points else [],
                    euclid_m=round(d_eucl, 1),
                    path_len_m=cm.get("len_m", 0.0),
                    detour_ratio=round(detour_ratio, 2),
                    eta_s=cm.get("eta_s", 0.0),
                    sticky=cm.get("sticky", 0.0),
                    fleet_eta=alt_cars,
                    rejections=[a for a in cm.get("audit", []) if "reject" in a][:4],
                )

        # Assign remaining idle vehicles to coordinated frontier exploration on live_lanes.
        reserved_goals = [j.path.points[-1] for j in new_jobs.values()]
        planned_cover: set[tuple[str, int]] = set()
        planned_cells: set[int] = set()
        # Prune expired reservations AND release stale reservations of vehicles being re-planned now.
        self.reserved_cells = {
            cid: (rvid, exp)
            for cid, (rvid, exp) in self.reserved_cells.items()
            if exp > self.time and rvid in new_jobs and rvid in cars and not cars[rvid].disabled
        }
        res_ttl = 10.0

        def _mark_path_cover(path_obj: PlannedPath, owner_vid: str = "") -> None:
            rem_lanes = path_obj.lanes[path_obj.index :]
            if not rem_lanes:
                return
            seen_l: set[str] = set()
            for ln_id in rem_lanes:
                if ln_id in seen_l:
                    continue
                seen_l.add(ln_id)
                vis_c = g.lane_vis_cells.get(ln_id)
                if vis_c:
                    planned_cells.update(vis_c)
                    if owner_vid:
                        for cid_r in vis_c:
                            self.reserved_cells[cid_r] = (owner_vid, self.time + res_ttl)

        for jvid, j in new_jobs.items():
            _mark_path_cover(j.path, jvid)
            if j.name == "spoke_explore" and ":" in j.oid:
                slid_j, sidx_j = j.oid.rsplit(":", 1)
                if sidx_j.isdigit():
                    planned_cover.add((slid_j, int(sidx_j)))

        # Pre-commit ALL retained active spoke_explore & explore jobs across all free_vids BEFORE any
        # vehicle picks a new frontier target — guarantees order-independence and kills multi-car conga lines!
        for ovid in free_vids:
            if ovid in matched_vids or ovid in new_jobs:
                continue
            oj = old_jobs.get(ovid)
            if oj is None or g.closed_lanes.intersection(oj.path.lanes[oj.path.index :]):
                continue
            if (
                oj.name == "spoke_explore"
                and oj.path.remaining_length() > 2.0
                and self.verified < self.total_sig
                and not cur_sig_known
            ):
                new_jobs[ovid] = oj
                reserved_goals.append(oj.path.points[-1])
                _mark_path_cover(oj.path, ovid)
                if ":" in oj.oid:
                    slid_o, sidx_o = oj.oid.rsplit(":", 1)
                    if sidx_o.isdigit():
                        planned_cover.add((slid_o, int(sidx_o)))
                continue
            turning_now = abs(self.trackers[ovid].steering) > 0.35 if ovid in self.trackers else False
            if oj.name == "checkpoint" and turning_now and oj.path.remaining_length() > 5.0:
                new_jobs[ovid] = oj
                reserved_goals.append(oj.path.points[-1])
                _mark_path_cover(oj.path, ovid)
                continue
            if oj.name == "explore" and oj.path.lanes[-1] in g.live_lanes:
                rem_len = oj.path.remaining_length()
                cur_lid = oj.path.lanes[min(oj.path.index, len(oj.path.lanes) - 1)]
                cur_meta = g.lanes.get(cur_lid)
                in_short_or_turn = False
                if cur_meta is not None:
                    n_c = len(cur_meta.pts)
                    turn_cos = dot(
                        unit(cur_meta.pts[0], cur_meta.pts[min(3, n_c - 1)]),
                        unit(cur_meta.pts[max(0, n_c - 4)], cur_meta.pts[-1]),
                    )
                    in_short_or_turn = cur_meta.s[-1] < 22.0 or turn_cos < 0.90
                min_hold_rem = max(18.0, cars[ovid].speed * 3.4)
                if rem_len > min_hold_rem or (in_short_or_turn and rem_len >= 14.0) or (turning_now and rem_len > 8.5):
                    new_jobs[ovid] = oj
                    reserved_goals.append(oj.path.points[-1])
                    _mark_path_cover(oj.path, ovid)

        # Derive authoritative cell-level OBSERVED / EVER_OBSERVED / UNSEEN sets from covered_survey.
        obs_cells = {g.survey_cell[k] for k in self.covered_survey if k in g.survey_cell}
        ever_obs_cells = {g.survey_cell[k] for k in self.ever_covered_survey if k in g.survey_cell}
        all_cell_ids = set(g.cell_points)
        unvisited_live_cells = all_cell_ids - ever_obs_cells - planned_cells
        # When spokes are truly urgent (all live cells swept, OR final signal open with <= 3 live cells left),
        # coordinate multi-car spoke probing via Hungarian min-cost assignment so cars NEVER cross paths in an X!
        unvisited_live_cnt = len(unvisited_live_cells)
        spoke_urgent_global = (
            self.verified < self.total_sig
            and not cur_sig_known
            and bool(g.spoke_survey_points)
            and (
                unvisited_live_cnt == 0
                or (self.total_sig > 0 and self.verified >= self.total_sig - 1 and unvisited_live_cnt <= 8)
            )
        )
        entry_stops = g.entry_stop_points()
        if spoke_urgent_global:
            idle_for_spokes = [
                v for v in free_vids if v not in matched_vids and v not in new_jobs
            ]
            # Include vehicles currently finishing spoke_reverse OR near the tip of spoke_explore as virtual
            # Hungarian participants (projected to their reverse-exit pose + remaining time) so an idle car
            # NEVER steals their neighboring spoke in an X-crossing!
            busy_spokes: list[tuple[str, Point2, float, float]] = []
            for bv, bj in new_jobs.items():
                if bv not in cars or cars[bv].disabled or not bj.path.points:
                    continue
                if bj.name == "spoke_reverse":
                    r_end = bj.path.points[-1]
                    r_yaw = (
                        math.atan2(bj.path.points[-2][1] - r_end[1], bj.path.points[-2][0] - r_end[0])
                        if len(bj.path.points) >= 2
                        else cars[bv].yaw
                    )
                    busy_spokes.append((bv, r_end, r_yaw, bj.path.remaining_length() / 2.1 + 4.0))
                elif bj.name == "spoke_explore" and bj.path.remaining_length() < 35.0:
                    sp_end = bj.path.points[-1]
                    sp_yaw = (
                        math.atan2(sp_end[1] - bj.path.points[-2][1], sp_end[0] - bj.path.points[-2][0])
                        if len(bj.path.points) >= 2
                        else cars[bv].yaw
                    )
                    rp_proj = g.feeder_reverse_path(sp_end, sp_yaw)
                    if rp_proj is not None and len(rp_proj.points) >= 2:
                        r_end = rp_proj.points[-1]
                        r_yaw = math.atan2(rp_proj.points[-2][1] - r_end[1], rp_proj.points[-2][0] - r_end[0])
                        t_proj = bj.path.remaining_length() / 5.0 + rp_proj.s[-1] / 2.1 + 6.0
                        busy_spokes.append((bv, r_end, r_yaw, t_proj))
            busy_map = {bv: (re, ry, te) for bv, re, ry, te in busy_spokes}
            sp_vids = idle_for_spokes + [bv for bv, _, _, _ in busy_spokes]
            open_spokes = [
                (skey, spt)
                for skey, spt in g.spoke_survey_points.items()
                if skey not in self.covered_spoke and skey not in planned_cover
            ]
            if len(idle_for_spokes) >= 1 and open_spokes:
                sp_paths: dict[tuple[str, int], PlannedPath] = {}
                sp_mat: list[list[float]] = []
                for svid in sp_vids:
                    scar = cars[svid]
                    r_f = 9.6 if scar.is_cargo else 6.1
                    if svid in busy_map:
                        rev_end, rev_yaw, rev_eta_s = busy_map[svid]
                        tr_sp = g.tree(
                            rev_end,
                            rev_yaw,
                            allow_entry=scar.is_cargo,
                            allow_feeder=True,
                            min_turn_radius=r_f,
                        )
                    else:
                        tr_sp = get_tree(svid, allow_feeder=True)
                        rev_eta_s = 0.0
                    sp_row: list[float] = []
                    for sp_i, (skey, spt) in enumerate(open_spokes):
                        if tr_sp is None:
                            sp_row.append(BIG_COST)
                            continue
                        slid, sidx = skey
                        if slid not in tr_sp[1] or (slid == tr_sp[0][0] and sidx <= tr_sp[0][1]):
                            sp_row.append(BIG_COST)
                            continue
                        p_sp = g.route(
                            tr_sp,
                            spt,
                            radius=1.0,
                            only_lane=slid,
                            require_live=False,
                            allow_entry_goal=False,
                            min_turn_radius=r_f,
                        )
                        if (
                            p_sp is None
                            or p_sp.s[-1] <= 8.0
                            or g.entry_lanes.intersection(p_sp.lanes)
                            or g.ring_lanes.intersection(p_sp.lanes)
                            or (entry_stops and min(math.dist(p_sp.points[-1], es) for es in entry_stops) < 18.0)
                        ):
                            sp_row.append(BIG_COST)
                            continue
                        sp_paths[(svid, sp_i)] = p_sp
                        eta_sp = rev_eta_s + self.estimate_path_eta(p_sp, scar, dwell_s=0.5)
                        pen_ever = 320.0 if skey in self.ever_covered_spoke else 0.0
                        # Convex makespan cost (eta^1.3) balances parallel finish times when one car is finishing reverse!
                        sp_row.append((max(1.0, eta_sp) ** 1.30) * 2.5 + pen_ever + (0.0 if scar.is_cargo else 15.0))
                    sp_mat.append(sp_row)
                for ri, ci in hungarian_min_cost(sp_mat):
                    svid = sp_vids[ri]
                    skey, spt = open_spokes[ci]
                    if svid not in idle_for_spokes:
                        # Reserve this spoke for the reversing car that will exit right next to it!
                        planned_cover.add(skey)
                        continue
                    p_sp = sp_paths[(svid, ci)]
                    new_jobs[svid] = VehicleJob("spoke_explore", p_sp, oid=f"{skey[0]}:{skey[1]}", target=spt, priority=12)
                    reserved_goals.append(spt)
                    planned_cover.add(skey)
                    _mark_path_cover(p_sp, svid)
                    self._record_decision(
                        "explore",
                        vid=svid,
                        role="cargo" if cars[svid].is_cargo else "patrol",
                        mode="spoke_hungarian",
                        chosen_lane=skey[0],
                        plan_end=[round(spt[0], 1), round(spt[1], 1)],
                        path_len_m=round(p_sp.s[-1], 1),
                    )

        for vid in free_vids:
            if vid in matched_vids or vid in new_jobs:
                continue
            car = cars[vid]
            old = old_jobs.get(vid)
            old_explore_valid = (
                old is not None
                and old.name == "explore"
                and old.path.lanes[-1] in g.live_lanes
                and not g.closed_lanes.intersection(old.path.lanes[old.path.index :])
            )

            # If sitting on a dead-end feeder or closed-road stub without a forward task, smoothly reverse to live_lane.
            snap_v = g.snap(car.pos, car.yaw, max_radius=5.0, prefer_open=False)
            if snap_v is not None and snap_v[0] not in g.live_lanes and snap_v[0] not in g.entry_lanes and snap_v[0] not in g.ring_lanes:
                rev_path = g.feeder_reverse_path(car.pos, car.yaw)
                if rev_path is not None:
                    new_jobs[vid] = VehicleJob("spoke_reverse", rev_path, priority=80)
                    continue

            tr = get_tree(vid, allow_feeder=False)
            if tr is None:
                if old is not None and not self._path_hits_closed(old.path, allow_scan_terminal=(old.name == "scan")):
                    new_jobs[vid] = old
                continue

            (s_lid, s_idx), dist_map, prev_map = tr
            other_pos = [c.pos for ov, c in cars.items() if ov != vid and not c.disabled]
            # Active teammate reservations (exclude own expired/previous reservation; TTL-bounded).
            team_res_cells = planned_cells | {
                cid_r for cid_r, (rvid, exp) in self.reserved_cells.items() if rvid != vid and exp > self.time
            }
            fresh_cells = all_cell_ids - ever_obs_cells - team_res_cells
            if not fresh_cells:
                fresh_cells = all_cell_ids - obs_cells - team_res_cells

            # Cache predecessor-only Dijkstra-path visibility footprints per lane lid (exact up to target idx!).
            lane_pred_cells: dict[str, frozenset[int]] = {}

            def _pred_vis_cells(target_lid: str) -> frozenset[int]:
                cached = lane_pred_cells.get(target_lid)
                if cached is not None:
                    return cached
                acc: set[int] = set()
                cur_l = prev_map.get(target_lid)
                for _ in range(28):
                    if cur_l is None:
                        break
                    vc = g.lane_vis_cells.get(cur_l)
                    if vc:
                        acc.update(vc)
                    if cur_l == s_lid or cur_l not in prev_map:
                        break
                    cur_l = prev_map[cur_l]
                res_set = frozenset(acc)
                lane_pred_cells[target_lid] = res_set
                return res_set

            # Helper: trace first exit branch + live red-light wait along Step-1 Dijkstra chain.
            def _step1_chain_info(target_lid: str) -> tuple[str, float]:
                chain_rev: list[str] = []
                cur_l = target_lid
                for _ in range(28):
                    chain_rev.append(cur_l)
                    if cur_l == s_lid or cur_l not in prev_map:
                        break
                    cur_l = prev_map[cur_l]
                first_branch = chain_rev[-2] if len(chain_rev) >= 2 else target_lid
                # Gentle tie-breaker for imminent red lights on Step 1 (capped small so explore isn't repelled to unlit outer walls).
                light_pen = 0.0
                if self.last_lights:
                    dist_acc = 0.0
                    for ln_c in reversed(chain_rev):
                        lm = g.lanes[ln_c]
                        if lm.road_id in self.last_lights and dist_acc < 65.0:
                            lt = self.last_lights[lm.road_id]
                            col = str(lt.get("color", "")).lower()
                            rem_lt = float(lt.get("seconds_until_change", 8.0))
                            if col != "green":
                                light_pen += min(6.0, max(0.0, rem_lt - dist_acc / 6.5) * 0.4)
                        dist_acc += lm.s[-1]
                        if dist_acc > 70.0:
                            break
                return first_branch, light_pen

            # Lightweight 2-step finite-horizon lookahead (bounded <= 145 m forward rollout from lid1, memoized).
            la_cache: dict[str, tuple[float, int]] = {}

            def _lookahead_value(lid1: str, step1_cells: frozenset[int]) -> tuple[float, int]:
                if not fresh_cells:
                    return 0.0, 0
                cached_la = la_cache.get(lid1)
                if cached_la is not None:
                    return cached_la
                closed_l = g.closed_lanes
                best_d: dict[str, float] = {lid1: 0.0}
                frontier: list[tuple[float, str, frozenset[int]]] = [(0.0, lid1, frozenset())]
                best_new_cnt = 0
                best_int_sum = 0.0
                best_fut_score = 0.0
                expansions = 0
                while frontier and expansions < 24:
                    d_cur, ln_u, acc_c = heappop(frontier)
                    if d_cur > best_d.get(ln_u, math.inf):
                        continue
                    expansions += 1
                    for ln_v in g.next_lanes.get(ln_u, ()):
                        if ln_v in closed_l or ln_v in g.ring_lanes or ln_v in g.entry_lanes or ln_v in g.feeder_only_lanes:
                            continue
                        if not g._edge_is_open(ln_u, ln_v, closed_l):
                            continue
                        step_d = g.lanes[ln_v].s[-1] if (ln_u, ln_v) not in g.lane_change_edges else 18.0
                        nd = d_cur + step_d
                        if nd > 210.0 or nd >= best_d.get(ln_v, math.inf):
                            continue
                        best_d[ln_v] = nd
                        nv = acc_c | g.lane_vis_cells.get(ln_v, frozenset())
                        new_la = (nv - step1_cells) & fresh_cells
                        add_new = len(new_la)
                        if add_new > best_new_cnt:
                            best_new_cnt = add_new
                        int_s = sum(g.cell_interiority.get(c_la, 0.5) for c_la in new_la)
                        if int_s > best_int_sum:
                            best_int_sum = int_s
                        # Weight continuation cells by rotation-invariant interiority so branches leading into
                        # interior corridors decisively beat outer-wall corner loops!
                        add_w = 0.25 * add_new + 1.15 * int_s
                        sc = add_w / max(55.0, nd)
                        if sc > best_fut_score:
                            best_fut_score = sc
                        heappush(frontier, (nd, ln_v, nv))
                fut_bonus = 95.0 * min(best_fut_score, 0.10) + 12.0 * min(best_int_sum, 4.5) + 1.0 * min(best_new_cnt, 6)
                out_la = (-fut_bonus, best_new_cnt)
                la_cache[lid1] = out_la
                return out_la

            fresh_interior_exist = any(g.cell_interiority.get(c_fi, 0.0) >= 0.55 for c_fi in fresh_cells)
            # Measure interiority at the vehicle's ACTUAL current position (nearest cell), not whole-lane average!
            if g.cell_points:
                cur_cid = min(g.cell_points, key=lambda c_id: math.dist(g.cell_points[c_id], car.pos))
                cur_pos_int = g.cell_interiority.get(cur_cid, 0.5)
            else:
                cur_pos_int = 0.5
            # Candidate tuple: (score, lid, idx, pt, is_spoke, breakdown_dict)
            raw_live_cands: list[tuple[float, str, int, Point2, frozenset[int], dict[str, Any]]] = []
            for key, pt in g.survey_points.items():
                lid, idx = key
                if lid not in dist_map:
                    continue
                if lid == s_lid and idx <= s_idx:
                    continue
                d_euclid = math.dist(pt, car.pos)
                if d_euclid < 24.0:
                    continue
                travel_c = max(10.0, dist_map[lid] + g.lanes[lid].s[idx])
                cid_k = g.survey_cell.get(key, -1)
                cand_cells = _pred_vis_cells(lid) | g.survey_prefix_vis.get(key, frozenset())
                new_cells = cand_cells & fresh_cells
                ov_cells = cand_cells & team_res_cells
                ov_ratio = len(ov_cells) / max(1, len(cand_cells))
                net_gain = max(0.0, len(new_cells) - 0.85 * len(ov_cells))

                info_rew = 0.0
                ov_pen = 0.0
                if cid_k in obs_cells or cid_k in team_res_cells:
                    ov_pen = 140.0 * ov_ratio
                    base_score = travel_c + 1200.0 + ov_pen
                elif cid_k in ever_obs_cells:
                    stale_age = max(0.0, self.time - self.cell_last_seen_t.get(cid_k, 0.0))
                    interact_bonus = 28.0 if key not in self.ever_interacted_survey else 0.0
                    ov_pen = 120.0 * ov_ratio
                    info_rew = min(90.0, 0.30 * stale_age) + interact_bonus
                    base_score = travel_c + 420.0 - info_rew + ov_pen
                else:
                    cluster_cnt = len(g.survey_neighbors_60.get(cid_k, frozenset()) & fresh_cells)
                    # Floor denominator at 85 m to eliminate short-offset survey-point double-dipping at junctions
                    # (e.g. a branch whose first point sits 9 m closer to the intersection than the straight exit).
                    gain_rate = net_gain / max(85.0, travel_c)
                    orphan_bonus = 28.0 if (cluster_cnt <= 2 and travel_c < 115.0) else 0.0
                    starve_bonus = min(35.0, max(0.0, self.time - 80.0) * 0.14)
                    int_score = g.cell_interiority.get(cid_k, 0.5)
                    interior_bonus = 24.0 * max(0.0, int_score - 0.35)
                    info_rew = (
                        4.2 * min(cluster_cnt, 7)
                        + 680.0 * min(gain_rate, 0.075)
                        + orphan_bonus
                        + starve_bonus
                        + interior_bonus
                    )
                    ov_pen = 160.0 * ov_ratio
                    base_score = travel_c - info_rew + ov_pen

                align_pos = dot(car.heading, unit(car.pos, pt))
                u_key = g.survey_dirs.get(key)
                align_dir = dot(car.heading, u_key) if u_key is not None else align_pos
                # Keep smooth 28.0 straight sweep INSIDE the grid, but break outer-wall lock-in (10.0) when
                # riding a low-interiority boundary wall while interior corridors remain unvisited!
                align_w = 10.0 if (fresh_interior_exist and cur_pos_int < 0.48) else 28.0
                align_rew = align_w * (0.55 * align_pos + 0.45 * align_dir)
                c_val = base_score - align_rew
                if len(free_vids) >= 3 and d_euclid < 45.0:
                    c_val += 55.0
                close_rep = (
                    sum(max(0.0, 95.0 - math.dist(pt, rg)) * 1.2 for rg in reserved_goals)
                    + sum(max(0.0, 65.0 - math.dist(pt, op)) * 0.8 for op in other_pos)
                )
                c_val += close_rep
                # A Cargo truck that has already crossed the roundabout stays near undelivered berths while awaiting Lv3 convergence.
                if car.is_cargo and vid in self.passed_cargo and berth_pts:
                    c_val += 0.55 * min(math.dist(pt, bp) for bp in berth_pts)
                raw_live_cands.append(
                    (
                        c_val,
                        lid,
                        idx,
                        pt,
                        cand_cells,
                        {
                            "lane": lid,
                            "pt": [round(pt[0], 1), round(pt[1], 1)],
                            "travel": round(travel_c, 1),
                            "info_rew": round(info_rew, 1),
                            "ov_pen": round(ov_pen + close_rep, 1),
                            "align": round(-align_rew, 1),
                            "ov_ratio": round(ov_ratio, 2),
                        },
                    )
                )

            # Beam-select up to 10 diverse top candidates (<= 3 per initial exit branch) for 2-step lookahead + live light check.
            raw_live_cands.sort(key=lambda x: x[0])
            beam_cands: list[tuple[float, str, int, Point2, bool, dict[str, Any]]] = []
            branch_cnt: dict[str, int] = {}
            for base_sc, lid, idx, pt, cand_cells, bd in raw_live_cands:
                if len(beam_cands) >= 10:
                    break
                br, l_pen = _step1_chain_info(lid)
                if branch_cnt.get(br, 0) >= 3:
                    continue
                branch_cnt[br] = branch_cnt.get(br, 0) + 1
                la_delta, fut_cnt = _lookahead_value(lid, cand_cells)
                # Penalize driving FAR (> 120 m) into a dead pocket with 0 fresh continuation while large frontiers exist.
                if fut_cnt == 0 and bd["travel"] > 120.0 and len(fresh_cells) > 10:
                    la_delta += 20.0
                tot_sc = base_sc + l_pen + la_delta
                bd["light"] = round(l_pen, 1)
                bd["lookahead"] = round(la_delta, 1)
                bd["fut_new"] = fut_cnt
                bd["total"] = round(tot_sc, 1)
                beam_cands.append((tot_sc, lid, idx, pt, False, bd))
            # Append fallback tail candidates (in case all beam candidates fail route check)
            if len(beam_cands) < 16:
                beam_keys = {(x[1], x[2]) for x in beam_cands}
                for base_sc, lid, idx, pt, _, bd in raw_live_cands[:20]:
                    if (lid, idx) not in beam_keys:
                        bd["total"] = round(base_sc, 1)
                        beam_cands.append((base_sc, lid, idx, pt, False, bd))
                        if len(beam_cands) >= 16:
                            break
            candidates: list[tuple[float, str, int, Point2, bool, dict[str, Any]]] = beam_cands

            tr_all_exp = None
            if self.verified < self.total_sig and not cur_sig_known and g.spoke_survey_points:
                tr_all_exp = get_tree(vid, allow_feeder=True)
                if tr_all_exp is not None:
                    (sa_lid, sa_idx), dist_all, _ = tr_all_exp
                    for skey, spt in g.spoke_survey_points.items():
                        if skey in self.covered_spoke or skey in planned_cover:
                            continue
                        slid, sidx = skey
                        if slid not in dist_all or (slid == sa_lid and sidx <= sa_idx):
                            continue
                        align_s = dot(car.heading, unit(car.pos, spt))
                        spoke_urgent = unvisited_live_cnt <= 3 or (
                            self.total_sig > 0 and self.verified >= self.total_sig - 1
                        )
                        spoke_pen = -95.0 if spoke_urgent else 420.0
                        if skey in self.ever_covered_spoke:
                            spoke_pen += 320.0
                        c_val = (
                            dist_all[slid]
                            + g.lanes[slid].s[sidx]
                            - 28.0 * align_s
                            + spoke_pen
                            + (0.0 if car.is_cargo else (15.0 if spoke_urgent else 45.0))
                        )
                        c_val += sum(max(0.0, 45.0 - math.dist(spt, op)) * 1.5 for op in other_pos)
                        candidates.append(
                            (
                                c_val,
                                slid,
                                sidx,
                                spt,
                                True,
                                {"lane": slid, "pt": [round(spt[0], 1), round(spt[1], 1)], "spoke": True, "total": round(c_val, 1)},
                            )
                        )

            candidates.sort(key=lambda x: x[0])
            r_fillet = 9.6 if car.is_cargo else 6.1
            assigned_exp = False
            for _, lid, idx, pt, is_spoke, bd_chosen in candidates[:16]:
                if is_spoke:
                    p_exp = g.route(
                        tr_all_exp,
                        pt,
                        radius=1.0,
                        only_lane=lid,
                        require_live=False,
                        allow_entry_goal=False,
                        min_turn_radius=r_fillet,
                    )
                    if p_exp is None or p_exp.s[-1] <= 8.0:
                        continue
                    if g.entry_lanes.intersection(p_exp.lanes) or g.ring_lanes.intersection(p_exp.lanes):
                        continue
                    if entry_stops and min(math.dist(p_exp.points[-1], es) for es in entry_stops) < 18.0:
                        continue
                else:
                    p_exp = g.route(tr, pt, radius=1.0, only_lane=lid, require_live=True, min_turn_radius=r_fillet)
                    if p_exp is None or p_exp.s[-1] <= 16.0:
                        continue

                # Avoid switching from an active explore path into an abrupt turn while inside/near a short junction.
                if old_explore_valid and old is not None and old.path.remaining_length() > 4.0 and len(p_exp.points) >= 3:
                    j_chk = min(len(p_exp.points) - 1, max(1, int(12.0 / 0.8)))
                    init_dir = unit(p_exp.points[0], p_exp.points[j_chk])
                    if dot(car.heading, init_dir) < 0.70:
                        continue

                job_name = "spoke_explore" if is_spoke else "explore"
                job_oid = f"{lid}:{idx}" if is_spoke else ""
                new_jobs[vid] = VehicleJob(job_name, p_exp, oid=job_oid, target=pt, priority=10)
                reserved_goals.append(pt)
                if is_spoke:
                    planned_cover.add((lid, idx))
                else:
                    _mark_path_cover(p_exp, vid)
                # Log explore decision only when target actually changes (keeps logs concise & auditable).
                if old is None or old.name != job_name or old.target is None or math.dist(old.target, pt) > 8.0:
                    self._record_decision(
                        "explore",
                        vid=vid,
                        role="cargo" if car.is_cargo else "patrol",
                        mode=job_name,
                        cur_lane=s_lid,
                        chosen_lane=lid,
                        plan_end=[round(pt[0], 1), round(pt[1], 1)],
                        path_len_m=round(p_exp.s[-1], 1),
                        top_candidates=[c[5] for c in candidates[:4]],
                    )
                assigned_exp = True
                break

            if not assigned_exp and old_explore_valid and old is not None and old.path.remaining_length() > 4.0:
                new_jobs[vid] = old
                reserved_goals.append(old.path.points[-1])
                _mark_path_cover(old.path, vid)

        self.jobs = new_jobs
