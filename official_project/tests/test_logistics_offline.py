"""Comprehensive offline regression & closed-loop kinematic tests for logistics/."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
LOGISTICS_DIR = ROOT / "logistics"
DUMPS_DIR = ROOT / "logs" / "logistics_dumps"

if str(LOGISTICS_DIR) not in sys.path:
    sys.path.insert(0, str(LOGISTICS_DIR))

from controller import (
    BRAKE_HOLD,
    SPEED_ZONE_CAP_MPS,
    STEER_RATE_LIMIT,
    DynamicObstacle,
    ObstacleTracker,
    VehicleDynamicsTracker,
    VehicleState,
    build_speed_profile,
    compute_control,
)
from road_graph import (
    LINE_DASH,
    LINE_MIDDLE,
    LINE_SIDE,
    LINE_SOLID,
    RoadGraph,
    dot,
    move,
    obb_clearance,
    perp_left,
    sub,
    unit,
)
from scheduler import LogisticsFleet, VehicleJob, extract_key_candidates, hungarian_min_cost


def load_real_dump(prefix: str) -> tuple[dict, dict, dict]:
    matches = sorted(DUMPS_DIR.glob(f"{prefix}_*_seed*.json"))
    if not matches:
        raise FileNotFoundError(f"Missing {prefix} dump under {DUMPS_DIR}")
    d = json.loads(matches[-1].read_text(encoding="utf-8"))
    static = dict(d["static_data"])
    raw_sd = d["raw_responses"]["scene_static_data"]["scene_static_data"]
    static["junction_arms"] = raw_sd.get("junction_arms", [])
    static["traffic_signal_approaches"] = raw_sd.get("traffic_signal_approaches", [])
    return d, d["task"], static


class KinematicUnitySim:
    """Realistic multi-vehicle closed-loop simulator calibrated to live FactoryWarehouse logs.

    Includes:
    - Real weak braking gain (`k_brake ~ 5.0` -> `brake=0.055` gives `-0.275 m/s^2`),
    - Asymmetric Cargo (`k_thr ~ 18`) vs Patrol (`k_thr ~ 95`) throttle gain,
    - 0.25 s pedal lag + 0.18 s yaw/steering lag + `R_min = 3.43 m`,
    - Strict rule monitors: |a| > 5.0 (0.5 s), speed zone > 15.5 km/h (0.5 s),
      red light crossing, static obstacle collision, Patrol roundabout entry,
      unowned roundabout entry, closed road entry, and yellow/outer border crossing.
    """

    def __init__(
        self,
        task: dict,
        static: dict,
        init_states: list[dict],
        *,
        signals_pos: dict[str, tuple[float, float]],
        roadblock_pos: tuple[float, float],
        closed_roads: list[str],
        berths: list[dict],
        use_report_obs: bool = False,
    ) -> None:
        self.task = json.loads(json.dumps(task))
        if use_report_obs and "report_observation" not in self.task["allowed_actions"]:
            self.task["allowed_actions"].append("report_observation")
        self.static = static
        self.graph = RoadGraph(static)
        self.info = {str(v["vehicle_id"]): v for v in static["vehicles"]}

        # Vehicle physical states
        self.veh: dict[str, dict] = {}
        for s in init_states:
            vid = str(s["vehicle_id"])
            p = s["pose"]
            self.veh[vid] = {
                "x": float(p["pos_x"]),
                "y": float(p["pos_y"]),
                "yaw": -math.radians(float(p["ori_z"])),
                "v": float(s["speed_mps"]),
                "thr_eff": 0.0,
                "brk_eff": 0.15,
                "steer_eff": 0.0,
                "a_cur": 0.0,
                "harsh_sec": 0.0,
                "sl_over_sec": 0.0,
                "border_sec": 0.0,
                "is_cargo": str(self.info[vid]["role"]).lower() == "cargo",
            }

        self.signals_order = [
            str(o["object_id"]) for o in self.task["shared_task_objects"] if o["object_type"] == "signal"
        ]
        self.signals_pos = dict(signals_pos)
        self.verified = 0
        self.roadblock_id = "dyn_roadblock_sim"
        self.roadblock_pos = roadblock_pos
        self.closed_roads = list(closed_roads)
        self.roadblock_scanned = False
        self.berths = [dict(b) for b in berths]
        self.use_report_obs = use_report_obs
        self.berth_obs_reporters: dict[str, set[str]] = {b["object_id"]: set() for b in self.berths}
        self.delivered_berths: set[str] = set()
        self.delivered_trucks: set[str] = set()

        self.gate_id = next(
            (str(o["object_id"]) for o in self.task["shared_task_objects"] if o["object_type"] == "intersection"),
            None,
        )
        self.gate_center = (
            (float(next(o for o in self.task["shared_task_objects"] if o["object_id"] == self.gate_id)["position"]["x"]),
             float(next(o for o in self.task["shared_task_objects"] if o["object_id"] == self.gate_id)["position"]["y"]))
            if self.gate_id
            else None
        )
        self.owner = ""
        self.passed_trucks: set[str] = set()
        self.check_id = next(
            (str(o["object_id"]) for o in self.task["shared_task_objects"] if o["object_type"] == "checkpoint"),
            None,
        )
        self.check_pos = None
        if self.check_id:
            co = next(o for o in self.task["shared_task_objects"] if o["object_id"] == self.check_id)
            if co.get("position"):
                self.check_pos = (float(co["position"]["x"]), float(co["position"]["y"]))
        self.check_dwell = 0.0
        self.check_done = self.check_pos is None

        # Traffic light phases (20 s cycle: 12 s green, 3 s yellow, 5 s red for NS; opposite for EW)
        self.approaches = list(static.get("traffic_signal_approaches") or [])
        self.violations: list[str] = []
        self.t = 0.0

    def _traffic_signals(self) -> list[dict]:
        cyc = 24.0
        el = self.t % cyc
        out = []
        for ap in self.approaches:
            grp = str(ap.get("signal_group", "NS")).upper()
            phase_t = el if grp == "NS" else (el + 12.0) % cyc
            if phase_t < 9.0:
                color, rem = "green", 9.0 - phase_t
            elif phase_t < 12.0:
                color, rem = "yellow", 12.0 - phase_t
            else:
                color, rem = "red", cyc - phase_t
            out.append(
                {
                    "road_id": str(ap["road_id"]),
                    "signal_group": grp,
                    "color": color,
                    "cycle_elapsed_seconds": phase_t,
                    "seconds_until_change": rem,
                }
            )
        return out

    def get_states(self) -> list[dict]:
        res = []
        for vid, st in self.veh.items():
            ori_z = (-math.degrees(st["yaw"])) % 360.0
            res.append(
                {
                    "vehicle_id": vid,
                    "state": "Moving" if abs(st["v"]) > 0.05 else "Idle",
                    "pose": {
                        "pos_x": st["x"],
                        "pos_y": st["y"],
                        "pos_z": 0.0,
                        "vel_x": st["v"],
                        "vel_y": 0.0,
                        "vel_z": 0.0,
                        "ori_x": 0.0,
                        "ori_y": 0.0,
                        "ori_z": ori_z,
                    },
                    "speed_mps": st["v"],
                    "control": {
                        "gear": 2 if st.get("rev_gear") else 1,
                        "throttle": st["thr_eff"],
                        "brake": st["brk_eff"],
                        "steering": st["steer_eff"],
                    },
                }
            )
        return res

    def get_task_state(self) -> dict:
        shared = []
        for idx, sid in enumerate(self.signals_order):
            st = "verified" if idx < self.verified else ("ready" if idx == self.verified else "locked")
            shared.append(
                {
                    "object_id": sid,
                    "object_type": "signal",
                    "state": st,
                    "information_level": "lv0",
                    "information_level_index": 0,
                    "position": None,
                    "uncertainty_region": None,
                }
            )
        if self.gate_id and self.gate_center:
            shared.append(
                {
                    "object_id": self.gate_id,
                    "object_type": "intersection",
                    "state": "available" if self.roadblock_scanned else "locked",
                    "information_level": "lv3",
                    "information_level_index": 3,
                    "position": {"x": self.gate_center[0], "y": self.gate_center[1], "z": 0.0},
                }
            )
        if self.check_id and self.check_pos:
            shared.append(
                {
                    "object_id": self.check_id,
                    "object_type": "checkpoint",
                    "state": "completed" if self.check_done else "available",
                    "information_level": "lv3",
                    "information_level_index": 3,
                    "position": {"x": self.check_pos[0], "y": self.check_pos[1], "z": 0.0},
                }
            )
        if self.verified >= len(self.signals_order):
            shared.append(
                {
                    "object_id": self.roadblock_id,
                    "object_type": "roadblock",
                    "state": "scanned" if self.roadblock_scanned else "active",
                    "information_level": "lv3" if self.roadblock_scanned else "lv0",
                    "information_level_index": 3 if self.roadblock_scanned else 0,
                    "position": {"x": self.roadblock_pos[0], "y": self.roadblock_pos[1], "z": 0.0}
                    if self.roadblock_scanned
                    else None,
                    "road_ids": list(self.closed_roads) if self.roadblock_scanned else [],
                    "lane_ids": [],
                }
            )
        if self.roadblock_scanned:
            for b in self.berths:
                oid = b["object_id"]
                exact = (not self.use_report_obs) or (len(self.berth_obs_reporters[oid]) >= 2)
                shared.append(
                    {
                        "object_id": oid,
                        "object_type": "destination",
                        "parking_area_id": oid,
                        "state": "delivered" if oid in self.delivered_berths else "available",
                        "information_level": "lv3" if exact else "lv1",
                        "information_level_index": 3 if exact else 1,
                        "position": {"x": b["x"], "y": b["y"], "z": 0.0} if exact else None,
                        "uncertainty_region": None
                        if exact
                        else {"shape": "circle", "center": {"x": b["x"] + 2.0, "y": b["y"] + 2.0, "z": 0.0}, "radius_m": 12.0},
                    }
                )
        done = (
            self.verified >= len(self.signals_order)
            and self.roadblock_scanned
            and self.check_done
            and len(self.delivered_berths) >= len(self.berths)
        )
        return {
            "phase": "Completed" if done else "Running",
            "instance_seed": 0,
            "shared_task_objects": shared,
            "verified_signal_count": self.verified,
            "total_signal_count": len(self.signals_order),
            "unlocked_destination_count": len(self.berths) if self.roadblock_scanned else 0,
            "total_destination_count": len(self.berths),
            "roadblock_active": self.verified >= len(self.signals_order),
            "intersection_owner": self.owner,
        }

    def get_observations(self) -> dict[str, dict]:
        tsigs = self._traffic_signals()
        out = {}
        for vid, st in self.veh.items():
            px, py = st["x"], st["y"]
            vis = []
            # Signals visible within 30 m
            for idx, sid in enumerate(self.signals_order):
                sx, sy = self.signals_pos[sid]
                d = math.hypot(sx - px, sy - py)
                if d <= 30.0:
                    s_state = "verified" if idx < self.verified else ("key_visible" if (idx == self.verified and d <= 3.0) else "locked")
                    vis.append(
                        {
                            "object_id": sid,
                            "object_type": "signal",
                            "state": s_state,
                            "distance_m": d,
                            "position": {"x": sx, "y": sy, "z": 0.0},
                            "hint": f"KEY_{idx}" if s_state == "key_visible" else "",
                            "numeric_id": 100 + idx,
                        }
                    )
            # Roadblock visible within 30 m
            drb = math.hypot(self.roadblock_pos[0] - px, self.roadblock_pos[1] - py)
            if drb <= 30.0:
                vis.append(
                    {
                        "object_id": self.roadblock_id,
                        "object_type": "roadblock" if self.verified >= len(self.signals_order) else "beacon",
                        "state": "scanned" if self.roadblock_scanned else "active",
                        "distance_m": drb,
                        "position": {"x": self.roadblock_pos[0], "y": self.roadblock_pos[1], "z": 0.0},
                        "numeric_id": 200,
                    }
                )
            # Berths visible within 30 m
            if self.roadblock_scanned:
                for b_idx, b in enumerate(self.berths):
                    oid = b["object_id"]
                    db = math.hypot(b["x"] - px, b["y"] - py)
                    if db <= 30.0:
                        need_tok = self.use_report_obs and vid not in self.berth_obs_reporters[oid]
                        vis.append(
                            {
                                "object_id": oid,
                                "object_type": "destination",
                                "state": "available",
                                "distance_m": db,
                                "position": {"x": b["x"], "y": b["y"], "z": 0.0},
                                "observation_token": f"TOK_{vid}_{oid}" if need_tok else "",
                                "numeric_id": 300 + b_idx,
                            }
                        )
            # SDK-style merged obstacles (verifies our filter ignores numeric_id > 0 static markers!)
            obs_merged = [
                {
                    "id": vo["numeric_id"],
                    "type": 15,
                    "pos_x": vo["position"]["x"],
                    "pos_y": vo["position"]["y"],
                    "pos_z": 0.0,
                    "vel_x": 0.0,
                    "vel_y": 0.0,
                    "length": 0.0,
                    "width": 0.0,
                    "height": 0.0,
                }
                for vo in vis
            ]
            out[vid] = {
                "vehicle_id": vid,
                "role": self.info[vid]["role"],
                "phase": "Running",
                "position": {"x": px, "y": py, "z": 0.0},
                "visible_objects": vis,
                "obstacles": obs_merged,
                "traffic_signals": tsigs,
            }
        return out

    def interact(self, vid: str, oid: str, action: str, payload: dict | None) -> bool:
        st = self.veh[vid]
        px, py = st["x"], st["y"]
        if action == "submit_key":
            if self.verified < len(self.signals_order) and oid == self.signals_order[self.verified]:
                sx, sy = self.signals_pos[oid]
                if math.hypot(sx - px, sy - py) <= 3.0 and (payload or {}).get("key") == f"KEY_{self.verified}":
                    self.verified += 1
                    return True
            return False
        if action == "scan":
            if self.verified >= len(self.signals_order) and oid == self.roadblock_id:
                if math.hypot(self.roadblock_pos[0] - px, self.roadblock_pos[1] - py) <= 10.0:
                    self.roadblock_scanned = True
                    return True
            return False
        if action == "report_observation":
            if oid in self.berth_obs_reporters and (payload or {}).get("observation_token"):
                self.berth_obs_reporters[oid].add(vid)
                return True
            return False
        if action == "request_entry":
            if st["is_cargo"] and self.roadblock_scanned and self.owner == "" and abs(st["v"]) < 0.2:
                self.owner = vid
                return True
            return False
        if action == "release":
            if self.owner == vid and st["is_cargo"]:
                self.owner = ""
                self.passed_trucks.add(vid)
                return True
            return False
        if action == "deliver":
            if st["is_cargo"] and vid in self.passed_trucks and vid not in self.delivered_trucks and abs(st["v"]) < 0.2:
                b = next((x for x in self.berths if x["object_id"] == oid), None)
                if b and oid not in self.delivered_berths and math.hypot(b["x"] - px, b["y"] - py) <= 3.0:
                    self.delivered_berths.add(oid)
                    self.delivered_trucks.add(vid)
                    return True
            return False
        return False

    def step(self, outputs: dict, dt: float) -> None:
        self.t += dt
        for vid, out in outputs.items():
            st = self.veh[vid]
            prev_x, prev_y = st["x"], st["y"]
            # First-order actuator lag matching real Unity ~0.25 s / 0.18 s
            alpha_p = min(1.0, dt / 0.25)
            alpha_s = min(1.0, dt / 0.18)
            st["thr_eff"] += alpha_p * (out.throttle - st["thr_eff"])
            st["brk_eff"] += alpha_p * (out.brake - st["brk_eff"])
            st["steer_eff"] += alpha_s * (out.steering - st["steer_eff"])

            k_thr = 18.0 if st["is_cargo"] else 95.0
            k_brk = 5.0 if st["is_cargo"] else 5.5
            is_rev = bool(getattr(out, "reverse", False))
            st["rev_gear"] = is_rev
            a_thr = (-k_thr if is_rev else k_thr) * st["thr_eff"]
            if st["v"] > 0.01:
                a_brk = -k_brk * st["brk_eff"]
            elif st["v"] < -0.01:
                a_brk = k_brk * st["brk_eff"]
            else:
                a_brk = 0.0
            drag = 0.06 * st["v"]
            a = a_thr + a_brk - drag
            v_raw = st["v"] + a * dt
            if is_rev:
                if st["v"] <= 0.01 and v_raw > 0.0 and out.brake > 0.05:
                    v_raw = 0.0
                v_new = max(-6.0, min(14.0, v_raw))
            else:
                if st["v"] >= -0.01 and v_raw < 0.0 and out.brake > 0.05:
                    v_raw = 0.0
                v_new = max(0.0 if st["v"] >= -0.01 else -6.0, min(14.0, v_raw))
            a_actual = (v_new - st["v"]) / dt
            st["a_cur"] = a_actual

            # Forward/reverse kinematic bicycle calibrated to measured live Unity turning radii:
            # Cargo R_min ~ 9.64 m, Patrol R_min ~ 5.6 m (reverse ~ 1.175x wider).
            r_min = 9.64 if st["is_cargo"] else 5.6
            v_mid = 0.5 * (st["v"] + v_new)
            if v_mid < 0.0:
                r_min *= 0.704 / 0.599
            kappa = -st["steer_eff"] / r_min
            st["yaw"] += v_mid * kappa * dt
            st["x"] += v_mid * math.cos(st["yaw"]) * dt
            st["y"] += v_mid * math.sin(st["yaw"]) * dt
            st["v"] = v_new

            # Monitor |a| > 5.0 m/s^2 for 0.5 s
            if abs(a_actual) > 5.0:
                st["harsh_sec"] += dt
                if st["harsh_sec"] >= 0.5:
                    self.violations.append(f"harsh_accel:{vid}@t={self.t:.1f}")
                    st["harsh_sec"] = 0.0
            else:
                st["harsh_sec"] = 0.0

            # Monitor zero-score: Patrol entering roundabout ring/entry or 6 m mutex
            if self.gate_center and not st["is_cargo"]:
                if math.hypot(st["x"] - self.gate_center[0], st["y"] - self.gate_center[1]) < 21.0:
                    self.violations.append(f"patrol_roundabout:{vid}@t={self.t:.1f}")

            # Monitor zero-score: unauthorized Cargo entering roundabout ring
            if self.gate_center and st["is_cargo"] and self.owner != vid:
                if math.hypot(st["x"] - self.gate_center[0], st["y"] - self.gate_center[1]) < 19.0:
                    self.violations.append(f"unauth_roundabout:{vid}@t={self.t:.1f}")

            # Monitor static obstacle collision (OBB vs vehicle half-width)
            hw = self.info[vid]["width_m"] * 0.5
            for so in self.graph.static_objects:
                if so.clearance((st["x"], st["y"])) < hw - 0.05:
                    self.violations.append(f"collision:{vid}:{so.obj_id}@t={self.t:.1f}")

            # Monitor speed limit zones (> 15.5 km/h = 4.306 m/s for 0.5 s)
            snap = self.graph.snap((st["x"], st["y"]), st["yaw"], max_radius=2.5)
            if snap is not None and self.graph.lanes[snap[0]].is_speed_limit and st["v"] > 4.306:
                st["sl_over_sec"] += dt
                if st["sl_over_sec"] >= 0.5:
                    self.violations.append(f"speed_zone:{vid}:{snap[0]}@t={self.t:.1f}")
                    st["sl_over_sec"] = 0.0
            else:
                st["sl_over_sec"] = 0.0

            # Monitor closed road entry after scan
            if self.roadblock_scanned and snap is not None and self.graph.lanes[snap[0]].road_id in self.closed_roads:
                self.violations.append(f"closed_road:{vid}:{snap[0]}@t={self.t:.1f}")

            # Monitor red-light stop-line crossing
            if snap is not None and st["v"] > 0.2:
                rid = self.graph.lanes[snap[0]].road_id
                stop_seg = self.graph.road_stop_lines.get(rid)
                if stop_seg is not None:
                    sig_now = next((s_l for s_l in self._traffic_signals() if s_l["road_id"] == rid), None)
                    if sig_now and sig_now["color"] == "red":
                        sa_pt, sb_pt = stop_seg
                        s_norm = perp_left(unit(sa_pt, sb_pt))
                        hdg = (math.cos(st["yaw"]), math.sin(st["yaw"]))
                        hl = self.info[vid]["length_m"] * 0.5
                        p_prev_front = move((prev_x, prev_y), hdg, hl)
                        p_now_front = move((st["x"], st["y"]), hdg, hl)
                        d_prev = dot(sub(p_prev_front, sa_pt), s_norm)
                        d_now = dot(sub(p_now_front, sa_pt), s_norm)
                        if d_prev * d_now < 0.0 and math.dist(p_now_front, ((sa_pt[0] + sb_pt[0]) * 0.5, (sa_pt[1] + sb_pt[1]) * 0.5)) < 8.0:
                            self.violations.append(f"red_light:{vid}:{rid}@t={self.t:.1f}")

        # Checkpoint O auto-scoring
        if self.check_pos and not self.check_done:
            if any(math.hypot(s["x"] - self.check_pos[0], s["y"] - self.check_pos[1]) <= 3.0 for s in self.veh.values()):
                self.check_dwell += dt
                if self.check_dwell >= 0.5:
                    self.check_done = True
            else:
                self.check_dwell = 0.0


class TestLogisticsOffline(unittest.TestCase):
    def test_01_hungarian_assignment_exactness(self) -> None:
        mat = [
            [10.0, 2.0, 8.0],
            [3.0, 9.0, 7.0],
            [6.0, 5.0, 1.0],
        ]
        pairs = sorted(hungarian_min_cost(mat))
        self.assertEqual(pairs, [(0, 1), (1, 0), (2, 2)])

        # Rectangular with forbidden edges
        rect = [
            [1e9, 4.0],
            [2.0, 3.0],
            [5.0, 1e9],
        ]
        pairs_r = sorted(hungarian_min_cost(rect))
        self.assertEqual(pairs_r, [(0, 1), (1, 0)])

    def test_02_real_dumps_obb_guardrail_and_middle_line_compliance(self) -> None:
        for vname in ("v1", "v2", "v3"):
            _, task, static = load_real_dump(vname)
            gate = next(o for o in task["shared_task_objects"] if o["object_type"] == "intersection")
            g = RoadGraph(static, (gate["position"]["x"], gate["position"]["y"]))

            # All 4 roundabout arms must produce valid crossing paths.
            self.assertEqual(len(g.arms), 4)
            for arm in g.arms:
                cp = g.crossing_path(arm)
                self.assertIsNotNone(cp, f"{vname} arm {arm['arm']} missing crossing path")
                self.assertGreater(cp.s[-1], 20.0)

            # Speed-limit roads must be detected directly from traffic_sign_type (zero missed!).
            sl_count = sum(1 for ln in g.lanes.values() if ln.is_speed_limit)
            self.assertGreaterEqual(sl_count, 6)

            # No cone bypass may EVER cross a yellow MIDDLE_LINE!
            for lid, items in g.avoid_cones.items():
                meta = g.lanes[lid]
                for _, _, side in items:
                    border = meta.left_border if side == 1 else meta.right_border
                    adj = meta.left_lane_id if side == 1 else meta.right_lane_id
                    if adj in ("", "-1"):
                        self.assertNotEqual(
                            border,
                            LINE_MIDDLE,
                            f"{vname} lane {lid} illegally planned bypass across MIDDLE_LINE",
                        )
                        self.assertNotIn(border, (LINE_SIDE, LINE_SOLID))

            # v1 staggered-cone chicane (lanes 188/189) must auto-close by bypass envelope collision check,
            # while isolated single cones (e.g. lane 26) remain legally bypassable.
            if vname == "v1":
                self.assertIn("188", g.static_closed)
                self.assertIn("189", g.static_closed)
                self.assertNotIn("26", g.static_closed)

            # v2/v3 guardrail ob_axis_narrow (y in [-130.67,-122.67]) blocks 257/258/259,
            # while leaving outer opposite lane 256 (y=-134.58) OPEN!
            if vname in ("v2", "v3"):
                self.assertNotIn("256", g.static_closed, f"{vname} guardrail wrongly closed outer lane 256")
                self.assertIn("257", g.static_closed, f"{vname} guardrail edge is 0.41 m from lane 257")
                self.assertIn("259", g.static_closed, f"{vname} guardrail should close blocked lane 259")
                self.assertNotIn("186", g.static_closed, f"{vname} lane 186 single cones (15 m apart) must stay open")

            # Patrol tree must NEVER include entry_lanes or ring_lanes.
            st0 = static["vehicles"][0]
            # Snap from first spawn point in dump
            d, _, _ = load_real_dump(vname)
            p0 = d["vehicle_states_t0"][0]["pose"]
            tr_patrol = g.tree((p0["pos_x"], p0["pos_y"]), -math.radians(p0["ori_z"]), allow_entry=False, allow_feeder=False)
            self.assertIsNotNone(tr_patrol)
            self.assertFalse(g.entry_lanes.intersection(tr_patrol[1]))
            self.assertFalse(g.ring_lanes.intersection(tr_patrol[1]))
            self.assertFalse(g.feeder_only_lanes.intersection(tr_patrol[1]))

    def test_03_closed_loop_braking_no_overshoot_under_weak_unity_brake(self) -> None:
        """Reproduce live-log weak brake (k_brake=5.0) & verify zero 46 m overshoot and |a| <= 5."""
        _, task, static = load_real_dump("v1")
        g = RoadGraph(static)
        # Straight run down x=-11.75 from y=95 to y=-16.7 (exact v1/v2 Car 1 path that overshot by 46 m!)
        tr = g.tree((-11.75, 95.0), -math.pi / 2)
        path = g.route(tr, (-11.75, -16.7), radius=2.0)
        self.assertIsNotNone(path)

        for is_cargo in (True, False):
            tracker = VehicleDynamicsTracker(is_cargo=is_cargo)
            x, y, yaw, v = -11.75, 95.0, -math.pi / 2, 0.0
            thr_eff, brk_eff, steer_eff = 0.0, 0.14, 0.0
            dt = 1.0 / 15.0
            max_abs_a = 0.0
            min_y = y
            for _ in range(int(45.0 / dt)):
                car = VehicleState("c", (x, y), yaw, v, 4.66, 1.88, is_cargo, False)
                out = compute_control(car, path, tracker, {}, [], [], dt, cruise_mps=6.0)
                thr_eff += (dt / 0.25) * (out.throttle - thr_eff)
                brk_eff += (dt / 0.25) * (out.brake - brk_eff)
                steer_eff += (dt / 0.18) * (out.steering - steer_eff)
                a = (18.0 if is_cargo else 95.0) * thr_eff - (5.0 * brk_eff if v > 0.01 else 0.0) - 0.06 * v
                v_new = max(0.0, v + a * dt)
                max_abs_a = max(max_abs_a, abs((v_new - v) / dt))
                r_min = 9.64 if is_cargo else 5.6
                yaw += 0.5 * (v + v_new) * (-steer_eff / r_min) * dt
                x += 0.5 * (v + v_new) * math.cos(yaw) * dt
                y += 0.5 * (v + v_new) * math.sin(yaw) * dt
                v = v_new
                min_y = min(min_y, y)
                if y < -14.0 and v < 0.05:
                    break
            # Must reach near goal (-16.7) and stop cleanly with overshoot < 1.2 m (old code overshot 46.1 m!).
            self.assertLess(abs(y - (-16.7)), 1.5, f"cargo={is_cargo} stopped at y={y:.2f} (goal -16.7)")
            self.assertGreater(min_y, -18.0, f"cargo={is_cargo} overshot to y={min_y:.2f}")
            self.assertLess(max_abs_a, 4.8, f"cargo={is_cargo} exceeded harsh accel limit: {max_abs_a:.2f}")

    def test_04_90deg_turn_smooth_tracking_and_speed_limit_zone(self) -> None:
        """Verify 90-degree corner stays well inside lane boundaries & respects speed-limit road 40."""
        _, task, static = load_real_dump("v2")
        g = RoadGraph(static)
        # Car 2 path along x=-245 (through speed-limit road 40) + 90-deg turn onto y=-235!
        tr = g.tree((-245.08, -20.0), -math.pi / 2)
        path = g.route(tr, (-190.0, -235.08), radius=2.0)
        self.assertIsNotNone(path)
        speeds = build_speed_profile(path, cruise_mps=6.5)
        # Speed on road 40 (speed_flags=True) must be <= 3.80 m/s!
        sl_speeds = [spd for spd, flag in zip(speeds, path.speed_flags) if flag]
        self.assertTrue(sl_speeds)
        self.assertLessEqual(max(sl_speeds), SPEED_ZONE_CAP_MPS + 1e-6)

        tracker = VehicleDynamicsTracker(is_cargo=False)
        x, y, yaw, v = -245.08, -20.0, -math.pi / 2, 4.5
        thr_eff, brk_eff, steer_eff = 0.0, 0.0, 0.0
        dt = 1.0 / 15.0
        max_cte = 0.0
        max_steer_step = 0.0
        prev_steer = 0.0
        for _ in range(int(75.0 / dt)):
            car = VehicleState("p", (x, y), yaw, v, 4.7, 1.82, False, False)
            out = compute_control(car, path, tracker, {}, [], g.static_objects, dt, cruise_mps=6.5)
            max_steer_step = max(max_steer_step, abs(out.steering - prev_steer))
            prev_steer = out.steering
            thr_eff += (dt / 0.25) * (out.throttle - thr_eff)
            brk_eff += (dt / 0.25) * (out.brake - brk_eff)
            steer_eff += (dt / 0.18) * (out.steering - steer_eff)
            a = 95.0 * thr_eff - (5.5 * brk_eff if v > 0.01 else 0.0) - 0.06 * v
            v_new = max(0.0, v + a * dt)
            yaw += 0.5 * (v + v_new) * (-steer_eff / 5.6) * dt
            x += 0.5 * (v + v_new) * math.cos(yaw) * dt
            y += 0.5 * (v + v_new) * math.sin(yaw) * dt
            v = v_new
            max_cte = max(max_cte, abs(out.cte))
            if math.hypot(x - (-190.0), y - (-235.08)) < 2.0 and v < 0.1:
                break
        # Real Patrol R_min=5.6 m: must stay tightly centered well below yellow-line margin (< 0.40 m)!
        self.assertLess(max_cte, 0.40, f"90-deg turn CTE too high: {max_cte:.2f} m")
        self.assertLessEqual(max_steer_step, STEER_RATE_LIMIT * dt + 1e-3, "Steering step was not smooth")

    def test_05_red_light_stop_and_obstacle_dedup(self) -> None:
        _, _, static = load_real_dump("v2")
        g = RoadGraph(static)
        # Approach signalized road 288 (x=-175 -> -160 along y=-235.08, exact v2 Car 2 red light!)
        tr = g.tree((-205.0, -235.08), 0.0)
        path = g.route(tr, (-140.0, -235.08), radius=2.0)
        self.assertIsNotNone(path)
        self.assertTrue(any(rid == "288" for _, rid in path.stops))

        lights = {"288": {"road_id": "288", "color": "red", "seconds_until_change": 10.0}}
        tracker = VehicleDynamicsTracker(is_cargo=False)
        x, y, yaw, v = -205.0, -235.08, 0.0, 5.5
        thr_eff, brk_eff = 0.0, 0.0
        dt = 1.0 / 15.0
        for _ in range(int(12.0 / dt)):
            car = VehicleState("p", (x, y), yaw, v, 4.7, 1.82, False, False)
            out = compute_control(car, path, tracker, lights, [], [], dt, cruise_mps=6.0)
            thr_eff += (dt / 0.25) * (out.throttle - thr_eff)
            brk_eff += (dt / 0.25) * (out.brake - brk_eff)
            a = 95.0 * thr_eff - (5.5 * brk_eff if v > 0.01 else 0.0) - 0.06 * v
            v = max(0.0, v + a * dt)
            x += v * dt
        stop_x = g.road_stop_lines["288"][0][0]
        # Front bumper (x + 2.35) must stop strictly BEFORE stop line!
        self.assertLess(x + 2.35, stop_x + 0.1, f"Ran red light: bumper={x + 2.35:.2f} vs stop={stop_x:.2f}")
        self.assertLess(v, 0.1)

        # Verify ObstacleTracker filters SDK-merged visible_objects (cone/signal) & tracks moving car velocity.
        ot = ObstacleTracker()
        fleet = {"v1": VehicleState("v1", (0.0, 0.0), 0.0, 0.0, 4.7, 1.8, False, False)}
        obs_t0 = {
            "v1": {
                "visible_objects": [
                    {"object_id": "sig1", "object_type": "signal", "position": {"x": 5.0, "y": 0.0, "z": 0.0}, "numeric_id": 10},
                    {"object_id": "c1", "object_type": "cone", "position": {"x": 8.0, "y": 0.0, "z": 0.0}, "numeric_id": 11},
                    {"object_id": "suv1", "object_type": "suv", "position": {"x": 15.0, "y": 2.0, "z": 0.0}, "width_m": 2.0, "length_m": 4.5, "numeric_id": 12},
                ],
                "obstacles": [
                    {"id": 10, "type": 15, "pos_x": 5.0, "pos_y": 0.0, "length": 0.0, "width": 0.0},
                    {"id": 11, "type": 15, "pos_x": 8.0, "pos_y": 0.0, "length": 2.3, "width": 2.0},
                    {"id": 12, "type": 15, "pos_x": 15.0, "pos_y": 2.0, "length": 4.5, "width": 2.0},
                ],
            }
        }
        dyn0, _ = ot.update(obs_t0, fleet, 1.0)
        self.assertEqual(len(dyn0), 1)
        self.assertEqual(dyn0[0].kind, "suv")

        obs_t1 = json.loads(json.dumps(obs_t0))
        obs_t1["v1"]["visible_objects"][2]["position"]["x"] = 16.0
        obs_t1["v1"]["obstacles"][2]["pos_x"] = 16.0
        dyn1, _ = ot.update(obs_t1, fleet, 1.2)
        self.assertEqual(len(dyn1), 1)
        self.assertGreater(dyn1[0].vel[0], 2.0)

    def test_06_v2_car4_anti_hold_and_off_path_auto_recovery(self) -> None:
        """Reproduce v2 Car 4 seeing a signal mid-turn near roundabout & Car 1 off_path recovery."""
        d2, task2, static2 = load_real_dump("v2")
        fleet = LogisticsFleet(task2, static2, cruise_mps=6.0)
        obs0 = {
            vid: {**d2["observations_t0"][vid], "traffic_signals": d2["raw_responses"]["observations_t0"][vid]["observation"].get("traffic_signals", [])}
            for vid in d2["vehicle_ids"]
        }
        fleet.tick(d2["vehicle_states_t0"], obs0, d2["task_state_t0"], 0.1, lambda *a: False)

        # 1) Bumped 4.4 m off lane (exact live Log-1 Cargo freeze spot (-16.15, 69.42)) ->
        #    MUST enter smooth 'recover' crawl (NEVER paralyze in off_path!) and rejoin the lane cleanly.
        g2 = fleet.graph
        tr_rec = g2.tree((-11.75, 70.0), -math.pi / 2)
        p_rec = g2.route(tr_rec, (-11.75, 10.0), radius=2.0)
        self.assertIsNotNone(p_rec)
        trk_rec = VehicleDynamicsTracker(is_cargo=True)
        rx, ry, ryaw, rv = -16.15, 69.42, -math.radians(83.1), 0.0
        dt = 1.0 / 15.0
        rejoined = False
        for _ in range(int(12.0 / dt)):
            car_r = VehicleState("c1", (rx, ry), ryaw, rv, 4.66, 1.88, True, False)
            out_r = compute_control(car_r, p_rec, trk_rec, {}, [], [], dt, cruise_mps=6.0)
            self.assertFalse(out_r.off_path, "4.4 m lateral bump must recover smoothly without off_path freeze!")
            a = 18.0 * out_r.throttle - (5.0 * out_r.brake if rv > 0.01 else 0.0) - 0.06 * rv
            rv = max(0.0, rv + a * dt)
            ryaw += rv * (-out_r.steering / 9.64) * dt
            rx += rv * math.cos(ryaw) * dt
            ry += rv * math.sin(ryaw) * dt
            if abs(rx - (-11.75)) < 1.0:
                rejoined = True
                break
        self.assertTrue(rejoined, f"Bumped Cargo failed to rejoin lane; ended at ({rx:.2f}, {ry:.2f})")

        # 2) Far teleport (> 10 m off current path, onto another road) -> triggers off_path and replans cleanly next tick!
        st_mut = json.loads(json.dumps(d2["vehicle_states_t0"]))
        st_mut[0]["pose"]["pos_x"] = -165.08
        st_mut[0]["pose"]["pos_y"] = -10.0
        out1 = fleet.tick(st_mut, obs0, d2["task_state_t0"], 0.3, lambda *a: False)
        self.assertTrue(out1[d2["vehicle_ids"][0]].off_path)
        out2 = fleet.tick(st_mut, obs0, d2["task_state_t0"], 0.4, lambda *a: False)
        self.assertFalse(out2[d2["vehicle_ids"][0]].off_path)
        self.assertIn(d2["vehicle_ids"][0], fleet.jobs)

    def test_07_full_end_to_end_v1_and_v2_closed_loop_mission(self) -> None:
        """Full multi-vehicle mission on real v1, v2 & v3 maps: A->B->C -> Scan F -> Replan -> Mutex -> O -> Berth."""
        for vname, use_obs_conv in (("v1", False), ("v2", True), ("v3", True)):
            d, task, static = load_real_dump(vname)
            sigs = [str(o["object_id"]) for o in task["shared_task_objects"] if o["object_type"] == "signal"]
            # Place signals on real outer corridors (incl. exact live-v2 Signal coord (-76.79, -228.85))
            # + roadblock near fence + berths past dead-end east roads!
            signals_pos = {
                sigs[0]: (-11.75, 10.0),
                sigs[1]: (-165.08, -10.0),
                sigs[2]: (-76.79, -228.85),
            }
            berths = [{"object_id": "berth_D", "x": -11.75, "y": -356.5}]
            if vname in ("v2", "v3"):
                berths.append({"object_id": "berth_E", "x": -165.08, "y": -356.5})

            sim = KinematicUnitySim(
                task,
                static,
                d["vehicle_states_t0"],
                signals_pos=signals_pos,
                roadblock_pos=(-85.08, -258.0),
                closed_roads=["156", "157"],
                berths=berths,
                use_report_obs=use_obs_conv,
            )
            fleet = LogisticsFleet(sim.task, static, cruise_mps=7.0)
            # Pre-seed signal positions after initial discovery OR let cars discover via explore!
            # Test genuine blind discovery from t=0 (signals hidden until within 30 m!).
            dt = 0.20  # 5 Hz fast test step (verified smooth & stable)
            max_steps = int(580.0 / dt)
            for _ in range(max_steps):
                ts = sim.get_task_state()
                if ts["phase"] == "Completed":
                    break
                outs = fleet.tick(sim.get_states(), sim.get_observations(), ts, sim.t, sim.interact)
                sim.step(outs, dt)

            self.assertEqual(sim.violations, [], f"{vname} violations: {sim.violations[:5]}")
            self.assertEqual(sim.verified, 3, f"{vname} signals verified={sim.verified}/3 at t={sim.t:.1f}s")
            self.assertTrue(sim.roadblock_scanned, f"{vname} failed to scan roadblock")
            self.assertTrue(sim.check_done, f"{vname} failed checkpoint O")
            self.assertEqual(
                len(sim.delivered_berths),
                len(berths),
                f"{vname} delivered={sim.delivered_berths} passed={sim.passed_trucks} at t={sim.t:.1f}s",
            )

    def test_08_generalization_on_rotated_translated_unseen_map(self) -> None:
        """Prove zero hardcoded coordinates/IDs by rotating & shifting the entire v1 map by 37 deg + (500, -400)."""
        d, task, static = load_real_dump("v1")
        ang = math.radians(37.0)
        ca, sa = math.cos(ang), math.sin(ang)
        ox, oy = 500.0, -400.0

        def xform_pt(p: dict) -> dict:
            x, y = float(p["x"]), float(p["y"])
            return {"x": x * ca - y * sa + ox, "y": x * sa + y * ca + oy, "z": float(p.get("z", 0.0))}

        def xform_xy(x: float, y: float) -> tuple[float, float]:
            return x * ca - y * sa + ox, x * sa + y * ca + oy

        rot_static = json.loads(json.dumps(static))
        for r in rot_static["roads"]:
            r["begin_pos"] = xform_pt(r["begin_pos"])
            r["end_pos"] = xform_pt(r["end_pos"])
            r["stop_line"] = [xform_pt(p) for p in (r.get("stop_line") or [])]
            for ln in r["lanes"]:
                ln["path_points"] = [xform_pt(p) for p in ln["path_points"]]
                ln["left_border"]["path_points"] = [xform_pt(p) for p in ln["left_border"]["path_points"]]
                ln["right_border"]["path_points"] = [xform_pt(p) for p in ln["right_border"]["path_points"]]
        for o in rot_static["static_objects"]:
            o["position"] = xform_pt(o["position"])
            o["orientation_degrees"]["z"] = (float(o["orientation_degrees"]["z"]) - 37.0) % 360.0
        for a in rot_static["junction_arms"]:
            a["stop_line"] = [xform_pt(p) for p in a["stop_line"]]

        rot_task = json.loads(json.dumps(task))
        for o in rot_task["shared_task_objects"]:
            if o.get("position") is not None:
                o["position"] = xform_pt(o["position"])

        rot_states = json.loads(json.dumps(d["vehicle_states_t0"]))
        for s in rot_states:
            nx, ny = xform_xy(s["pose"]["pos_x"], s["pose"]["pos_y"])
            s["pose"]["pos_x"], s["pose"]["pos_y"] = nx, ny
            s["pose"]["ori_z"] = (float(s["pose"]["ori_z"]) - 37.0) % 360.0

        sigs = [str(o["object_id"]) for o in rot_task["shared_task_objects"] if o["object_type"] == "signal"]
        signals_pos = {
            sigs[0]: xform_xy(-11.75, 10.0),
            sigs[1]: xform_xy(-165.08, -10.0),
            sigs[2]: xform_xy(-76.79, -228.85),
        }
        bx, by = xform_xy(-11.75, -356.5)
        sim = KinematicUnitySim(
            rot_task,
            rot_static,
            rot_states,
            signals_pos=signals_pos,
            roadblock_pos=xform_xy(-85.08, -258.0),
            closed_roads=["156", "157"],
            berths=[{"object_id": "berth_rot", "x": bx, "y": by}],
        )
        fleet = LogisticsFleet(sim.task, rot_static, cruise_mps=7.0)
        dt = 0.20
        for _ in range(int(580.0 / dt)):
            ts = sim.get_task_state()
            if ts["phase"] == "Completed":
                break
            outs = fleet.tick(sim.get_states(), sim.get_observations(), ts, sim.t, sim.interact)
            sim.step(outs, dt)

        self.assertEqual(sim.violations, [], f"Rotated unseen map violations: {sim.violations[:5]}")
        self.assertEqual(sim.verified, 3)
        self.assertTrue(sim.roadblock_scanned)
        self.assertTrue(sim.check_done)
        self.assertEqual(len(sim.delivered_berths), 1)

    def test_09_utf8_no_bom_and_hygiene(self) -> None:
        files = list(LOGISTICS_DIR.glob("*.py")) + [ROOT / "run_logistics.bat", Path(__file__)]
        bad_win = "C:" + "\\Users\\"
        bad_posix = "C:" + "/Users/"
        for fp in files:
            raw = fp.read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"BOM detected in {fp}")
            txt = raw.decode("utf-8")
            self.assertNotIn(bad_win, txt, f"Host user path leaked in {fp}")
            self.assertNotIn(bad_posix, txt, f"Host user path leaked in {fp}")

    def test_10_live_regressions_key_candidates_suv_yield_and_real_unity_turns(self) -> None:
        """Verify fixes for all live v1 failures: hint key extraction, 8.33 m/s SUV cone-yield, real R_min turns."""
        # A. Multi-format hint key extraction & rejection rotation
        self.assertEqual(extract_key_candidates("K7-9421")[0], "K7-9421")
        self.assertEqual(extract_key_candidates("现场验证码：SIG-A-8821")[0], "SIG-A-8821")
        self.assertEqual(extract_key_candidates("Key: AB12-34")[0], "AB12-34")
        self.assertEqual(extract_key_candidates("铭牌 key=7392 请提交")[0], "7392")

        # Verify fleet rotates key candidates when server rejects first format
        d1, task1, static1 = load_real_dump("v1")
        sig_a = next(str(o["object_id"]) for o in task1["shared_task_objects"] if o["object_type"] == "signal")
        fleet_k = LogisticsFleet(task1, static1, cruise_mps=6.0)
        sent_keys: list[str] = []

        def fake_interact(_vid: str, _oid: str, act: str, pay: dict | None) -> bool:
            if act == "submit_key":
                k = str((pay or {}).get("key", ""))
                sent_keys.append(k)
                return k == "现场铭牌：A9-01"  # force fallback to 2nd candidate!
            return False

        obs_k = {
            vid: {
                "visible_objects": [
                    {
                        "object_id": sig_a,
                        "object_type": "signal",
                        "state": "key_visible",
                        "distance_m": 1.2,
                        "position": {"x": -11.75, "y": 100.0, "z": 0.0},
                        "hint": "现场铭牌：A9-01",
                    }
                ]
                if i == 0
                else [],
                "obstacles": [],
                "traffic_signals": [],
            }
            for i, vid in enumerate(d1["vehicle_ids"])
        }
        fleet_k.tick(d1["vehicle_states_t0"], obs_k, d1["task_state_t0"], 0.1, fake_interact)
        fleet_k.tick(d1["vehicle_states_t0"], obs_k, d1["task_state_t0"], 0.6, fake_interact)
        self.assertEqual(sent_keys, ["A9-01", "现场铭牌：A9-01"])

        # B. Exact live Log-1 t=15..18 s crash: Cargo bypassing cone (-11.67, 36.67) vs 8.33 m/s oncoming SUV!
        g1 = RoadGraph(static1)
        tr_c = g1.tree((-11.75, 58.0), -math.pi / 2)
        path_c = g1.route(tr_c, (-11.75, 5.0), radius=2.0)
        self.assertIsNotNone(path_c)
        trk_c = VehicleDynamicsTracker(is_cargo=True)
        ot = ObstacleTracker()
        cx, cy, cyaw, cv = -11.75, 58.0, -math.pi / 2, 4.5
        sx, sy = -11.25, 0.0  # northbound SUV at +8.33 m/s
        thr_e, brk_e, str_e = 0.0, 0.0, 0.0
        dt = 1.0 / 15.0
        min_suv_dist = 999.0
        for step in range(int(18.0 / dt)):
            t_now = step * dt
            sy += 8.333 * dt
            sx_cur = -11.25 if sy < 24.0 else (-11.25 + min(1.0, (sy - 24.0) / 14.0) * 3.0)
            car = VehicleState("c1", (cx, cy), cyaw, cv, 5.25, 2.50, True, False)
            d_suv = math.hypot(cx - sx_cur, cy - sy)
            min_suv_dist = min(min_suv_dist, d_suv)
            vis_list = []
            if d_suv <= 30.0:
                vis_list.append(
                    {
                        "object_id": "suv_live",
                        "object_type": "suv",
                        "position": {"x": sx_cur, "y": sy, "z": 0.0},
                        "velocity": {"x": 0.0, "y": 8.333, "z": 0.0},
                        "length_m": 4.85,
                        "width_m": 1.93,
                    }
                )
            dyn, _ = ot.update({"c1": {"visible_objects": vis_list, "obstacles": []}}, {"c1": car}, t_now)
            # Include scheduler's oncoming cone-yield block just like live fleet.tick
            traffic = list(dyn)
            for cone in g1.cones:
                rel_c = sub(cone.pos, car.pos)
                ac = dot(rel_c, car.heading)
                if 3.0 < ac < 26.0 and abs(dot(rel_c, perp_left(car.heading))) <= 3.2:
                    for ob in dyn:
                        os = math.hypot(*ob.vel)
                        if os >= 0.35 and dot(ob.vel, car.heading) < -0.45 * os:
                            u_ob = (ob.vel[0] / os, ob.vel[1] / os)
                            ro = sub(cone.pos, ob.pos)
                            if -5.0 < dot(ro, u_ob) < max(30.0, os * 4.5 + 12.0) and abs(dot(ro, perp_left(u_ob))) < 5.8:
                                traffic.append(DynamicObstacle(move(car.pos, car.heading, max(0.5, ac - 13.5)), (0.0, 0.0), 2.5, 1.0, "yield"))
                                break
            out = compute_control(car, path_c, trk_c, {}, traffic, g1.static_objects, dt, cruise_mps=6.0)
            thr_e += (dt / 0.25) * (out.throttle - thr_e)
            brk_e += (dt / 0.25) * (out.brake - brk_e)
            str_e += (dt / 0.18) * (out.steering - str_e)
            a = 18.0 * thr_e - (5.0 * brk_e if cv > 0.01 else 0.0) - 0.06 * cv
            cv_new = max(0.0, cv + a * dt)
            cyaw += 0.5 * (cv + cv_new) * (-str_e / 9.64) * dt
            cx += 0.5 * (cv + cv_new) * math.cos(cyaw) * dt
            cy += 0.5 * (cv + cv_new) * math.sin(cyaw) * dt
            cv = cv_new
        self.assertGreater(min_suv_dist, 2.3, f"Cargo collided with 8.33 m/s SUV (min_dist={min_suv_dist:.2f} m)!")
        self.assertLess(cy, 30.0, f"Cargo failed to resume & pass cone after SUV passed (y={cy:.1f})")

        # C. Real Unity R_min=9.64 m Cargo & 5.6 m Patrol on R=13 m right turn (old Cargo CTE was +1.66 m!)
        for is_cargo, r_min, max_allowed_cte in ((False, 5.6, 0.28), (True, 9.64, 0.32)):
            tr_r = g1.tree((-210.0, -331.58), math.pi)
            p_r = g1.route(tr_r, (-241.58, -285.0), radius=2.0)
            self.assertIsNotNone(p_r)
            trk_r = VehicleDynamicsTracker(is_cargo=is_cargo)
            rx, ry, ryaw, rv = -210.0, -331.58, math.pi, 4.8
            te, be, se = 0.0, 0.0, 0.0
            worst_cte = 0.0
            min_turn_v = 99.0
            for _ in range(int(20.0 / dt)):
                car = VehicleState("t", (rx, ry), ryaw, rv, 4.66, 1.88, is_cargo, False)
                out = compute_control(car, p_r, trk_r, {}, [], [], dt, cruise_mps=6.0)
                te += (dt / 0.25) * (out.throttle - te)
                be += (dt / 0.25) * (out.brake - be)
                se += (dt / 0.18) * (out.steering - se)
                a = (18.0 if is_cargo else 95.0) * te - (5.0 * be if rv > 0.01 else 0.0) - 0.06 * rv
                rv_new = max(0.0, rv + a * dt)
                ryaw += 0.5 * (rv + rv_new) * (-se / r_min) * dt
                rx += 0.5 * (rv + rv_new) * math.cos(ryaw) * dt
                ry += 0.5 * (rv + rv_new) * math.sin(ryaw) * dt
                rv = rv_new
                if -243.0 < rx < -226.0 and -332.5 < ry < -314.0:
                    worst_cte = max(worst_cte, abs(out.cte))
                    min_turn_v = min(min_turn_v, rv)
                if ry > -295.0:
                    break
            self.assertLess(worst_cte, max_allowed_cte, f"cargo={is_cargo} R=13m turn CTE={worst_cte:.2f} m")
            self.assertGreater(min_turn_v, 4.4, f"cargo={is_cargo} slowed down too much in R=13m turn: {min_turn_v:.2f} m/s")

        # D. Cargo (R_min=9.64 m) tight R=5.2 m left turn with exact C1 circular-arc fillet (old overshoot was +3.07 m!)
        tr_l = g1.tree((40.0, -235.08), 0.0)
        p_l = g1.route(tr_l, (71.75, -195.0), radius=2.0, min_turn_radius=9.6)
        self.assertIsNotNone(p_l)
        trk_l = VehicleDynamicsTracker(is_cargo=True)
        lx, ly, lyaw, lv = 40.0, -235.08, 0.0, 4.8
        te = be = se = 0.0
        max_lx = 0.0
        for _ in range(int(20.0 / dt)):
            out = compute_control(VehicleState("cl", (lx, ly), lyaw, lv, 4.66, 1.88, True, False), p_l, trk_l, {}, [], g1.static_objects, dt, cruise_mps=6.0)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            lv_new = max(0.0, lv + (18.0 * te - (5.0 * be if lv > 0.01 else 0.0) - 0.06 * lv) * dt)
            lyaw += 0.5 * (lv + lv_new) * (-se / 9.64) * dt
            lx += 0.5 * (lv + lv_new) * math.cos(lyaw) * dt
            ly += 0.5 * (lv + lv_new) * math.sin(lyaw) * dt
            lv = lv_new
            max_lx = max(max_lx, lx)
            if ly > -200.0:
                break
        # Exit lane is x=71.75 (outer solid edge x=73.50); filleted Cargo arc must stay strictly < 72.5 m!
        self.assertLess(max_lx, 72.5, f"Cargo tight left turn overshot exit lane: max_x={max_lx:.2f} (lane=71.75)")

    def test_11_fillet_no_180_barb_and_wall_pin_reverse_escape(self) -> None:
        """Root Cause 1: no 180-deg barb on close corner, safe rear-target recover, explore hold, and wall reverse."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # A. Exact t=198.16 close corner (-165.08, -228.55) -> (-124.5, -235.1) must have zero foldback barb
        tr = g1.tree((-165.08, -228.55), -math.pi / 2)
        p_close = g1.route(tr, (-124.5, -235.1), radius=2.0, min_turn_radius=9.6)
        self.assertIsNotNone(p_close)
        for i in range(1, len(p_close.points) - 1):
            u_seg = unit(p_close.points[i - 1], p_close.points[i])
            v_seg = unit(p_close.points[i], p_close.points[i + 1])
            if u_seg != (0.0, 0.0) and v_seg != (0.0, 0.0):
                self.assertGreater(dot(u_seg, v_seg), 0.3, f"180-deg barb at idx {i}: {p_close.points[i - 1 : i + 2]}")

        # Closed-loop Cargo starting from (-165.08, -228.55) at v=2.44 must NEVER steer right (+1.0) into west wall
        trk = VehicleDynamicsTracker(is_cargo=True)
        cx, cy, cyaw, cv = -165.08, -228.55, -math.pi / 2, 2.44
        te = be = se = 0.0
        dt = 1.0 / 15.0
        min_x = cx
        for _ in range(int(8.0 / dt)):
            out = compute_control(VehicleState("c1", (cx, cy), cyaw, cv, 4.66, 1.88, True, False), p_close, trk, {}, [], g1.static_objects, dt, cruise_mps=6.0)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            cv_new = max(0.0, cv + (18.0 * te - (5.0 * be if cv > 0.01 else 0.0) - 0.06 * cv) * dt)
            cyaw += 0.5 * (cv + cv_new) * (-se / 9.64) * dt
            cx += 0.5 * (cv + cv_new) * math.cos(cyaw) * dt
            cy += 0.5 * (cv + cv_new) * math.sin(cyaw) * dt
            cv = cv_new
            min_x = min(min_x, cx)
        self.assertGreater(min_x, -166.2, f"Cargo veered right off corner to x={min_x:.2f}")

        # B. Recover mode when target is behind vehicle (dot(u, delta) < 0) must turn BACK toward lane, not away
        tr_rec = g1.tree((-165.08, -210.0), -math.pi / 2)
        p_rec = g1.route(tr_rec, (-165.08, -229.0), radius=2.0)
        self.assertIsNotNone(p_rec)
        # Car is 4 m EAST of southbound lane (-161.08) and facing NORTH (pi/2) -> must steer LEFT (-1.0) back west
        car_back = VehicleState("cb", (-161.08, -225.0), math.pi / 2, 1.5, 4.66, 1.88, True, False)
        trk_b = VehicleDynamicsTracker(is_cargo=True)
        out_b = compute_control(car_back, p_rec, trk_b, {}, [], [], dt)
        self.assertLess(out_b.steering, 0.0, "Recover with rear target steered away from lane instead of back toward it")

        # C. Explore chaining guard: inside short approach lane 334, hold straight explore instead of snapping 90-deg turn
        fleet_exp = LogisticsFleet(task1, static1, cruise_mps=6.0)
        v1_id = d1["vehicle_ids"][0]
        tr_south = g1.tree((-165.08, -210.0), -math.pi / 2)
        p_south = g1.route(tr_south, (-165.08, -238.0), radius=2.0)
        self.assertIsNotNone(p_south)
        from scheduler import VehicleJob
        fleet_exp.jobs[v1_id] = VehicleJob("explore", p_south, target=(-165.08, -238.0), priority=10)
        fleet_exp.covered_survey = {k for k in g1.survey_points if math.dist(g1.survey_points[k], (-124.5, -235.1)) > 20.0}
        st_334 = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_334[0]["pose"]["pos_x"], st_334[0]["pose"]["pos_y"], st_334[0]["pose"]["ori_z"] = -165.08, -224.0, 90.0
        st_334[0]["speed_mps"] = 3.0
        obs_empty = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet_exp.tick(st_334, obs_empty, d1["task_state_t0"], 1.0, lambda *a: False)
        self.assertIn(v1_id, fleet_exp.jobs)
        self.assertEqual(fleet_exp.jobs[v1_id].target, (-165.08, -238.0))

        # D. Wall-pinning reverse escape: stuck with positive throttle & |v| < 0.10 >= 2.5 s -> GearMode.REVERSE 2.5 s
        fleet_pin = LogisticsFleet(task1, static1, cruise_mps=6.0)
        st_pin = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_pin[0]["pose"]["pos_x"], st_pin[0]["pose"]["pos_y"], st_pin[0]["pose"]["ori_z"] = -168.0, -245.0, 90.0
        st_pin[0]["speed_mps"] = 0.0
        tr_pin = g1.tree((-165.08, -240.0), -math.pi / 2)
        p_pin = g1.route(tr_pin, (-165.08, -275.0), radius=2.0)
        rev_seen = False
        rev_ended_replan = False
        min_rev_vt = 0.0
        t_cur = 0.0
        fleet_pin.next_plan_time = 99.0
        while t_cur < 7.0:
            t_cur += 0.2
            if not rev_seen:
                fleet_pin.jobs[v1_id] = VehicleJob("explore", p_pin, target=(-165.08, -275.0), priority=10)
            outs_p = fleet_pin.tick(st_pin, obs_empty, d1["task_state_t0"], t_cur, lambda *a: False)
            out0 = outs_p[v1_id]
            if out0.reverse:
                rev_seen = True
                self.assertLessEqual(out0.target_speed, 0.0)
                min_rev_vt = min(min_rev_vt, out0.target_speed)
                st_pin[0]["speed_mps"] = -1.4
                st_pin[0]["pose"]["pos_y"] += 1.4 * 0.2
            elif rev_seen:
                rev_ended_replan = True
                break
        self.assertTrue(rev_seen, "Wall-pinning >= 2.5 s failed to trigger GearMode.REVERSE escape")
        self.assertLess(min_rev_vt, -1.0, "Wall-pinning escape did not command negative reverse speed")
        self.assertTrue(rev_ended_replan, "Wall-pinning escape failed to exit reverse after 2.5 s")

        # E. main.py run_session maps out.reverse=True to reverse_gear (GearMode.REVERSE)
        from main import run_session

        class _FakeCtrl:
            def __init__(self) -> None:
                self.gear = 1
                self.throttle = 0.0
                self.brake = 0.0
                self.steering = 0.0

        sent_gears: list[int] = []

        class _FakeAPI:
            def __init__(self) -> None:
                self.step_n = 0

            def connect(self) -> None:
                pass

            def get_task(self) -> dict:
                return task1

            def get_scene_static_data(self) -> dict:
                return static1

            def get_vehicle_states(self) -> list[dict]:
                st_s = json.loads(json.dumps(d1["vehicle_states_t0"]))
                # Place Cargo 1 on spoke 185 facing north (ori_z=270 -> yaw=+pi/2) so replan triggers spoke_reverse
                st_s[0]["pose"]["pos_x"], st_s[0]["pose"]["pos_y"], st_s[0]["pose"]["ori_z"] = -81.58, -172.0, 270.0
                st_s[0]["speed_mps"] = 0.0
                return st_s

            def get_observation(self, vid: str) -> dict:
                return {"visible_objects": [], "obstacles": [], "traffic_signals": []}

            def get_task_state(self) -> dict:
                self.step_n += 1
                ts = json.loads(json.dumps(d1["task_state_t0"]))
                if self.step_n > 3:
                    ts["phase"] = "Completed"
                return ts

            def set_vehicle_controls(self, ctrls: dict) -> None:
                sent_gears.append(ctrls[v1_id].gear)

            def get_events(self, after_sequence: int = 0) -> list:
                return []

            def stop_vehicles(self, ids: list) -> None:
                pass

            def close(self) -> None:
                pass

        run_session(
            _FakeAPI(),
            _FakeCtrl,
            1,
            RuntimeError,
            lambda *a, **kw: None,
            listen=False,
            reverse_gear=2,
        )
        self.assertIn(2, sent_gears, "run_session did not forward GearMode.REVERSE when out.reverse=True")

    def test_12_roundabout_spoke_discovery_and_reverse_exit(self) -> None:
        """Root Cause 2: discover signal C inside roundabout spoke (185) and reverse out cleanly without mutex violation."""
        d1, task1, static1 = load_real_dump("v1")
        gate = next(o for o in task1["shared_task_objects"] if o["object_type"] == "intersection")
        g1 = RoadGraph(static1, (gate["position"]["x"], gate["position"]["y"]))

        # A. Spoke survey points: exactly ONE deepest point per radial spoke (no double-reverse), >= 18 m from entry stops;
        # and 100% of live survey_points must be mutually reachable from vehicle spawn (zero unreachable stubs stealing spacing).
        self.assertEqual(len(g1.spoke_survey_points), 4)
        covered_lids = {lid for lid, _ in g1.spoke_survey_points}
        for req_lid in ("116", "122", "126", "185"):
            self.assertIn(req_lid, covered_lids, f"Missing spoke_survey_point on feeder {req_lid}")
        tr_spawn = g1.tree((-11.7, 100.0), -math.pi / 2, allow_entry=False, allow_feeder=False)
        self.assertIsNotNone(tr_spawn)
        for slid_s, _ in g1.survey_points:
            self.assertIn(slid_s, tr_spawn[1], f"Unreachable survey_point on lane {slid_s}")
        self.assertIn("181", g1.live_lanes, "Lane 181 (Signal A corridor) must stay live via 181->180 lane change")
        self.assertIn("181", tr_spawn[1], "Lane 181 must be reachable from vehicle spawn")
        self.assertTrue(
            any(lid in ("180", "181") for lid, _ in g1.survey_points),
            "East 180/181 corridor missing from survey_points",
        )
        entry_stops = g1.entry_stop_points()
        for (lid, _), pt in g1.spoke_survey_points.items():
            self.assertNotIn(lid, g1.entry_lanes)
            self.assertNotIn(lid, g1.ring_lanes)
            self.assertGreaterEqual(min(math.dist(pt, es) for es in entry_stops), 18.0)

        # B. Straight spoke_reverse out of feeder 185 back onto live_lane keeps |cte| < 0.30 m (zero line crossing)
        rev_p = g1.feeder_reverse_path((-81.58, -172.0), math.pi / 2)
        self.assertIsNotNone(rev_p)
        self.assertIn(rev_p.lanes[-1], g1.live_lanes)
        trk_r = VehicleDynamicsTracker(is_cargo=False)
        px, py, pyaw, pv = -81.58, -172.0, math.pi / 2, 0.0
        te = be = se = 0.0
        dt = 1.0 / 15.0
        max_rev_cte = 0.0
        for _ in range(int(45.0 / dt)):
            car = VehicleState("p_rev", (px, py), pyaw, pv, 4.7, 1.82, False, False)
            out = compute_control(car, rev_p, trk_r, {}, [], [], dt, cruise_mps=2.2, reverse=True)
            self.assertTrue(out.reverse)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            a = -95.0 * te + (5.5 * be if pv < -0.01 else 0.0) - 0.06 * pv
            pv_new = max(-4.0, min(0.0, pv + a * dt))
            v_mid = 0.5 * (pv + pv_new)
            pyaw += v_mid * (-se / (5.6 * (0.704 / 0.599))) * dt
            px += v_mid * math.cos(pyaw) * dt
            py += v_mid * math.sin(pyaw) * dt
            pv = pv_new
            max_rev_cte = max(max_rev_cte, abs(out.cte))
            if py < -238.0 and abs(pv) < 0.15:
                break
        self.assertLess(max_rev_cte, 0.30, f"Spoke reverse CTE too large: {max_rev_cte:.2f} m")
        snap_done = g1.snap((px, py), pyaw, max_radius=3.5)
        self.assertIsNotNone(snap_done)
        self.assertIn(snap_done[0], g1.live_lanes)

        # C. Full closed-loop v1 mission with Signal C hidden deep inside spoke 185 at (-81.58, -185.0)
        sigs = [str(o["object_id"]) for o in task1["shared_task_objects"] if o["object_type"] == "signal"]
        signals_pos = {
            sigs[0]: (-11.75, 10.0),
            sigs[1]: (-165.08, -10.0),
            sigs[2]: (-81.58, -185.0),
        }
        sim = KinematicUnitySim(
            task1,
            static1,
            d1["vehicle_states_t0"],
            signals_pos=signals_pos,
            roadblock_pos=(-85.08, -258.0),
            closed_roads=["156", "157"],
            berths=[{"object_id": "berth_D", "x": -11.75, "y": -356.5}],
        )
        fleet = LogisticsFleet(sim.task, static1, cruise_mps=7.0)
        dt_sim = 0.20
        for _ in range(int(580.0 / dt_sim)):
            ts = sim.get_task_state()
            if ts["phase"] == "Completed":
                break
            outs = fleet.tick(sim.get_states(), sim.get_observations(), ts, sim.t, sim.interact)
            sim.step(outs, dt_sim)
        self.assertEqual(sim.violations, [], f"Spoke Signal C violations: {sim.violations[:5]}")
        self.assertEqual(sim.verified, 3, f"Failed to discover Signal C in spoke 185: verified={sim.verified}/3")
        self.assertTrue(sim.roadblock_scanned)
        self.assertEqual(len(sim.delivered_berths), 1)

    def test_13_narrow_single_cone_inlane_shift_and_no_cross_opposing_ext(self) -> None:
        """True 2.50 m Cargo width closes centerline-cone lane 0/1 while LINE_DASH 181->180 keeps 181 live."""
        _, _, s1 = load_real_dump("v1")
        g1 = RoadGraph(s1)
        # Live Unity proved Cargo true width is 2.45 m (not 1.88 m): lane 0/1 centerline cone is unpassable!
        self.assertIn("0", g1.static_closed)
        self.assertIn("1", g1.static_closed)
        # Legal LINE_DASH lane change 181->180 keeps lane 181 (Signal A) live without touching closed lane 0/1.
        self.assertIn(("181", "180"), g1.lane_change_edges)
        self.assertIn("181", g1.live_lanes)
        for closed_id in ("188", "189"):
            self.assertIn(closed_id, g1.static_closed)

        for vname in ("v2", "v3"):
            _, _, sv = load_real_dump(vname)
            gv = RoadGraph(sv)
            for closed_id in ("188", "189", "257", "258", "259"):
                self.assertIn(closed_id, gv.static_closed, f"{vname} {closed_id} must stay closed")

        # Cargo departs Signal A on lane 181 cleanly via S-curve 181 -> 180 -> 453 -> 2 (zero cone/curb hit!)
        tr181 = g1.tree((30.0, -131.08), 0.0)
        p181 = g1.route(tr181, (68.3, -175.0), radius=2.5, min_turn_radius=9.6)
        self.assertIsNotNone(p181)
        self.assertIn("180", p181.lanes)
        self.assertNotIn("0", p181.lanes)
        self.assertNotIn("1", p181.lanes)
        trk0 = VehicleDynamicsTracker(is_cargo=True)
        cx, cy, cyaw, cv = 30.0, -131.08, 0.0, 2.5
        te = be = se = 0.0
        dt = 1.0 / 15.0
        worst_cte = 0.0
        for _ in range(int(35.0 / dt)):
            out = compute_control(VehicleState("c0", (cx, cy), cyaw, cv, 5.25, 2.50, True, False), p181, trk0, {}, [], g1.static_objects, dt, cruise_mps=5.03)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            cv_new = max(0.0, min(5.03, cv + (18.0 * te - (5.0 * be if cv > 0.01 else 0.0) - 0.06 * cv) * dt))
            cyaw += 0.5 * (cv + cv_new) * (-se / 9.8) * dt
            cx += 0.5 * (cv + cv_new) * math.cos(cyaw) * dt
            cy += 0.5 * (cv + cv_new) * math.sin(cyaw) * dt
            cv = cv_new
            worst_cte = max(worst_cte, abs(out.cte))
            if math.hypot(cx - 68.3, cy - (-175.0)) < 3.0:
                break
        self.assertLess(math.hypot(cx - 68.3, cy - (-175.0)), 4.0, f"Cargo failed 181->180->453->2 exit ({cx:.1f},{cy:.1f})")
        self.assertLess(worst_cte, 0.40, f"181->180->453->2 exit CTE too large: {worst_cte:.2f} m")

        # allow_terminal_ext must NOT cross opposing centerline from lane 183 to Signal A (33.33, -131.67) on lane 181
        tr_opp = g1.tree((48.0, -127.58), math.pi)
        p_opp = g1.route(tr_opp, (33.33, -131.67), radius=2.95, only_lane="183", allow_terminal_ext=True)
        self.assertIsNone(p_opp, "allow_terminal_ext illegally jumped across opposing lane 183/181 centerline")
        tr_same = g1.tree((10.0, -131.08), 0.0)
        p_same = g1.route(tr_same, (33.33, -131.67), radius=2.95, require_live=True, allow_terminal_ext=False)
        self.assertIsNotNone(p_same)
        self.assertFalse(p_same.terminal_ext)
        self.assertIn("181", p_same.lanes)

    def test_14_two_car_defer_checkpoint_and_reset_covered_survey(self) -> None:
        """Root Cause 4: 2-car fleets explore in parallel before O; covered_survey resets on unseen signal unlock."""
        d1, task1, static1 = load_real_dump("v1")
        fleet = LogisticsFleet(task1, static1, cruise_mps=6.0)
        obs0 = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(d1["vehicle_states_t0"], obs0, d1["task_state_t0"], 0.1, lambda *a: False)

        for vid in d1["vehicle_ids"]:
            self.assertIn(vid, fleet.jobs)
            self.assertEqual(fleet.jobs[vid].name, "explore", f"2-car fleet sent {vid} to {fleet.jobs[vid].name} instead of exploring")

        # Mark extra survey points covered, then verify signal 0->1 with unseen signal B -> covered_survey resets
        some_keys = list(fleet.graph.survey_points.keys())[:6]
        fleet.covered_survey.update(some_keys)
        ts_next = json.loads(json.dumps(d1["task_state_t0"]))
        ts_next["verified_signal_count"] = 1
        sigs = [str(o["object_id"]) for o in ts_next["shared_task_objects"] if o["object_type"] == "signal"]
        ts_next["shared_task_objects"][0]["state"] = "verified"
        ts_next["shared_task_objects"][1]["state"] = "ready"
        fleet.tick(d1["vehicle_states_t0"], obs0, ts_next, 0.2, lambda *a: False)
        for k in some_keys:
            if math.dist(fleet.graph.survey_points[k], fleet.cars[d1["vehicle_ids"][0]].pos) >= 26.5 and (
                math.dist(fleet.graph.survey_points[k], fleet.cars[d1["vehicle_ids"][1]].pos) >= 26.5
            ):
                self.assertNotIn(k, fleet.covered_survey, "covered_survey was not reset when unseen signal unlocked")

    def test_15_reversing_pedestrian_and_two_wheeler_early_stop(self) -> None:
        """Root Cause 5: fac_ped2 (0x0 size) reversing near edge stops Cargo >= 3.4 m early & caps speed <= 2.0 m/s."""
        _, _, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)
        tr = g1.tree((-165.08, 0.0), -math.pi / 2)
        path = g1.route(tr, (-165.08, -60.0), radius=2.0)
        self.assertIsNotNone(path)

        ot = ObstacleTracker()
        trk = VehicleDynamicsTracker(is_cargo=True)
        cx, cy, cyaw, cv = -165.08, -2.0, -math.pi / 2, 4.5
        ped_x, ped_y, ped_vx = -162.8, -26.67, -1.25
        te = be = 0.0
        dt = 1.0 / 15.0
        max_abs_a = 0.0
        speed_within_12m = 99.0
        min_bumper_gap = 999.0

        for step in range(int(12.0 / dt)):
            t_now = step * dt
            # Pedestrian walks across to edge (-167.2) then reverses back (+1.25 m/s) across lane
            ped_x += ped_vx * dt
            if ped_x < -167.2:
                ped_vx = 1.25
            car = VehicleState("c1", (cx, cy), cyaw, cv, 4.66, 1.88, True, False)
            obs = {
                "c1": {
                    "visible_objects": [
                        {
                            "object_id": "fac_ped2",
                            "object_type": "pedestrian",
                            "position": {"x": ped_x, "y": ped_y, "z": 0.0},
                            "velocity": {"x": ped_vx, "y": 0.0, "z": 0.0},
                            "length_m": 0.0,
                            "width_m": 0.0,
                        },
                        {
                            "object_id": "tw_1",
                            "object_type": "two_wheeler",
                            "position": {"x": -165.08, "y": -90.0, "z": 0.0},
                            "velocity": {"x": -2.5, "y": 0.0, "z": 0.0},
                            "length_m": 2.0,
                            "width_m": 0.75,
                        },
                    ],
                    "obstacles": [],
                }
            }
            dyn, _ = ot.update(obs, {"c1": car}, t_now)
            ped_ob = next(o for o in dyn if o.kind == "pedestrian")
            tw_ob = next(o for o in dyn if o.kind == "two_wheeler")
            self.assertGreaterEqual(ped_ob.half_w, 1.45)
            self.assertGreaterEqual(tw_ob.half_w, 1.45)

            out = compute_control(car, path, trk, {}, dyn, [], dt, cruise_mps=6.0)
            if math.hypot(cx - ped_x, cy - ped_y) <= 12.0:
                speed_within_12m = min(speed_within_12m, out.target_speed)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            a = 18.0 * te - (5.0 * be if cv > 0.01 else 0.0) - 0.06 * cv
            cv_new = max(0.0, cv + a * dt)
            max_abs_a = max(max_abs_a, abs((cv_new - cv) / dt))
            cy -= 0.5 * (cv + cv_new) * dt
            cv = cv_new
            bumper_y = cy - 2.33
            if abs(ped_x - cx) < 3.5:
                min_bumper_gap = min(min_bumper_gap, bumper_y - ped_y)

        self.assertLessEqual(speed_within_12m, 2.05)
        self.assertGreater(min_bumper_gap, 3.4, f"Cargo crept too close to reversing pedestrian: gap={min_bumper_gap:.2f} m")
        self.assertLess(max_abs_a, 4.9)

    def test_16_patrol_k_steer_clamp_and_r52_no_inner_cut(self) -> None:
        """Root Cause 6: Patrol k_steer stays in [4.5, 6.0], ignores transient slew, and never cuts inner yellow line."""
        trk_p = VehicleDynamicsTracker(is_cargo=False)
        trk_c = VehicleDynamicsTracker(is_cargo=True)
        # Transient steering change (>= 0.05) must NOT corrupt k_steer; extreme yaw_rate still clamped
        trk_p.steering = 0.50
        trk_p.prev_steering = 0.30
        trk_p.prev_steering2 = 0.30
        trk_p.observe(4.0, 0.067, yaw=0.0)
        trk_p.observe(4.0, 0.067, yaw=-0.01)  # transient yaw_rate
        self.assertAlmostEqual(trk_p.k_steer, 5.8, places=6)

        for _ in range(40):
            trk_p.steering = -0.60
            trk_p.prev_steering = -0.60
            trk_p.prev_steering2 = -0.60
            trk_p.observe(5.0, 0.067, yaw=0.0)
            trk_p.steering = -0.60
            trk_p.prev_steering = -0.60
            trk_p.prev_steering2 = -0.60
            trk_p.observe(5.0, 0.067, yaw=0.01)  # artificially tiny yaw_rate -> would drift to 14.5 without clamp
        self.assertLessEqual(trk_p.k_steer, 6.0)
        self.assertGreaterEqual(trk_p.k_steer, 4.5)

        for _ in range(40):
            trk_c.steering = -0.60
            trk_c.prev_steering = -0.60
            trk_c.prev_steering2 = -0.60
            trk_c.observe(5.0, 0.067, yaw=0.0)
            trk_c.steering = -0.60
            trk_c.prev_steering = -0.60
            trk_c.prev_steering2 = -0.60
            trk_c.observe(5.0, 0.067, yaw=0.005)
        self.assertLessEqual(trk_c.k_steer, 10.8)
        self.assertGreaterEqual(trk_c.k_steer, 8.2)

        # Patrol R=5.2 m left turn (even with R_min=5.9 m physical chassis) must NOT cut inside double yellow (> 0.81 m)
        _, _, static2 = load_real_dump("v2")
        g2 = RoadGraph(static2)
        tr = g2.tree((-245.08, -190.0), -math.pi / 2)
        path = g2.route(tr, (-190.0, -235.08), radius=2.0)
        self.assertIsNotNone(path)
        trk_turn = VehicleDynamicsTracker(is_cargo=False)
        px, py, pyaw, pv = -245.08, -190.0, -math.pi / 2, 4.5
        te = be = se = 0.0
        dt = 1.0 / 15.0
        max_in_cte = 0.0
        for _ in range(int(20.0 / dt)):
            out = compute_control(VehicleState("p2", (px, py), pyaw, pv, 4.7, 1.82, False, False), path, trk_turn, {}, [], [], dt, cruise_mps=6.5)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            pv_new = max(0.0, pv + (95.0 * te - (5.5 * be if pv > 0.01 else 0.0) - 0.06 * pv) * dt)
            pyaw += 0.5 * (pv + pv_new) * (-se / 5.9) * dt
            px += 0.5 * (pv + pv_new) * math.cos(pyaw) * dt
            py += 0.5 * (pv + pv_new) * math.sin(pyaw) * dt
            pv = pv_new
            if py < -225.0:
                max_in_cte = max(max_in_cte, out.cte)
            self.assertLessEqual(trk_turn.k_steer, 6.0)
            if px > -195.0:
                break
        self.assertLess(max_in_cte, 0.45, f"Patrol cut inner corner by {max_in_cte:.2f} m")

    def test_17_unlit_stop_line_parsing_and_yellow_red_24m_buffer(self) -> None:
        """Root Cause 7: all stop_line roads get stop_idx; lights check rid in lights; 2.4 m buffer prevents overrun."""
        _, _, static2 = load_real_dump("v2")
        g2 = RoadGraph(static2)
        # Road 192 has a stop_line even when absent from static.traffic_signal_approaches
        self.assertIn("226", g2.lanes)
        self.assertIsNotNone(g2.lanes["226"].stop_idx)
        tr_u = g2.tree((-10.0, -260.0), math.pi / 2)
        p_u = g2.route(tr_u, (-10.0, -210.0), radius=2.0)
        self.assertIsNotNone(p_u)
        self.assertTrue(any(rid == "192" for _, rid in p_u.stops))
        # When 192 is NOT in lights, car must NOT brake for unlit stop_line
        out_unlit = compute_control(VehicleState("p", (-10.0, -242.0), math.pi / 2, 4.5, 4.7, 1.82, False, False), p_u, VehicleDynamicsTracker(False), {}, [], [], 0.067)
        self.assertNotEqual(out_unlit.reason, "light")

        # Curved lane 550 / road 498 approach at 4.8 m/s on expiring green (rem=2.2 s -> yellow) stops >= 2.2 m before line
        _, _, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)
        tr_550 = g1.tree((-161.58, -280.0), math.pi / 2)
        p_550 = g1.route(tr_550, (-120.0, -235.08), radius=2.0)
        self.assertIsNotNone(p_550)
        self.assertTrue(any(rid == "498" for _, rid in p_550.stops))

        trk = VehicleDynamicsTracker(is_cargo=False)
        px, py, pyaw, pv = -161.58, -275.0, math.pi / 2, 4.8
        te = be = se = 0.0
        dt = 1.0 / 15.0
        for step in range(int(12.0 / dt)):
            t_now = step * dt
            # Green with only 4.0 s remaining at t=0 -> transitions to yellow at t=4.0 -> red at t=7.0
            if t_now < 4.0:
                lt = {"498": {"road_id": "498", "color": "green", "seconds_until_change": 4.0 - t_now}}
            elif t_now < 7.0:
                lt = {"498": {"road_id": "498", "color": "yellow", "seconds_until_change": 7.0 - t_now}}
            else:
                lt = {"498": {"road_id": "498", "color": "red", "seconds_until_change": 10.0}}
            out = compute_control(VehicleState("p498", (px, py), pyaw, pv, 4.7, 1.82, False, False), p_550, trk, lt, [], [], dt, cruise_mps=6.0)
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            pv_new = max(0.0, pv + (95.0 * te - (5.5 * be if pv > 0.01 else 0.0) - 0.06 * pv) * dt)
            pyaw += 0.5 * (pv + pv_new) * (-se / 5.6) * dt
            px += 0.5 * (pv + pv_new) * math.cos(pyaw) * dt
            py += 0.5 * (pv + pv_new) * math.sin(pyaw) * dt
            pv = pv_new
        stop_y = g1.road_stop_lines["498"][0][1]
        front_y = py + 2.35 * math.sin(pyaw)
        self.assertLess(pv, 0.1)
        self.assertLess(front_y, stop_y - 0.5, f"Overran curved stop line 498: front_y={front_y:.2f} vs stop_y={stop_y:.2f}")

        # Verify early braking triggers while STILL green when rem < eta + 2.5 and safe stop distance exists
        out_early = compute_control(
            VehicleState("p_early", (-161.58, -250.0), math.pi / 2, 4.8, 4.7, 1.82, False, False),
            p_550,
            VehicleDynamicsTracker(is_cargo=False),
            {"498": {"road_id": "498", "color": "green", "seconds_until_change": 4.0}},
            [],
            [],
            dt,
            cruise_mps=6.0,
        )
        self.assertEqual(out_early.reason, "light")

    def test_18_live_144329_five_root_causes(self) -> None:
        """Regression suite for all 5 live 20261215_144329 root causes: conga-line, true dims, L1 turns, light latch, rear-end."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) Bug A: Pre-reserving retained explore jobs kills two-car conga line regardless of vid order.
        fleet = LogisticsFleet(task1, static1, cruise_mps=5.5)
        obs0 = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(d1["vehicle_states_t0"], obs0, d1["task_state_t0"], 0.1, lambda *a: False)
        v1_id, v2_id = sorted(d1["vehicle_ids"])
        # Force Car 2 (later sorted id) onto a long mid-explore leg, then expire Car 1's job and replan!
        j2_goal = fleet.jobs[v2_id].path.points[-1]
        fleet.jobs.pop(v1_id, None)
        fleet.next_plan_time = 0.0
        fleet.tick(d1["vehicle_states_t0"], obs0, d1["task_state_t0"], 1.0, lambda *a: False)
        j1_goal = fleet.jobs[v1_id].path.points[-1]
        self.assertGreater(
            math.dist(j1_goal, j2_goal),
            80.0,
            f"Car 1 copied Car 2's active explore goal! j1={j1_goal} vs j2={j2_goal}",
        )

        # 2) Bug B: True Unity physical collider floors + Cargo lane 26 cone clearance >= 1.55 m.
        st_c = VehicleState.from_sdk(d1["vehicle_states_t0"][0], static1["vehicles"][0])
        st_p = VehicleState.from_sdk(d1["vehicle_states_t0"][1], static1["vehicles"][1])
        self.assertGreaterEqual(st_c.width, 2.50)
        self.assertGreaterEqual(st_c.length, 5.25)
        self.assertGreaterEqual(st_p.width, 2.00)
        self.assertGreaterEqual(st_p.length, 4.90)
        cone26 = next(c for c in g1.cones if c.obj_id == "el_mwrtv3i630rvv")
        p26 = g1.route(g1.tree((-11.75, 58.0), -math.pi / 2), (-11.75, 5.0), radius=2.0, min_turn_radius=9.6)
        self.assertIsNotNone(p26)
        self.assertGreater(min(cone26.clearance(pt) for pt in p26.points), 1.55)

        # 3) Bug C: Cargo (5.25x2.50, R_min=9.8 m) clears LINE_MIDDLE on EV6/EV14/EV16 left turns!
        dt = 1.0 / 15.0
        for label, p0, yaw0, goal in (
            ("EV6", (71.75, 25.0), math.pi / 2, (35.0, 70.08)),
            ("EV14", (-205.0, -231.58), math.pi, (-245.08, -270.0)),
            ("EV16", (-245.08, -295.0), -math.pi / 2, (-205.0, -335.08)),
        ):
            pc = g1.route(g1.tree(p0, yaw0), goal, radius=2.5, min_turn_radius=9.6)
            self.assertIsNotNone(pc)
            trkc = VehicleDynamicsTracker(is_cargo=True)
            cx, cy, cyaw, cv = p0[0], p0[1], yaw0, 5.0
            te = be = se = 0.0
            max_dy_over = -99.0
            for _ in range(int(35.0 / dt)):
                out = compute_control(VehicleState("c1", (cx, cy), cyaw, cv, 5.25, 2.50, True, False), pc, trkc, {}, [], g1.static_objects, dt, cruise_mps=5.03)
                te += (dt / 0.25) * (out.throttle - te)
                be += (dt / 0.25) * (out.brake - be)
                se += (dt / 0.18) * (out.steering - se)
                cv_new = max(0.0, min(5.03, cv + (18.0 * te - (5.0 * be if cv > 0.01 else 0.0) - 0.06 * cv) * dt))
                cyaw += 0.5 * (cv + cv_new) * (-se / 9.8) * dt
                cx += 0.5 * (cv + cv_new) * math.cos(cyaw) * dt
                cy += 0.5 * (cv + cv_new) * math.sin(cyaw) * dt
                cv = cv_new
                hx, hy = math.cos(cyaw), math.sin(cyaw)
                lx, ly = -hy, hx
                for sl in (-2.60, 2.60):
                    for sw in (-1.225, 1.225):
                        cp = (cx + sl * hx + sw * lx, cy + sl * hy + sw * ly)
                        for clid, cidx, cq in g1.nearby(cp, 2.5):
                            cm = g1.lanes[clid]
                            cu = g1._lane_tangent(cm, cidx)
                            if dot((hx, hy), cu) < 0.3:
                                continue
                            if dot(sub(cp, cm.pts[0]), g1._lane_tangent(cm, 0)) < 0.0:
                                continue
                            if dot(sub(cp, cm.pts[-1]), g1._lane_tangent(cm, len(cm.pts) - 1)) > 0.0:
                                continue
                            if cm.left_border == LINE_MIDDLE:
                                max_dy_over = max(max_dy_over, dot(sub(cp, cq), perp_left(cu)) - cm.width * 0.5)
                if math.hypot(cx - goal[0], cy - goal[1]) < 3.0:
                    break
            self.assertLess(max_dy_over, 0.0, f"{label} crossed LINE_MIDDLE by {max_dy_over:+.2f} m")

        # 4) Bug D: Expiring-green monotonic stop-latch eliminates EV1/EV17 can_stop_safely flip-flop!
        p_ev1 = g1.route(g1.tree((-45.0, 70.08), math.pi), (-95.0, 70.08), radius=2.5)
        self.assertIsNotNone(p_ev1)
        rid_ev1 = p_ev1.stops[0][1]
        stop_x_ev1 = g1.road_stop_lines[rid_ev1][0][0]
        trk_l = VehicleDynamicsTracker(is_cargo=True)
        lx, ly, lyaw, lv = -58.0, 70.08, math.pi, 5.03
        te = be = 0.0
        latched_seen = False
        for step in range(int(10.0 / dt)):
            t_now = step * dt
            # Green expires at t=2.8 s (exact EV1 dilemma window!) -> yellow -> red
            if t_now < 2.8:
                lt = {rid_ev1: {"road_id": rid_ev1, "color": "green", "seconds_until_change": 2.8 - t_now}}
            elif t_now < 5.8:
                lt = {rid_ev1: {"road_id": rid_ev1, "color": "yellow", "seconds_until_change": 5.8 - t_now}}
            else:
                lt = {rid_ev1: {"road_id": rid_ev1, "color": "red", "seconds_until_change": 10.0}}
            out = compute_control(VehicleState("c_ev1", (lx, ly), lyaw, lv, 5.25, 2.50, True, False), p_ev1, trk_l, lt, [], [], dt, cruise_mps=5.03)
            if trk_l.latched_stop_rid == rid_ev1:
                latched_seen = True
            elif latched_seen:
                self.fail(f"Stop-latch flip-flopped off at t={t_now:.2f}s (x={lx:.2f}, v={lv:.2f})!")
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            lv = max(0.0, min(5.03, lv + (18.0 * te - (5.0 * be if lv > 0.01 else 0.0) - 0.06 * lv) * dt))
            lx -= lv * dt
        self.assertTrue(latched_seen)
        self.assertLess(lv, 0.1)
        self.assertGreater(lx - 2.625, stop_x_ev1 - 0.05, f"Cargo overran EV1 stop line: front={lx-2.625:.2f} vs {stop_x_ev1:.2f}")

        # 5) Bug E: Stopped Cargo facing West does NOT stay frozen when two_wheeler approaches from BEHIND!
        p_ev13 = g1.route(g1.tree((-155.26, -231.58), math.pi), (-210.0, -231.58), radius=2.5)
        self.assertIsNotNone(p_ev13)
        tw_behind = DynamicObstacle(pos=(-148.5, -231.58), vel=(-3.5, 0.0), half_w=1.45, half_l=1.20, kind="two_wheeler")
        out_ev13 = compute_control(
            VehicleState("c_ev13", (-155.26, -231.58), math.pi, 0.0, 5.25, 2.50, True, False),
            p_ev13,
            VehicleDynamicsTracker(is_cargo=True),
            {},
            [tw_behind],
            [],
            dt,
            cruise_mps=5.03,
        )
        self.assertNotEqual(out_ev13.reason, "traffic", "Stopped Cargo froze for trailing two_wheeler behind bumper!")
        self.assertGreater(out_ev13.target_speed, 2.0)

    def test_19_live_165046_spoke_exit_signal_and_turn_suv_yield(self) -> None:
        """Regression suite for 20261215_165046: Signal C on exit_only lane 184, mid-turn SUV yield, mid-turn hold."""
        d1, task1, static1 = load_real_dump("v1")
        gate = next(o for o in task1["shared_task_objects"] if o["object_type"] == "intersection")
        g1 = RoadGraph(static1, (gate["position"]["x"], gate["position"]["y"]))

        # 1) Signal C on unreachable exit_only lane 184 (-85.1, -180.7): Patrol on lane 185 smoothly nudges across
        #    LINE_DASH to within 2.5 m (<= 3.0 m key_visible radius) without entering ring/entry, then reverses out!
        sig_c_pt = (-85.08, -180.7)
        tr_185 = g1.tree((-81.58, -210.0), math.pi / 2, allow_entry=False, allow_feeder=True)
        p_sigc = g1.route(tr_185, sig_c_pt, radius=2.95, require_live=False, allow_terminal_ext=True)
        self.assertIsNotNone(p_sigc, "Failed to build LINE_DASH nudge path to unreachable exit_only Signal C on lane 184")
        self.assertLessEqual(math.dist(p_sigc.points[-1], sig_c_pt), 2.5)
        self.assertFalse(g1.entry_lanes.intersection(p_sigc.lanes))
        self.assertFalse(g1.ring_lanes.intersection(p_sigc.lanes))
        rev_from_nudge = g1.feeder_reverse_path(p_sigc.points[-1], math.pi / 2)
        self.assertIsNotNone(rev_from_nudge)
        self.assertIn(rev_from_nudge.lanes[-1], g1.live_lanes)
        self.assertLess(math.dist(rev_from_nudge.points[0], p_sigc.points[-1]), 0.15)

        # 1b) Signal B on reachable opposing lane 259 (-205.0, -126.67) across double-yellow from lane 257:
        #     MUST NEVER illegally cross double-yellow (routes legally onto lane 259/258 instead!).
        sig_b_pt = (-205.0, -126.67)
        tr_257 = g1.tree((-230.0, -131.1), 0.0, allow_entry=False, allow_feeder=False)
        p_sigb_legal = g1.route(tr_257, sig_b_pt, radius=2.95, require_live=True, allow_terminal_ext=True)
        self.assertIsNotNone(p_sigb_legal)
        self.assertFalse(p_sigb_legal.terminal_ext, "Must never cross double-yellow into reachable lane 259")
        self.assertIn(p_sigb_legal.lanes[-1], ("258", "259"))
        self.assertLessEqual(math.dist(p_sigb_legal.points[-1], sig_b_pt), 2.95)

        # 2) Full closed-loop v1 mission with 165046 Signal B (opposite lane 259) & Signal C (exit_only lane 184!)
        sigs = [str(o["object_id"]) for o in task1["shared_task_objects"] if o["object_type"] == "signal"]
        sim = KinematicUnitySim(
            task1,
            static1,
            d1["vehicle_states_t0"],
            signals_pos={
                sigs[0]: (-11.75, 10.0),
                sigs[1]: sig_b_pt,
                sigs[2]: sig_c_pt,
            },
            roadblock_pos=(-85.08, -258.0),
            closed_roads=["156", "157"],
            berths=[{"object_id": "berth_D", "x": -11.75, "y": -356.5}],
        )
        fleet = LogisticsFleet(sim.task, static1, cruise_mps=7.0)
        dt_sim = 0.20
        for _ in range(int(760.0 / dt_sim)):
            ts = sim.get_task_state()
            if ts["phase"] == "Completed":
                break
            outs = fleet.tick(sim.get_states(), sim.get_observations(), ts, sim.t, sim.interact)
            sim.step(outs, dt_sim)
        self.assertEqual(sim.violations, [], f"165046 exit_only Signal C violations: {sim.violations[:5]}")
        self.assertEqual(sim.verified, 3, f"Failed to verify exit_only Signal C: verified={sim.verified}/3 at t={sim.t:.1f}s")
        self.assertTrue(sim.roadblock_scanned)
        self.assertEqual(len(sim.delivered_berths), 1)

        # 3) Path-aligned cone-yield catches 8.33 m/s SUV even while Cargo is mid-right-turn on lane 441!
        fleet_y = LogisticsFleet(task1, static1, cruise_mps=6.0)
        v1_id = d1["vehicle_ids"][0]
        p_441 = g1.route(g1.tree((50.0, 66.58), 0.0), (68.25, 5.6), radius=2.5, min_turn_radius=9.6)
        self.assertIsNotNone(p_441)
        st_y = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_y[0]["pose"]["pos_x"] = 62.61
        st_y[0]["pose"]["pos_y"] = 63.97
        st_y[0]["pose"]["ori_z"] = 29.3  # mid-right-turn heading SE!
        st_y[0]["speed_mps"] = 4.8
        obs_y = {
            vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []}
            for vid in d1["vehicle_ids"]
        }
        obs_y[v1_id]["visible_objects"].append(
            {
                "object_id": "suv_441",
                "object_type": "suv",
                "position": {"x": 71.8, "y": 28.0, "z": 0.0},
                "velocity": {"x": 0.0, "y": 8.333, "z": 0.0},
                "length_m": 4.85,
                "width_m": 1.93,
            }
        )
        # Seed job and step fleet.tick with SUV approaching cone (68.3, 45.0)
        fleet_y.tick(st_y, obs_y, d1["task_state_t0"], 0.1, lambda *a: False)
        fleet_y.jobs[v1_id].path = p_441
        fleet_y.next_plan_time = 999.0
        out_y = fleet_y.tick(st_y, obs_y, d1["task_state_t0"], 0.2, lambda *a: False)[v1_id]
        self.assertEqual(out_y.reason, "traffic", f"Mid-turn Cargo failed to yield to 8.33 m/s SUV: rsn={out_y.reason}")
        self.assertGreater(out_y.brake, 0.10)

    def test_20_avoid_signalized_right_turn_and_red_light_cost(self) -> None:
        """Transit avoid_lights routes around signalized right turns & lit junctions without distorting explore."""
        _, _, static1 = load_real_dump("v1")
        g_lit = RoadGraph(static1)
        self.assertEqual(len(g_lit.lit_roads), 56)
        lit_right_rids = {m.road_id for m in g_lit.lanes.values() if m.is_lit_right}
        self.assertEqual(len(lit_right_rids), 28)

        # 1) Classification & mild explore base_cost (+12 lit, +0 unlit; is_lit_right distinguishes signalized right turns).
        m_r_lit = g_lit.lanes["555"]  # road 503 (signalized right turn)
        m_s_lit = g_lit.lanes["330"]  # road 286 (signalized straight approach)
        m_r_unlit = g_lit.lanes["515"]  # road 467 (unlit right turn at J07)
        self.assertTrue(m_r_lit.is_lit_right)
        self.assertFalse(m_s_lit.is_lit_right)
        self.assertFalse(m_r_unlit.is_lit_right)
        self.assertAlmostEqual(m_r_lit.base_cost - m_r_lit.s[-1], 12.0, places=2)
        self.assertAlmostEqual(m_r_unlit.base_cost - m_r_unlit.s[-1], 0.0, places=2)

        # 2) O -> Signal B with avoid_lights=True routes around both lit intersections (0 lights, only +65 m!).
        tr_o = g_lit.tree((-83.3, -333.3), math.pi, allow_entry=False, allow_feeder=False, avoid_lights=True)
        p_o_b = g_lit.route(tr_o, (-204.5, -127.6), radius=8.0, allow_terminal_ext=True)
        self.assertIsNotNone(p_o_b)
        lit_hits_ob = [rid for _, rid in p_o_b.stops if rid in g_lit.lit_roads]
        self.assertEqual(lit_hits_ob, [], f"O->SigB should route around lit junctions, hit {lit_hits_ob}")
        self.assertLess(p_o_b.s[-1], 400.0)

        # 3) Signal B -> South spoke with avoid_lights=True avoids BOTH signalized right turns (0 right-turn lights!).
        tr_b = g_lit.tree((-204.5, -127.6), 0.0, allow_entry=False, allow_feeder=True, avoid_lights=True)
        p_b_s = g_lit.route(tr_b, (-81.6, -209.8), radius=8.0, allow_terminal_ext=True)
        self.assertIsNotNone(p_b_s)
        r_hits_bs = [rid for _, rid in p_b_s.stops if rid in lit_right_rids]
        self.assertEqual(r_hits_bs, [], f"SigB->SpokeS should avoid signalized right turns, hit {r_hits_bs}")

        # 4) Rotation/translation invariance: rotating map by 37 deg gives identical is_lit_right classification.
        th = math.radians(37.0)
        ct, st = math.cos(th), math.sin(th)
        sd_rot = json.loads(json.dumps(static1))
        for r in sd_rot["roads"]:
            for pt in r.get("stop_line") or []:
                x, y = pt["x"], pt["y"]
                pt["x"], pt["y"] = x * ct - y * st + 500.0, x * st + y * ct - 400.0
            for ln in r.get("lanes") or []:
                for pt in ln.get("path_points") or []:
                    x, y = pt["x"], pt["y"]
                    pt["x"], pt["y"] = x * ct - y * st + 500.0, x * st + y * ct - 400.0
        g_rot = RoadGraph(sd_rot)
        self.assertTrue(g_rot.lanes["555"].is_lit_right)
        self.assertFalse(g_rot.lanes["330"].is_lit_right)
        self.assertFalse(g_rot.lanes["515"].is_lit_right)
        self.assertEqual(sum(1 for m in g_rot.lanes.values() if m.is_lit_right), 28)

    def test_21_two_gear_upshift_cone_yield_patrol_fillet_and_codex_upgrades(self) -> None:
        """Verify 1->2 upshift state machine, successor-lane cone yield, Patrol R=5.25 fillet, and scan/makespan guards."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) 1->2 golden-pulse upshift for Patrol (1st-top=4.78 -> 0.805 pulse -> 0.018 wait -> 2nd gear 8.0 m/s, |a|<=4.5)
        trk = VehicleDynamicsTracker(is_cargo=False)
        dt = 1.0 / 15.0
        v = 4.78
        gear_sim = 1
        max_abs_a = 0.0
        saw_pulse = False
        for step in range(int(8.0 / dt)):
            a_m = trk.observe(v, dt)
            max_abs_a = max(max_abs_a, abs(a_m))
            thr, brk = trk.compute_pedals(v, 8.0, dt, allow_upshift=True)
            if thr >= 0.80:
                saw_pulse = True
                gear_sim = 2
            # Realistic Unity 2-gear plant: 1st gear caps at 4.78 m/s; 2nd gear climbs smoothly to 8.0+ m/s
            if gear_sim == 1:
                a_true = 0.0 if v >= 4.78 else min(3.0, 85.0 * thr)
                v = min(4.78, max(0.0, v + a_true * dt))
            else:
                a_true = (32.0 * thr - 8.0 * brk - 0.08 * v) if thr > 0.0 else (-0.12 * v - 8.0 * brk)
                a_true = max(-4.0, min(3.8, a_true))
                v = max(0.0, v + a_true * dt)
        self.assertTrue(saw_pulse, "Patrol never fired 0.805 golden upshift pulse at 4.78 m/s wall")
        self.assertTrue(trk.in_high_gear, "Patrol failed to lock 2nd gear after upshift")
        self.assertGreater(v, 7.2, f"2nd gear failed to cruise near 8.0 m/s (v={v:.2f})")
        self.assertLess(max_abs_a, 4.5, f"Upshift caused harsh acceleration spike |a|={max_abs_a:.2f}")

        # 1b) 1-gear-only vehicle stops retrying after 2 failed upshift attempts (no endless 0.805 pulsing!)
        trk_1g = VehicleDynamicsTracker(is_cargo=True)
        for _ in range(int(12.0 / dt)):
            trk_1g.observe(5.03, dt)
            trk_1g.compute_pedals(5.03, 8.0, dt, allow_upshift=True)
        self.assertFalse(trk_1g.in_high_gear)
        self.assertEqual(trk_1g.upshift_retries, 2)
        thr_after, _ = trk_1g.compute_pedals(5.03, 8.0, dt, allow_upshift=True)
        self.assertLessEqual(thr_after, 0.42, "1-gear-only truck must stop pulsing after 2 retries")

        # 2) Successor-lane cone yield (175206 EV 1..4): explore goal ending at (68.3, 53.3) BEFORE cone (68.3, 45.0)
        #    STILL triggers yield to oncoming 8.33 m/s SUV AND close-range yield (y=54.8) is never skipped!
        fleet_y = LogisticsFleet(task1, static1, cruise_mps=8.0)
        v1_id = d1["vehicle_ids"][0]
        p_short = g1.route(g1.tree((50.0, 66.58), 0.0), (68.25, 53.3), radius=2.5, min_turn_radius=9.6)
        self.assertIsNotNone(p_short)
        st_y = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_y[0]["pose"]["pos_x"] = 66.05
        st_y[0]["pose"]["pos_y"] = 60.27
        st_y[0]["pose"]["ori_z"] = 51.7
        st_y[0]["speed_mps"] = 4.6
        obs_y = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        obs_y[v1_id]["visible_objects"].append(
            {
                "object_id": "suv_441_short",
                "object_type": "suv",
                "position": {"x": 71.8, "y": 24.0, "z": 0.0},
                "velocity": {"x": 0.0, "y": 8.333, "z": 0.0},
                "length_m": 4.85,
                "width_m": 1.93,
            }
        )
        fleet_y.tick(st_y, obs_y, d1["task_state_t0"], 0.1, lambda *a: False)
        fleet_y.jobs[v1_id].path = p_short
        fleet_y.next_plan_time = 999.0
        out_short = fleet_y.tick(st_y, obs_y, d1["task_state_t0"], 0.2, lambda *a: False)[v1_id]
        self.assertEqual(out_short.reason, "traffic", f"Short-goal Cargo missed oncoming SUV before cone: rsn={out_short.reason}")
        self.assertGreater(out_short.brake, 0.10)

        # 3) Patrol R=5.25 corner fillet on lane 78->358->77 (175206 EV 6 & EV 8) keeps outer bumper well inside LINE_SIDE!
        p_358 = g1.route(g1.tree((-225.0, -29.92), math.pi), (-245.08, -50.0), radius=2.0, min_turn_radius=6.1)
        self.assertIsNotNone(p_358)
        trk_p = VehicleDynamicsTracker(is_cargo=False)
        px, py, pyaw, pv = -225.0, -29.92, math.pi, 4.78
        te = be = se = 0.0
        max_out_x = -999.0
        worst_cte = 0.0
        for _ in range(int(18.0 / dt)):
            car_p = VehicleState("p358", (px, py), pyaw, pv, 4.9, 2.0, False, False)
            out_p = compute_control(car_p, p_358, trk_p, {}, [], g1.static_objects, dt, cruise_mps=6.0)
            te += (dt / 0.25) * (out_p.throttle - te)
            be += (dt / 0.25) * (out_p.brake - be)
            se += (dt / 0.18) * (out_p.steering - se)
            a_p = min(4.0, 85.0 * te) - (6.0 * be if pv > 0.01 else 0.0) - 0.06 * pv
            pv_n = max(0.0, min(4.78, pv + a_p * dt))
            vm = 0.5 * (pv + pv_n)
            pyaw += vm * (-se / 5.8) * dt
            px += vm * math.cos(pyaw) * dt
            py += vm * math.sin(pyaw) * dt
            pv = pv_n
            if -37.0 <= py <= -29.5:
                worst_cte = max(worst_cte, abs(out_p.cte))
                # Front-right corner must stay > -246.83 (west outer solid line at x=-245.08 - 1.75 = -246.83)!
                fr_x = px + 2.35 * math.cos(pyaw) + 0.92 * math.sin(pyaw)
                max_out_x = max(max_out_x, -fr_x)
            if py < -48.0:
                break
        self.assertLess(worst_cte, 0.28, f"Patrol lane 358 corner CTE too high: {worst_cte:.2f} m")
        self.assertLess(max_out_x, 246.70, f"Patrol front-right corner grazed outer edge x=-246.83: {-max_out_x:.2f}")

        # 4) Codex scan pre-position guard: if active Signal C is unroutable (off-map), spare car MUST NOT camp on scan!
        fleet_g = LogisticsFleet(task1, static1, cruise_mps=8.0)
        ts_g = json.loads(json.dumps(d1["task_state_t0"]))
        ts_g["verified_signal_count"] = 2
        sig_objs = [o for o in ts_g["shared_task_objects"] if o["object_type"] == "signal"]
        sig_objs[0]["state"] = "verified"
        sig_objs[1]["state"] = "verified"
        sig_objs[2]["state"] = "ready"
        sig_objs[2]["position"] = {"x": 9999.0, "y": 9999.0, "z": 0.0}  # unroutable!
        ts_g["shared_task_objects"].append(
            {"object_id": "rb_guard", "object_type": "roadblock", "state": "inactive", "position": {"x": -85.08, "y": -258.0, "z": 0.0}}
        )
        obs_empty = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet_g.tick(d1["vehicle_states_t0"], obs_empty, ts_g, 1.0, lambda *a: False)
        self.assertFalse(
            any(j.name == "scan" for j in fleet_g.jobs.values()),
            f"Spare car must not pre-position on scan when Signal C is unroutable: { {k: j.name for k, j in fleet_g.jobs.items()} }",
        )

    def test_22_live_181331_scan_open_moving_roadblock_and_explore_flow(self) -> None:
        """Verify 181331 blockers: scan_open when roadblock_active=False in Scan phase, moving roadblock obstacle, no explore goal brake."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) Live 181331 exact bug: verified=3, phase='Scan', roadblock_active=False, dyn_roadblock_east visible & moving!
        fleet = LogisticsFleet(task1, static1, cruise_mps=9.0)
        ts_scan = json.loads(json.dumps(d1["task_state_t0"]))
        ts_scan["phase"] = "Scan"
        ts_scan["verified_signal_count"] = 3
        ts_scan["roadblock_active"] = False  # exact Unity live value in 181331!
        for o in ts_scan["shared_task_objects"]:
            if o["object_type"] == "signal":
                o["state"] = "verified"
        v1_id, v2_id = d1["vehicle_ids"]
        st_scan = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_scan[0]["pose"]["pos_x"] = -81.6
        st_scan[0]["pose"]["pos_y"] = -242.37
        st_scan[0]["pose"]["ori_z"] = 270.0
        st_scan[0]["speed_mps"] = 0.0
        obs_scan = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        obs_scan[v1_id]["visible_objects"].append(
            {
                "object_id": "dyn_roadblock_east",
                "object_type": "roadblock",
                "display_name": "动态路障",
                "state": "active",
                "distance_m": 8.5,
                "position": {"x": -85.1, "y": -250.0, "z": 0.8},
                "velocity": {"x": 0.54, "y": 2.72, "z": 0.0},
                "length_m": 4.85,
                "width_m": 1.93,
            }
        )
        actions_called: list[tuple[str, str, str]] = []

        def fake_interact(vid: str, oid: str, act: str, payload: Any) -> bool:
            actions_called.append((vid, oid, act))
            return False  # keep scan_open testable for assignment too

        fleet.tick(st_scan, obs_scan, ts_scan, 1.0, fake_interact)
        self.assertTrue(fleet.scan_open, "scan_open must be True when verified==total_sig / phase=='Scan' even if roadblock_active=False")
        self.assertIn((v1_id, "dyn_roadblock_east", "scan"), actions_called, "Must immediately call scan on active roadblock <= 10 m")
        # Moving physical roadblock truck (4.85x1.93 m) must be tracked as a dynamic obstacle (not dropped as non-traffic)!
        self.assertTrue(
            any(tr_item[3] == "roadblock" for tr_item in fleet.obs_tracker._tracks),
            "Moving physical roadblock truck must be tracked by ObstacleTracker to avoid collision",
        )
        # And at least one vehicle must be assigned scan/stage (NOT both stuck in explore!).
        job_names = {j.name for j in fleet.jobs.values()}
        self.assertTrue(
            bool(job_names & {"scan", "probe", "stage"}),
            f"Must assign scan/stage in Scan phase, got jobs={ {k: j.name for k, j in fleet.jobs.items()} }",
        )

        # 2) Explore continuous cruise suppresses phantom 'goal' braking at 18-26 m before intermediate waypoint (at 8 m/s)!
        p_str = g1.route(g1.tree((10.0, 66.58), 0.0), (52.6, 66.58), radius=2.0)
        self.assertIsNotNone(p_str)
        trk_e = VehicleDynamicsTracker(is_cargo=True)
        trk_e.in_high_gear = True
        car_e = VehicleState("c_exp", (32.35, 66.58), 0.0, 7.5, 5.25, 2.50, True, False)
        out_stop = compute_control(car_e, p_str, trk_e, {}, [], [], 1.0 / 15.0, cruise_mps=9.0, stop_at_goal=True)
        out_flow = compute_control(car_e, p_str, trk_e, {}, [], [], 1.0 / 15.0, cruise_mps=9.0, stop_at_goal=False)
        self.assertEqual(out_stop.reason, "goal")
        self.assertNotEqual(out_flow.reason, "goal", "stop_at_goal=False must suppress explore phantom goal braking")
        self.assertGreater(out_flow.target_speed, 8.5)

    def test_23_live_191025_cargo_g2_accel_patrol_47m_fillet_and_midbypass(self) -> None:
        """Verify 191025 fixes: Cargo G2 brisk accel (a/thr=1.4), no pre-turn upshift, Patrol lane 434/470 fillet, mid-bypass pass."""
        d1, _, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)
        dt = 1.0 / 15.0

        # 1) Cargo G2 with measured live gain a = 1.40 * thr accelerates 2.3 -> 8.5 m/s in < 6.0 s (was 15+ s!)
        trk_c = VehicleDynamicsTracker(is_cargo=True)
        trk_c.in_high_gear = True
        trk_c.k_throttle = 2.0
        v_c = 2.34
        t_hit_85 = None
        for step in range(int(8.0 / dt)):
            trk_c.observe(v_c, dt)
            thr, brk = trk_c.compute_pedals(v_c, 9.0, dt)
            a_true = 1.42 * thr - 6.0 * brk
            v_c = max(0.0, v_c + a_true * dt)
            if v_c >= 8.5 and t_hit_85 is None:
                t_hit_85 = (step + 1) * dt
        self.assertIsNotNone(t_hit_85, f"Cargo G2 failed to reach 8.5 m/s (final v={v_c:.2f})")
        self.assertLess(t_hit_85, 6.0, f"Cargo G2 too sluggish: {t_hit_85:.2f} s to reach 8.5 m/s")

        # 1b) Cargo must NOT fire upshift right before opening left turn at (-11.75, 87.2) -> (28.8, 66.6)!
        p_open = g1.route(g1.tree((-11.67, 100.0), -math.pi / 2), (28.8, 66.6), radius=2.0, min_turn_radius=9.6)
        self.assertIsNotNone(p_open)
        trk_o = VehicleDynamicsTracker(is_cargo=True)
        trk_o.at_1st_top_sec = 0.5
        car_o = VehicleState("c_open", (-11.75, 87.2), -math.pi / 2, 5.03, 5.25, 2.50, True, False)
        out_o = compute_control(car_o, p_open, trk_o, {}, [], g1.static_objects, dt, cruise_mps=9.0, stop_at_goal=False)
        self.assertEqual(trk_o.upshift_phase, "IDLE", f"Should not trigger upshift 13 m before left turn: {trk_o.upshift_phase}")
        self.assertLess(out_o.throttle, 0.50)

        # 2) Patrol non-circular tight left turns lane 434 (EV 8) & lane 470 (EV 11) ARE filleted and stay inside x=73.5!
        for label, pt0, pt1 in [
            ("EV8_434", (52.0, -33.42), (71.75, -10.0)),
            ("EV11_470", (52.0, -235.08), (71.75, -210.0)),
        ]:
            p_raw = g1.route(g1.tree(pt0, 0.0), pt1, radius=2.0, min_turn_radius=0.0)
            p_fil = g1.route(g1.tree(pt0, 0.0), pt1, radius=2.0, min_turn_radius=6.1)
            self.assertIsNotNone(p_fil)
            self.assertNotEqual(p_raw.points, p_fil.points, f"{label} must be filleted for Patrol R=6.1")
            trk_p = VehicleDynamicsTracker(is_cargo=False)
            px, py, pyaw, pv = pt0[0], pt0[1], 0.0, 5.0
            te = be = se = 0.0
            max_fr_x = -999.0
            for _ in range(int(18.0 / dt)):
                car_p = VehicleState("p_ev", (px, py), pyaw, pv, 4.9, 2.0, False, False)
                out_p = compute_control(car_p, p_fil, trk_p, {}, [], g1.static_objects, dt, cruise_mps=7.0)
                te += (dt / 0.25) * (out_p.throttle - te)
                be += (dt / 0.25) * (out_p.brake - be)
                se += (dt / 0.18) * (out_p.steering - se)
                a_p = min(4.0, 85.0 * te) - (6.0 * be if pv > 0.01 else 0.0) - 0.06 * pv
                pv_n = max(0.0, min(5.0, pv + a_p * dt))
                vm = 0.5 * (pv + pv_n)
                pyaw += vm * (-se / 5.8) * dt
                px += vm * math.cos(pyaw) * dt
                py += vm * math.sin(pyaw) * dt
                pv = pv_n
                fr_x = px + 2.35 * math.cos(pyaw) + 0.92 * math.sin(pyaw)
                max_fr_x = max(max_fr_x, fr_x)
                if py > pt1[1] - 3.0:
                    break
            self.assertLess(max_fr_x, 73.35, f"{label} front-right bumper grazed east edge x=73.50: {max_fr_x:.2f}")

        # 3) Mid-bypass oncoming SUV (EV 9): Car 2 already committed inside cone bypass (-10.37, 45.32) with SUV 25 m ahead
        #    MUST keep moving to clear the cone & return right (NEVER park dead in oncoming lane!)
        p_bp = g1.route(g1.tree((-11.75, 58.0), -math.pi / 2), (-11.75, 5.6), radius=2.0, min_turn_radius=6.1)
        self.assertIsNotNone(p_bp)
        trk_b = VehicleDynamicsTracker(is_cargo=False)
        car_b = VehicleState("p_bp", (-10.37, 45.32), -math.radians(74.0), 2.5, 4.9, 2.0, False, False)
        suv_on = DynamicObstacle((-8.25, 20.0), (0.0, 8.333), 0.96, 2.42, "suv")
        out_b = compute_control(car_b, p_bp, trk_b, {}, [suv_on], g1.static_objects, dt, cruise_mps=7.0)
        self.assertGreater(out_b.target_speed, 2.0, f"Car parked dead inside oncoming bypass: rsn={out_b.reason} vt={out_b.target_speed}")

    def test_24_nearby_euclidean_disjoint_paths_no_false_repulsion(self) -> None:
        """Disjoint-path nearby goals incur zero overlap repulsion; 16:50/17:52 fork continuous 180 m replay stays south."""
        d1, task1, static1 = load_real_dump("v1")
        v1_id, v2_id = d1["vehicle_ids"]
        g1 = RoadGraph(static1)

        # 1) Pure geometric check: Car 1 exploring (-11.75, -70.44) vs Car 2 at (-165.08, 17.52) heading south
        #    toward (-165.08, -46.7) are only 155.1 m apart (inside old 190 m Euclidean wall), yet have 0 cell overlap!
        fleet = LogisticsFleet(task1, static1, cruise_mps=8.5)
        st = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st[0]["pose"]["pos_x"], st[0]["pose"]["pos_y"], st[0]["pose"]["ori_z"] = 36.88, -29.92, 180.0
        st[0]["speed_mps"] = 4.8
        st[1]["pose"]["pos_x"], st[1]["pose"]["pos_y"], st[1]["pose"]["ori_z"] = -165.08, 17.52, 90.0
        st[1]["speed_mps"] = 4.8
        p1 = fleet.graph.route(fleet.graph.tree((36.88, -29.92), math.pi, allow_entry=False, allow_feeder=False), (-11.75, -70.44), radius=8.0, require_live=True)
        self.assertIsNotNone(p1)
        fleet.jobs[v1_id] = VehicleJob("explore", p1, target=p1.points[-1], priority=10)
        obs = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(st, obs, d1["task_state_t0"], 59.5, lambda *a: False)
        dec2 = [e for e in fleet.decision_log if e.get("vid") == v2_id and e.get("kind") == "explore"]
        self.assertTrue(dec2, "Expected structured explore decision log for Car 2")
        top0 = dec2[-1]["top_candidates"][0]
        self.assertEqual(top0["ov_ratio"], 0.0, f"Disjoint corridor falsely penalized with overlap: {top0}")
        self.assertEqual(top0["ov_pen"], 0.0, f"155 m disjoint corridor should have zero ov_pen/close_rep: {top0}")

        # 2) Continuous closed-loop 180 m replay (NOT just first endpoint!) from live 16:50 t=59.45s state
        #    with blind exploration (no signals revealed): Car 2 passes straight through y=-30 (y < -35)
        #    and smoothly traverses legal short turn 55->549->258 with 0 violations!
        log_1650 = ROOT / "logs" / "logistics_runs" / "20261215_165046_438201.jsonl"
        sim = KinematicUnitySim(
            task1,
            static1,
            st,
            signals_pos={str(o["object_id"]): (9999.0, 9999.0) for o in task1["shared_task_objects"] if o["object_type"] == "signal"},
            roadblock_pos=(-85.08, -258.0),
            closed_roads=["156", "157"],
            berths=[{"object_id": "berth_D", "x": -11.75, "y": -356.5}],
        )
        sim.t = 59.5
        fl2 = LogisticsFleet(sim.task, static1, cruise_mps=8.5)
        if log_1650.exists():
            with open(log_1650, encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    if rec.get("tag") == "frame" and rec["t"] <= 59.5:
                        for cr in rec["cars"].values():
                            cp = tuple(cr["xy"])
                            for k, pt in fl2.graph.survey_points.items():
                                if math.dist(cp, pt) < 26.5:
                                    fl2.covered_survey.add(k)
                                    fl2.ever_covered_survey.add(k)
        p1_b = fl2.graph.route(fl2.graph.tree((36.88, -29.92), math.pi, allow_entry=False, allow_feeder=False), (-11.75, -70.44), radius=8.0, require_live=True)
        if p1_b is not None:
            fl2.jobs[v1_id] = VehicleJob("explore", p1_b, target=p1_b.points[-1], priority=10)
        dist2 = 0.0
        prev2 = (-165.08, 17.52)
        seen_lanes2: list[str] = []
        passed_south = False
        for _ in range(int(50.0 / 0.2)):
            outs = fl2.tick(sim.get_states(), sim.get_observations(), sim.get_task_state(), sim.t, sim.interact)
            sim.step(outs, 0.2)
            cur2 = (sim.veh[v2_id]["x"], sim.veh[v2_id]["y"])
            dist2 += math.dist(prev2, cur2)
            prev2 = cur2
            sn = g1.snap(cur2, sim.veh[v2_id]["yaw"], max_radius=5.0)
            if sn:
                seen_lanes2.append(sn[0])
            if cur2[1] < -40.0 and abs(cur2[0] - (-165.08)) < 8.0:
                passed_south = True
            if dist2 >= 180.0:
                break
        self.assertEqual(sim.violations, [], f"Continuous fork replay had violations: {sim.violations[:3]}")
        self.assertTrue(passed_south, f"Car 2 failed to continue south past y=-30 over 180 m! lanes={list(dict.fromkeys(seen_lanes2))}")

    def test_25_high_detour_detection_legal_inlane_and_dynamic_eta_handoff(self) -> None:
        """High-detour detection logs anomaly, refuses double-yellow crossing, and hands off via dynamic ETA."""
        d1, task1, static1 = load_real_dump("v1")
        v1_id, v2_id = d1["vehicle_ids"]
        sig_id = str(next(o["object_id"] for o in task1["shared_task_objects"] if o["object_type"] == "signal"))
        b_pt = (-205.0, -126.67)

        # 1) Patrol at 17:52 first-see pose (-234.6, -131.2) heading east (678 m loop) vs Cargo at (-165.1, -95.0)
        #    heading south (63 m via 55->549->258!): dynamic ETA MUST hand signal B to Cargo (NOT lock Patrol at -350)!
        fleet = LogisticsFleet(task1, static1, cruise_mps=8.5)
        st = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st[0]["pose"]["pos_x"], st[0]["pose"]["pos_y"], st[0]["pose"]["ori_z"] = -165.08, -95.0, 90.0
        st[0]["speed_mps"] = 5.0
        st[1]["pose"]["pos_x"], st[1]["pose"]["pos_y"], st[1]["pose"]["ori_z"] = -234.60, -131.18, 0.0
        st[1]["speed_mps"] = 5.0
        # Pre-assign Patrol onto the 678 m loop to simulate incumbent lock-in
        tr_p = fleet.graph.tree((-234.60, -131.18), 0.0, allow_entry=False, allow_feeder=False, avoid_lights=True)
        p_long = fleet.graph.route(tr_p, b_pt, radius=2.95, require_live=True, allow_terminal_ext=False, vehicle_width=2.0)
        self.assertIsNotNone(p_long)
        self.assertGreater(p_long.s[-1], 600.0)
        self.assertFalse(p_long.terminal_ext, "Must never cross double-yellow for reachable opposing lane 258/259")
        fleet.jobs[v2_id] = VehicleJob("signal", p_long, oid=sig_id, target=b_pt, priority=90)
        fleet.seen_objects[sig_id] = {
            "object_id": sig_id,
            "object_type": "signal",
            "state": "ready",
            "position": {"x": b_pt[0], "y": b_pt[1], "z": 0.0},
            "distance_m": 29.8,
        }
        obs = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(st, obs, d1["task_state_t0"], 135.0, lambda *a: False)
        self.assertEqual(fleet.jobs[v1_id].name, "signal", "Dynamic ETA should hand off 678 m loop to 63 m teammate!")
        self.assertEqual(fleet.jobs[v1_id].oid, sig_id)
        self.assertLess(fleet.jobs[v1_id].path.s[-1], 100.0)

        # 2) Conversely, when incumbent Patrol is already on legal lane 259 only 18 m (~3 s <= 14 s) from B,
        #    dynamic ETA hysteresis locks Patrol in and prevents stealing even if Cargo is 15 m away!
        fleet2 = LogisticsFleet(task1, static1, cruise_mps=8.5)
        st2 = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st2[0]["pose"]["pos_x"], st2[0]["pose"]["pos_y"], st2[0]["pose"]["ori_z"] = -190.0, -124.08, 180.0
        st2[1]["pose"]["pos_x"], st2[1]["pose"]["pos_y"], st2[1]["pose"]["ori_z"] = -187.0, -127.58, 180.0
        tr_inc = fleet2.graph.tree((-187.0, -127.58), math.pi, allow_entry=False, allow_feeder=False)
        p_near = fleet2.graph.route(tr_inc, b_pt, radius=2.95, require_live=True, allow_terminal_ext=False, vehicle_width=2.0)
        self.assertIsNotNone(p_near)
        fleet2.jobs[v2_id] = VehicleJob("signal", p_near, oid=sig_id, target=b_pt, priority=90)
        fleet2.seen_objects[sig_id] = dict(fleet.seen_objects[sig_id])
        fleet2.tick(st2, obs, d1["task_state_t0"], 140.0, lambda *a: False)
        self.assertEqual(fleet2.jobs[v2_id].name, "signal", "Near-confirmation incumbent (ETA <= 14 s) must NOT be stolen!")

    def test_26_short_turn_lane_discovery_obb_tracking_and_avoid_lights(self) -> None:
        """Generalized short-turn arc discovery works across V1/V2/V3 & 37-deg rotation, tracks with 0 OBB viol, and respects closures."""
        d1, _, static1 = load_real_dump("v1")
        _, _, static2 = load_real_dump("v2")
        _, _, static3 = load_real_dump("v3")
        g1 = RoadGraph(static1)
        g2 = RoadGraph(static2)
        g3 = RoadGraph(static3)

        # 1) Topology discovery across V1/V2/V3 with positive 4-corner OBB clearance
        self.assertEqual(len(g1.short_turn_arcs), 8, f"Expected 8 legal central right turns on v1, got {len(g1.short_turn_arcs)}")
        self.assertGreaterEqual(len(g2.short_turn_arcs), 4)
        self.assertGreaterEqual(len(g3.short_turn_arcs), 4)
        for (a, b), info in g1.short_turn_arcs.items():
            self.assertGreaterEqual(info["min_margin"], 0.20, f"Short turn {a}->{b} has tight OBB margin {info['min_margin']:.3f}")
            self.assertGreaterEqual(info["r_arc"], 10.5)

        # 2) fork_south_to_B drops from 549 m to ~175 m; mid_53_to_B drops from 616 m to ~63 m
        p_mid = g1.route(g1.tree((-165.08, -95.0), -math.pi / 2, allow_entry=False, allow_feeder=False), (-205.0, -126.67), radius=2.95, min_turn_radius=6.1, vehicle_width=2.0)
        self.assertIsNotNone(p_mid)
        self.assertLess(p_mid.s[-1], 80.0, f"Short turn 55->549->258 should shrink mid_53_to_B to ~63 m, got {p_mid.s[-1]:.1f}")
        self.assertIn("258", p_mid.lanes)

        # 3) Rotation & translation invariance (37 deg + (500, -400)): exact same 8 short-turn arcs!
        th = math.radians(37.0)
        ct, st_sin = math.cos(th), math.sin(th)
        sd_rot = json.loads(json.dumps(static1))
        for r in sd_rot["roads"]:
            for pt in r.get("stop_line") or []:
                x, y = pt["x"], pt["y"]
                pt["x"], pt["y"] = x * ct - y * st_sin + 500.0, x * st_sin + y * ct - 400.0
            for ln in r.get("lanes") or []:
                for pt in ln.get("path_points") or []:
                    x, y = pt["x"], pt["y"]
                    pt["x"], pt["y"] = x * ct - y * st_sin + 500.0, x * st_sin + y * ct - 400.0
        for obj in sd_rot.get("static_objects") or []:
            pos = obj.get("position")
            if pos:
                x, y = pos["x"], pos["y"]
                pos["x"], pos["y"] = x * ct - y * st_sin + 500.0, x * st_sin + y * ct - 400.0
            if "ori_z" in obj:
                obj["ori_z"] = (float(obj["ori_z"]) - 37.0) % 360.0
        g_rot = RoadGraph(sd_rot)
        self.assertEqual(set(g_rot.short_turn_arcs.keys()), set(g1.short_turn_arcs.keys()))

        # 4) Closed-loop tracking of Cargo (5.25x2.50, R_min=9.8) through short turn 55->549->258 with 0 OBB violations
        p_cargo = g1.route(g1.tree((-165.08, -75.0), -math.pi / 2), (-215.0, -124.08), radius=2.5, min_turn_radius=9.6)
        self.assertIsNotNone(p_cargo)
        self.assertTrue(any(rid == "497" for _, rid in p_cargo.stops), "Short turn 55->549->258 must preserve road 497 stop line!")
        trk = VehicleDynamicsTracker(is_cargo=True)
        dt = 1.0 / 15.0
        cx, cy, cyaw, cv = -165.08, -75.0, -math.pi / 2, 5.0
        te = be = se = 0.0
        max_cte = 0.0
        for _ in range(int(28.0 / dt)):
            out = compute_control(VehicleState("c_st", (cx, cy), cyaw, cv, 5.25, 2.50, True, False), p_cargo, trk, {}, [], g1.static_objects, dt, cruise_mps=6.5)
            max_cte = max(max_cte, abs(out.cte))
            te += (dt / 0.25) * (out.throttle - te)
            be += (dt / 0.25) * (out.brake - be)
            se += (dt / 0.18) * (out.steering - se)
            cv_n = max(0.0, min(6.5, cv + (18.0 * te - (5.0 * be if cv > 0.01 else 0.0) - 0.06 * cv) * dt))
            cyaw += 0.5 * (cv + cv_n) * (-se / 9.8) * dt
            cx += 0.5 * (cv + cv_n) * math.cos(cyaw) * dt
            cy += 0.5 * (cv + cv_n) * math.sin(cyaw) * dt
            cv = cv_n
            if math.hypot(cx - (-215.0), cy - (-124.08)) < 3.0:
                break
        self.assertLess(max_cte, 0.25, f"Cargo short-turn tracking CTE too large: {max_cte:.2f} m")
        self.assertLess(math.hypot(cx - (-215.0), cy - (-124.08)), 4.0)

        # 5) Signalized right-turn avoidance still holds within the +95 m budget (C1_start -> SigB avoids lit right 497)
        lit_r = {m.road_id for m in g1.lanes.values() if m.is_lit_right}
        p_av_f = g1.route(g1.tree((-11.75, 100.0), -math.pi / 2, allow_entry=False, allow_feeder=False, avoid_lights=False), (-205.0, -126.67), radius=8.0)
        p_av_t = g1.route(g1.tree((-11.75, 100.0), -math.pi / 2, allow_entry=False, allow_feeder=False, avoid_lights=True), (-205.0, -126.67), radius=8.0)
        self.assertIsNotNone(p_av_f)
        self.assertIsNotNone(p_av_t)
        self.assertTrue(any(r in lit_r for _, r in p_av_f.stops))
        self.assertEqual([r for _, r in p_av_t.stops if r in lit_r], [])

        # 6) Dynamic road closure invalidates short-turn arc through closed via_lanes!
        g_cl = RoadGraph(static1)
        g_cl.close_roads_and_lanes(["497"], [])
        tr_cl = g_cl.tree((-165.08, -95.0), -math.pi / 2, allow_entry=False, allow_feeder=False)
        p_cl = g_cl.route(tr_cl, (-205.0, -126.67), radius=2.95, min_turn_radius=6.1, vehicle_width=2.0)
        self.assertTrue(p_cl is None or "549" not in p_cl.lanes, "Closed road 497 must invalidate short turn 55->549->258!")

    def test_27_short_turn_lane_rejection_on_narrow_geometry_or_obstacle(self) -> None:
        """Short turn lane MUST be rejected when static obstacle blocks sweep or geometry violates R_min/OBB margin."""
        _, _, static1 = load_real_dump("v1")

        # 1) Inject static obstacle directly inside the 55->549->258 widening sweep arc -> MUST reject ("55", "258")!
        sd_obs = json.loads(json.dumps(static1))
        sd_obs.setdefault("static_objects", []).append(
            {
                "object_id": "test_blocker_549",
                "object_type": "cone",
                "position": {"x": -169.0, "y": -118.0, "z": 0.0},
                "length_m": 1.0,
                "width_m": 1.0,
                "ori_z": 0.0,
            }
        )
        g_obs = RoadGraph(sd_obs)
        self.assertNotIn(("55", "258"), g_obs.short_turn_arcs, "Blocked short turn 55->258 MUST be rejected!")

        # 2) Narrow the short turn lane & adjacent junction lanes so Cargo/Patrol OBB margin fails -> MUST reject!
        sd_nar = json.loads(json.dumps(static1))
        for r in sd_nar["roads"]:
            for ln in r.get("lanes") or []:
                if str(ln.get("id")) in ("53", "54", "55", "549", "258", "324", "325", "546"):
                    ln["width"] = 1.6
        g_nar = RoadGraph(sd_nar)
        self.assertNotIn(("55", "258"), g_nar.short_turn_arcs, "Too-narrow short turn 55->258 violating OBB margin MUST be rejected!")

    def test_28_bidirectional_interaction_reachability_and_inlane_lateral_offset(self) -> None:
        """Opposite road directions share OBSERVED cell but keep distinct INTERACTION_REACHABLE keys; legal in-lane offset works."""
        _, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) Divided 4-lane road y=-129 has BOTH eastbound (256/257) & westbound (258/259) directional survey points!
        eb_keys = [k for k in g1.survey_points if k[0] in ("256", "257")]
        wb_keys = [k for k in g1.survey_points if k[0] in ("258", "259")]
        self.assertTrue(eb_keys and wb_keys, "Both eastbound and westbound directions must exist in survey_points!")
        # Verify opposite directions map to nearby shared spatial obs_cells while carrying opposing heading vectors
        eb_u = g1.survey_dirs[eb_keys[0]]
        wb_u = g1.survey_dirs[wb_keys[0]]
        self.assertLess(dot(eb_u, wb_u), -0.90)

        # 2) Passing eastbound on 257 marks OBSERVED (covered_survey) for BOTH directions,
        #    yet marks INTERACTION_REACHABLE (ever_interacted_survey) ONLY for same-direction keys within 2.95 m!
        fleet = LogisticsFleet(task1, static1, cruise_mps=7.0)
        d1, _, _ = load_real_dump("v1")
        st = json.loads(json.dumps(d1["vehicle_states_t0"]))
        k_eb = eb_keys[0]
        pt_eb = g1.survey_points[k_eb]
        st[1]["pose"]["pos_x"], st[1]["pose"]["pos_y"], st[1]["pose"]["ori_z"] = pt_eb[0], pt_eb[1], 0.0
        obs = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(st, obs, d1["task_state_t0"], 10.0, lambda *a: False)
        self.assertIn(k_eb, fleet.ever_interacted_survey)
        for kw in wb_keys:
            self.assertNotIn(kw, fleet.ever_interacted_survey, "Eastbound pass must NOT mark westbound key interaction-reachable!")

        # 3) Legal in-lane lateral offset: target shifted 3.25 m left of lane 258 centerline (still inside 258+259 same-dir
        #    legal half, <= 3.0 m after 0.65 m in-lane offset) succeeds with terminal_ext=False, while opposing target across
        #    double-yellow from lane 257 (4.41 m) is NEVER illegally reached via in-lane offset!
        target_same_dir_edge = (-205.0, -127.35)  # 3.27 m from lane 258 center (-124.08), inside same-dir side
        tr_258 = g1.tree((-180.0, -124.08), math.pi, allow_entry=False, allow_feeder=False)
        p_off = g1.route(tr_258, target_same_dir_edge, radius=2.95, only_lane="258", allow_terminal_ext=False, vehicle_width=2.0)
        self.assertIsNotNone(p_off, "Legal in-lane lateral offset should reach 3.27 m same-direction edge target")
        self.assertFalse(p_off.terminal_ext)
        self.assertLessEqual(math.dist(p_off.points[-1], target_same_dir_edge), 2.95)
        tr_257 = g1.tree((-230.0, -131.08), 0.0, allow_entry=False, allow_feeder=False)
        p_opp_only = g1.route(tr_257, (-205.0, -126.67), radius=2.95, only_lane="257", allow_terminal_ext=False, vehicle_width=2.0)
        self.assertIsNone(p_opp_only, "Opposing target 4.41 m across double-yellow MUST be unreachable from lane 257!")

    def test_29_unvisited_starvation_guarantee_and_reservation_ttl_release(self) -> None:
        """RESERVED cells expire after TTL or vehicle loss, and lone unvisited pockets are guaranteed eventual visit."""
        d1, task1, static1 = load_real_dump("v1")
        v1_id, v2_id = d1["vehicle_ids"]
        fleet = LogisticsFleet(task1, static1, cruise_mps=8.5)
        g = fleet.graph

        # 1) Reservation TTL release: seed a reservation owned by Car 1 expiring at t=15.0, then replan at t=20.0 -> cleared!
        sample_cid = next(iter(g.cell_points.keys()))
        fleet.reserved_cells[sample_cid] = (v1_id, 15.0)
        obs = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet.tick(d1["vehicle_states_t0"], obs, d1["task_state_t0"], 20.0, lambda *a: False)
        if sample_cid in fleet.reserved_cells:
            self.assertGreater(fleet.reserved_cells[sample_cid][1], 20.0, "Expired reservation was not pruned/refreshed!")

        # 2) Starvation guarantee: mark all cells EXCEPT ONE far pocket (and all spokes) covered -> MUST route to lone cell!
        fleet2 = LogisticsFleet(task1, static1, cruise_mps=8.5)
        target_key = next(k for k, pt in g.survey_points.items() if pt[0] > 40.0 and pt[1] < -110.0 and pt[1] > -150.0)
        target_cid = g.survey_cell[target_key]
        for k, cid in g.survey_cell.items():
            if cid != target_cid:
                fleet2.covered_survey.add(k)
                fleet2.ever_covered_survey.add(k)
        fleet2.covered_spoke.update(g.spoke_survey_points.keys())
        fleet2.ever_covered_spoke.update(g.spoke_survey_points.keys())
        fleet2.tick(d1["vehicle_states_t0"], obs, d1["task_state_t0"], 120.0, lambda *a: False)
        chosen_pts = [j.path.points[-1] for j in fleet2.jobs.values() if j.name == "explore"]
        self.assertTrue(
            any(math.dist(p, g.survey_points[target_key]) < 35.0 for p in chosen_pts),
            f"Lone unvisited pocket {g.survey_points[target_key]} was starved! chosen={chosen_pts}",
        )

    def test_30_blind_30m_partial_observability_and_structured_decision_logs(self) -> None:
        """Strict 30 m blind mission completes without peeking hidden signals and emits clean structured logs."""
        d1, task1, static1 = load_real_dump("v1")
        s1 = [str(o["object_id"]) for o in task1["shared_task_objects"] if o["object_type"] == "signal"]
        # Unseen opposite-side placement (not training positions): A on 182/183, B on 256/257, C inside West spoke
        sig_pos = {s1[0]: (33.33, -124.5), s1[1]: (-205.0, -134.5), s1[2]: (-125.0, -131.0)}
        sim = KinematicUnitySim(
            task1,
            static1,
            d1["vehicle_states_t0"],
            signals_pos=sig_pos,
            roadblock_pos=(-85.08, -258.0),
            closed_roads=["156", "157"],
            berths=[{"object_id": "berth_D", "x": -11.75, "y": -356.5}],
        )
        # Confirm hidden positions are NOT present in initial task_state
        for o in sim.get_task_state()["shared_task_objects"]:
            if o["object_id"] in sig_pos:
                self.assertIsNone(o.get("position"), "Hidden signal position leaked before 30 m observation!")

        fleet = LogisticsFleet(sim.task, static1, cruise_mps=8.5)
        drained_all: list[dict] = []
        for _ in range(int(600.0 / 0.2)):
            ts = sim.get_task_state()
            if ts["phase"] == "Completed":
                break
            outs = fleet.tick(sim.get_states(), sim.get_observations(), ts, sim.t, sim.interact)
            sim.step(outs, 0.2)
            drained_all.extend(fleet.drain_decisions())
        self.assertEqual(sim.violations, [], f"Blind mission violations: {sim.violations[:3]}")
        self.assertEqual(sim.get_task_state()["phase"], "Completed", f"Blind unseen mission failed to complete by t={sim.t:.1f}s")
        self.assertEqual(sim.verified, 3)
        # Structured decision logs are concise (event-driven, NOT per-frame!) and record all 3 signal milestones
        self.assertGreater(len(drained_all), 5)
        self.assertLess(len(drained_all), 450, f"Decision log too noisy (looks per-frame): {len(drained_all)} entries")
        kinds = {e["kind"] for e in drained_all}
        self.assertTrue({"explore", "assign", "signal_milestone"}.issubset(kinds), f"Missing log kinds: {kinds}")
        for sid in s1:
            ms = fleet.signal_milestones.get(sid, {})
            self.assertTrue({"first_seen", "first_3m", "key_visible", "verified"}.issubset(ms.keys()), f"Incomplete milestones for {sid}: {ms}")
            self.assertLessEqual(ms["first_seen"], ms["verified"])

    def test_31_interior_first_anti_pingpong_scan_guard_and_bypass_clear(self) -> None:
        """Regression suite for 20261215_212901 live run: interior-first exploration, anti-ping-pong, scan guard, bypass clear."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) Rotation-invariant interiority clearly separates outer perimeter walls from interior arteries.
        c_inner = min(g1.cell_points, key=lambda c: math.dist(g1.cell_points[c], (-165.1, 5.6)))
        c_outer = min(g1.cell_points, key=lambda c: math.dist(g1.cell_points[c], (71.8, -146.7)))
        self.assertGreater(g1.cell_interiority[c_inner], 0.75)
        self.assertLess(g1.cell_interiority[c_outer], 0.35)

        # 2) Patrol riding the North outer wall (247) turns INWARD onto interior avenue 36 at x=-165 instead of lapping the perimeter!
        fleet_in = LogisticsFleet(task1, static1, cruise_mps=8.5)
        st_in = json.loads(json.dumps(d1["vehicle_states_t0"]))
        st_in[0]["pose"]["pos_x"], st_in[0]["pose"]["pos_y"], st_in[0]["pose"]["ori_z"] = -11.75, 5.0, 90.0
        st_in[1]["pose"]["pos_x"], st_in[1]["pose"]["pos_y"], st_in[1]["pose"]["ori_z"] = -140.0, 70.08, 180.0
        obs_empty = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        fleet_in.tick(st_in, obs_empty, task1, 20.0, lambda *a: False)
        v_patrol = next(v for v in d1["vehicle_ids"] if not fleet_in.cars[v].is_cargo)
        p_job = fleet_in.jobs[v_patrol]
        self.assertTrue(
            bool({"297", "36"} & set(p_job.path.lanes)) and p_job.path.points[-1][1] < 60.0,
            f"Patrol stayed on North outer wall instead of turning south into interior 297->36: end={p_job.path.points[-1]} lanes={p_job.path.lanes}",
        )

        # 3) Check-(a) bypass clear guard: Cargo already alongside bypassed cone 26 with oncoming SUV > 14 m clears back right!
        cone26 = next(c for c in g1.cones if c.obj_id == "el_mwrtv3i630rvv")
        p26 = g1.route(g1.tree((-11.75, 58.0), -math.pi / 2), (-11.75, 5.0), radius=2.0, min_turn_radius=9.6)
        self.assertIsNotNone(p26)
        suv_on = DynamicObstacle(pos=(-8.85, 18.0), vel=(0.0, 8.3), half_w=1.0, half_l=2.4, kind="suv")
        out_bp = compute_control(
            VehicleState("c1", (-8.85, 36.5), -math.pi / 2, 2.6, 5.25, 2.50, True, False),
            p26,
            VehicleDynamicsTracker(is_cargo=True),
            {},
            [suv_on],
            g1.static_objects,
            0.067,
            cruise_mps=5.03,
        )
        self.assertGreater(out_bp.target_speed, 1.5, f"Cargo parked dead in oncoming lane beside cone! reason={out_bp.reason} v_tgt={out_bp.target_speed}")

        # 4) Active scan Cargo truck beats Patrol on scan ETA -> stage must NOT steal it!
        fleet_sc = LogisticsFleet(task1, static1, cruise_mps=8.5)
        fleet_sc.scan_open = True
        fleet_sc.scanned = False
        fleet_sc.verified = 3
        task_sc = json.loads(json.dumps(task1))
        task_sc["phase"] = "Scan"
        for o in task_sc["shared_task_objects"]:
            if o["object_type"] == "signal":
                o["state"] = "verified"
        task_sc["shared_task_objects"].append(
            {"object_id": "dyn_rb_test", "object_type": "roadblock", "state": "active", "position": {"x": -81.7, "y": -261.7, "z": 0.0}}
        )
        st_sc = json.loads(json.dumps(d1["vehicle_states_t0"]))
        # Cargo at (-145, -235.1) heading east (~75 m to scan); Patrol at (-92, -231.6) heading west (~540 m loop!)
        st_sc[0]["pose"]["pos_x"], st_sc[0]["pose"]["pos_y"], st_sc[0]["pose"]["ori_z"] = -145.0, -235.08, 0.0
        st_sc[1]["pose"]["pos_x"], st_sc[1]["pose"]["pos_y"], st_sc[1]["pose"]["ori_z"] = -92.0, -231.58, 180.0
        fleet_sc.tick(st_sc, obs_empty, task_sc, 560.0, lambda *a: False)
        v_cargo = next(v for v in d1["vehicle_ids"] if fleet_sc.cars[v].is_cargo)
        self.assertEqual(fleet_sc.jobs[v_cargo].name, "scan", f"Stage stole active scan from faster Cargo! job={fleet_sc.jobs[v_cargo].name}")

    def test_32_scan_closed_terminal_reuse_and_snap_segment_fork(self) -> None:
        """Regression for 20261215_222454: snap() segment distance prevents curving-turn hijacks & scan reuses its static_closed terminal stub."""
        d1, task1, static1 = load_real_dump("v1")
        g1 = RoadGraph(static1)

        # 1) Straight intersection lanes 310 & 332 must NEVER be hijacked by denser curving connectors 533 & 556.
        for y in (-17.0, -17.5, -18.0, -18.5, -19.0, -19.5, -20.0):
            sn = g1.snap((-165.08, y), -math.pi / 2)
            self.assertIsNotNone(sn)
            self.assertEqual(sn[0], "310", f"y={y} snapped to {sn} instead of straight lane 310")
        for x in (-178.0, -177.5, -177.0, -176.5, -176.0, -175.0):
            sn = g1.snap((x, -235.08), 0.0)
            self.assertIsNotNone(sn)
            self.assertEqual(sn[0], "332", f"x={x} snapped to {sn} instead of straight lane 332")
        # Positive control: vehicle genuinely committed onto curving turn 533 still snaps to 533.
        m533 = g1.lanes["533"]
        mid_i = min(len(m533.pts) - 2, max(6, len(m533.pts) // 2))
        t533 = g1._lane_tangent(m533, mid_i)
        sn533 = g1.snap(m533.pts[mid_i], math.atan2(t533[1], t533[0]))
        self.assertIsNotNone(sn533)
        self.assertEqual(sn533[0], "533", f"Mid-turn vehicle on 533 failed to snap to 533: {sn533}")
        # T-junction dead-end guard: turning from 258 onto live 347 must NOT snap onto dead-end stub 64!
        sn_tj = g1.snap((-228.72, -124.02), math.pi, prefer_open=False)
        self.assertIsNotNone(sn_tj)
        self.assertEqual(sn_tj[0], "347", f"T-junction right-turn hijacked by dead-end stub 64: {sn_tj}")

        # 2) Patrol on scan ending in static_closed lane '188' must REUSE its direct path across both fork traps!
        fleet = LogisticsFleet(task1, static1, cruise_mps=8.5)
        task_sc = json.loads(json.dumps(task1))
        task_sc["phase"] = "Scan"
        task_sc["verified_signal_count"] = 3
        for o in task_sc["shared_task_objects"]:
            if o["object_type"] == "signal":
                o["state"] = "verified"
        task_sc["shared_task_objects"].append(
            {"object_id": "dyn_roadblock_east", "object_type": "roadblock", "state": "active", "position": {"x": -81.7, "y": -261.7, "z": 0.0}}
        )
        obs_empty = {vid: {"visible_objects": [], "obstacles": [], "traffic_signals": []} for vid in d1["vehicle_ids"]}
        v_cargo = next(v for v in d1["vehicle_ids"] if str(fleet.vehicle_info[v].get("role", "")).lower() == "cargo")
        v_patrol = next(v for v in d1["vehicle_ids"] if str(fleet.vehicle_info[v].get("role", "")).lower() != "cargo")

        st = json.loads(json.dumps(d1["vehicle_states_t0"]))
        by_id = {s["vehicle_id"]: s for s in st}
        # Cargo parked at roundabout south entrance waiting for scan; Patrol heading south along x=-165.08.
        by_id[v_cargo]["pose"]["pos_x"], by_id[v_cargo]["pose"]["pos_y"], by_id[v_cargo]["pose"]["ori_z"] = -81.5, -155.8, -90.0
        by_id[v_cargo]["speed_mps"] = 0.0
        by_id[v_patrol]["pose"]["pos_x"], by_id[v_patrol]["pose"]["pos_y"], by_id[v_patrol]["pose"]["ori_z"] = -165.08, 17.0, 90.0
        by_id[v_patrol]["speed_mps"] = 6.0

        fleet.tick(st, obs_empty, task_sc, 425.0, lambda *a: False)
        j0 = fleet.jobs.get(v_patrol)
        self.assertIsNotNone(j0)
        self.assertEqual(j0.name, "scan")
        orig_path = j0.path
        self.assertEqual(orig_path.lanes[-1], "188")
        self.assertIn("188", fleet.graph.static_closed)
        self.assertLess(orig_path.s[-1], 400.0, f"Initial scan path detoured: {orig_path.s[-1]:.1f} m")
        self.assertFalse(fleet._path_hits_closed(orig_path, allow_scan_terminal=True))

        # Advance Patrol into exact 222454 fork 1 (-165.08, -18.5) on 310 -> MUST reuse orig_path!
        by_id[v_patrol]["pose"]["pos_x"], by_id[v_patrol]["pose"]["pos_y"], by_id[v_patrol]["pose"]["ori_z"] = -165.08, -18.5, 90.0
        fleet.tick(st, obs_empty, task_sc, 433.0, lambda *a: False)
        self.assertEqual(fleet.jobs[v_patrol].name, "scan")
        self.assertIs(fleet.jobs[v_patrol].path, orig_path, "Scan path was needlessly replanned at (-165.08, -18.5)!")

        # Fresh Patrol approaching from west on y=-235.08 into exact 222454 fork 2 (-177.0, -235.08) on 332 -> direct & reused!
        fleet_w = LogisticsFleet(task1, static1, cruise_mps=8.5)
        by_id[v_patrol]["pose"]["pos_x"], by_id[v_patrol]["pose"]["pos_y"], by_id[v_patrol]["pose"]["ori_z"] = -210.0, -235.08, 0.0
        fleet_w.tick(st, obs_empty, task_sc, 535.0, lambda *a: False)
        jw = fleet_w.jobs.get(v_patrol)
        self.assertIsNotNone(jw)
        self.assertEqual(jw.name, "scan")
        orig_path_w = jw.path
        self.assertLess(orig_path_w.s[-1], 170.0, f"West-approach scan detoured: {orig_path_w.s[-1]:.1f} m")
        by_id[v_patrol]["pose"]["pos_x"], by_id[v_patrol]["pose"]["pos_y"], by_id[v_patrol]["pose"]["ori_z"] = -177.0, -235.08, 0.0
        fleet_w.tick(st, obs_empty, task_sc, 540.0, lambda *a: False)
        self.assertEqual(fleet_w.jobs[v_patrol].name, "scan")
        self.assertIs(fleet_w.jobs[v_patrol].path, orig_path_w, "Scan path was needlessly replanned at (-177.0, -235.08)!")

        # 3) Safety guard: dynamically closing an upstream lane OR forbidding '188' itself MUST still invalidate immediately!
        upstream_lid = next(ln for ln in orig_path.lanes[orig_path.index :] if ln != "188")
        fleet.graph.close_roads_and_lanes([], [upstream_lid])
        self.assertTrue(
            fleet._path_hits_closed(orig_path, allow_scan_terminal=True),
            f"Upstream forbidden lane {upstream_lid} failed to invalidate scan path!",
        )
        # Fresh graph: forbidding terminal lane '188' itself must also invalidate scan path.
        fleet2 = LogisticsFleet(task1, static1, cruise_mps=8.5)
        fleet2.graph.close_roads_and_lanes([], ["188"])
        self.assertTrue(
            fleet2._path_hits_closed(orig_path, allow_scan_terminal=True),
            "Dynamically forbidden terminal lane 188 failed to invalidate scan path!",
        )


if __name__ == "__main__":
    unittest.main()
