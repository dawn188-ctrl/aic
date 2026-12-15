"""Smooth lateral tracking + closed-loop adaptive longitudinal control + safety shield.

Key design choices:
1. Lateral tracking preserves the silky geometric Pure Pursuit feel
   (`-2 * k_steer * y_lat / L_d^2` + rate limiter), enhanced with curvature-adaptive
   lookahead, gentle Stanley cross-track damping, and realistic corner speed limits
   (`a_lat <= 1.60 m/s^2`) so 90-degree turns and cone bypasses never cross lane lines.
2. Longitudinal control uses per-vehicle closed-loop acceleration feedback with
   online brake/throttle gain estimation (initialized from real live-log data)
   and immediate backoff above `|a_meas| > 3.2 m/s^2` (staying safely under the
   `5.0 m/s^2 / 0.5 s` penalty limit while eliminating 24-46 m braking overshoot).
3. Dynamic obstacle perception deduplicates `visible_objects` vs SDK-merged
   `obstacles`, filters non-blocking task markers cleanly, and tracks world-frame
   obstacle velocity across frames (immune to body/world velocity ambiguity).
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
import math
import re
from typing import Any

from road_graph import (
    PlannedPath,
    Point2,
    RoadGraph,
    StaticObstacle,
    cross2,
    dot,
    effective_vehicle_dims,
    move,
    perp_left,
    sub,
    unit,
    xy,
)

# Physical & scoring safety constants (calibrated from live FactoryWarehouse logs; refined online).
STEER_GAIN_PATROL = 5.8        # Measured live Patrol R_min ~5.5-6.5 m
STEER_GAIN_CARGO = 9.8         # Measured live Cargo R_min ~9.6-10.9 m
STEER_RATE_LIMIT = 4.2         # Crisp yet smooth wheel slew rate (/s)

A_LAT_CORNER_MAX = 2.35        # Keep R=13 m right turns at ~5.5 m/s; tighten inner R=5.2 m turns safely
A_PLAN_DECEL = 1.25            # Conservative braking profile decel (m/s^2)
SPEED_ZONE_CAP_MPS = 3.80      # Safe margin below 15.5 km/h (4.306 m/s) penalty threshold
CONES_BYPASS_CAP_MPS = 2.65    # Tight lateral tracking around static cones
GLOBAL_SPEED_CAP_MPS = 15.5    # Safe margin below 60 km/h (16.67 m/s) penalty threshold

BRAKE_HOLD = 0.14              # Firm flat-ground hold on FactoryWarehouse
BRAKE_MAX_NORMAL = 0.65
BRAKE_MAX_EMERG = 0.85
THROTTLE_MAX_CARGO = 0.42
THROTTLE_MAX_PATROL = 0.32
# Unity automatic transmission 1->2 upshift golden pulse (proven in main.py / vla_main.py; keeps |a| <= 5.0 m/s^2).
UPSHIFT_TRIGGER_THR = 0.805
UPSHIFT_HOLD_SEC = 0.048
UPSHIFT_WAIT_THR = 0.018
UPSHIFT_WAIT_SEC = 0.48
SHIFT_CUT_SEC = 0.25
THROTTLE_MAX_PATROL_G2 = 0.16
# Live 191025 proved Cargo G2 produces a/thr = 1.35..1.45 m/s^2 (so thr=0.92 gives brisk ~1.3 m/s^2, still << 5.0!).
THROTTLE_MAX_CARGO_G2 = 0.92

_NON_TRAFFIC_KEYWORDS = (
    "signal",
    "sign",
    "checkpoint",
    "destination",
    "berth",
    "parking_slot",
    "intersection",
    "roadblock",
    "beacon",
    "cone",
    "fence",
    "guardrail",
)
_SPEED_LIMIT_RE = re.compile(r"SpeedLimit\|(\d+(?:\.\d+)?)", re.IGNORECASE)


def clamp(x: float, low: float, high: float) -> float:
    return max(low, min(high, x))


@dataclass
class VehicleState:
    vid: str
    pos: Point2
    yaw: float
    speed: float
    length: float
    width: float
    is_cargo: bool
    disabled: bool
    raw_state: str = ""

    @classmethod
    def from_sdk(cls, state: dict[str, Any], info: dict[str, Any]) -> "VehicleState":
        pose = state["pose"]
        st_name = str(state.get("state", "")).lower()
        eff_l, eff_w = effective_vehicle_dims(info)
        return cls(
            vid=str(state["vehicle_id"]),
            pos=(float(pose["pos_x"]), float(pose["pos_y"])),
            yaw=-math.radians(float(pose["ori_z"])),
            speed=float(state["speed_mps"]),
            length=eff_l,
            width=eff_w,
            is_cargo=str(info.get("role", "")).lower() == "cargo",
            disabled=st_name in ("completed", "failed"),
            raw_state=st_name,
        )

    @property
    def heading(self) -> Point2:
        return math.cos(self.yaw), math.sin(self.yaw)


@dataclass
class ControlOutput:
    throttle: float = 0.0
    brake: float = BRAKE_HOLD
    steering: float = 0.0
    target_speed: float = 0.0
    reason: str = "hold"
    cte: float = 0.0
    off_path: bool = False
    a_meas: float = 0.0
    reverse: bool = False


def _is_pedestrian_kind(kind: str) -> bool:
    return any(w in kind for w in ("ped", "walker", "person"))


def _is_vr_user_kind(kind: str) -> bool:
    return _is_pedestrian_kind(kind) or any(
        w in kind for w in ("two_wheel", "bike", "cycl", "motor", "scooter")
    )


@dataclass
class DynamicObstacle:
    pos: Point2
    vel: Point2       # World-frame velocity (m/s)
    half_w: float
    half_l: float
    kind: str


class ObstacleTracker:
    """Deduplicates local observations and estimates true world-frame velocities."""

    def __init__(self) -> None:
        self._tracks: list[tuple[Point2, Point2, float, str]] = []  # (pos, vel, ts, kind)

    def update(
        self,
        observations: dict[str, dict[str, Any]],
        fleet: dict[str, VehicleState],
        now: float,
    ) -> tuple[list[DynamicObstacle], list[tuple[Point2, float]]]:
        """Return deduplicated dynamic obstacles and any observed speed-limit signs."""
        # Each raw item: (pos, hw, hl, kind, direct_vel_or_None)
        raw_dynamic: list[tuple[Point2, float, float, str, Point2 | None]] = []
        speed_signs: list[tuple[Point2, float]] = []

        for obs in observations.values():
            vis_positions: list[Point2] = []
            for vo in obs.get("visible_objects") or []:
                pos_raw = vo.get("position")
                if not pos_raw:
                    continue
                q = xy(pos_raw)
                vis_positions.append(q)
                kind = str(vo.get("object_type", "")).lower()
                if "speed" in kind:
                    speed_signs.append((q, SPEED_ZONE_CAP_MPS))
                    continue
                if any(w in kind for w in _NON_TRAFFIC_KEYWORDS):
                    # Moving physical roadblock trucks (e.g. dyn_roadblock_east 4.85x1.93 m) ARE collidable obstacles!
                    if not ("roadblock" in kind and float(vo.get("length_m") or 0.0) >= 1.5):
                        continue
                if any(math.dist(q, c.pos) < 1.0 for c in fleet.values()):
                    continue
                if _is_vr_user_kind(kind):
                    hw = max(1.45, float(vo.get("width_m") or 0.0) * 0.5)
                    hl = max(0.80 if _is_pedestrian_kind(kind) else 1.20, float(vo.get("length_m") or 0.0) * 0.5)
                else:
                    hw = max(0.35, float(vo.get("width_m") or 1.8) * 0.5)
                    hl = max(0.40, float(vo.get("length_m") or 4.5) * 0.5)
                # FactoryWarehouse visible_objects provides direct world-frame velocity {x, y}.
                vel_raw = vo.get("velocity")
                direct_vel: Point2 | None = None
                if isinstance(vel_raw, dict) and ("x" in vel_raw and "y" in vel_raw):
                    vx, vy = float(vel_raw["x"]), float(vel_raw["y"])
                    if math.hypot(vx, vy) >= 0.08:
                        direct_vel = (vx, vy)
                raw_dynamic.append((q, hw, hl, kind or "vehicle", direct_vel))

            # Native ObstacleInfo entries (filter out SDK-merged visible_objects & static markers).
            for ob in obs.get("obstacles") or []:
                if "pos_x" not in ob or "pos_y" not in ob:
                    continue
                q = (float(ob["pos_x"]), float(ob["pos_y"]))
                extra = str(ob.get("extra_info") or "")
                m_sl = _SPEED_LIMIT_RE.search(extra)
                if m_sl:
                    cap_mps = max(2.0, float(m_sl.group(1)) / 3.6 - 0.35)
                    speed_signs.append((q, cap_mps))
                    continue
                # Skip if already represented in visible_objects (SDK _obstacle_info copies visible_objects here).
                if any(math.dist(q, vp) < 0.8 for vp in vis_positions):
                    continue
                # metacar ObstacleType: CONE=7, STATIC=15, SPEED_LIMIT_SIGN=26, PARKING_SLOT=30, etc.
                ob_type = ob.get("type")
                ob_type_str = str(ob_type).upper()
                if ob_type in (7, 15, 26, 30) or any(
                    w in ob_type_str for w in ("STATIC", "CONE", "SIGN", "PARKING", "BARRIER", "FENCE")
                ):
                    continue
                if any(math.dist(q, c.pos) < 1.0 for c in fleet.values()):
                    continue
                if _is_vr_user_kind(ob_type_str.lower()):
                    hw = max(1.45, float(ob.get("width") or 0.0) * 0.5)
                    hl = max(1.0, float(ob.get("length") or 0.0) * 0.5)
                else:
                    hw = max(0.35, float(ob.get("width") or 1.8) * 0.5)
                    hl = max(0.40, float(ob.get("length") or 4.5) * 0.5)
                raw_dynamic.append((q, hw, hl, f"obs_{ob_type_str}", None))

        # Spatial deduplication across multi-vehicle observations (prefer entries carrying direct_vel).
        deduped: list[tuple[Point2, float, float, str, Point2 | None]] = []
        for item in raw_dynamic:
            match_i = next((i for i, prev in enumerate(deduped) if math.dist(item[0], prev[0]) < 0.75), -1)
            if match_i < 0:
                deduped.append(item)
            elif deduped[match_i][4] is None and item[4] is not None:
                deduped[match_i] = item

        # Use direct world velocity when available; otherwise estimate via cross-frame finite difference.
        new_tracks: list[tuple[Point2, Point2, float, str]] = []
        out: list[DynamicObstacle] = []
        used_prev: set[int] = set()

        for q, hw, hl, kind, direct_vel in deduped:
            best_idx = -1
            best_d = 3.5
            for idx, (pq, _, pts, _) in enumerate(self._tracks):
                if idx in used_prev:
                    continue
                dt_tr = now - pts
                if dt_tr <= 0.01 or dt_tr > 0.6:
                    continue
                d = math.dist(q, pq)
                if d < best_d and d / dt_tr < 18.0:
                    best_d = d
                    best_idx = idx
            if best_idx >= 0:
                used_prev.add(best_idx)
            if direct_vel is not None:
                vel = direct_vel
            elif best_idx >= 0:
                pq, pvel, pts, _ = self._tracks[best_idx]
                dt_tr = max(0.02, now - pts)
                vx_raw = (q[0] - pq[0]) / dt_tr
                vy_raw = (q[1] - pq[1]) / dt_tr
                vx = 0.55 * vx_raw + 0.45 * pvel[0]
                vy = 0.55 * vy_raw + 0.45 * pvel[1]
                if math.hypot(vx, vy) < 0.15:
                    vx, vy = 0.0, 0.0
                vel = (vx, vy)
            else:
                vel = (0.0, 0.0)
            new_tracks.append((q, vel, now, kind))
            out.append(DynamicObstacle(pos=q, vel=vel, half_w=hw, half_l=hl, kind=kind))

        self._tracks = new_tracks
        return out, speed_signs


@dataclass
class VehicleDynamicsTracker:
    """Per-vehicle closed-loop longitudinal & steering tracker with online gain adaptation."""

    is_cargo: bool
    k_brake: float = 5.0          # Measured live baseline: Cargo ~4.2, Patrol ~6.5
    k_throttle: float = 20.0      # Measured live baseline: Cargo ~18, Patrol ~90
    k_steer: float = 5.8          # Measured live baseline: Cargo ~9.8 m, Patrol ~5.8 m
    prev_speed: float | None = None
    prev_yaw: float | None = None
    a_meas: float = 0.0
    raw_a: float = 0.0
    throttle: float = 0.0
    brake: float = BRAKE_HOLD
    steering: float = 0.0
    prev_steering: float = 0.0
    prev_steering2: float = 0.0
    latched_stop_rid: str | None = None
    in_high_gear: bool = False
    upshift_phase: str = "IDLE"
    upshift_timer: float = 0.0
    upshift_retries: int = 0
    at_1st_top_sec: float = 0.0
    high_gear_wall_sec: float = 0.0
    cut_timer: float = 0.0

    def __post_init__(self) -> None:
        self.k_throttle = 18.0 if self.is_cargo else 85.0
        self.k_steer = STEER_GAIN_CARGO if self.is_cargo else STEER_GAIN_PATROL

    def observe(self, speed: float, dt: float, yaw: float | None = None, *, reverse: bool = False) -> float:
        v_obs = abs(speed) if reverse else speed
        raw_a = 0.0
        if self.prev_speed is not None and 0.015 <= dt <= 0.5:
            prev_obs = abs(self.prev_speed) if reverse else self.prev_speed
            raw_a = (v_obs - prev_obs) / dt
            self.raw_a = raw_a
            self.a_meas = 0.50 * raw_a + 0.50 * self.a_meas
            # Gently refine online brake/throttle gains during clean forward steady-state excitation.
            if not reverse:
                if self.brake >= 0.04 and speed > 0.6 and raw_a < -0.15:
                    est_kb = clamp(-raw_a / self.brake, 3.0, 45.0)
                    self.k_brake = 0.85 * self.k_brake + 0.15 * est_kb
                elif self.throttle >= 0.012 and self.brake <= 0.001 and speed > 0.3 and raw_a > 0.15 and self.upshift_phase == "IDLE":
                    kt_floor = 1.2 if (self.is_cargo and self.in_high_gear) else 8.0
                    est_kt = clamp(raw_a / self.throttle, kt_floor, 180.0)
                    self.k_throttle = 0.85 * self.k_throttle + 0.15 * est_kt
        # Track Unity automatic 1->2 gear lock & wall-fallback detection (Patrol 1st-top=4.78, Cargo=5.03 m/s).
        self.cut_timer = max(0.0, self.cut_timer - dt)
        v_wall = 5.03 if self.is_cargo else 4.78
        if reverse:
            self.in_high_gear = False
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.at_1st_top_sec = 0.0
            self.high_gear_wall_sec = 0.0
        else:
            if not self.in_high_gear:
                caught_ramp = self.upshift_phase == "RAMP" and (
                    (self.throttle >= 0.72 and speed >= v_wall + 0.35)
                    or (self.throttle >= 0.15 and speed >= v_wall + 0.24)
                )
                caught_wait = self.upshift_phase == "WAIT" and (
                    speed >= v_wall + 0.35
                    or (self.upshift_timer >= 0.20 and (speed >= v_wall + 0.17 or (speed >= v_wall + 0.08 and raw_a > 0.8)))
                )
                caught_probe = self.upshift_phase == "PROBE" and speed >= v_wall + 0.17
                caught_natural = self.upshift_phase == "IDLE" and speed >= v_wall + 0.65 and abs(raw_a) < 3.5
                if caught_ramp or caught_wait or caught_probe or caught_natural:
                    from_ph = self.upshift_phase
                    self.in_high_gear = True
                    self.high_gear_wall_sec = 0.0
                    self.upshift_timer = 0.0
                    self.upshift_retries = 0
                    self.upshift_phase = "IDLE"
                    if self.is_cargo:
                        # Live 191025: Cargo G2 torque gain is ~1.4 m/s^2 per unit throttle (zero surge risk!).
                        self.k_throttle = min(self.k_throttle, 2.0)
                        if from_ph != "IDLE" and raw_a >= 2.2:
                            self.cut_timer = SHIFT_CUT_SEC
                            self.throttle = 0.12
                        else:
                            self.throttle = max(0.35, self.throttle)
                    elif from_ph == "PROBE" and raw_a < 2.0:
                        self.throttle = max(0.030, self.throttle)
                    else:
                        self.cut_timer = SHIFT_CUT_SEC
                        self.throttle = 0.030
            elif v_wall - 0.12 <= speed <= v_wall + 0.14 and self.throttle >= 0.07 and self.a_meas <= 0.10:
                self.high_gear_wall_sec += dt
                if self.high_gear_wall_sec >= 0.40:
                    self.in_high_gear = False
                    self.high_gear_wall_sec = 0.0
                    self.upshift_timer = 0.0
                    self.upshift_phase = "IDLE"
            else:
                self.high_gear_wall_sec = 0.0
            if (not self.in_high_gear) and v_wall - 0.14 <= speed <= v_wall + 0.16 and raw_a <= 0.25:
                self.at_1st_top_sec += dt
            elif speed < v_wall - 0.38:
                self.at_1st_top_sec = 0.0
        if not reverse and yaw is not None and self.prev_yaw is not None and 0.015 <= dt <= 0.5:
            dyaw = math.atan2(math.sin(yaw - self.prev_yaw), math.cos(yaw - self.prev_yaw))
            yaw_rate = dyaw / dt
            # Refine k_steer strictly after 2-step steady steering (> 0.13 s) and clamp tightly by role.
            ks_min, ks_max = (8.2, 10.8) if self.is_cargo else (4.5, 6.0)
            if (
                speed > 1.8
                and 0.15 <= abs(self.steering) <= 0.90
                and abs(self.steering - self.prev_steering) < 0.04
                and abs(self.prev_steering - self.prev_steering2) < 0.04
                and abs(yaw_rate) > 0.08
                and yaw_rate * self.steering < 0.0
            ):
                est_ks = clamp(abs(self.steering) * speed / abs(yaw_rate), ks_min, ks_max)
                self.k_steer = clamp(0.92 * self.k_steer + 0.08 * est_ks, ks_min, ks_max)
        self.prev_steering2 = self.prev_steering
        self.prev_steering = self.steering
        self.prev_speed = speed
        if yaw is not None:
            self.prev_yaw = yaw
        return self.a_meas

    def compute_pedals(
        self,
        speed: float,
        target_speed: float,
        dt: float,
        *,
        emergency: bool = False,
        allow_upshift: bool = False,
    ) -> tuple[float, float]:
        """Compute smooth, closed-loop (throttle, brake) respecting |a| <= 5.0 m/s^2."""
        a_meas = self.a_meas

        # Full stop / hold regime
        if target_speed < 0.08:
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.throttle = 0.0
            if abs(speed) <= 0.12:
                self.brake = BRAKE_HOLD
                return 0.0, self.brake
            a_des = clamp(-1.8 * speed, -3.4 if emergency else -2.4, -0.9)
            brk = self._update_brake(a_des, a_meas, dt, emergency=emergency)
            return 0.0, brk

        err = target_speed - speed
        if err < (-0.16 if self.in_high_gear else -0.12):
            # Deceleration regime
            self.upshift_phase = "IDLE"
            self.upshift_timer = 0.0
            self.throttle = 0.0
            a_des = clamp(1.4 * err, -3.5 if emergency else -2.3, -0.35)
            brk = self._update_brake(a_des, a_meas, dt, emergency=emergency)
            return 0.0, brk

        # Acceleration / cruise regime
        self.brake = 0.0
        if self.cut_timer > 0.0:
            # Brief torque cut right after 2nd gear engages; preserve self.throttle resume memory.
            return 0.0, 0.0

        # 1->2 golden-pulse automatic upshift state machine (capped at 2 retries so 1-gear-only trucks stop cleanly).
        if (not self.in_high_gear) and self.upshift_retries < 2:
            if self.upshift_phase == "COOLDOWN":
                self.upshift_timer += dt
                if self.upshift_timer >= 2.0:
                    self.upshift_phase, self.upshift_timer = "IDLE", 0.0
            if allow_upshift and self.upshift_phase == "IDLE" and self.at_1st_top_sec >= 0.08:
                self.upshift_phase, self.upshift_timer = "RAMP", 0.0
            if self.upshift_phase in ("RAMP", "HOLD", "WAIT", "PROBE"):
                if not allow_upshift:
                    self.upshift_phase, self.upshift_timer = "IDLE", 0.0
                    self.throttle = min(self.throttle, 0.08 if self.is_cargo else 0.025)
                elif self.upshift_phase == "RAMP":
                    self.throttle = min(UPSHIFT_TRIGGER_THR, self.throttle + 3.0 * dt)
                    if self.throttle >= UPSHIFT_TRIGGER_THR - 1e-4:
                        self.throttle, self.upshift_phase, self.upshift_timer = UPSHIFT_TRIGGER_THR, "HOLD", 0.0
                    return self.throttle, 0.0
                elif self.upshift_phase == "HOLD":
                    self.upshift_timer += dt
                    hold_t = min(0.11, UPSHIFT_HOLD_SEC + 0.030 * self.upshift_retries)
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
                            self.upshift_phase, self.upshift_timer = "PROBE", 0.0
                            self.throttle = 0.09 if self.is_cargo else 0.030
                    else:
                        if self.upshift_timer >= 1.0:
                            self.upshift_retries += 1
                            self.upshift_phase, self.upshift_timer = "COOLDOWN", 0.0
                            self.throttle = 0.08 if self.is_cargo else 0.025
                            return self.throttle, 0.0
                        probe_cap = 0.16 if self.is_cargo else 0.045
                        self.throttle = min(probe_cap, self.throttle + 0.064 * dt)
                    return (0.0, 0.0) if self.raw_a > 3.4 else (self.throttle, 0.0)

        a_des = clamp(1.15 * err, 0.0, 2.0)
        if err <= 0.02 and speed > 0.25:
            # Gentle cruise sustain decay so speed settles smoothly without hunting.
            self.throttle = max(0.0, self.throttle - 0.04 * dt)
            return self.throttle, 0.0

        if self.in_high_gear:
            thr_max = THROTTLE_MAX_CARGO_G2 if self.is_cargo else THROTTLE_MAX_PATROL_G2
            rate_up = 0.90 if self.is_cargo else 0.064
        else:
            thr_max = THROTTLE_MAX_CARGO if self.is_cargo else THROTTLE_MAX_PATROL
            rate_up = 0.18 if self.is_cargo else 0.045
        kt_eff = max(self.k_throttle, 1.2 if (self.is_cargo and self.in_high_gear) else 8.0)
        ff = clamp(a_des / kt_eff, 0.0, thr_max)
        # Closed-loop acceleration trim (raises throttle smoothly if heavy Cargo lags, cuts if Patrol surges).
        if self.raw_a > 3.5 or a_meas > 3.2:
            cmd = self.throttle * 0.50
        elif a_meas > 2.5:
            cmd = min(self.throttle, ff)
        else:
            acc_err = a_des - a_meas
            gain_i = 0.35 if (self.is_cargo and self.in_high_gear) else 0.045
            cmd = max(ff, self.throttle + gain_i * acc_err * dt)
            # Minimum breakaway nudge from standstill
            if speed < 0.20 and a_des > 0.2:
                cmd = max(cmd, 0.014 if self.is_cargo else 0.011)
        cmd = clamp(cmd, 0.0, thr_max)
        self.throttle = clamp(cmd, max(0.0, self.throttle - 0.25 * dt), self.throttle + rate_up * dt)
        return (0.0, 0.0) if (self.in_high_gear and self.raw_a > 3.5) else (self.throttle, 0.0)

    def _update_brake(self, a_des: float, a_meas: float, dt: float, *, emergency: bool) -> float:
        brk_max = BRAKE_MAX_EMERG if emergency else BRAKE_MAX_NORMAL
        ff = clamp((-a_des) / max(self.k_brake, 3.0), BRAKE_HOLD, brk_max)
        # Immediate anti-harsh-braking protection (|a| > 5.0 m/s^2 for 0.5 s = -50 pts).
        if a_meas < -3.8:
            cmd = self.brake * 0.50
        elif a_meas < -3.1:
            cmd = self.brake * 0.72
        else:
            # If actual decel is weaker than desired (a_meas > a_des), ramp brake up closed-loop.
            acc_err = a_meas - a_des  # > 0 means not braking hard enough yet
            cmd = max(ff, self.brake + (0.28 if emergency else 0.18) * acc_err * dt)
        rate_up = 1.10 if emergency else 0.60
        cmd = clamp(cmd, 0.04, brk_max)
        self.brake = clamp(cmd, max(0.0, self.brake - 0.80 * dt), self.brake + rate_up * dt)
        return self.brake


def _signed_kappa(pts: list[Point2], idx: int, span: int = 3) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    a = pts[max(0, idx - span)]
    b = pts[min(n - 1, idx + span)]
    p = pts[idx]
    u, v = sub(p, a), sub(b, p)
    denom = math.hypot(*u) * math.hypot(*v) * math.dist(a, b)
    if denom <= 1e-2:
        return 0.0
    return 2.0 * cross2(u, v) / denom


def build_speed_profile(
    path: PlannedPath,
    cruise_mps: float,
    extra_speed_zones: list[tuple[Point2, float]] | None = None,
    *,
    k_steer: float = STEER_GAIN_PATROL,
) -> list[float]:
    """Compute curvature-, speed-zone-, and cone-bypass-aware speed profile with backward braking."""
    n = len(path.points)
    if n == 0:
        return []
    cap = min(cruise_mps, GLOBAL_SPEED_CAP_MPS)
    speeds = [cap] * n
    pts = path.points
    s = path.s
    inv_r_min = 1.0 / max(k_steer, 3.0)

    tight_caps: list[float] = [cap] * n
    is_large_turn = k_steer >= 8.0
    for i in range(n):
        if path.speed_flags[i]:
            speeds[i] = min(speeds[i], SPEED_ZONE_CAP_MPS)
        if path.bypass_flags[i]:
            speeds[i] = min(speeds[i], CONES_BYPASS_CAP_MPS)
        kappa = abs(_signed_kappa(pts, i, span=4))
        if kappa > 0.015:
            v_curve = math.sqrt(A_LAT_CORNER_MAX / kappa)
            # Slow tight turns approaching vehicle's physical R_min (Patrol R < 8 m; Cargo R < 10.5 m)
            # while leaving wide R=13.7 m right turns (kappa ~ 0.073) at full cruise speed.
            if kappa > 0.125 or kappa > inv_r_min * 0.95:
                v_curve = min(v_curve, 2.15 if not is_large_turn else 2.35)
                tight_caps[i] = min(tight_caps[i], v_curve)
            elif is_large_turn and kappa > 0.095:
                v_curve = min(v_curve, 2.35)
                tight_caps[i] = min(tight_caps[i], v_curve)
            speeds[i] = min(speeds[i], max(2.10, v_curve))

    # Forward exit-hold pass: keep tight-corner speed cap for 3.6 m past apex/arc exit so neither car
    # surges to 5 m/s while steering is still unwinding (eliminates outer solid-line exit overshoot).
    for i in range(n):
        if tight_caps[i] < cap:
            tc = tight_caps[i]
            j = i + 1
            while j < n and s[j] - s[i] <= 3.6:
                if tc < speeds[j]:
                    speeds[j] = tc
                j += 1

    # Apply any dynamically observed speed-limit signs (direction-agnostic 25 m radius ahead).
    if extra_speed_zones:
        for sign_pos, sign_cap in extra_speed_zones:
            for i, p in enumerate(pts):
                if math.dist(p, sign_pos) < 25.0:
                    speeds[i] = min(speeds[i], sign_cap)

    # Backward kinematic pass so vehicle finishes decelerating BEFORE corners / speed zones / bypasses.
    for i in range(n - 2, -1, -1):
        ds = max(0.0, s[i + 1] - s[i])
        v_prev = math.sqrt(speeds[i + 1] * speeds[i + 1] + 2.0 * A_PLAN_DECEL * ds)
        if v_prev < speeds[i]:
            speeds[i] = v_prev

    return speeds


def compute_control(
    car: VehicleState,
    path: PlannedPath | None,
    tracker: VehicleDynamicsTracker,
    lights: dict[str, dict[str, Any]],
    traffic: list[DynamicObstacle],
    static_objects: list[StaticObstacle],
    dt: float,
    *,
    cruise_mps: float = 6.0,
    extra_speed_zones: list[tuple[Point2, float]] | None = None,
    stop_margin_goal: float = 0.25,
    stop_at_goal: bool = True,
    reverse: bool = False,
) -> ControlOutput:
    """Compute one smooth, safe control step for a single vehicle."""
    a_meas = tracker.observe(car.speed, dt, yaw=car.yaw, reverse=reverse)

    if path is None or car.disabled or not path.points:
        thr, brk = tracker.compute_pedals(abs(car.speed), 0.0, dt)
        tracker.steering = clamp(0.0, tracker.steering - STEER_RATE_LIMIT * dt, tracker.steering + STEER_RATE_LIMIT * dt)
        return ControlOutput(thr, brk, tracker.steering, 0.0, "hold", 0.0, False, a_meas)

    # Come to a gentle stop before engaging reverse gear from forward rolling motion.
    if reverse and car.speed > 0.25:
        thr, brk = tracker.compute_pedals(car.speed, 0.0, dt)
        tracker.steering = clamp(0.0, tracker.steering - STEER_RATE_LIMIT * dt, tracker.steering + STEER_RATE_LIMIT * dt)
        return ControlOutput(thr, brk, tracker.steering, 0.0, "hold", 0.0, False, a_meas, reverse=False)

    k_steer = tracker.k_steer
    eff_cruise = min(cruise_mps, 2.2) if reverse else cruise_mps
    prof_key = (round(eff_cruise, 2), len(extra_speed_zones or ()), round(k_steer, 0))
    if path.profile_key != prof_key or len(path.speeds) != len(path.points):
        path.speeds = build_speed_profile(path, eff_cruise, extra_speed_zones, k_steer=k_steer)
        path.profile_key = prof_key

    p = car.pos
    u = car.heading
    pts = path.points
    s = path.s
    n = len(pts)

    idx = path.locate(p)
    p0 = pts[idx]
    tan0 = unit(pts[max(0, idx - 1)], pts[min(n - 1, idx + 1)])
    if tan0 == (0.0, 0.0):
        tan0 = (-u[0], -u[1]) if reverse else u

    # Signed cross-track error (+ = car is to the left of forward-facing centerline)
    tan_ref = (-tan0[0], -tan0[1]) if reverse else tan0
    cte = dot(sub(p, p0), perp_left(tan_ref))
    dist_to_path = math.dist(p, p0)
    along = s[idx] + dot(sub(p, p0), tan0)
    abs_v = abs(car.speed)

    def ahead_idx(dist_m: float) -> int:
        return min(n - 1, bisect_left(s, along + dist_m, lo=idx))

    # Steering law:
    # - Reverse mode: Hurwitz-stable reverse Stanley centerline tracker.
    # - Off-lane rejoin (> 1.85 m): Pure Pursuit toward forward target (safe fallback when target is behind car).
    # - Normal tracking: Bounded curvature feedforward (<= 0.78) + authoritative Stanley CTE damping.
    k_scale = k_steer / STEER_GAIN_PATROL
    if reverse:
        yaw_err_fwd = math.atan2(cross2(u, tan_ref), dot(u, tan_ref))
        kappa_rev = _signed_kappa(pts, idx, span=3)
        steer_ff_rev = clamp(k_steer * 1.175 * kappa_rev, -0.90, 0.90)
        raw_steer = clamp(
            steer_ff_rev + 1.45 * k_scale * yaw_err_fwd + 1.05 * k_scale * math.atan2(cte, max(1.0, abs_v)),
            -1.0,
            1.0,
        )
    elif dist_to_path > 1.85:
        j_join = ahead_idx(clamp(dist_to_path * 1.5, 5.0, 12.0))
        delta = sub(pts[j_join], p)
        if dot(u, delta) < 0.0:
            for look_m in (16.0, 22.0, 28.0):
                j_try = ahead_idx(look_m)
                d_try = sub(pts[j_try], p)
                if dot(u, d_try) > 0.0:
                    j_join, delta = j_try, d_try
                    break
        if dot(u, delta) < 0.0:
            if dot(u, tan0) > 0.25:
                yaw_err = math.atan2(cross2(u, tan0), dot(u, tan0))
                raw_steer = clamp(
                    -1.15 * k_scale * yaw_err + 1.05 * k_scale * math.atan2(cte, max(1.6, 0.40 * abs_v)),
                    -1.0,
                    1.0,
                )
            else:
                ref = sub(p0, p) if dist_to_path > 1.5 else tan0
                cr_ref = cross2(u, ref)
                if abs(cr_ref) < 0.15 * max(1.0, math.hypot(*ref)):
                    cr_ref = cross2(u, tan0)
                raw_steer = -1.0 if cr_ref >= 0.0 else 1.0
        else:
            d2 = max(8.0, dot(delta, delta))
            raw_steer = clamp(-2.0 * k_steer * cross2(u, delta) / d2, -1.0, 1.0)
    else:
        # Phase-matched curvature feedforward: advance slightly on sharp turns (|k| > 0.12) to eliminate outer drift.
        d_lag = clamp(0.10 + 0.14 * abs_v, 0.30, 1.15)
        j_ff = ahead_idx(d_lag)
        k_lead = _signed_kappa(pts, min(n - 1, j_ff + 2), span=3)
        if abs(k_lead) > 0.12:
            kappa_ff = (_signed_kappa(pts, j_ff, span=3) + k_lead) * 0.5
        else:
            kappa_ff = (
                _signed_kappa(pts, max(0, j_ff - 2), span=3)
                + _signed_kappa(pts, j_ff, span=3)
                + _signed_kappa(pts, min(n - 1, j_ff + 1), span=3)
            ) / 3.0

        # Use local tangent tan0 (NOT ahead tangent) so heading error is 0 in steady-state arcs (zero double-count!).
        yaw_err = math.atan2(cross2(u, tan0), dot(u, tan0))

        inside_err = cte if kappa_ff > 0.0 else (-cte if kappa_ff < 0.0 else 0.0)
        ff_cap = 0.78 if inside_err > 0.55 else 1.0
        cte_gain = 1.85 if abs(cte) > 0.20 else 1.25
        steer_ff = clamp(-k_steer * kappa_ff, -ff_cap, ff_cap)
        steer_hdg = -2.25 * k_scale * yaw_err
        steer_cte = cte_gain * k_scale * math.atan2(cte, max(1.0, 0.35 * abs_v))
        # High-speed steering envelope (> 5.2 m/s) prevents 2nd-gear fishtailing on straights.
        s_env = clamp(1.0 - 0.16 * max(0.0, abs_v - 5.2), 0.30, 1.0)
        raw_steer = clamp(steer_ff + steer_hdg + steer_cte, -s_env, s_env)

    steer = clamp(raw_steer, tracker.steering - STEER_RATE_LIMIT * dt, tracker.steering + STEER_RATE_LIMIT * dt)
    tracker.steering = steer

    # Active backward slide (e.g. post-collision knockback): brake cleanly to stop, then immediately resume.
    if not reverse and car.speed < -0.8:
        thr, brk = tracker.compute_pedals(car.speed, 0.0, dt, emergency=True)
        return ControlOutput(thr, brk, steer, 0.0, "off_path", cte, True, a_meas)

    # Only request hard replan if knocked very far (> 10 m) onto another street; otherwise crawl back onto lane!
    if dist_to_path > 10.0:
        thr, brk = tracker.compute_pedals(abs_v, 0.0, dt, emergency=True)
        return ControlOutput(thr, brk, steer, 0.0, "off_path", cte, True, a_meas, reverse=reverse)

    # Preview speed profile slightly ahead to account for ~0.25 s actuator lag.
    preview_idx = ahead_idx(max(0.5, abs_v * 0.35))
    v_target = min(path.speeds[idx], path.speeds[preview_idx])
    if not reverse and abs(steer) > 0.88:
        v_target = min(v_target, 2.50)
    reason = "reverse" if reverse else ("cruise" if v_target >= min(eff_cruise, GLOBAL_SPEED_CAP_MPS) - 0.05 else "profile")
    if not reverse and dist_to_path > 1.85:
        v_target = min(v_target, 2.2)
        reason = "recover"
    elif path.speed_flags[idx] or path.speed_flags[preview_idx]:
        reason = "speed_zone"
    elif path.bypass_flags[idx] or path.bypass_flags[preview_idx]:
        reason = "bypass"

    # Distance to stopping events (explore continuous cruise suppresses phantom braking before chained waypoints).
    gap = (s[-1] - along - stop_margin_goal) if stop_at_goal else 999.0
    stop_reason = "goal"
    emergency = False

    # 1. Traffic lights: stop cleanly 2.5 m before stop line with monotonic stop-latch (zero dilemma flip-flop).
    active_light_rids: set[str] = set()
    for stop_s, rid in path.stops:
        if rid not in lights:
            continue
        d_front = stop_s - along - car.length * 0.5
        if d_front < -0.15 or d_front > 54.0:
            continue
        active_light_rids.add(rid)
        light = lights[rid]
        color = str(light.get("color", "")).lower()
        rem = float(light.get("seconds_until_change", 99.0))
        if reverse:
            eta = d_front / max(1.5, abs_v)
            must_stop = (color != "green") or (rem < eta + 5.0 and d_front >= 0.5)
            free = d_front - 2.0
        else:
            v_eta = min(max(1.8, abs_v), max(1.8, v_target))
            eta = d_front / v_eta
            d_stop_min = (abs_v * abs_v) / (2.0 * 1.85) + abs_v * 0.30 + 1.0
            can_stop_safely = (abs_v < 1.0 and d_front >= 0.5) or (d_front > d_stop_min)
            if color == "green" and rem >= max(4.0, eta + 1.5) and tracker.latched_stop_rid == rid:
                tracker.latched_stop_rid = None
            if color != "green":
                must_stop = True
                tracker.latched_stop_rid = rid
            elif tracker.latched_stop_rid == rid:
                must_stop = True
            elif rem < eta + 1.80 and can_stop_safely:
                must_stop = True
                tracker.latched_stop_rid = rid
            else:
                must_stop = False
            free = d_front - 2.5
        if must_stop and free < gap:
            gap, stop_reason = free, "light"
            if free < max(2.2, (abs_v * abs_v) / 2.8) and abs_v > 1.8:
                emergency = True
    if tracker.latched_stop_rid is not None and tracker.latched_stop_rid not in active_light_rids:
        tracker.latched_stop_rid = None

    # 2. Dynamic traffic, vulnerable road users (pedestrian/two_wheeler), & own-fleet spacetime conflict check.
    scan_end = ahead_idx(max(24.0, abs_v * 4.2 + 12.0))
    for ob in traffic:
        dist_now = math.dist(p, ob.pos)
        if dist_now > 42.0:
            continue
        is_ped = _is_pedestrian_kind(ob.kind)
        is_vr = _is_vr_user_kind(ob.kind)
        if not reverse and is_ped and dist_now <= 12.0:
            rel_ped = sub(ob.pos, p)
            if dot(rel_ped, tan0) > -1.0 and abs(dot(rel_ped, perp_left(tan0))) < 5.5:
                v_target = min(v_target, 2.0)
                if reason == "cruise":
                    reason = "traffic"

        ob_speed = math.hypot(*ob.vel)
        lat_margin = 1.10 if is_vr else 0.45
        lon_stop_buf = 3.4 if is_vr else 1.8
        # (a) Static / instantaneous path occupancy check (strictly ahead along direction of travel).
        min_d_along = 0.0 if ob.kind == "yield" else car.length * 0.45
        for t_idx in range(idx, scan_end + 1, 2):
            d_along = s[t_idx] - along
            if d_along < min_d_along:
                continue
            if d_along > gap + car.length * 0.5 + 4.0:
                break
            tang = unit(pts[max(0, t_idx - 2)], pts[min(n - 1, t_idx + 2)])
            if tang == (0.0, 0.0):
                tang = tan0
            rel = sub(ob.pos, pts[t_idx])
            lon = dot(rel, tang)
            lat = abs(dot(rel, perp_left(tang)))
            if lat < car.width * 0.5 + ob.half_w + lat_margin and -0.4 < lon < ob.half_l + (1.2 if is_vr else 0.75):
                # Mirror check-(b)'s bypass-clear guard: if already alongside a bypassed cone (<= 6.5 m) inside the
                # oncoming lane with > 14 m to an oncoming car, keep clearing back right instead of parking head-on!
                if (
                    not is_vr
                    and ob_speed > 0.25
                    and dot(ob.vel, tang) < -0.5
                    and path.bypass_flags[idx]
                    and dist_now > 14.0
                    and any(so.category == "cone" and math.dist(p, so.pos) <= 6.5 for so in static_objects)
                ):
                    break
                free = (d_along + (lon if is_vr else 0.0)) - car.length * 0.5 - lon_stop_buf
                if free < gap:
                    gap, stop_reason = free, "traffic"
                    if free < max(3.0, abs_v * abs_v / 2.2) and abs_v > 1.8:
                        emergency = True
                break

        # (b) Continuous time-grid spacetime intersection for moving obstacles (catches 8.3 m/s SUVs & pedestrians).
        lon_now = dot(sub(ob.pos, p), tan0)
        ob_same_dir = dot(ob.vel, tan0)
        # Never freeze or slam brakes for a vehicle approaching from behind in the same direction (prevents rear-end hits).
        if ob_speed > 0.25 and not (lon_now < -car.length * 0.25 and ob_same_dir > 0.15):
            pred_lat_margin = 1.10 if is_vr else 0.55
            pred_lon_buf = 3.4 if is_vr else 2.2
            for t_pred in (0.15, 0.40, 0.70, 1.05, 1.45, 1.95, 2.55, 3.20):
                fut_ob = move(ob.pos, ob.vel, t_pred)
                hit_moving = False
                for v_scale in (1.0, 0.5):
                    if v_scale == 0.5 and abs_v < 0.3 and lon_now < 0.0:
                        continue
                    d_ego = max(abs_v * v_scale, 1.4 if v_scale == 1.0 else 0.0) * t_pred
                    j_e = ahead_idx(d_ego)
                    tang = unit(pts[max(0, j_e - 2)], pts[min(n - 1, j_e + 2)])
                    if tang == (0.0, 0.0):
                        tang = tan0
                    rel = sub(fut_ob, pts[j_e])
                    lon = dot(rel, tang)
                    lat = abs(dot(rel, perp_left(tang)))
                    if (
                        lat < car.width * 0.5 + ob.half_w + pred_lat_margin
                        and abs(lon) < car.length * 0.5 + ob.half_l + (2.2 if is_vr else 1.6)
                    ):
                        oncoming = dot(ob.vel, tang) < -0.5 and not is_vr
                        if oncoming:
                            # ONLY if ALREADY physically alongside the bypassed cone (<= 6.5 m) inside the oncoming
                            # lane with >= 14 m to the oncoming car, clear the cone back right instead of parking dead!
                            if (
                                path.bypass_flags[idx]
                                and dist_now > 14.0
                                and any(so.category == "cone" and math.dist(p, so.pos) <= 6.5 for so in static_objects)
                            ):
                                continue
                            # Stop well clear before impact point when closing head-on.
                            free = max(0.0, min(d_ego - 2.5, dist_now - car.length * 0.5 - ob.half_l - 12.0))
                        else:
                            free = max(0.0, d_ego - car.length * 0.5 - ob.half_l - pred_lon_buf)
                        if free < gap:
                            gap, stop_reason = free, "traffic"
                            if free < max(4.5, abs_v * abs_v / 2.0) and abs_v > 1.5:
                                emergency = True
                        hit_moving = True
                        break
                if hit_moving:
                    break

    # 3. Close-range physical safety bubble against static obstacles along steered bumper & planned path.
    near_path_end = ahead_idx(8.0)
    kappa_cmd = -steer / max(k_steer, 3.0)
    yaw_sweep = car.yaw + math.pi if reverse else car.yaw
    kappa_sweep = -kappa_cmd if reverse else kappa_cmd
    for so in static_objects:
        if math.dist(p, so.pos) > 15.0:
            continue
        # Exact front/rear-body-disk sweep (disk centered at L/2 - W/2 -> true bumper at L/2, no +0.94 m false stick-out).
        hit_free: float | None = None
        end_disk = max(0.5, car.length * 0.5 - car.width * 0.5)
        max_sweep = clamp(abs_v * 0.28, 0.20, 1.1)
        for step_d in (0.0, max_sweep * 0.5, max_sweep):
            ang = yaw_sweep + kappa_sweep * step_d
            probe = (
                p[0] + (end_disk + step_d) * math.cos(ang),
                p[1] + (end_disk + step_d) * math.sin(ang),
            )
            if so.clearance(probe) < car.width * 0.5 + 0.10:
                hit_free = max(0.0, step_d - 0.30)
                break
        # Path-following sweep (0..8 m) avoids false triggers when cleanly curving around a bypassed cone.
        if hit_free is None:
            for t_idx in range(idx, near_path_end + 1):
                if so.clearance(pts[t_idx]) < car.width * 0.5 + 0.14:
                    hit_free = max(0.0, (s[t_idx] - along) - car.length * 0.5 - 1.0)
                    break
        if hit_free is not None and hit_free < gap:
            gap, stop_reason = hit_free, "static_obs"
            emergency = True

    # Convert stopping gap to conservative kinematic speed limit (earlier gentle ramp for traffic lights).
    a_stop = 0.95 if stop_reason == "light" else A_PLAN_DECEL
    v_stop = min(
        math.sqrt(2.0 * a_stop * max(0.0, gap)),
        max(0.0, gap * 1.45),
    )
    if v_stop < v_target:
        v_target = v_stop
        reason = stop_reason

    # Only upshift on genuine long straights (>= 26 m ahead stays >= 5.6 m/s; prevents shifting right before a turn!).
    upshift_look_idx = ahead_idx(26.0)
    allow_upshift = (
        not reverse
        and not emergency
        and v_target >= 5.6
        and path.speeds[upshift_look_idx] >= 5.6
        and abs(steer) <= 0.14
        and dist_to_path <= 0.65
        and gap > 36.0
        and not path.speed_flags[idx]
        and not path.speed_flags[preview_idx]
        and not path.bypass_flags[idx]
        and not path.bypass_flags[preview_idx]
    )
    thr, brk = tracker.compute_pedals(abs_v, v_target, dt, emergency=emergency, allow_upshift=allow_upshift)
    return ControlOutput(
        thr,
        brk,
        steer,
        -v_target if reverse else v_target,
        reason,
        cte,
        False,
        a_meas,
        reverse=reverse,
    )
