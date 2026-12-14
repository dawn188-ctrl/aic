"""独立轻量级异常黑匣子模块：正常行驶零磁盘 IO，仅在异常瞬间抓取现场全量快照与前视相机图。

功能：
1. 维护最近 1.5 s (45 帧) 运动学与控制量环形缓冲（纯内存，单帧微秒级开销）。
2. 自动监测以下异常并按冷却节流落盘 JSON + 前视 JPG（存入 logs/blackbox/）：
   - STUCK_ZERO_V    : 非红灯/非驻停状态下车速长期停滞（|v| < 0.15 且目标车速 > 0.5）
   - WAIT_CRS / WAIT_VRU / WAIT_BLK : 路口礼让/防堵等待超过阈值
   - PEAK_ACC        : 单帧加速度 |raw_acc| >= 4.2 m/s²（逼近或突破 5 m/s² 扣分红线）
   - LARGE_CTE       : 非变道直行/弯道循迹横向偏差 |cte| >= 0.48 m（疑似切弯压沿）
   - OVERTAKE_BLOCKED: 前方有慢车阻挡但持续未超车（定位禁超原因）
   - PARK_TRIM       : 泊车入框校验未达标进入微调（记录四角偏差与邻车净距）
   - TELEPORT_RETRY  : 触发真实传送重开（保留传送前 1.5 s 现场轨迹）
3. 内置 CLI 俯视图渲染工具（仅依赖已有 OpenCV）：
   python blackbox.py [snapshot.json]  -> 打印诊断摘要并生成 840x840 厘米级 BEV 俯视图 PNG。
"""

from collections import deque
import json
import logging
import math
import os
import queue
import sys
import threading
import time

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover
    cv2 = None
    np = None

# ==================== 核心可调参数 ====================
BLACKBOX_ENABLED = True
BLACKBOX_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "blackbox")
MAX_SNAPSHOTS = 60            # 最多保留快照组数，超出自动清理最旧记录
RING_FRAMES = 45              # 异常前环形历史帧数（30 Hz 下约 1.5 s）
SAVE_CAMERA_ON_TRIGGER = True # 触发异常时保存一帧前视 RGB 相机图 (JPG)

STUCK_TRIGGER_SEC = 2.5       # 非红灯停滞触发时长 (s)
INTER_WAIT_TRIGGER_SEC = 2.5  # CRS / VRU / BLK 持续等待触发时长 (s)
OT_BLOCK_TRIGGER_SEC = 2.5    # 慢车阻挡未超车触发时长 (s)
PEAK_ACC_THRESH = 4.2         # 急加/急减触发阈值 (m/s²)
LARGE_CTE_THRESH = 0.68       # 大横向偏移触发阈值 (m，仅捕获真正越界/甩尾，不因正常弯道刷屏)
NEAR_OBS_RADIUS_M = 65.0      # 快照收录障碍物半径 (m)
NEAR_BORDER_RADIUS_M = 24.0   # 快照收录车道边界线半径 (m)
# ======================================================

logger = logging.getLogger("autodrive")

COOLDOWNS_SEC = {
    "STUCK_ZERO_V": 8.0,
    "WAIT_CRS": 8.0,
    "WAIT_VRU": 8.0,
    "WAIT_BLK": 10.0,
    "PEAK_ACC": 3.5,
    "LARGE_CTE": 8.0,
    "EDGE_CLOSE": 8.0,
    "OVERTAKE_BLOCKED": 8.0,
    "PARK_TRIM": 3.0,
    "PARK_STUCK": 8.0,
    "TELEPORT_RETRY": 5.0,
}


def _r(val: float, n: int = 3) -> float:
    return round(float(val), n)


def _enum_name(val) -> str:
    return val.name if hasattr(val, "name") else str(val)


def _obb_corners(cx: float, cy: float, yaw: float, hl: float, hw: float) -> list[tuple[float, float]]:
    c, s = math.cos(yaw), math.sin(yaw)
    return [
        (cx + dx * c - dy * s, cy + dx * s + dy * c)
        for dx, dy in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))
    ]


class AnomalyBlackBox:
    """事件驱动型异常黑匣子：异常时无感抓取全量现场与前视相机图，绝不干扰主控。"""

    def __init__(self, enabled: bool = BLACKBOX_ENABLED, out_dir: str = BLACKBOX_DIR):
        self.enabled = enabled
        self.out_dir = out_dir
        self._write_q: queue.Queue = queue.Queue(maxsize=8)
        self._worker = threading.Thread(target=self._writer_loop, daemon=True, name="blackbox-writer")
        self._worker.start()
        self.reset(0)

    def _writer_loop(self):
        while True:
            task = self._write_q.get()
            try:
                self._write_task(*task)
            except Exception:
                pass
            finally:
                self._write_q.task_done()

    def flush(self, timeout: float = 2.0):
        t0 = time.monotonic()
        while self._write_q.unfinished_tasks > 0 and (time.monotonic() - t0) < timeout:
            time.sleep(0.01)

    def reset(self, ep_idx: int):
        self.ep_idx = ep_idx
        self.ring: deque[dict] = deque(maxlen=RING_FRAMES)
        self.last_fire: dict[str, float] = {}
        self.stuck_sec = 0.0
        self.park_stuck_sec = 0.0
        self.inter_wait_sec = 0.0
        self.ot_block_sec = 0.0
        self.last_trim_count = 0
        self.last_time: float | None = None
        # 每帧由主控轻量化注入的只读上下文引用（零拷贝）
        self.ctx_obs_vels: list[tuple[float, float, float]] = []
        self.ctx_active_plan: list = []
        self.ctx_near_tl = False
        self.ctx_route_kappa = 0.0
        self.ctx_teleport = False
        self.ctx_sub_changed = False
        self.saved_count = 0
        if self.enabled:
            try:
                os.makedirs(self.out_dir, exist_ok=True)
                self._prune_old_files()
            except Exception:
                pass

    def set_context(
        self,
        obs_vels: list[tuple[float, float, float]] | None = None,
        active_plan: list | None = None,
        near_tl: bool = False,
        route_kappa: float = 0.0,
        teleport: bool = False,
        sub_changed: bool = False,
    ):
        self.ctx_obs_vels = obs_vels or []
        self.ctx_active_plan = active_plan or []
        self.ctx_near_tl = bool(near_tl)
        self.ctx_route_kappa = float(route_kappa)
        self.ctx_teleport = bool(teleport)
        self.ctx_sub_changed = bool(sub_changed)

    def observe(self, msg, static_data, pedal, park_ctrl, vc, cam_frames=None) -> str | None:
        """在每帧下发控制量后调用；正常帧仅压入环形缓冲，异常帧自动落盘并返回保存路径。"""
        if not self.enabled:
            return None
        try:
            return self._observe_impl(msg, static_data, pedal, park_ctrl, vc, cam_frames)
        except Exception:
            return None

    def _observe_impl(self, msg, static_data, pedal, park_ctrl, vc, cam_frames) -> str | None:
        now = time.monotonic()
        dt = 1.0 / 30.0 if self.last_time is None else max(0.005, min(0.10, now - self.last_time))
        self.last_time = now

        pg = msg.pose_gnss
        mv = msg.main_vehicle
        st = msg.scene_status
        spd = float(mv.speed)
        yaw = -math.radians(pg.ori_z)
        slp_deg = math.degrees(math.asin(max(-0.99, min(0.99, pedal.slope_sin))))

        # 1) 轻量级 1.5 s 历史轨迹入环（先于真实传送检查，保留传送前最后时刻）
        entry = {
            "f": int(pedal.frame_idx),
            "t": _r(st.used_time, 2),
            "x": _r(pg.pos_x, 2),
            "y": _r(pg.pos_y, 2),
            "z": _r(pg.pos_z, 2),
            "yaw_d": _r(math.degrees(yaw), 1),
            "v": _r(spd, 2),
            "vt": _r(pedal.last_target_speed, 2),
            "thr": _r(vc.throttle, 4),
            "brk": _r(vc.brake, 3),
            "str": _r(vc.steering, 3),
            "gear": _enum_name(vc.gear)[0],
            "ra": _r(pedal.raw_acc, 2),
            "a": _r(pedal.meas_acc, 2),
            "slp": _r(slp_deg, 1),
            "cte": _r(pedal.last_cte, 2),
            "de": _r(pedal.last_d_end, 1),
            "int": pedal.last_inter_tag,
            "tl": pedal.last_tl_str,
            "ot": int(pedal.ot_lane_k),
            "pk": park_ctrl.last_status if park_ctrl.active else "",
        }
        pre_ring = list(self.ring)
        self.ring.append(entry)

        # 2) 多类异常判定（带冷却，不干扰控制逻辑）
        reason = None
        extra_diag: dict = {}

        inter_tag = pedal.last_inter_tag or ""
        waiting_signal = inter_tag in ("RED", "YEL")
        in_parked = pedal.parked_lock or (park_ctrl.active and park_ctrl.phase == "PARKED")

        # 2a) 真实传送重开
        if self.ctx_teleport:
            reason = "TELEPORT_RETRY"

        # 2b) 急加/急减逼近 5 m/s² 红线
        if reason is None and pedal.frame_idx >= 5 and 18.0 > abs(pedal.raw_acc) >= PEAK_ACC_THRESH:
            reason = "PEAK_ACC"

        # 2c) 泊车入框校验未达标触发微调 / 泊车执行段长时间停滞
        if reason is None and park_ctrl.active and park_ctrl.trim_count > self.last_trim_count:
            self.last_trim_count = park_ctrl.trim_count
            reason = "PARK_TRIM"
        elif not park_ctrl.active:
            self.last_trim_count = 0

        if park_ctrl.active and park_ctrl.phase == "EXECUTE" and abs(spd) < 0.06:
            self.park_stuck_sec += dt
        else:
            self.park_stuck_sec = 0.0
        if reason is None and self.park_stuck_sec >= 4.0:
            reason = "PARK_STUCK"
            extra_diag["park_stuck_sec"] = _r(self.park_stuck_sec, 2)

        # 2d) 路口礼让/绿灯防堵持续等待
        if not in_parked and inter_tag in ("CRS", "VRU", "BLK") and abs(spd) < 0.25:
            self.inter_wait_sec += dt
        else:
            self.inter_wait_sec = 0.0
        if reason is None and self.inter_wait_sec >= INTER_WAIT_TRIGGER_SEC:
            reason = f"WAIT_{inter_tag}"
            extra_diag["inter_wait_sec"] = _r(self.inter_wait_sec, 2)

        # 2e) 非红灯/非驻停莫名停滞（目标车速 > 0.5 却长期走不动）
        if (
            not in_parked
            and not waiting_signal
            and not park_ctrl.active
            and pedal.frame_idx > 45
            and abs(spd) < 0.15
            and pedal.last_target_speed > 0.5
        ):
            self.stuck_sec += dt
        else:
            self.stuck_sec = 0.0
        if reason is None and self.stuck_sec >= STUCK_TRIGGER_SEC:
            reason = "STUCK_ZERO_V"
            extra_diag["stuck_sec"] = _r(self.stuck_sec, 2)

        # 2f) 循迹大横向偏移或逼近硬边沿线（排除主动变道/泊车/传送首帧）
        if (
            reason is None
            and not park_ctrl.active
            and not pedal.ot_active
            and pedal.ot_lane_k == 0
            and pedal.frame_idx > 10
        ):
            if abs(pedal.last_cte) >= LARGE_CTE_THRESH:
                reason = "LARGE_CTE"
            elif getattr(pedal, "min_hard_border_m", 99.0) < 0.22 and abs(spd) > 0.5:
                reason = "EDGE_CLOSE"
                extra_diag["min_hard_border_m"] = _r(pedal.min_hard_border_m, 3)

        # 2g) 前方有慢车/静止车阻挡但持续未超车或被困在超车道内停滞
        slow_front = None
        if not park_ctrl.active and not in_parked and not waiting_signal and (pedal.ot_lane_k == 0 or abs(spd) < 2.0) and abs(spd) < 8.5:
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)
            for idx, obs in enumerate(msg.obstacles):
                tname = _enum_name(obs.type)
                if tname not in ("CAR", "TRUCK", "BUS", "SPECIAL_VEHICLE"):
                    continue
                lon = (obs.pos_x - pg.pos_x) * cos_y + (obs.pos_y - pg.pos_y) * sin_y
                lat = -(obs.pos_x - pg.pos_x) * sin_y + (obs.pos_y - pg.pos_y) * cos_y
                if 2.0 < lon < 34.0 and abs(lat) < 1.9:
                    espd = self.ctx_obs_vels[idx][2] if idx < len(self.ctx_obs_vels) else 0.0
                    if espd < 9.0:
                        slow_front = {"lon": _r(lon, 1), "lat": _r(lat, 2), "spd": _r(espd, 2), "type": tname}
                        break
        if slow_front is not None and not self.ctx_near_tl and abs(self.ctx_route_kappa) <= 0.04:
            self.ot_block_sec += dt
        else:
            self.ot_block_sec = 0.0
        if reason is None and self.ot_block_sec >= OT_BLOCK_TRIGGER_SEC:
            reason = "OVERTAKE_BLOCKED"
            extra_diag["slow_front"] = slow_front
            extra_diag["ot_block_sec"] = _r(self.ot_block_sec, 2)

        # 清除单帧脉冲标志
        self.ctx_teleport = False
        self.ctx_sub_changed = False

        if reason is None:
            return None

        cd = COOLDOWNS_SEC.get(reason, 5.0)
        if now - self.last_fire.get(reason, -999.0) < cd:
            return None
        self.last_fire[reason] = now

        return self._dump_snapshot(
            reason, msg, static_data, pedal, park_ctrl, vc, cam_frames,
            pre_ring + [entry], extra_diag,
        )

    def _dump_snapshot(
        self, reason: str, msg, static_data, pedal, park_ctrl, vc, cam_frames,
        history: list[dict], extra_diag: dict,
    ) -> str:
        pg = msg.pose_gnss
        mv = msg.main_vehicle
        st = msg.scene_status
        yaw = -math.radians(pg.ori_z)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)

        ts_str = time.strftime("%Y%m%d_%H%M%S")
        stem = f"{ts_str}_ep{self.ep_idx:02d}_f{pedal.frame_idx:05d}_{reason}"
        json_path = os.path.join(self.out_dir, f"{stem}.json")

        # 仅当摄像头非全黑（如 VLA/真实渲染画面）时轻量拷贝一帧给后台线程编码，零阻塞主控
        cam_copy = None
        if SAVE_CAMERA_ON_TRIGGER and cam_frames and cv2 is not None:
            try:
                frame_img = cam_frames[0].frame
                if frame_img is not None and getattr(frame_img, "size", 0) > 0:
                    if int(frame_img[::16, ::16].max()) > 0:
                        cam_copy = frame_img.copy()
            except Exception:
                cam_copy = None

        # 收集周围 65 m 障碍物（同时保留协议原始 vel 与位置差分估算 est_vel）
        obs_near = []
        for idx, obs in enumerate(msg.obstacles):
            d = math.hypot(obs.pos_x - pg.pos_x, obs.pos_y - pg.pos_y)
            if d > NEAR_OBS_RADIUS_M and _enum_name(obs.type) != "PARKING_SLOT":
                continue
            lon = (obs.pos_x - pg.pos_x) * cos_y + (obs.pos_y - pg.pos_y) * sin_y
            lat = -(obs.pos_x - pg.pos_x) * sin_y + (obs.pos_y - pg.pos_y) * cos_y
            evx, evy, espd = self.ctx_obs_vels[idx] if idx < len(self.ctx_obs_vels) else (0.0, 0.0, 0.0)
            obs_near.append({
                "id": int(getattr(obs, "id", -1)),
                "type": _enum_name(obs.type),
                "x": _r(obs.pos_x, 2),
                "y": _r(obs.pos_y, 2),
                "z": _r(obs.pos_z, 2),
                "ori_z": _r(obs.ori_z, 1),
                "len": _r(obs.length, 2),
                "wid": _r(obs.width, 2),
                "hgt": _r(obs.height, 2),
                "raw_vx": _r(obs.vel_x, 2),
                "raw_vy": _r(obs.vel_y, 2),
                "est_vx": _r(evx, 2),
                "est_vy": _r(evy, 2),
                "est_spd": _r(espd, 2),
                "d_ego": _r(d, 2),
                "lon": _r(lon, 2),
                "lat": _r(lat, 2),
                "extra": getattr(obs, "extra_info", None),
            })
        obs_near.sort(key=lambda o: o["d_ego"])
        obs_near = obs_near[:24]

        # 收集周围 90 m 信号灯
        tls_near = []
        for grp in getattr(msg, "traffic_light_groups", []) or []:
            for tl in getattr(grp, "traffic_lights", []) or []:
                d_tl = math.hypot(tl.position.x - pg.pos_x, tl.position.y - pg.pos_y)
                if d_tl <= 90.0:
                    tls_near.append({
                        "road_id": str(tl.road_id),
                        "x": _r(tl.position.x, 2),
                        "y": _r(tl.position.y, 2),
                        "d_ego": _r(d_tl, 1),
                        "L": f"{_enum_name(tl.left_state)[0]}{tl.left_remaining_time:.1f}",
                        "S": f"{_enum_name(tl.straight_state)[0]}{tl.straight_remaining_time:.1f}",
                        "R": f"{_enum_name(tl.right_state)[0]}{tl.right_remaining_time:.1f}",
                    })

        # 采样当前实时轨迹与规划前瞻路径
        traj_pts = [[_r(p.x, 2), _r(p.y, 2)] for p in (msg.trajectory or [])]
        plan_pts = []
        if self.ctx_active_plan:
            step = max(1, len(self.ctx_active_plan) // 25)
            plan_pts = [[_r(p.x, 2), _r(p.y, 2)] for p in self.ctx_active_plan[::step][:28]]

        ep_pt = st.end_point
        park_info = None
        if park_ctrl.active and park_ctrl.scene is not None:
            sc = park_ctrl.scene
            park_info = {
                "phase": park_ctrl.phase,
                "status": park_ctrl.last_status,
                "trim_count": int(park_ctrl.trim_count),
                "elapsed": _r(park_ctrl.park_elapsed, 2),
                "is_parallel": bool(sc["is_parallel"]),
                "slot_center": [_r(sc["sx"], 2), _r(sc["sy"], 2)],
                "goal_center": [_r(park_ctrl.goal_center[0], 2), _r(park_ctrl.goal_center[1], 2)],
                "goal_yaw_d": _r(math.degrees(sc["goal_yaw"]), 1),
                "stage_pose": [_r(v, 2) for v in park_ctrl.stage_pose],
                "segments": [[_r(l, 2), _r(k, 3)] for l, k in park_ctrl.segments],
                "seg_idx": int(park_ctrl.seg_idx),
                "rev_break_thr": _r(park_ctrl.rev_break_thr, 4),
                "flat_boost": _r(park_ctrl.flat_boost, 4),
            }

        snap = {
            "meta": {
                "time": ts_str,
                "ep": int(self.ep_idx),
                "frame": int(pedal.frame_idx),
                "reason": reason,
                "sub_scene": st.sub_scene_name or "",
                "used_time": _r(st.used_time, 2),
                "time_limit": _r(st.time_limit, 1),
                "end_point": [_r(ep_pt.x, 2), _r(ep_pt.y, 2), _r(ep_pt.z, 2)] if ep_pt else None,
                "camera_file": f"{stem}_cam.jpg" if cam_copy is not None else None,
                "extra": extra_diag,
            },
            "ego": {
                "x": _r(pg.pos_x, 3),
                "y": _r(pg.pos_y, 3),
                "z": _r(pg.pos_z, 3),
                "ori_x": _r(pg.ori_x, 2),
                "ori_y": _r(pg.ori_y, 2),
                "ori_z": _r(pg.ori_z, 2),
                "yaw_deg": _r(math.degrees(yaw), 2),
                "len": _r(mv.length if mv.length > 1.0 else 4.81, 2),
                "wid": _r(mv.width if mv.width > 1.0 else 2.18, 2),
                "speed": _r(mv.speed, 3),
                "pos_speed": _r(pedal.pos_speed, 3),
                "target_speed": _r(pedal.last_target_speed, 2),
                "gear_fb": _enum_name(mv.gear),
                "gear_cmd": _enum_name(vc.gear),
                "throttle": _r(vc.throttle, 4),
                "brake": _r(vc.brake, 4),
                "steer": _r(vc.steering, 3),
                "raw_acc": _r(pedal.raw_acc, 2),
                "meas_acc": _r(pedal.meas_acc, 2),
                "slope_deg": _r(math.degrees(math.asin(max(-0.99, min(0.99, pedal.slope_sin)))), 2),
                "cte": _r(pedal.last_cte, 3),
                "d_end": _r(pedal.last_d_end, 2),
                "in_high_gear": bool(pedal.in_high_gear),
                "broke_static": bool(pedal.broke_static),
                "calib_done": bool(pedal.break_thr_calibrated),
                "calib_break_thr": _r(pedal.calib_break_thr, 4),
                "scene_thr_scale": _r(pedal.scene_thr_scale, 3),
                "upshift_phase": pedal.upshift_phase,
                "stop_active": bool(pedal.stop_active),
                "parked_lock": bool(pedal.parked_lock),
                "ot_lane_k": int(pedal.ot_lane_k),
                "ot_active": bool(pedal.ot_active),
                "near_tl": bool(self.ctx_near_tl),
                "route_kappa": _r(self.ctx_route_kappa, 4),
                "inter_tag": pedal.last_inter_tag,
                "crs_wait_sec": _r(pedal.crs_wait_sec, 2),
                "tl_str": pedal.last_tl_str,
            },
            "obstacles_near": obs_near,
            "traffic_lights_near": tls_near,
            "trajectory": traj_pts,
            "active_plan": plan_pts,
            "borders_near": [],
            "stop_lines_near": [],
            "parking": park_info,
            "history": history,
        }
        idx_line = {
            "file": f"{stem}.json",
            "cam": snap["meta"]["camera_file"],
            "ep": int(self.ep_idx),
            "f": int(pedal.frame_idx),
            "reason": reason,
            "sub": st.sub_scene_name or "",
            "v": _r(mv.speed, 2),
            "vt": _r(pedal.last_target_speed, 1),
            "thr": _r(vc.throttle, 4),
            "brk": _r(vc.brake, 3),
            "str": _r(vc.steering, 2),
            "ra": _r(pedal.raw_acc, 2),
            "cte": _r(pedal.last_cte, 2),
            "int": pedal.last_inter_tag,
            "n_obs": len(obs_near),
        }
        road_bboxes = list(getattr(pedal, "road_bboxes", []) or [])
        try:
            self._write_q.put_nowait((stem, json_path, snap, idx_line, cam_copy, static_data, road_bboxes, pg.pos_x, pg.pos_y))
            self.saved_count += 1
        except queue.Full:
            pass
        return json_path

    def _write_task(self, stem, json_path, snap, idx_line, cam_copy, static_data, road_bboxes, px, py):
        os.makedirs(self.out_dir, exist_ok=True)
        # 在后台线程内结合道路 AABB 提取周围 24 m 车道线，完全不占用 30 Hz 控制帧
        borders_near = []
        stop_lines_near = []
        if static_data and getattr(static_data, "roads", None):
            seen_seg = set()
            pad = NEAR_BORDER_RADIUS_M + 12.0
            for r_i, r in enumerate(static_data.roads):
                if r_i < len(road_bboxes):
                    x0, x1, y0, y1 = road_bboxes[r_i]
                    if px < x0 - pad or px > x1 + pad or py < y0 - pad or py > y1 + pad:
                        continue
                sl = getattr(r, "stop_line", None) or []
                if len(sl) >= 2:
                    mx = sum(p.x for p in sl) / len(sl)
                    my = sum(p.y for p in sl) / len(sl)
                    if math.hypot(mx - px, my - py) <= 35.0:
                        stop_lines_near.append({
                            "road_id": str(r.id),
                            "pts": [[_r(p.x, 2), _r(p.y, 2)] for p in sl],
                        })
                for lane in r.lanes:
                    for b in (lane.left_border, lane.right_border):
                        bt = _enum_name(b.type)
                        pts = b.path_points
                        for i in range(len(pts) - 1):
                            p1, p2 = pts[i], pts[i + 1]
                            if min(math.hypot(p1.x - px, p1.y - py), math.hypot(p2.x - px, p2.y - py)) <= NEAR_BORDER_RADIUS_M:
                                key = (bt, round(p1.x, 1), round(p1.y, 1), round(p2.x, 1), round(p2.y, 1))
                                if key not in seen_seg:
                                    seen_seg.add(key)
                                    borders_near.append([bt, _r(p1.x, 2), _r(p1.y, 2), _r(p2.x, 2), _r(p2.y, 2)])
        snap["borders_near"] = borders_near
        snap["stop_lines_near"] = stop_lines_near

        if cam_copy is not None and cv2 is not None:
            try:
                ok, buf = cv2.imencode(".jpg", cam_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok:
                    buf.tofile(os.path.join(self.out_dir, f"{stem}_cam.jpg"))
                else:
                    snap["meta"]["camera_file"] = None
                    idx_line["cam"] = None
            except Exception:
                snap["meta"]["camera_file"] = None
                idx_line["cam"] = None

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(snap, f, ensure_ascii=False, separators=(",", ":"))
        with open(os.path.join(self.out_dir, "index.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(idx_line, ensure_ascii=False) + "\n")
        logger.info("[BLACKBOX] %s -> %s (obs=%d, cam=%s)", snap["meta"]["reason"], f"{stem}.json", idx_line["n_obs"], bool(idx_line["cam"]))
        self._prune_old_files()

    def _prune_old_files(self):
        try:
            jsons = sorted(
                (f for f in os.listdir(self.out_dir) if f.endswith(".json")),
                key=lambda fn: os.path.getmtime(os.path.join(self.out_dir, fn)),
            )
            excess = len(jsons) - MAX_SNAPSHOTS
            for fn in jsons[: max(0, excess)]:
                stem = fn[:-5]
                for ext in (".json", "_cam.jpg", "_bev.png"):
                    p = os.path.join(self.out_dir, stem + ext)
                    if os.path.exists(p):
                        os.remove(p)
        except Exception:
            pass


# ==================== 离线俯视图 (BEV) 渲染与文字报告 ====================

def render_bev(json_path: str, out_png: str | None = None, radius_m: float = 32.0) -> str:
    """将黑匣子 JSON 渲染为 840x840 俯视现场图 (车头朝上或世界正北朝上)，精准还原每辆车与每条车道线。"""
    if cv2 is None or np is None:
        raise RuntimeError("需要 opencv-python 和 numpy 才能渲染 BEV 俯视图")
    with open(json_path, encoding="utf-8") as f:
        snap = json.load(f)

    size = 840
    scale = (size * 0.46) / max(radius_m, 8.0)  # px / m
    ego = snap["ego"]
    ex, ey = ego["x"], ego["y"]
    eyaw = math.radians(ego["yaw_deg"])

    def to_px(wx: float, wy: float) -> tuple[int, int]:
        px = int(round(size * 0.5 + (wx - ex) * scale))
        py = int(round(size * 0.5 - (wy - ey) * scale))
        return px, py

    img = np.full((size, size, 3), (28, 30, 34), dtype=np.uint8)

    # 1) 距离参考圆环 (10 m / 20 m / 30 m)
    for rm in (10, 20, 30):
        rad = int(round(rm * scale))
        cv2.circle(img, (size // 2, size // 2), rad, (52, 56, 62), 1)
        cv2.putText(img, f"{rm}m", (size // 2 + rad - 24, size // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 96, 104), 1)

    # 2) 车道边界线与停止线
    border_colors = {
        "MIDDLE_LINE": ((0, 215, 255), 2),
        "SIDE_LINE": ((230, 230, 230), 2),
        "SOLID_LINE": ((0, 140, 255), 2),
        "DASH_LINE": ((110, 115, 125), 1),
    }
    for bt, x1, y1, x2, y2 in snap.get("borders_near", []):
        col, th = border_colors.get(bt, ((100, 100, 100), 1))
        cv2.line(img, to_px(x1, y1), to_px(x2, y2), col, th, cv2.LINE_AA)
    for sl in snap.get("stop_lines_near", []):
        pts = sl.get("pts", [])
        for i in range(len(pts) - 1):
            cv2.line(img, to_px(pts[i][0], pts[i][1]), to_px(pts[i + 1][0], pts[i + 1][1]), (255, 0, 255), 2, cv2.LINE_AA)

    # 3) 规划前瞻路径、实时轨迹与 1.5 s 历史轨迹
    for pts_key, col, th in (
        ("active_plan", (80, 220, 100), 2),
        ("trajectory", (255, 220, 60), 2),
    ):
        pts = snap.get(pts_key, [])
        for i in range(len(pts) - 1):
            cv2.line(img, to_px(pts[i][0], pts[i][1]), to_px(pts[i + 1][0], pts[i + 1][1]), col, th, cv2.LINE_AA)
    hist = snap.get("history", [])
    for i in range(len(hist) - 1):
        cv2.line(img, to_px(hist[i]["x"], hist[i]["y"]), to_px(hist[i + 1]["x"], hist[i + 1]["y"]), (255, 160, 80), 2, cv2.LINE_AA)

    # 4) 周围障碍物 OBB + 估算速度箭头(红) + 协议原始速度箭头(橙)
    for o in snap.get("obstacles_near", []):
        ot = o["type"]
        oy = -math.radians(o["ori_z"])
        hl = max(0.3, 0.5 * (o["len"] if o["len"] > 0.2 else 1.0))
        hw = max(0.3, 0.5 * (o["wid"] if o["wid"] > 0.2 else 1.0))
        poly = np.array([to_px(px, py) for px, py in _obb_corners(o["x"], o["y"], oy, hl, hw)], dtype=np.int32)
        if ot == "PARKING_SLOT":
            cv2.polylines(img, [poly], True, (255, 255, 0), 2, cv2.LINE_AA)
        elif ot in ("PEDESTRIAN", "BICYCLE", "RIDER", "BICYCLE_STATIC"):
            cv2.fillPoly(img, [poly], (0, 210, 255))
        elif ot in ("CAR", "TRUCK", "BUS", "SPECIAL_VEHICLE"):
            cv2.fillPoly(img, [poly], (60, 70, 210))
            cv2.polylines(img, [poly], True, (180, 190, 255), 1, cv2.LINE_AA)
        else:
            cv2.polylines(img, [poly], True, (140, 140, 140), 1, cv2.LINE_AA)
        # 实测速度矢量 (2 s 位移)
        if o["est_spd"] > 0.3:
            cv2.arrowedLine(
                img, to_px(o["x"], o["y"]),
                to_px(o["x"] + o["est_vx"] * 2.0, o["y"] + o["est_vy"] * 2.0),
                (80, 80, 255), 2, tipLength=0.25,
            )
        # 协议原始速度矢量（若明显不同于实测则画亮橙色预警）
        raw_s = math.hypot(o["raw_vx"], o["raw_vy"])
        if raw_s > 0.3 and abs(raw_s - o["est_spd"]) > 0.8:
            rvx = o["raw_vx"] * math.cos(oy) - o["raw_vy"] * math.sin(oy)
            rvy = o["raw_vx"] * math.sin(oy) + o["raw_vy"] * math.cos(oy)
            cv2.arrowedLine(
                img, to_px(o["x"], o["y"]),
                to_px(o["x"] + rvx * 2.0, o["y"] + rvy * 2.0),
                (0, 165, 255), 2, tipLength=0.25,
            )
        p_txt = to_px(o["x"], o["y"])
        if 10 < p_txt[0] < size - 10 and 10 < p_txt[1] < size - 10:
            lbl = f"{ot[:4]} d={o['d_ego']:.0f} v={o['est_spd']:.1f}"
            cv2.putText(img, lbl, (p_txt[0] + 5, p_txt[1] - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (235, 235, 235), 1)

    # 5) 自车 OBB 与车头箭头
    epoly = np.array(
        [to_px(px, py) for px, py in _obb_corners(ex, ey, eyaw, 0.5 * ego["len"], 0.5 * ego["wid"])],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [epoly], (70, 185, 70))
    cv2.polylines(img, [epoly], True, (220, 255, 220), 2, cv2.LINE_AA)
    cv2.arrowedLine(
        img, to_px(ex, ey),
        to_px(ex + 3.2 * math.cos(eyaw), ey + 3.2 * math.sin(eyaw)),
        (255, 255, 255), 2, tipLength=0.3,
    )

    # 6) 顶部 HUD 诊断文字
    meta = snap["meta"]
    hud = [
        f"[{meta['reason']}] ep={meta['ep']} f={meta['frame']} t={meta['used_time']}/{meta['time_limit']}s",
        f"v={ego['speed']:.2f}/{ego['target_speed']:.1f} thr={ego['throttle']:.4f} brk={ego['brake']:.3f} str={ego['steer']:+.2f} gear={ego['gear_fb']}->{ego['gear_cmd']}",
        f"ra={ego['raw_acc']:+.2f} a={ego['meas_acc']:+.2f} cte={ego['cte']:+.2f} slp={ego['slope_deg']:+.1f}d hiG={ego['in_high_gear']} int={ego['inter_tag'] or '-'} tl={ego['tl_str'] or '-'} ot=L{ego['ot_lane_k']}",
    ]
    cv2.rectangle(img, (0, 0), (size, 74), (16, 18, 22), -1)
    for k, line in enumerate(hud):
        cv2.putText(img, line, (10, 20 + k * 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 240, 240), 1, cv2.LINE_AA)

    if out_png is None:
        out_png = json_path[:-5] + "_bev.png" if json_path.endswith(".json") else json_path + "_bev.png"
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("BEV PNG 编码失败")
    buf.tofile(out_png)
    return out_png


def print_summary(json_path: str):
    with open(json_path, encoding="utf-8") as f:
        s = json.load(f)
    m, e = s["meta"], s["ego"]
    print(f"=== BlackBox [{m['reason']}] ep={m['ep']} f={m['frame']} sub='{m['sub_scene']}' t={m['used_time']}/{m['time_limit']}s ===")
    print(
        f"Ego: pos=({e['x']},{e['y']},{e['z']}) yaw={e['yaw_deg']}d v={e['speed']}/{e['target_speed']} "
        f"thr={e['throttle']} brk={e['brake']} str={e['steer']} ra={e['raw_acc']} cte={e['cte']} "
        f"hiG={e['in_high_gear']} broke={e['broke_static']} scale={e['scene_thr_scale']} int={e['inter_tag']} tl={e['tl_str']} ot=L{e['ot_lane_k']}"
    )
    if m.get("extra"):
        print(f"Extra: {m['extra']}")
    if s.get("parking"):
        print(f"Parking: {s['parking']}")
    print(f"Obstacles near ({len(s['obstacles_near'])}):")
    for o in s["obstacles_near"][:8]:
        print(
            f"  - {o['type']:15s} id={o['id']:3d} d={o['d_ego']:5.1f}m lon/lat=({o['lon']:+5.1f},{o['lat']:+5.1f}) "
            f"est_v={o['est_spd']:4.1f} raw_v=({o['raw_vx']:+.1f},{o['raw_vy']:+.1f}) ori={o['ori_z']:.0f}d"
        )


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else None
    if target is None:
        if not os.path.isdir(BLACKBOX_DIR):
            print("尚无黑匣子快照目录:", BLACKBOX_DIR)
            raise SystemExit(0)
        jsons = sorted(
            (os.path.join(BLACKBOX_DIR, f) for f in os.listdir(BLACKBOX_DIR) if f.endswith(".json")),
            key=os.path.getmtime,
        )
        if not jsons:
            print("目录为空，尚无异常快照:", BLACKBOX_DIR)
            raise SystemExit(0)
        target = jsons[-1]
    print_summary(target)
    png_path = render_bev(target)
    print("BEV 俯视图已生成:", png_path)
