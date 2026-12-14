"""AIC VLA 键盘手操 + 全量探针录制工具（独立脚本，不修改套一/套二任何文件）。

按键操作（支持在 Unity 仿真窗口前台直接控制，无需切回黑框）：
  W / ↑     : 平顺前进（复用 VLAChassis 防超加速度）
  S / ↓     : 平顺刹车；停稳后继续按住自动挂倒挡慢倒
  A / ←     : 左转（松开自动回正）
  D / →     : 右转（松开自动回正）
  Space     : 平顺刹停驻车
  Shift     : 临时提速巡航（最高 4.0 m/s）
  1 / 2 / 3 : 切换巡航目标速度档位（1.5 / 2.6 / 3.8 m/s）
  M         : 打点标记（立即记录当前精确坐标并保存四路相机拼接图）
  Ctrl+C    : 退出工具

探针落盘目录：logs/manual_probe/<时间戳>_<场景名>/
  - static_data.json : 协议静态数据（区域、建筑、相机内外参等）
  - telemetry.jsonl  : 5 Hz 轨迹/控车/协议障碍物/实时视觉检测与读牌流水
  - frames/*.jpg     : 每 1.0 s 及打点/新读牌时的四路相机 2x2 拼接图
  - summary.json     : 整局汇总（车牌聚类坐标、可读距离区间、障碍物统计、全部打点）
"""

import ctypes
import json
import math
import os
from pathlib import Path
import re
import sys
import time

# 防止本机代理劫持 127.0.0.1:5061 / 5063
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

import cv2
import numpy as np

from metacar import GearMode, SceneAPI, VehicleControl

from vla_main import (
    BRAKE_HOLD_FLAT,
    VLAChassis,
    clamp,
    detect_vla_task_kind,
)
from vla_vision import AsyncVisionWorker

OUT_ROOT = Path(__file__).resolve().parent / "logs" / "manual_probe"

# Windows 虚拟键码
VK_SPACE = 0x20
VK_SHIFT = 0x10
VK_LEFT = 0x25
VK_UP = 0x26
VK_RIGHT = 0x27
VK_DOWN = 0x28
VK_1 = 0x31
VK_2 = 0x32
VK_3 = 0x33
VK_A = 0x41
VK_D = 0x44
VK_M = 0x4D
VK_S = 0x53
VK_W = 0x57

SPEED_GEARS = {1: 1.5, 2: 2.6, 3: 3.8}


def _sanitize_name(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|、\s]+', "_", (name or "unknown").strip())
    return cleaned.strip("_") or "unknown"


class WindowsKeyReader:
    """无依赖读取 Windows 实时按键状态（前台在 Unity 画面时同样生效）。"""

    def __init__(self):
        self._user32 = ctypes.windll.user32 if hasattr(ctypes, "windll") else None
        self._prev_edges: dict[int, bool] = {}

    def is_down(self, vk: int) -> bool:
        if self._user32 is None:
            return False
        return bool(self._user32.GetAsyncKeyState(vk) & 0x8000)

    def just_pressed(self, vk: int) -> bool:
        cur = self.is_down(vk)
        prev = self._prev_edges.get(vk, False)
        self._prev_edges[vk] = cur
        return cur and not prev

    def sample(self) -> dict:
        return {
            "fwd": self.is_down(VK_W) or self.is_down(VK_UP),
            "rev": self.is_down(VK_S) or self.is_down(VK_DOWN),
            "left": self.is_down(VK_A) or self.is_down(VK_LEFT),
            "right": self.is_down(VK_D) or self.is_down(VK_RIGHT),
            "brake": self.is_down(VK_SPACE),
            "boost": self.is_down(VK_SHIFT),
            "mark": self.just_pressed(VK_M),
            "spd1": self.just_pressed(VK_1),
            "spd2": self.just_pressed(VK_2),
            "spd3": self.just_pressed(VK_3),
        }


def compute_manual_control(
    msg,
    chassis: VLAChassis,
    keys: dict,
    speed: float,
    dt: float,
    cruise_v: float,
) -> VehicleControl:
    """将键盘意图转为平顺、防超加速度的 MetaCar VehicleControl。"""
    abs_v = abs(speed)
    raw_steer = (-0.92 if keys["left"] else 0.0) + (0.92 if keys["right"] else 0.0)
    max_str = chassis._steer_limit_for_speed(abs_v)
    steer = chassis._slew_steer(clamp(raw_steer, -max_str, max_str), dt, abs_v)

    # 1) 空格急停驻车
    if keys["brake"]:
        if abs_v <= 0.18:
            return chassis.hold_drive(dt, steer_target=raw_steer)
        _, brk = chassis._step_brake_move(abs_v, 0.0, dt)
        return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=steer)

    # 2) 按住 W：切回 D 挡并平顺加速至目标巡航速
    if keys["fwd"] and not keys["rev"]:
        v_tgt = 4.0 if keys["boost"] else cruise_v
        if msg.main_vehicle.gear != GearMode.DRIVE:
            if chassis.still_sec >= 0.20:
                return VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer)
            _, brk = chassis._step_brake_move(abs_v, 0.0, dt)
            return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=steer)
        thr, brk = chassis._step_longitudinal(speed, v_tgt, dt, stop_dist=None, is_rev=False)
        return VehicleControl(gear=GearMode.DRIVE, throttle=thr, brake=brk, steering=steer)

    # 3) 按住 S：前进中先刹停；低速/停稳后自动切 R 挡平滑倒车
    if keys["rev"] and not keys["fwd"]:
        if speed > 0.22 and msg.main_vehicle.gear != GearMode.REVERSE:
            _, brk = chassis._step_brake_move(abs_v, 0.0, dt)
            return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=steer)
        rev_v = 1.8 if keys["boost"] else 1.25
        return chassis.step_reverse(msg, dt, raw_steer, target_v=rev_v, stop_dist=None)

    # 4) 松开油门/刹车：平顺减速直至稳停，避免自由滑行撞车
    if abs_v <= 0.16:
        if msg.main_vehicle.gear != GearMode.DRIVE and chassis.still_sec >= 0.20:
            return VehicleControl(gear=GearMode.DRIVE, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer)
        chassis.throttle = 0.0
        chassis.brake = BRAKE_HOLD_FLAT
        return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=BRAKE_HOLD_FLAT, steering=steer)
    _, brk = chassis._step_brake_move(abs_v, 0.0, dt)
    return VehicleControl(gear=msg.main_vehicle.gear, throttle=0.0, brake=brk, steering=steer)


def save_jpg_unicode(path: Path, img: np.ndarray, quality: int = 82) -> bool:
    """兼容 Windows 中文路径的 JPEG 落盘（规避 cv2.imwrite 静默丢图）。"""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return True


def build_quad_frame(
    cam_imgs: dict[str, np.ndarray],
    hud_lines: list[str],
) -> np.ndarray | None:
    """将四路相机拼为 640x480 2x2 轻量预览图（前/右/左/后）并叠加位姿与读牌信息。"""
    if not cam_imgs:
        return None
    cell_w, cell_h = 320, 240
    labels = [("0", "CAM0 FRONT"), ("1", "CAM1 RIGHT"), ("2", "CAM2 LEFT"), ("3", "CAM3 REAR")]
    cells = []
    for cid, title in labels:
        im = cam_imgs.get(cid)
        if im is None or im.size == 0:
            tile = np.zeros((cell_h, cell_w, 3), dtype=np.uint8)
        else:
            tile = cv2.resize(im, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(tile, (0, 0), (145, 22), (0, 0, 0), -1)
        cv2.putText(tile, title, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(tile)
    quad = np.vstack([np.hstack([cells[0], cells[1]]), np.hstack([cells[2], cells[3]])])
    if hud_lines:
        bar_h = 18 * len(hud_lines) + 8
        cv2.rectangle(quad, (0, quad.shape[0] - bar_h), (quad.shape[1], quad.shape[0]), (0, 0, 0), -1)
        for idx, txt in enumerate(hud_lines):
            y_txt = quad.shape[0] - bar_h + 16 + idx * 18
            cv2.putText(quad, txt, (8, y_txt), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return quad


def _serialize_obstacles(obstacles) -> list[dict]:
    out = []
    for o in (obstacles or []):
        out.append({
            "id": getattr(o, "id", None),
            "type": str(getattr(o, "type", "")),
            "x": round(float(getattr(o, "pos_x", 0.0)), 2),
            "y": round(float(getattr(o, "pos_y", 0.0)), 2),
            "vx": round(float(getattr(o, "vel_x", 0.0) or 0.0), 2),
            "vy": round(float(getattr(o, "vel_y", 0.0) or 0.0), 2),
            "l": round(float(getattr(o, "length", 0.0) or 0.0), 2),
            "w": round(float(getattr(o, "width", 0.0) or 0.0), 2),
        })
    return out


def _aggregate_plates(plate_records: list[dict]) -> dict:
    by_sid: dict[str, dict] = {}
    for rec in plate_records:
        sid = rec["id"]
        b = by_sid.setdefault(
            sid,
            {
                "hits": 0,
                "max_conf": 0.0,
                "max_pw": 0,
                "min_dist_m": 999.0,
                "max_dist_m": 0.0,
                "xs": [],
                "ys": [],
                "cls_counts": {},
                "color_counts": {},
            },
        )
        b["hits"] += 1
        b["max_conf"] = max(b["max_conf"], rec["conf"])
        b["max_pw"] = max(b["max_pw"], rec["pw"])
        b["min_dist_m"] = min(b["min_dist_m"], rec["d"])
        b["max_dist_m"] = max(b["max_dist_m"], rec["d"])
        b["xs"].append(rec["xy"][0])
        b["ys"].append(rec["xy"][1])
        c = rec.get("cls", "vehicle")
        col = rec.get("color", "unknown")
        b["cls_counts"][c] = b["cls_counts"].get(c, 0) + 1
        if col != "unknown":
            b["color_counts"][col] = b["color_counts"].get(col, 0) + 1

    summary = {}
    for sid, b in sorted(by_sid.items()):
        xs, ys = b["xs"], b["ys"]
        summary[sid] = {
            "hits": b["hits"],
            "max_conf": round(b["max_conf"], 3),
            "max_pw": b["max_pw"],
            "dist_range_m": [round(b["min_dist_m"], 2), round(b["max_dist_m"], 2)],
            "mean_xy": [round(sum(xs) / len(xs), 2), round(sum(ys) / len(ys), 2)],
            "spread_m": round(math.hypot(max(xs) - min(xs), max(ys) - min(ys)), 2),
            "cls_counts": b["cls_counts"],
            "color_counts": b["color_counts"],
        }
    return summary


def run_manual_episode(ep_idx: int, vision: AsyncVisionWorker, key_reader: WindowsKeyReader):
    api = SceneAPI()
    chassis = VLAChassis()
    out_dir: Path | None = None
    tel_fp = None

    speed_level = 2
    cruise_v = SPEED_GEARS[speed_level]
    frame_idx = 0
    max_v = 0.0
    total_dist = 0.0
    prev_xy: tuple[float, float] | None = None
    last_tel_t = -1.0
    last_frame_t = -1.0
    last_hud_t = -1.0
    last_vis_t = -1.0
    last_sign_t = -1.0
    last_det_items: list[dict] = []
    last_sign_lines: list[str] = []
    all_plate_records: list[dict] = []
    seen_sids: set[str] = set()
    marks: list[dict] = []
    obs_types_seen: dict[str, int] = {}
    sub_name = "unknown"
    kind = "unknown"
    last_t = 0.0
    xs_traj: list[float] = []
    ys_traj: list[float] = []

    try:
        print(f"\n[手操探针 第 {ep_idx} 局] 等待连接仿真器 (127.0.0.1:5061)...", flush=True)
        api.connect()
        vision.reset_episode()
        static_data = api.get_scene_static_data()
        kind = detect_vla_task_kind(static_data)

        for msg, cam_frames in api.main_loop():
            frame_idx += 1
            x, y, yaw, speed, dt, now_t = chassis.update_kinematics(msg)
            last_t = now_t
            max_v = max(max_v, abs(speed))
            xs_traj.append(x)
            ys_traj.append(y)
            if prev_xy is not None:
                step_d = math.hypot(x - prev_xy[0], y - prev_xy[1])
                if step_d < 3.0:
                    total_dist += step_d
            prev_xy = (x, y)

            cam_imgs = {cf.id: cf.frame for cf in (cam_frames or [])}
            cam_infos = {c.id: c for c in (msg.sensor.ego_rgb_cams or [])}

            if frame_idx == 1:
                sub_name = msg.scene_status.sub_scene_name or kind
                ts_tag = time.strftime("%Y%m%d_%H%M%S")
                out_dir = OUT_ROOT / f"{ts_tag}_{_sanitize_name(sub_name)}"
                (out_dir / "frames").mkdir(parents=True, exist_ok=True)
                static_dump = {
                    "kind": kind,
                    "sub_scene_name": sub_name,
                    "time_limit": float(msg.scene_status.time_limit),
                    "spawn": {"x": round(x, 3), "y": round(y, 3), "z": round(float(msg.pose_gnss.pos_z), 3), "ori_z": round(float(msg.pose_gnss.ori_z), 2)},
                    "cameras": [c.model_dump(mode="json", by_alias=True) for c in (msg.sensor.ego_rgb_cams or [])],
                    "static_data": static_data.model_dump(mode="json", by_alias=True),
                }
                (out_dir / "static_data.json").write_text(
                    json.dumps(static_dump, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                tel_fp = (out_dir / "telemetry.jsonl").open("w", encoding="utf-8")
                print(
                    f"[已连接] 场景='{sub_name}' ({kind}) 出生=({x:.1f},{y:.1f}) 限时={msg.scene_status.time_limit:.0f}s\n"
                    f"  探针目录: {out_dir}\n"
                    f"  按键: W/S前倒 | A/D转向 | Space停 | Shift提速 | 1/2/3速度档({cruise_v}m/s) | M打点截四摄",
                    flush=True,
                )

            # 键盘采样与速度档位切换
            keys = key_reader.sample()
            for lvl, kname in ((1, "spd1"), (2, "spd2"), (3, "spd3")):
                if keys[kname]:
                    speed_level = lvl
                    cruise_v = SPEED_GEARS[lvl]
                    print(f"\n[速度档] 切换至 {lvl} 档 ({cruise_v:.1f} m/s)", flush=True)

            # 严守 vla_extension=None，防止探索中途提前触发任务 2/3 提交结算
            vc = compute_manual_control(msg, chassis, keys, speed, dt, cruise_v)
            api.set_vehicle_control(vc, vla_extension=None)

            # 异步视觉探针（后台跑检测 + OCR，零阻塞操控帧率）
            new_plates: list[dict] = []
            if vision.ready:
                snap = vision.pop_patrol()
                if snap is not None:
                    last_det_items = [
                        {
                            "cam": it.cam_id,
                            "cls": it.cls_name,
                            "conf": round(it.conf, 2),
                            "xy": [round(it.world_xy[0], 2), round(it.world_xy[1], 2)],
                            "d": round(it.dist_m, 2),
                            "color": it.body_color,
                        }
                        for it in snap.items
                    ]
                for h in vision.pop_plate_hits():
                    rec = {
                        "t": round(now_t, 2),
                        "id": h.sticker_id,
                        "conf": round(h.conf, 3),
                        "pw": int(h.plate_w),
                        "xy": [round(h.world_xy[0], 2), round(h.world_xy[1], 2)],
                        "d": round(math.hypot(h.world_xy[0] - h.ego_x, h.world_xy[1] - h.ego_y), 2),
                        "cls": h.cls_name,
                        "color": h.body_color,
                    }
                    new_plates.append(rec)
                    all_plate_records.append(rec)
                sign_res = vision.pop_sign()
                if sign_res is not None and sign_res.lines:
                    last_sign_lines = list(sign_res.lines)

                if cam_imgs and (now_t - last_vis_t) >= 0.16:
                    if vision.submit_patrol(cam_imgs, cam_infos, x, y, yaw, skip_world_pts=[]):
                        last_vis_t = now_t
                if kind == "function_zone" and "0" in cam_imgs and (now_t - last_sign_t) >= 0.60:
                    if vision.submit_sign(cam_imgs["0"]):
                        last_sign_t = now_t

            obs_list = _serialize_obstacles(msg.obstacles)
            for ob in obs_list:
                obs_types_seen[ob["type"]] = obs_types_seen.get(ob["type"], 0) + 1

            # 判定是否写入探针行与四摄拼图
            new_sid_flag = any(p["id"] not in seen_sids for p in new_plates)
            for p in new_plates:
                if p["id"] not in seen_sids:
                    seen_sids.add(p["id"])
                    print(
                        f"\n[新读牌] t={now_t:5.1f}s id={p['id']} conf={p['conf']:.2f} pw={p['pw']} "
                        f"d={p['d']:.1f}m pos={p['xy']} cls={p['cls']} color={p['color']}",
                        flush=True,
                    )

            event = None
            if keys["mark"]:
                event = "mark"
                mk = {
                    "idx": len(marks) + 1,
                    "t": round(now_t, 2),
                    "x": round(x, 2),
                    "y": round(y, 2),
                    "yaw_deg": round(math.degrees(yaw), 1),
                    "v": round(speed, 2),
                    "plates_so_far": sorted(seen_sids),
                }
                marks.append(mk)
                print(
                    f"\n[打点 #{mk['idx']}] t={mk['t']:.1f}s pos=({mk['x']:.2f},{mk['y']:.2f}) yaw={mk['yaw_deg']:.1f}°",
                    flush=True,
                )
            elif abs(chassis.raw_acc) >= 3.5:
                event = "peak_acc"
            elif new_plates:
                event = "plate"
            elif now_t - last_tel_t >= 0.20 or frame_idx <= 2:
                event = "tick"

            if event is not None and tel_fp is not None:
                last_tel_t = now_t
                row = {
                    "event": event,
                    "t": round(now_t, 3),
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(float(msg.pose_gnss.pos_z), 3),
                    "ori_z": round(float(msg.pose_gnss.ori_z), 2),
                    "yaw_deg": round(math.degrees(yaw), 2),
                    "v": round(speed, 3),
                    "gear": vc.gear.name[0],
                    "raw_a": round(chassis.raw_acc, 2),
                    "thr": round(vc.throttle, 4),
                    "brk": round(vc.brake, 3),
                    "str": round(vc.steering, 3),
                    "obstacles": obs_list,
                    "det": last_det_items,
                    "plates": new_plates,
                }
                if last_sign_lines and event in ("mark", "tick"):
                    row["sign"] = last_sign_lines
                tel_fp.write(json.dumps(row, ensure_ascii=False) + "\n")
                if event == "mark":
                    tel_fp.flush()

            # 每 1.0 s 或打点/新牌保存四路 2x2 拼接图
            if out_dir is not None and cam_imgs and (event == "mark" or new_sid_flag or (now_t - last_frame_t) >= 1.0):
                last_frame_t = now_t
                tag = f"mark{len(marks):02d}_" if event == "mark" else ("new_" if new_sid_flag else "")
                hud = [
                    f"t={now_t:5.1f}s pos=({x:6.2f},{y:6.2f}) yaw={math.degrees(yaw):+6.1f} v={speed:4.2f} g={vc.gear.name[0]} obs={len(obs_list)}",
                    f"plates={','.join(sorted(seen_sids)) or 'none'} det={len(last_det_items)}",
                ]
                quad = build_quad_frame(cam_imgs, hud)
                if quad is not None:
                    fname = out_dir / "frames" / f"{tag}t{int(round(now_t * 1000)):06d}.jpg"
                    save_jpg_unicode(fname, quad, quality=82)

            if now_t - last_hud_t >= 0.40:
                last_hud_t = now_t
                print(
                    f"\rt={now_t:5.1f}s pos=({x:6.2f},{y:6.2f}) yaw={math.degrees(yaw):+6.1f}° "
                    f"v={speed:+5.2f} g={vc.gear.name[0]} str={vc.steering:+.2f} "
                    f"obs={len(obs_list)} det={len(last_det_items)} 牌={sorted(seen_sids)}   ",
                    end="",
                    flush=True,
                )

    finally:
        if tel_fp is not None:
            tel_fp.close()
        if out_dir is not None:
            plate_summary = _aggregate_plates(all_plate_records)
            summary = {
                "kind": kind,
                "sub_scene_name": sub_name,
                "frames": frame_idx,
                "duration_s": round(last_t, 2),
                "total_dist_m": round(total_dist, 2),
                "max_v": round(max_v, 2),
                "peak_raw_a": round(chassis.peak_raw_acc, 2),
                "traj_bbox": {
                    "x": [round(min(xs_traj), 2), round(max(xs_traj), 2)] if xs_traj else [],
                    "y": [round(min(ys_traj), 2), round(max(ys_traj), 2)] if ys_traj else [],
                },
                "protocol_obstacle_types": obs_types_seen,
                "sign_lines": last_sign_lines,
                "plates": plate_summary,
                "marks": marks,
            }
            (out_dir / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"\n\n[手操探针 第 {ep_idx} 局结束] 时长={last_t:.1f}s 里程={total_dist:.1f}m 极速={max_v:.2f}m/s")
            print(f"  探针汇总已保存: {out_dir / 'summary.json'}")
            print(f"  协议障碍物类型计数: {obs_types_seen}")
            print(f"  识别到车牌汇总 ({len(plate_summary)} 个):")
            for sid, info in plate_summary.items():
                print(
                    f"    - {sid}: hits={info['hits']} max_conf={info['max_conf']:.2f} pw={info['max_pw']} "
                    f"dist={info['dist_range_m']}m mean_xy={info['mean_xy']} spread={info['spread_m']}m "
                    f"cls={info['cls_counts']} color={info['color_counts']}",
                    flush=True,
                )
        for sock in (getattr(api, "_model_socket", None), getattr(api, "_streaming_socket", None)):
            try:
                if sock is not None:
                    sock.close()
            except Exception:
                pass


def _run_self_test():
    """离线自检：验证键盘控制映射、四摄拼图与车牌汇总逻辑。"""
    import types

    ch = VLAChassis()
    ch.broke_static = True
    ch.scene_thr_scale = 0.64
    msg_d = types.SimpleNamespace(main_vehicle=types.SimpleNamespace(speed=1.0, gear=GearMode.DRIVE))
    k_base = {k: False for k in ("fwd", "rev", "left", "right", "brake", "boost", "mark", "spd1", "spd2", "spd3")}

    # W + A -> 前进且左转 (steering < 0)
    k_wa = dict(k_base, fwd=True, left=True)
    vc_wa = compute_manual_control(msg_d, ch, k_wa, 1.0, 0.067, 2.6)
    assert vc_wa.gear == GearMode.DRIVE and vc_wa.throttle > 0.0 and vc_wa.steering < 0.0, vc_wa

    # S 在静止时切倒挡
    ch_r = VLAChassis()
    ch_r.still_sec = 0.30
    msg_stop = types.SimpleNamespace(main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.DRIVE))
    vc_r = compute_manual_control(msg_stop, ch_r, dict(k_base, rev=True), 0.0, 0.067, 2.6)
    assert vc_r.gear == GearMode.REVERSE, vc_r

    # 四摄拼图、中文路径写图与车牌聚类汇总
    import tempfile
    dummy = {str(i): np.full((120, 160, 3), 50 * (i + 1), dtype=np.uint8) for i in range(4)}
    quad = build_quad_frame(dummy, ["t=1.0s pos=(0,0)"])
    assert quad is not None and quad.shape == (480, 640, 3)
    with tempfile.TemporaryDirectory() as td:
        cn_jpg = Path(td) / "停车区违规检测任务（二）" / "frames" / "测试帧.jpg"
        assert save_jpg_unicode(cn_jpg, quad) and cn_jpg.exists() and cn_jpg.stat().st_size > 1000
        dec = cv2.imdecode(np.frombuffer(cn_jpg.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        assert dec is not None and dec.shape == quad.shape
    agg = _aggregate_plates([
        {"id": "B-01", "conf": 0.96, "pw": 52, "xy": [20.0, 21.0], "d": 7.5, "cls": "vehicle", "color": "red"},
        {"id": "B-01", "conf": 0.92, "pw": 44, "xy": [20.6, 21.4], "d": 9.2, "cls": "vehicle", "color": "red"},
    ])
    assert agg["B-01"]["hits"] == 2 and agg["B-01"]["dist_range_m"] == [7.5, 9.2], agg
    print("MANUAL_PROBE_SELF_TEST_OK")


def main():
    if "--self-test" in sys.argv:
        _run_self_test()
        return

    print("=" * 66, flush=True)
    print("  AIC VLA 键盘手操 + 全量探针工具 (绝不提前触发提交结算)", flush=True)
    print("  后台正在加载视觉识别探针 (vla_det.onnx + RapidOCR)...", flush=True)
    print("=" * 66, flush=True)
    vision = AsyncVisionWorker()
    key_reader = WindowsKeyReader()
    ep = 1
    try:
        while True:
            try:
                run_manual_episode(ep, vision, key_reader)
            except Exception as exc:
                print(f"\n[手操探针 第 {ep} 局断开] {type(exc).__name__}: {exc}", flush=True)
                time.sleep(0.5)
            ep += 1
    except KeyboardInterrupt:
        print("\n[手操探针] 用户中断退出。", flush=True)
    finally:
        vision.stop()


if __name__ == "__main__":
    main()
