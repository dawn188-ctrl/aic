"""VLA 四路相机离线采图工具（手控漫游 + 自动抓拍 + 退出自动打包 vla_images.zip）。

用法:
    双击 run_capture_vla.bat，或在终端运行:
        python capture_vla.py

按键说明（场景运行中）:
    W / ↑       : 轻踩前进（按住 Shift 稍快）
    S / ↓       : 轻踩刹车（R 挡下轻踩倒车）
    A / ←       : 左转
    D / →       : 右转
    F / R / G   : 切换 前进挡(D) / 倒车挡(R) / 驻车挡(P)
    Space       : 立即手动抓拍当前 4 路图像
    Ctrl+C      : 停止采集并自动生成 vla_images.zip（直接拖进 Colab）
"""

import json
import math
import os
import time
import zipfile
from pathlib import Path

# 防止本机代理软件劫持 127.0.0.1:5061 / 5063 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

import cv2
import keyboard
from metacar import GearMode, SceneAPI, VehicleControl

BASE_DIR = Path(__file__).resolve().parent
RAW_DIR = BASE_DIR / "raw_images"
META_PATH = BASE_DIR / "meta.jsonl"
ZIP_PATH = BASE_DIR / "vla_images.zip"

# 自动抓拍触发阈值（兼顾多视角覆盖与去重）
SNAP_DIST_M = 2.2
SNAP_YAW_DEG = 22.0
SNAP_MAX_IDLE_SEC = 4.0
SNAP_MIN_INTERVAL_SEC = 0.65
JPEG_QUALITY = 94

SCENE_TAG_MAP = {
    "文本导航": "textnav",
    "停车区违规": "parkviol",
    "功能区合规": "zonecomp",
}


def scene_to_tag(sub_name: str) -> str:
    for k, v in SCENE_TAG_MAP.items():
        if k in (sub_name or ""):
            return v
    return "vla"


def wrap_deg(deg: float) -> float:
    return (deg + 180.0) % 360.0 - 180.0


def save_jpeg(path: Path, bgr_img) -> bool:
    ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    if not ok:
        return False
    buf.tofile(str(path))
    return True


def pack_zip() -> int:
    imgs = sorted(RAW_DIR.glob("*.jpg"))
    if not imgs:
        print("\n[打包] 暂无采集到的图片，未生成 zip。", flush=True)
        return 0
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in imgs:
            zf.write(p, arcname=f"images/{p.name}")
        if META_PATH.exists():
            zf.write(META_PATH, arcname="meta.jsonl")
    size_mb = ZIP_PATH.stat().st_size / (1024 * 1024)
    print(f"\n[打包完成] 共 {len(imgs)} 张图 ({size_mb:.2f} MB) -> {ZIP_PATH}", flush=True)
    return len(imgs)


def read_manual_control(gear: GearMode, cur_speed: float) -> tuple[VehicleControl, GearMode]:
    if keyboard.is_pressed("f"):
        gear = GearMode.DRIVE
    elif keyboard.is_pressed("r"):
        gear = GearMode.REVERSE
    elif keyboard.is_pressed("g"):
        gear = GearMode.PARKING

    vc = VehicleControl(gear=gear)
    if gear == GearMode.PARKING:
        vc.brake = 1.0
        return vc, gear

    fast = keyboard.is_pressed("shift")
    # 仿真器 1 挡油门增益极高，手控采图保持微油门方便慢速绕车拍清细节
    thr_val = 0.022 if fast else 0.014
    max_spd = 4.2 if fast else 2.6

    up = keyboard.is_pressed("w") or keyboard.is_pressed("up")
    down = keyboard.is_pressed("s") or keyboard.is_pressed("down")
    left = keyboard.is_pressed("a") or keyboard.is_pressed("left")
    right = keyboard.is_pressed("d") or keyboard.is_pressed("right")

    if gear == GearMode.DRIVE:
        if up and cur_speed < max_spd:
            vc.throttle = thr_val
        elif down:
            vc.brake = 0.20
    elif gear == GearMode.REVERSE:
        if down and abs(cur_speed) < max_spd:
            vc.throttle = thr_val
        elif up:
            vc.brake = 0.20

    if left:
        vc.steering = -0.80
    elif right:
        vc.steering = 0.80
    return vc, gear


def capture_episode(ep_idx: int) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    api = SceneAPI()
    saved_groups = 0
    try:
        print(f"\n[采图第 {ep_idx} 局] 等待客户端启动 VLA 场景 (127.0.0.1:5061)...", flush=True)
        api.connect()
        gear = GearMode.DRIVE
        last_snap_pos: tuple[float, float] | None = None
        last_snap_yaw: float | None = None
        last_snap_t = 0.0
        last_space_t = 0.0
        frame_idx = 0
        tag = "vla"
        sub_name = ""

        for msg, cam_frames in api.main_loop():
            frame_idx += 1
            now = time.monotonic()
            pg = msg.pose_gnss
            spd = msg.main_vehicle.speed

            if frame_idx == 1:
                sub_name = msg.scene_status.sub_scene_name or "unknown"
                tag = scene_to_tag(sub_name)
                print(
                    f"[已连接] sub='{sub_name}' (tag={tag}) | 相机数={len(cam_frames)} | "
                    f"W/S/A/D 漫游, F/R/G 换挡, Space 手动拍, 关场景窗口进下一局",
                    flush=True,
                )

            vc, gear = read_manual_control(gear, spd)
            api.set_vehicle_control(vc)

            if not cam_frames:
                continue

            manual_snap = keyboard.is_pressed("space") and (now - last_space_t > 0.6)
            if manual_snap:
                last_space_t = now

            should_snap = False
            reason = ""
            if frame_idx == 2:
                should_snap, reason = True, "spawn"
            elif manual_snap:
                should_snap, reason = True, "manual"
            elif last_snap_pos is not None and (now - last_snap_t) >= SNAP_MIN_INTERVAL_SEC:
                moved = math.hypot(pg.pos_x - last_snap_pos[0], pg.pos_y - last_snap_pos[1])
                turned = abs(wrap_deg(pg.ori_z - (last_snap_yaw or 0.0)))
                if moved >= SNAP_DIST_M:
                    should_snap, reason = True, f"dist={moved:.1f}m"
                elif turned >= SNAP_YAW_DEG:
                    should_snap, reason = True, f"turn={turned:.0f}deg"
                elif abs(spd) > 0.25 and (now - last_snap_t) >= SNAP_MAX_IDLE_SEC:
                    should_snap, reason = True, "timer"

            if should_snap:
                saved_groups += 1
                ts_ms = int(time.time() * 1000)
                cam_files = []
                for cf in cam_frames:
                    fname = f"{tag}_ep{ep_idx:02d}_{saved_groups:04d}_cam{cf.id}.jpg"
                    if save_jpeg(RAW_DIR / fname, cf.frame):
                        cam_files.append(fname)
                record = {
                    "ts_ms": ts_ms,
                    "ep": ep_idx,
                    "group": saved_groups,
                    "sub_scene_name": sub_name,
                    "tag": tag,
                    "reason": reason,
                    "pos": [round(pg.pos_x, 3), round(pg.pos_y, 3), round(pg.pos_z, 3)],
                    "ori_z": round(pg.ori_z, 2),
                    "speed": round(spd, 3),
                    "files": cam_files,
                }
                with META_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                last_snap_pos = (pg.pos_x, pg.pos_y)
                last_snap_yaw = pg.ori_z
                last_snap_t = now
                print(
                    f"  [抓拍 #{saved_groups:03d}] {reason:10s} | +{len(cam_files)}图 | "
                    f"pos=({pg.pos_x:.1f},{pg.pos_y:.1f}) ori_z={pg.ori_z:.0f} gear={gear.name}",
                    flush=True,
                )

        print(f"[第 {ep_idx} 局结束] 本局抓拍 {saved_groups} 组（共 {saved_groups * 4} 张图）。", flush=True)
        return saved_groups
    finally:
        try:
            api._model_socket.close()
            api._streaming_socket.close()
        except Exception:
            pass


def main():
    print("=" * 64, flush=True)
    print("  AIC VLA 四路相机采图工具 (输出目录: vla_train/raw_images)", flush=True)
    print("  操作: W/S/A/D 慢速开, Shift 稍快, F=D挡 R=倒挡 G=P挡, Space=手拍", flush=True)
    print("  全部场景拍完后按 Ctrl+C -> 自动打包 vla_images.zip 上传 Colab", flush=True)
    print("=" * 64, flush=True)
    ep = 1
    try:
        while True:
            try:
                capture_episode(ep)
                ep += 1
            except Exception as e:
                print(f"[第 {ep} 局] 连接断开 ({type(e).__name__})，继续等待下一局...", flush=True)
                time.sleep(0.4)
                ep += 1
    except KeyboardInterrupt:
        print("\n收到停止指令，正在打包图片...", flush=True)
    finally:
        pack_zip()


if __name__ == "__main__":
    main()
