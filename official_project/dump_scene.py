"""AIC 仿真赛场景信息一键提取工具（不驱动车辆，采集完成后自动关闭 SmartCar.exe 退出场景）。

用法:
    python dump_scene.py              # 默认循环模式：提取一局 -> 关 SmartCar.exe -> 自动等待下一局 (Ctrl+C 退出)
    python dump_scene.py --once       # 单局模式：提取一局并关闭 SmartCar.exe 后退出
    python dump_scene.py --frames 5   # 指定采集帧数（默认 3 帧，约 0.1s）
    python dump_scene.py --keep-open  # 提取完不关闭 SmartCar.exe
"""

import argparse
import json
import math
import os
import re
import subprocess
import time
from pathlib import Path

# 防止本机代理软件劫持 127.0.0.1:5061 / 5063 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

from metacar import GearMode, SceneAPI, SceneStaticData, SimCarMsg, Vector3, VehicleControl

OUT_DIR = Path(__file__).resolve().parent / "logs" / "scene_dumps"


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|、\s]+', "_", (name or "unknown").strip())
    return cleaned.strip("_") or "unknown"


def close_smartcar() -> None:
    """只关闭 SmartCar.exe 场景进程，保留元动力客户端主界面方便继续点选下一场景。"""
    try:
        subprocess.run(
            ["taskkill", "/F", "/IM", "SmartCar.exe"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except Exception:
        pass


def analyze_polyline(pts: list[Vector3]) -> dict:
    n = len(pts)
    if n == 0:
        return {"count": 0, "length_m": 0.0}
    zs = [p.z for p in pts]
    length = 0.0
    max_up_deg = 0.0
    max_dn_deg = 0.0
    for i in range(1, n):
        dx = pts[i].x - pts[i - 1].x
        dy = pts[i].y - pts[i - 1].y
        dz = pts[i].z - pts[i - 1].z
        ds = math.hypot(dx, dy)
        length += ds
        if ds > 0.3:
            deg = math.degrees(math.atan2(dz, ds))
            if deg > max_up_deg:
                max_up_deg = deg
            if deg < max_dn_deg:
                max_dn_deg = deg

    # 按 >= 2.5m 步长抽样估算最小转弯半径
    sampled = [pts[0]]
    acc = 0.0
    for i in range(1, n):
        acc += math.hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y)
        if acc >= 2.5:
            sampled.append(pts[i])
            acc = 0.0
    min_r = 9999.0
    for i in range(1, len(sampled) - 1):
        a = math.hypot(sampled[i].x - sampled[i - 1].x, sampled[i].y - sampled[i - 1].y)
        b = math.hypot(sampled[i + 1].x - sampled[i].x, sampled[i + 1].y - sampled[i].y)
        c = math.hypot(sampled[i + 1].x - sampled[i - 1].x, sampled[i + 1].y - sampled[i - 1].y)
        cross = abs(
            (sampled[i].x - sampled[i - 1].x) * (sampled[i + 1].y - sampled[i].y)
            - (sampled[i].y - sampled[i - 1].y) * (sampled[i + 1].x - sampled[i].x)
        )
        if cross > 1e-4 and a * b * c > 1e-4:
            r = (a * b * c) / (2.0 * cross)
            if r < min_r:
                min_r = r

    return {
        "count": n,
        "length_m": round(length, 2),
        "z_min": round(min(zs), 3),
        "z_max": round(max(zs), 3),
        "max_uphill_deg": round(max_up_deg, 2),
        "max_downhill_deg": round(max_dn_deg, 2),
        "min_curve_radius_m": round(min_r, 2) if min_r < 9000.0 else None,
        "start": {"x": round(pts[0].x, 2), "y": round(pts[0].y, 2), "z": round(pts[0].z, 2)},
        "end": {"x": round(pts[-1].x, 2), "y": round(pts[-1].y, 2), "z": round(pts[-1].z, 2)},
    }


def find_ego_lane(static_data: SceneStaticData, x: float, y: float) -> dict | None:
    best = None
    best_d = float("inf")
    for road in static_data.roads:
        for lane in road.lanes:
            for pt in lane.path_points:
                d = math.hypot(pt.x - x, pt.y - y)
                if d < best_d:
                    best_d = d
                    best = {
                        "road_id": road.id,
                        "lane_id": lane.id,
                        "dist_to_center_m": round(d, 3),
                        "lane_width_m": round(lane.width, 3),
                        "lane_count_in_road": len(road.lanes),
                        "left_lane_id": lane.left_lane_id,
                        "right_lane_id": lane.right_lane_id,
                        "left_border": lane.left_border.type.name,
                        "right_border": lane.right_border.type.name,
                        "traffic_sign": road.traffic_sign_type.name,
                        "has_stop_line": len(road.stop_line) > 0,
                        "successor_ids": road.successor_ids,
                    }
    return best


def build_analysis(static_data: SceneStaticData, msgs: list[SimCarMsg]) -> dict:
    first_msg = msgs[0]
    last_msg = msgs[-1]
    pg = first_msg.pose_gnss
    mv = first_msg.main_vehicle
    st = first_msg.scene_status
    yaw = -math.radians(pg.ori_z)
    cos_y, sin_y = math.cos(yaw), math.sin(yaw)

    # 道路与车道统计
    lane_widths = sorted({round(l.width, 2) for r in static_data.roads for l in r.lanes})
    border_types = sorted(
        {
            b.type.name
            for r in static_data.roads
            for l in r.lanes
            for b in (l.left_border, l.right_border)
        }
    )
    lanes_per_road = sorted({len(r.lanes) for r in static_data.roads})
    stop_line_roads = [r.id for r in static_data.roads if r.stop_line]

    # 障碍物统计（含自车坐标系 lon/lat 及跨帧位移判断动静）
    obs_list = []
    last_obs_by_idx = last_msg.obstacles
    for idx, obs in enumerate(first_msg.obstacles):
        dx = obs.pos_x - pg.pos_x
        dy = obs.pos_y - pg.pos_y
        lon = dx * cos_y + dy * sin_y
        lat = -dx * sin_y + dy * cos_y
        spd = math.hypot(obs.vel_x, obs.vel_y)
        disp = 0.0
        if idx < len(last_obs_by_idx) and last_obs_by_idx[idx].type == obs.type:
            disp = math.hypot(last_obs_by_idx[idx].pos_x - obs.pos_x, last_obs_by_idx[idx].pos_y - obs.pos_y)
        obs_list.append(
            {
                "id": obs.id,
                "type": obs.type.name,
                "pos": [round(obs.pos_x, 2), round(obs.pos_y, 2), round(obs.pos_z, 2)],
                "ego_lon_lat": [round(lon, 2), round(lat, 2)],
                "speed_mps": round(spd, 2),
                "sample_disp_m": round(disp, 3),
                "size_lwh": [round(obs.length, 2), round(obs.width, 2), round(obs.height, 2)],
                "ori_z": round(obs.ori_z, 1),
                "extra_info": obs.extra_info,
            }
        )
    obs_list.sort(key=lambda item: math.hypot(item["ego_lon_lat"][0], item["ego_lon_lat"][1]))

    # 交通灯统计
    tl_list = []
    for grp in first_msg.traffic_light_groups:
        for tl in grp.traffic_lights:
            tl_list.append(
                {
                    "group_id": grp.id,
                    "road_id": tl.road_id,
                    "pos": [round(tl.position.x, 2), round(tl.position.y, 2)],
                    "left": f"{tl.left_state.name}({tl.left_remaining_time:.1f}s)",
                    "straight": f"{tl.straight_state.name}({tl.straight_remaining_time:.1f}s)",
                    "right": f"{tl.right_state.name}({tl.right_remaining_time:.1f}s)",
                }
            )

    end_pt = st.end_point
    end_info = None
    if end_pt is not None:
        dx_e, dy_e = end_pt.x - pg.pos_x, end_pt.y - pg.pos_y
        end_info = {
            "x": round(end_pt.x, 2),
            "y": round(end_pt.y, 2),
            "z": round(end_pt.z, 2),
            "dist_2d_m": round(math.hypot(dx_e, dy_e), 2),
            "ego_lon_lat": [round(dx_e * cos_y + dy_e * sin_y, 2), round(-dx_e * sin_y + dy_e * cos_y, 2)],
            "dz_m": round(end_pt.z - pg.pos_z, 2),
        }

    vla_summary = None
    if static_data.vla_extension is not None:
        vla = static_data.vla_extension
        vla_summary = {
            "buildings": [
                {"id": b.id, "name": b.name, "pos": [round(b.pos_x, 1), round(b.pos_y, 1)]}
                for b in vla.buildings
            ],
            "regions": [
                {
                    "id": r.id,
                    "type": r.type.name,
                    "pos": [round(r.pos_x, 1), round(r.pos_y, 1)],
                    "size_lw": [round(r.length, 1), round(r.width, 1)],
                }
                for r in vla.regions
            ],
        }

    return {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "frames_sampled": len(msgs),
        "sub_scene_name": st.sub_scene_name,
        "sub_scenes_count": len(static_data.sub_scenes),
        "sub_scene_names": [s.name for s in static_data.sub_scenes],
        "time_limit_s": st.time_limit,
        "end_point": end_info,
        "ego": {
            "pos": [round(pg.pos_x, 3), round(pg.pos_y, 3), round(pg.pos_z, 3)],
            "ori_xyz": [round(pg.ori_x, 2), round(pg.ori_y, 2), round(pg.ori_z, 2)],
            "yaw_deg": round(math.degrees(yaw), 2),
            "speed_mps": round(mv.speed, 3),
            "gear": mv.gear.name,
            "size_lwh": [round(mv.length, 2), round(mv.width, 2), round(mv.height, 2)],
        },
        "ego_start_lane": find_ego_lane(static_data, pg.pos_x, pg.pos_y),
        "route_summary": analyze_polyline(static_data.route),
        "trajectory_summary": analyze_polyline(first_msg.trajectory),
        "roads_summary": {
            "road_count": len(static_data.roads),
            "lanes_per_road": lanes_per_road,
            "lane_widths_m": lane_widths,
            "border_types": border_types,
            "stop_line_road_count": len(stop_line_roads),
        },
        "obstacles": obs_list,
        "traffic_lights": tl_list,
        "cameras": [
            {"id": c.id, "size": [c.image_width, c.image_height], "fov": round(c.fov, 1)}
            for c in first_msg.sensor.ego_rgb_cams
        ],
        "vla": vla_summary,
    }


def format_summary_text(analysis: dict) -> str:
    lines = [
        f"=== 场景快照: {analysis['sub_scene_name']} ===",
        f"采集时间: {analysis['captured_at']} | 采样帧数: {analysis['frames_sampled']} | 限时: {analysis['time_limit_s']}s | 子关卡数: {analysis['sub_scenes_count']}",
        f"自车起点: pos={analysis['ego']['pos']} ori={analysis['ego']['ori_xyz']} yaw={analysis['ego']['yaw_deg']}° 尺寸={analysis['ego']['size_lwh']}",
        f"终点信息: {analysis['end_point']}",
        f"起点车道: {analysis['ego_start_lane']}",
        f"道路汇总: {analysis['roads_summary']}",
        f"全局路线: {analysis['route_summary']}",
        f"实时轨迹: {analysis['trajectory_summary']}",
        f"障碍物数: {len(analysis['obstacles'])} (按距离近->远):",
    ]
    for obs in analysis["obstacles"][:25]:
        lines.append(
            f"  - [{obs['type']:16s}] id={obs['id']} lon/lat={obs['ego_lon_lat']} "
            f"v={obs['speed_mps']}m/s disp={obs['sample_disp_m']}m size={obs['size_lwh']} extra={obs['extra_info']}"
        )
    if len(analysis["obstacles"]) > 25:
        lines.append(f"  ... (共 {len(analysis['obstacles'])} 个，完整列表见 JSON)")
    if analysis["traffic_lights"]:
        lines.append(f"交通灯数: {len(analysis['traffic_lights'])}")
        for tl in analysis["traffic_lights"][:12]:
            lines.append(f"  - road={tl['road_id']} pos={tl['pos']} L={tl['left']} S={tl['straight']} R={tl['right']}")
    if analysis["vla"]:
        lines.append(f"VLA 建筑数={len(analysis['vla']['buildings'])} 区域数={len(analysis['vla']['regions'])}")
    lines.append(f"摄像头: {analysis['cameras']}")
    return "\n".join(lines)


def dump_one_scene(seq_idx: int, sample_frames: int, auto_close: bool) -> bool:
    api = SceneAPI()
    try:
        print(f"\n[提取 #{seq_idx}] 等待客户端启动场景 (127.0.0.1:5061)...", flush=True)
        api.connect()
        static_data = api.get_scene_static_data()
        msgs: list[SimCarMsg] = []

        # 车辆原地保持静止（零油门 + 满刹 + 挂空挡/驻车不移动，不触发车辆起步）
        hold_vc = VehicleControl(throttle=0.0, brake=1.0, steering=0.0, gear=GearMode.DRIVE)
        for sim_car_msg, _ in api.main_loop():
            msgs.append(sim_car_msg)
            api.set_vehicle_control(hold_vc)
            if len(msgs) >= sample_frames:
                break

        if not msgs:
            print(f"[提取 #{seq_idx}] 未收到动态帧，跳过保存。", flush=True)
            return False

        analysis = build_analysis(static_data, msgs)
        scene_name = analysis["sub_scene_name"] or f"scene_{seq_idx}"
        stem = sanitize_filename(scene_name)
        OUT_DIR.mkdir(parents=True, exist_ok=True)

        json_path = OUT_DIR / f"{stem}.json"
        txt_path = OUT_DIR / f"{stem}_summary.txt"

        payload = {
            "analysis": analysis,
            "static_data": static_data.model_dump(mode="json"),
            "first_frame": msgs[0].model_dump(mode="json"),
            "last_frame": msgs[-1].model_dump(mode="json"),
        }
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        summary_txt = format_summary_text(analysis)
        txt_path.write_text(summary_txt + "\n", encoding="utf-8")

        print(summary_txt, flush=True)
        print(f"[已保存] {json_path}", flush=True)
        return True
    finally:
        try:
            api._model_socket.close()
            api._streaming_socket.close()
        except Exception:
            pass
        if auto_close:
            close_smartcar()
            print("[已退出] 已自动关闭 SmartCar.exe 场景窗口（元动力启动器保持打开）。", flush=True)
            time.sleep(0.4)


def main():
    parser = argparse.ArgumentParser(description="提取 AIC 仿真场景静态与动态信息并自动退出场景")
    parser.add_argument("--once", action="store_true", help="提取 1 个场景后退出程序（默认循环等待下一个）")
    parser.add_argument("--frames", type=int, default=3, help="每个场景采样帧数（默认 3 帧）")
    parser.add_argument("--keep-open", action="store_true", help="提取完成后不自动关闭 SmartCar.exe")
    args = parser.parse_args()

    seq = 1
    while True:
        try:
            dump_one_scene(seq, max(1, args.frames), auto_close=not args.keep_open)
            if args.once:
                break
            seq += 1
        except KeyboardInterrupt:
            print("\n已手动停止场景信息提取工具。", flush=True)
            break
        except Exception as e:
            print(f"[提取 #{seq}] 连接中断 ({type(e).__name__}: {e})，准备重新监听...", flush=True)
            if args.once:
                break
            time.sleep(0.4)
            seq += 1


if __name__ == "__main__":
    main()
