"""AIC 厂仓物流多车协同场景信息只读探针（支持连续提取 v1/v2/v3 三个场景并生成对比汇总）。

特性：
  - 严格只读：绝不发送车辆控制或任务交互指令，仅采集静态地图、任务定义、任务状态、车辆状态、
    各车局部观测（含可见任务对象/动态障碍物/限速牌）、事件与通信帧率。
  - 保留原始协议字段：在调用官方 metacar_multiagent.ScenarioTaskAPI 校验的同时，记录原始 JSON
    响应中的 map_path 与额外未建模字段（避免被 Pydantic extra="ignore" 丢弃）。
  - 双连接模式：默认 connect 模式（场景监听 9100）；加 --listen 切为主动连接监听模式（SDK 0.1.2）。
  - 防重复覆盖：按 scenario_id/name + seed + 时间戳独立归档，并自动生成跨场景对比表。

用法：
  E:\\AIC\\.venv310\\python.exe -B dump_logistics.py               # 默认 connect 循环模式（依次启动 3 个场景）
  E:\\AIC\\.venv310\\python.exe -B dump_logistics.py --listen      # 监听模式（新版主动连接场景包）
  E:\\AIC\\.venv310\\python.exe -B dump_logistics.py --once        # 仅采集 1 局后退出
  E:\\AIC\\.venv310\\python.exe -B dump_logistics.py --max-scenes 3
  E:\\AIC\\.venv310\\python.exe -B dump_logistics.py --self-test   # 离线自测（Mock 协议校验 connect + listen）
"""

from __future__ import annotations

import argparse
from collections import Counter
import errno
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping

# 防止本机代理劫持 127.0.0.1:9100 本地环回通信
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_k, None)

try:
    from metacar import (
        DrivingType,
        GearMode,
        LineType,
        ObstacleInfo,
        ObstacleType,
        RoadInfo,
        TrafficSignType,
        Vector2,
        Vector3,
    )
    from metacar_multiagent import (
        MultiVehicleSceneStaticData,
        ScenarioAPIError,
        ScenarioCommandError,
        ScenarioConnectionError,
        ScenarioEvent,
        ScenarioObservation,
        ScenarioObservedTaskObject,
        ScenarioProtocolError,
        ScenarioSharedTaskObject,
        ScenarioTaskAPI,
        ScenarioTaskDefinition,
        ScenarioTaskObjective,
        ScenarioTaskState,
        ScenarioVehicleInfo,
        ScenarioVehicleState,
        StaticObjectInfo,
    )
except ImportError as _imp_err:
    sys.stderr.write(
        f"[错误] 缺少多车依赖 ({_imp_err})。\n"
        "请使用已安装 metacar-multiagent==0.1.2 的解释器运行，例如：\n"
        "  双击 run_dump_logistics.bat\n"
        "  或执行: ..\\.venv310\\python.exe -B dump_logistics.py\n"
    )
    sys.exit(2)


DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "logs" / "logistics_dumps"


class CapturingScenarioTaskAPI(ScenarioTaskAPI):
    """继承官方 ScenarioTaskAPI，额外保留每次 RPC 的原始 JSON 响应。"""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.last_raw_response: dict[str, Any] | None = None

    def new_channel(self) -> "CapturingScenarioTaskAPI":
        if not self.listen or self._listener_owner is not None:
            raise ValueError("需要监听模式的主连接")
        channel = CapturingScenarioTaskAPI(
            self.host,
            self.port,
            self.timeout,
            listen=True,
            listen_timeout=self.listen_timeout,
        )
        channel._listener_owner = self
        return channel

    def _request(self, command: Mapping[str, Any]) -> dict[str, Any]:
        self.last_raw_response = None
        resp = super()._request(command)
        self.last_raw_response = resp
        return resp


def sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|、\s]+', "_", (name or "unknown").strip())
    return cleaned.strip("_") or "unknown"


def wrap_deg(angle_deg: float) -> float:
    return ((angle_deg + 180.0) % 360.0) - 180.0


def dump_model(obj: Any) -> Any:
    if obj is None:
        return None
    if hasattr(obj, "model_dump"):
        return obj.model_dump(mode="json")
    if isinstance(obj, list):
        return [dump_model(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): dump_model(v) for k, v in obj.items()}
    return obj


def _known_keys(model_cls: type) -> set[str]:
    keys: set[str] = set()
    for name, field in getattr(model_cls, "model_fields", {}).items():
        keys.add(name)
        if getattr(field, "alias", None):
            keys.add(field.alias)
    return keys


def _preview_val(val: Any, limit: int = 120) -> Any:
    text = json.dumps(val, ensure_ascii=False) if isinstance(val, (dict, list)) else repr(val)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _collect_dict_extras(
    raw: Any,
    known: set[str],
    prefix: str,
    out: dict[str, Any],
) -> None:
    if not isinstance(raw, Mapping):
        return
    for k, v in raw.items():
        if k not in known:
            key = f"{prefix}.{k}" if prefix else str(k)
            if key not in out:
                out[key] = _preview_val(v)


def _collect_list_extras(
    items: Any,
    known: set[str],
    prefix: str,
    out: dict[str, Any],
) -> None:
    if not isinstance(items, list):
        return
    for item in items:
        _collect_dict_extras(item, known, prefix, out)


def discover_extra_keys(raw_map: Mapping[str, Any]) -> dict[str, Any]:
    """发现 Player 返回中超出 SDK 0.1.2 公开模型的附加字段（防止 extra='ignore' 静默丢失）。"""
    extras: dict[str, Any] = {}

    if isinstance(raw_map.get("handshake_task"), Mapping):
        _collect_dict_extras(raw_map["handshake_task"], _known_keys(ScenarioTaskDefinition), "handshake.task", extras)

    static_resp = raw_map.get("scene_static_data")
    if isinstance(static_resp, Mapping):
        _collect_dict_extras(static_resp, {"ok", "message", "scene_static_data", "map_path"}, "scene_static.resp", extras)
        sd = static_resp.get("scene_static_data")
        _collect_dict_extras(
            sd,
            _known_keys(MultiVehicleSceneStaticData) | {"map_path", "roads_omitted_count"},
            "scene_static",
            extras,
        )
        if isinstance(sd, Mapping):
            _collect_list_extras(sd.get("vehicles"), _known_keys(ScenarioVehicleInfo), "scene_static.vehicles[]", extras)
            _collect_list_extras(sd.get("static_objects"), _known_keys(StaticObjectInfo), "scene_static.static_objects[]", extras)

    task_resp = raw_map.get("task")
    if isinstance(task_resp, Mapping):
        _collect_dict_extras(task_resp, {"ok", "message", "task"}, "task.resp", extras)
        tk = task_resp.get("task")
        _collect_dict_extras(tk, _known_keys(ScenarioTaskDefinition), "task", extras)
        if isinstance(tk, Mapping):
            _collect_list_extras(tk.get("objectives"), _known_keys(ScenarioTaskObjective), "task.objectives[]", extras)
            _collect_list_extras(tk.get("shared_task_objects"), _known_keys(ScenarioSharedTaskObject), "task.shared_task_objects[]", extras)

    for tag in ("task_state_t0", "task_state_t1"):
        ts_resp = raw_map.get(tag)
        if isinstance(ts_resp, Mapping):
            _collect_dict_extras(ts_resp, {"ok", "message", "task_state"}, f"{tag}.resp", extras)
            ts = ts_resp.get("task_state")
            _collect_dict_extras(ts, _known_keys(ScenarioTaskState), tag, extras)
            if isinstance(ts, Mapping):
                _collect_list_extras(ts.get("shared_task_objects"), _known_keys(ScenarioSharedTaskObject), f"{tag}.shared_task_objects[]", extras)

    vs_resp = raw_map.get("vehicle_states_t0")
    if isinstance(vs_resp, Mapping):
        _collect_dict_extras(vs_resp, {"ok", "message", "vehicle_states"}, "vehicle_states.resp", extras)
        known_vs = {"vehicle_id", "state", "position", "orientation", "velocity", "speed_mps", "vehicle_control"}
        _collect_list_extras(vs_resp.get("vehicle_states"), known_vs, "vehicle_states[]", extras)

    obs_raw_map = raw_map.get("observations_t0")
    if isinstance(obs_raw_map, Mapping):
        known_obs = _known_keys(ScenarioObservation)
        known_vis = _known_keys(ScenarioObservedTaskObject)
        known_ob = _known_keys(ObstacleInfo)
        for obs_resp in obs_raw_map.values():
            if not isinstance(obs_resp, Mapping):
                continue
            _collect_dict_extras(obs_resp, {"ok", "message", "observation"}, "observation.resp", extras)
            ob = obs_resp.get("observation")
            _collect_dict_extras(ob, known_obs, "observation", extras)
            if isinstance(ob, Mapping):
                _collect_list_extras(ob.get("visible_objects"), known_vis, "observation.visible_objects[]", extras)
                _collect_list_extras(ob.get("obstacles"), known_ob, "observation.obstacles[]", extras)

    ev_resp = raw_map.get("events")
    if isinstance(ev_resp, Mapping):
        _collect_dict_extras(ev_resp, {"ok", "message", "events"}, "events.resp", extras)
        _collect_list_extras(ev_resp.get("events"), _known_keys(ScenarioEvent), "events[]", extras)

    return extras


def _safe_call(
    api: CapturingScenarioTaskAPI,
    label: str,
    fn: Callable[[], Any],
    errors: dict[str, str],
) -> tuple[Any, dict[str, Any] | None]:
    """调用单个只读 RPC；若 SDK 校验或命令拒绝，仍保留已收到的原始 JSON 响应。"""
    try:
        val = fn()
        return val, api.last_raw_response
    except ScenarioConnectionError:
        raise
    except (ScenarioProtocolError, ScenarioCommandError, ValueError, TypeError) as exc:
        errors[label] = f"{type(exc).__name__}: {exc}"
        return None, api.last_raw_response


def _strip_inline_roads(raw_static_resp: dict[str, Any] | None) -> dict[str, Any] | None:
    """避免 JSON 文件把庞大的 roads 数组在 static_data 与 raw_extras 中各存一份。"""
    if not isinstance(raw_static_resp, dict):
        return None
    out = dict(raw_static_resp)
    sd = out.get("scene_static_data")
    if isinstance(sd, dict) and "roads" in sd:
        sd_copy = dict(sd)
        roads_val = sd_copy.pop("roads")
        sd_copy["roads_omitted_count"] = len(roads_val) if isinstance(roads_val, list) else -1
        out["scene_static_data"] = sd_copy
    return out


def _pt_xy(pt: Any) -> tuple[float, float]:
    if hasattr(pt, "x") and hasattr(pt, "y"):
        return float(pt.x), float(pt.y)
    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
        return float(pt[0]), float(pt[1])
    if isinstance(pt, Mapping):
        return float(pt.get("x", 0.0)), float(pt.get("y", 0.0))
    return 0.0, 0.0


def _vec3_list(v: Any) -> list[float] | None:
    if v is None:
        return None
    return [round(float(v.x), 3), round(float(v.y), 3), round(float(v.z), 3)]


def _polyline_length(pts: list[Any]) -> float:
    if len(pts) < 2:
        return 0.0
    total = 0.0
    px, py = _pt_xy(pts[0])
    for pt in pts[1:]:
        x, y = _pt_xy(pt)
        total += math.hypot(x - px, y - py)
        px, py = x, y
    return total


def find_nearest_lane(roads: list[RoadInfo], x: float, y: float) -> dict[str, Any] | None:
    best: dict[str, Any] | None = None
    best_d = float("inf")
    for road in roads:
        for lane in road.lanes:
            for pt in lane.path_points:
                px, py = _pt_xy(pt)
                d = math.hypot(px - x, py - y)
                if d < best_d:
                    best_d = d
                    best = {
                        "road_id": road.id,
                        "lane_id": lane.id,
                        "dist_m": round(d, 3),
                        "lane_width_m": round(lane.width, 3),
                        "lane_count": len(road.lanes),
                        "left_border": lane.left_border.type.name,
                        "right_border": lane.right_border.type.name,
                        "left_lane_id": lane.left_lane_id,
                        "right_lane_id": lane.right_lane_id,
                        "driving_type": road.driving_type.name,
                        "traffic_sign": road.traffic_sign_type.name,
                        "successor_ids": list(road.successor_ids),
                    }
    return best


def analyze_roads(roads: list[RoadInfo]) -> dict[str, Any]:
    if not roads:
        return {"road_count": 0, "lane_count": 0, "roads": []}
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    lane_widths: set[float] = set()
    border_types: set[str] = set()
    driving_types: set[str] = set()
    traffic_signs: set[str] = set()
    stop_line_roads: list[str] = []
    junction_roads: list[str] = []
    dead_end_roads: list[str] = []
    road_items: list[dict[str, Any]] = []
    total_lanes = 0
    total_len = 0.0

    for r in roads:
        driving_types.add(r.driving_type.name)
        traffic_signs.add(r.traffic_sign_type.name)
        if r.stop_line:
            stop_line_roads.append(r.id)
        if len(r.predecessor_ids) > 1 or len(r.successor_ids) > 1:
            junction_roads.append(r.id)
        if len(r.predecessor_ids) == 0 or len(r.successor_ids) == 0:
            dead_end_roads.append(r.id)

        xs.extend([r.begin_pos.x, r.end_pos.x])
        ys.extend([r.begin_pos.y, r.end_pos.y])
        zs.extend([r.begin_pos.z, r.end_pos.z])

        r_widths: list[float] = []
        r_len = 0.0
        for ln in r.lanes:
            total_lanes += 1
            w = round(ln.width, 2)
            lane_widths.add(w)
            r_widths.append(w)
            border_types.add(ln.left_border.type.name)
            border_types.add(ln.right_border.type.name)
            r_len = max(r_len, _polyline_length(ln.path_points))
            for pt in ln.path_points:
                px, py = _pt_xy(pt)
                xs.append(px)
                ys.append(py)
        if r_len <= 0.0:
            r_len = math.hypot(r.end_pos.x - r.begin_pos.x, r.end_pos.y - r.begin_pos.y)
        total_len += r_len
        road_items.append(
            {
                "id": r.id,
                "lane_count": len(r.lanes),
                "lane_ids": [ln.id for ln in r.lanes],
                "lane_widths_m": sorted(set(r_widths)),
                "length_m": round(r_len, 2),
                "begin": _vec3_list(r.begin_pos),
                "end": _vec3_list(r.end_pos),
                "preds": list(r.predecessor_ids),
                "succs": list(r.successor_ids),
                "driving_type": r.driving_type.name,
                "traffic_sign": r.traffic_sign_type.name,
                "has_stop_line": bool(r.stop_line),
            }
        )

    return {
        "road_count": len(roads),
        "lane_count": total_lanes,
        "total_length_m": round(total_len, 2),
        "bbox": {
            "x": [round(min(xs), 2), round(max(xs), 2)],
            "y": [round(min(ys), 2), round(max(ys), 2)],
            "z": [round(min(zs), 2), round(max(zs), 2)],
        },
        "lane_widths_m": sorted(lane_widths),
        "border_types": sorted(border_types),
        "driving_types": sorted(driving_types),
        "traffic_signs": sorted(traffic_signs),
        "stop_line_roads": stop_line_roads,
        "junction_roads": junction_roads,
        "dead_end_roads": dead_end_roads,
        "roads": road_items,
    }


def analyze_static_objects(static_objects: list[StaticObjectInfo]) -> dict[str, Any]:
    by_cat: dict[str, list[StaticObjectInfo]] = {}
    for obj in static_objects:
        by_cat.setdefault(obj.category or "uncategorized", []).append(obj)

    cat_summary: dict[str, Any] = {}
    for cat, items in sorted(by_cat.items()):
        xs = [o.position.x for o in items]
        ys = [o.position.y for o in items]
        cat_summary[cat] = {
            "count": len(items),
            "length_range_m": [round(min(o.length_m for o in items), 2), round(max(o.length_m for o in items), 2)],
            "width_range_m": [round(min(o.width_m for o in items), 2), round(max(o.width_m for o in items), 2)],
            "bbox_xy": [[round(min(xs), 2), round(max(xs), 2)], [round(min(ys), 2), round(max(ys), 2)]],
            "sample_names": sorted({o.display_name for o in items if o.display_name})[:6],
        }

    items_out = [
        {
            "id": o.id,
            "category": o.category,
            "display_name": o.display_name,
            "pos": _vec3_list(o.position),
            "ori_deg": _vec3_list(o.orientation_degrees),
            "size_lwh": [round(o.length_m, 2), round(o.width_m, 2), round(o.height_m, 2)],
        }
        for o in static_objects
    ]
    return {"count": len(static_objects), "by_category": cat_summary, "items": items_out}


def _summarize_uncertainty(reg: Any) -> dict[str, Any] | None:
    if reg is None:
        return None
    out: dict[str, Any] = {"shape": reg.shape}
    if reg.center is not None:
        out["center"] = _vec3_list(reg.center)
    if reg.minimum is not None:
        out["min"] = _vec3_list(reg.minimum)
    if reg.maximum is not None:
        out["max"] = _vec3_list(reg.maximum)
    if reg.radius_m:
        out["radius_m"] = round(reg.radius_m, 2)
    if reg.diameter_m:
        out["diameter_m"] = round(reg.diameter_m, 2)
    return out


def _summarize_shared_objects(objs: list[ScenarioSharedTaskObject]) -> list[dict[str, Any]]:
    result = []
    for o in objs:
        result.append(
            {
                "object_id": o.object_id,
                "object_type": o.object_type,
                "display_name": o.display_name,
                "state": o.state,
                "information_level": f"{o.information_level}({o.information_level_index})",
                "parking_area_id": o.parking_area_id,
                "slot_number": o.slot_number,
                "pos": _vec3_list(o.position),
                "ori": _vec3_list(o.orientation),
                "size_lwh": [round(o.length_m, 2), round(o.width_m, 2), round(o.height_m, 2)],
                "obs_count": f"{o.valid_observation_count}/{o.required_observation_count}",
                "road_ids": list(o.road_ids),
                "lane_ids": list(o.lane_ids),
                "uncertainty_region": _summarize_uncertainty(o.uncertainty_region),
            }
        )
    return result


def _match_obstacle_disp(
    ob0: ObstacleInfo,
    obs1: list[ObstacleInfo],
    dup_ids_t0: set[int],
    dup_ids_t1: set[int],
) -> float:
    """稳健匹配同一障碍物跨采样窗口的位移；若 Unity 复用同 ID 则改按同类型最近邻匹配。"""
    same_type = [o for o in obs1 if o.type == ob0.type]
    if not same_type:
        return 0.0
    if ob0.id not in dup_ids_t0 and ob0.id not in dup_ids_t1:
        same_id = [o for o in same_type if o.id == ob0.id]
        if len(same_id) == 1:
            return math.hypot(same_id[0].pos_x - ob0.pos_x, same_id[0].pos_y - ob0.pos_y)
    # 存在 ID 复用或未命中唯一 ID 时，在合理半径内做最近邻估计
    dists = [math.hypot(o.pos_x - ob0.pos_x, o.pos_y - ob0.pos_y) for o in same_type]
    best = min(dists)
    return best if best <= 15.0 else 0.0


def extract_scene(
    api: CapturingScenarioTaskAPI,
    sample_sec: float,
    connection_mode: str,
) -> dict[str, Any]:
    """只读提取单局厂仓场景的全量信息。"""
    errors: dict[str, str] = {}
    raw_map: dict[str, Any] = {}

    t_start = time.monotonic()
    announced_raw = getattr(api, "_announced_task", None)
    if isinstance(announced_raw, Mapping):
        raw_map["handshake_task"] = dict(announced_raw)

    peer = None
    try:
        peer = list(api.peer_address) if api.peer_address else None
    except Exception:
        peer = None

    static_data, raw_static = _safe_call(api, "get_scene_static_data", api.get_scene_static_data, errors)
    raw_map["scene_static_data"] = _strip_inline_roads(raw_static)

    map_path = None
    if isinstance(raw_static, Mapping):
        map_path = raw_static.get("map_path")
        if not map_path and isinstance(raw_static.get("scene_static_data"), Mapping):
            map_path = raw_static["scene_static_data"].get("map_path")

    task, raw_task = _safe_call(api, "get_task", api.get_task, errors)
    raw_map["task"] = raw_task

    task_state_t0, raw_ts0 = _safe_call(api, "get_task_state", api.get_task_state, errors)
    raw_map["task_state_t0"] = raw_ts0

    vehicle_ids, raw_vids = _safe_call(api, "get_vehicle_ids", api.get_vehicle_ids, errors)
    raw_map["vehicle_ids"] = raw_vids

    vehicle_states_t0, raw_vs0 = _safe_call(api, "get_vehicle_states", api.get_vehicle_states, errors)
    raw_map["vehicle_states_t0"] = raw_vs0

    # 决定待查询观测的车辆列表（兼容某次调用失败时的兜底来源）
    ordered_vids: list[str] = []
    if isinstance(vehicle_ids, list) and vehicle_ids:
        ordered_vids = list(vehicle_ids)
    elif isinstance(vehicle_states_t0, list) and vehicle_states_t0:
        ordered_vids = [s.vehicle_id for s in vehicle_states_t0]
    elif task is not None and task.vehicles:
        ordered_vids = [v.vehicle_id for v in task.vehicles]
    elif static_data is not None and static_data.vehicles:
        ordered_vids = [v.vehicle_id for v in static_data.vehicles]

    # 对首车做一次单车 get_vehicle_state，检查是否存在批量接口未返回的字段
    if ordered_vids:
        _, raw_single_vs = _safe_call(
            api,
            f"get_vehicle_state({ordered_vids[0]})",
            lambda: api.get_vehicle_state(ordered_vids[0]),
            errors,
        )
        raw_map["single_vehicle_state_sample"] = raw_single_vs

    observations_t0: dict[str, ScenarioObservation | None] = {}
    raw_obs_t0: dict[str, Any] = {}
    for vid in ordered_vids:
        ob, raw_ob = _safe_call(api, f"get_observation_t0({vid})", lambda v=vid: api.get_observation(v), errors)
        observations_t0[vid] = ob
        raw_obs_t0[vid] = raw_ob
    raw_map["observations_t0"] = raw_obs_t0

    events_all: list[ScenarioEvent] = []
    events_t0, raw_ev0 = _safe_call(api, "get_events(0)", lambda: api.get_events(0), errors)
    raw_map["events"] = raw_ev0
    if isinstance(events_t0, list):
        events_all.extend(events_t0)
    last_seq = max((e.sequence for e in events_all), default=0)

    # 只读短窗轮询：测 get_vehicle_states 帧率/RTT + 监测动态障碍物与事件变化
    rtts_ms: list[float] = []
    vehicle_states_t1 = vehicle_states_t0
    task_state_t1 = task_state_t0
    observations_t1: dict[str, ScenarioObservation | None] = dict(observations_t0)
    raw_obs_t1: dict[str, Any] = dict(raw_obs_t0)

    poll_t0 = time.monotonic()
    last_obs_poll = poll_t0
    poll_deadline = poll_t0 + max(0.0, sample_sec)
    while time.monotonic() < poll_deadline:
        rpc_t0 = time.monotonic()
        st_now, _ = _safe_call(api, "poll.get_vehicle_states", api.get_vehicle_states, errors)
        rtts_ms.append((time.monotonic() - rpc_t0) * 1000.0)
        if isinstance(st_now, list):
            vehicle_states_t1 = st_now
        now = time.monotonic()
        if now - last_obs_poll >= 0.5:
            last_obs_poll = now
            ts_now, raw_ts_now = _safe_call(api, "poll.get_task_state", api.get_task_state, errors)
            if ts_now is not None:
                task_state_t1 = ts_now
                raw_map["task_state_t1"] = raw_ts_now
            evs_new, _ = _safe_call(api, "poll.get_events", lambda s=last_seq: api.get_events(s), errors)
            if isinstance(evs_new, list) and evs_new:
                events_all.extend(evs_new)
                last_seq = max(last_seq, max(e.sequence for e in evs_new))

    poll_elapsed = max(1e-6, time.monotonic() - poll_t0)
    # 采样窗结束时做终态观测快照
    if sample_sec > 0.0:
        ts_end, raw_ts_end = _safe_call(api, "get_task_state_t1", api.get_task_state, errors)
        if ts_end is not None:
            task_state_t1 = ts_end
            raw_map["task_state_t1"] = raw_ts_end
        st_end, _ = _safe_call(api, "get_vehicle_states_t1", api.get_vehicle_states, errors)
        if isinstance(st_end, list):
            vehicle_states_t1 = st_end
        for vid in ordered_vids:
            ob1, raw_ob1 = _safe_call(
                api, f"get_observation_t1({vid})", lambda v=vid: api.get_observation(v), errors
            )
            if ob1 is not None:
                observations_t1[vid] = ob1
                raw_obs_t1[vid] = raw_ob1
        evs_end, _ = _safe_call(api, "get_events_t1", lambda s=last_seq: api.get_events(s), errors)
        if isinstance(evs_end, list) and evs_end:
            events_all.extend(evs_end)

    extra_keys = discover_extra_keys(raw_map)
    polling_stats = {
        "sample_sec": round(poll_elapsed, 3),
        "states_loops": len(rtts_ms),
        "hz": round(len(rtts_ms) / poll_elapsed, 1) if rtts_ms else 0.0,
        "rtt_ms_min": round(min(rtts_ms), 2) if rtts_ms else None,
        "rtt_ms_avg": round(sum(rtts_ms) / len(rtts_ms), 2) if rtts_ms else None,
        "rtt_ms_max": round(max(rtts_ms), 2) if rtts_ms else None,
        "total_extract_sec": round(time.monotonic() - t_start, 3),
    }

    analysis = build_analysis(
        connection_mode=connection_mode,
        peer=peer,
        map_path=map_path,
        static_data=static_data,
        task=task,
        task_state_t0=task_state_t0,
        task_state_t1=task_state_t1,
        vehicle_ids=ordered_vids,
        vehicle_states_t0=vehicle_states_t0 or [],
        vehicle_states_t1=vehicle_states_t1 or [],
        observations_t0=observations_t0,
        observations_t1=observations_t1,
        raw_obs_t0=raw_obs_t0,
        events=events_all,
        polling_stats=polling_stats,
        extra_keys=extra_keys,
        errors=errors,
    )

    return {
        "analysis": analysis,
        "static_data": dump_model(static_data),
        "task": dump_model(task),
        "task_state_t0": dump_model(task_state_t0),
        "task_state_t1": dump_model(task_state_t1),
        "vehicle_ids": ordered_vids,
        "vehicle_states_t0": dump_model(vehicle_states_t0),
        "vehicle_states_t1": dump_model(vehicle_states_t1),
        "observations_t0": {vid: dump_model(ob) for vid, ob in observations_t0.items()},
        "observations_t1": {vid: dump_model(ob) for vid, ob in observations_t1.items()},
        "events": dump_model(events_all),
        "raw_responses": raw_map,
        "errors": errors,
    }


def build_analysis(
    *,
    connection_mode: str,
    peer: list[Any] | None,
    map_path: str | None,
    static_data: MultiVehicleSceneStaticData | None,
    task: ScenarioTaskDefinition | None,
    task_state_t0: ScenarioTaskState | None,
    task_state_t1: ScenarioTaskState | None,
    vehicle_ids: list[str],
    vehicle_states_t0: list[ScenarioVehicleState],
    vehicle_states_t1: list[ScenarioVehicleState],
    observations_t0: dict[str, ScenarioObservation | None],
    observations_t1: dict[str, ScenarioObservation | None],
    raw_obs_t0: dict[str, Any],
    events: list[ScenarioEvent],
    polling_stats: dict[str, Any],
    extra_keys: dict[str, Any],
    errors: dict[str, str],
) -> dict[str, Any]:
    roads = static_data.roads if static_data is not None else []
    static_vehicles = {v.vehicle_id: v for v in (static_data.vehicles if static_data else [])}
    task_vehicles = {v.vehicle_id: v for v in (task.vehicles if task else [])}
    st0_map = {s.vehicle_id: s for s in vehicle_states_t0}
    st1_map = {s.vehicle_id: s for s in vehicle_states_t1}

    vehicles_out: list[dict[str, Any]] = []
    for vid in vehicle_ids:
        spec = static_vehicles.get(vid) or task_vehicles.get(vid)
        s0 = st0_map.get(vid)
        s1 = st1_map.get(vid)
        disp = 0.0
        if s0 is not None and s1 is not None:
            disp = math.hypot(s1.pose.pos_x - s0.pose.pos_x, s1.pose.pos_y - s0.pose.pos_y)
        entry: dict[str, Any] = {
            "vehicle_id": vid,
            "display_name": spec.display_name if spec else "",
            "role": spec.role if spec else "",
            "size_lwh": (
                [round(spec.length_m, 2), round(spec.width_m, 2), round(spec.height_m, 2)]
                if spec
                else None
            ),
            "maximum_speed_mps": round(spec.maximum_speed_mps, 2) if spec else None,
            "state_t0": s0.state if s0 else None,
            "state_t1": s1.state if s1 else None,
            "pos_t0": (
                [round(s0.pose.pos_x, 3), round(s0.pose.pos_y, 3), round(s0.pose.pos_z, 3)]
                if s0
                else None
            ),
            "ori_t0": (
                [round(s0.pose.ori_x, 2), round(s0.pose.ori_y, 2), round(s0.pose.ori_z, 2)]
                if s0
                else None
            ),
            "yaw_lhs_deg": round(wrap_deg(-s0.pose.ori_z), 2) if s0 else None,
            "vel_t0": (
                [round(s0.pose.vel_x, 3), round(s0.pose.vel_y, 3), round(s0.pose.vel_z, 3)]
                if s0
                else None
            ),
            "speed_mps_t0": round(s0.speed_mps, 3) if s0 else None,
            "speed_mps_t1": round(s1.speed_mps, 3) if s1 else None,
            "sample_disp_m": round(disp, 4),
            "control_t0": (
                {
                    "gear": s0.control.gear.name,
                    "throttle": round(s0.control.throttle, 3),
                    "brake": round(s0.control.brake, 3),
                    "steering": round(s0.control.steering, 3),
                }
                if s0
                else None
            ),
            "nearest_lane": (
                find_nearest_lane(roads, s0.pose.pos_x, s0.pose.pos_y) if (s0 and roads) else None
            ),
        }
        vehicles_out.append(entry)

    # 各车观测汇总（区分原始 native obstacles 与 SDK 合并后的 obstacles，并定位移动障碍物和限速牌）
    obs_by_vehicle: dict[str, Any] = {}
    speed_limit_signs: list[dict[str, Any]] = []
    moving_obstacles: list[dict[str, Any]] = []

    for vid in vehicle_ids:
        ob0 = observations_t0.get(vid)
        ob1 = observations_t1.get(vid)
        if ob0 is None:
            obs_by_vehicle[vid] = None
            continue
        raw_ob_dict = (raw_obs_t0.get(vid) or {}).get("observation") if isinstance(raw_obs_t0.get(vid), Mapping) else None
        native_cnt = len(raw_ob_dict.get("obstacles") or []) if isinstance(raw_ob_dict, Mapping) else None

        vis_items = []
        for vo in ob0.visible_objects:
            vis_items.append(
                {
                    "object_id": vo.object_id,
                    "object_type": vo.object_type,
                    "display_name": vo.display_name,
                    "state": vo.state,
                    "distance_m": round(vo.distance_m, 2),
                    "pos": _vec3_list(vo.position),
                    "rel_pos": _vec3_list(vo.relative_position),
                    "hint": vo.hint,
                    "observation_token": vo.observation_token,
                    "numeric_id": vo.numeric_id,
                    "size_lwh": [round(vo.length_m, 2), round(vo.width_m, 2), round(vo.height_m, 2)],
                    "vel": _vec3_list(vo.velocity),
                    "uncertainty_region": _summarize_uncertainty(vo.uncertainty_region),
                }
            )

        obs1_list = ob1.obstacles if ob1 is not None else []
        dup_t0 = {oid for oid, cnt in Counter(o.id for o in ob0.obstacles).items() if cnt > 1}
        dup_t1 = {oid for oid, cnt in Counter(o.id for o in obs1_list).items() if cnt > 1}

        ob_items = []
        for o in ob0.obstacles:
            spd = math.hypot(o.vel_x, o.vel_y)
            disp = _match_obstacle_disp(o, obs1_list, dup_t0, dup_t1)
            dist = math.hypot(o.pos_x - ob0.position.x, o.pos_y - ob0.position.y)
            item = {
                "id": o.id,
                "type": o.type.name,
                "dist_m": round(dist, 2),
                "pos": [round(o.pos_x, 2), round(o.pos_y, 2), round(o.pos_z, 2)],
                "vel": [round(o.vel_x, 2), round(o.vel_y, 2)],
                "speed_mps": round(spd, 2),
                "sample_disp_m": round(disp, 3),
                "size_lwh": [round(o.length, 2), round(o.width, 2), round(o.height, 2)],
                "ori_z": round(o.ori_z, 1),
                "extra_info": o.extra_info,
            }
            ob_items.append(item)
            if o.type == ObstacleType.SPEED_LIMIT_SIGN or (
                isinstance(o.extra_info, str) and "speed" in o.extra_info.lower()
            ):
                speed_limit_signs.append({"observer": vid, **item})
            if spd > 0.05 or disp > 0.05:
                moving_obstacles.append({"observer": vid, **item})

        ob_items.sort(key=lambda x: (0 if (x["speed_mps"] > 0.05 or x["sample_disp_m"] > 0.05) else 1, x["dist_m"]))
        obs_by_vehicle[vid] = {
            "role": ob0.role,
            "phase": ob0.phase,
            "position": _vec3_list(ob0.position),
            "visible_count": len(vis_items),
            "native_obstacle_count": native_cnt,
            "sdk_obstacle_count": len(ob_items),
            "visible_objects": vis_items,
            "obstacles": ob_items,
        }

    def _state_brief(ts: ScenarioTaskState | None) -> dict[str, Any] | None:
        if ts is None:
            return None
        return {
            "phase": ts.phase,
            "instance_seed": ts.instance_seed,
            "signals": f"{ts.verified_signal_count}/{ts.total_signal_count}",
            "destinations": f"{ts.unlocked_destination_count}/{ts.total_destination_count}",
            "roadblock_active": ts.roadblock_active,
            "intersection_owner": ts.intersection_owner,
            "shared_object_count": len(ts.shared_task_objects),
        }

    return {
        "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "connection_mode": connection_mode,
        "peer": peer,
        "map_path": map_path,
        "scenario_id": task.scenario_id if task else "",
        "scenario_name": task.scenario_name if task else "",
        "api_version": task.api_version if task else "",
        "problem_type": task.problem_type if task else "",
        "instance_seed": task.instance_seed if task else (task_state_t0.instance_seed if task_state_t0 else 0),
        "coordinate_system": (
            static_data.coordinate_system
            if static_data
            else (task.coordinate_system if task else "")
        ),
        "control_mode": task.control_mode if task else "",
        "observation_model": task.observation_model if task else "",
        "allowed_actions": list(task.allowed_actions) if task else [],
        "polling": polling_stats,
        "task_state_t0": _state_brief(task_state_t0),
        "task_state_t1": _state_brief(task_state_t1),
        "objectives": [
            {
                "objective_id": o.objective_id,
                "objective_type": o.objective_type,
                "required_role": o.required_role,
                "state": o.state,
                "description": o.description,
            }
            for o in (task.objectives if task else [])
        ],
        "vehicles": vehicles_out,
        "shared_objects_task": _summarize_shared_objects(task.shared_task_objects if task else []),
        "shared_objects_state_t0": _summarize_shared_objects(
            task_state_t0.shared_task_objects if task_state_t0 else []
        ),
        "shared_objects_state_t1": _summarize_shared_objects(
            task_state_t1.shared_task_objects if task_state_t1 else []
        ),
        "roads_summary": analyze_roads(roads),
        "static_objects_summary": analyze_static_objects(static_data.static_objects if static_data else []),
        "observations": obs_by_vehicle,
        "observed_speed_limit_signs": speed_limit_signs,
        "moving_obstacles": moving_obstacles,
        "events": [
            {
                "seq": e.sequence,
                "t": round(e.elapsed_seconds, 2),
                "type": e.event_type,
                "vehicle_id": e.vehicle_id,
                "object_id": e.object_id,
                "message": e.message,
            }
            for e in events
        ],
        "extra_raw_keys": extra_keys,
        "errors": errors,
    }


def format_summary_text(analysis: dict[str, Any]) -> str:
    rs = analysis["roads_summary"]
    so = analysis["static_objects_summary"]
    poll = analysis["polling"]
    lines = [
        f"=== 厂仓多车场景快照: {analysis['scenario_name'] or analysis['scenario_id'] or 'unknown'} ===",
        f"scenario_id={analysis['scenario_id']} | problem_type={analysis['problem_type']} | "
        f"api_version={analysis['api_version']} | seed={analysis['instance_seed']}",
        f"采集时间={analysis['captured_at']} | 连接模式={analysis['connection_mode']} | "
        f"坐标系={analysis['coordinate_system']} | 控制模式={analysis['control_mode']} | 观测模型={analysis['observation_model']}",
        f"map_path={analysis['map_path']}",
        f"allowed_actions={analysis['allowed_actions']}",
        f"轮询性能: loops={poll['states_loops']} in {poll['sample_sec']}s -> {poll['hz']} Hz | "
        f"RTT(ms) min/avg/max={poll['rtt_ms_min']}/{poll['rtt_ms_avg']}/{poll['rtt_ms_max']} | 总耗时={poll['total_extract_sec']}s",
        f"任务状态 t0: {analysis['task_state_t0']}",
    ]
    if analysis["task_state_t1"] != analysis["task_state_t0"]:
        lines.append(f"任务状态 t1: {analysis['task_state_t1']}  <-- 采样窗内发生变化")

    lines.append(f"\n[任务目标] ({len(analysis['objectives'])} 项):")
    for obj in analysis["objectives"]:
        lines.append(
            f"  - {obj['objective_id']} [{obj['objective_type']}] role={obj['required_role'] or '*'} "
            f"state={obj['state']} | {obj['description']}"
        )

    lines.append(f"\n[任务车辆] ({len(analysis['vehicles'])} 辆):")
    for v in analysis["vehicles"]:
        ln = v["nearest_lane"]
        ln_str = (
            f"road={ln['road_id']} lane={ln['lane_id']} d={ln['dist_m']}m w={ln['lane_width_m']}m "
            f"borders={ln['left_border']}/{ln['right_border']}"
            if ln
            else "无最近车道"
        )
        lines.append(
            f"  - {v['vehicle_id']} ({v['display_name']} | role={v['role']}) size={v['size_lwh']} vmax={v['maximum_speed_mps']}m/s\n"
            f"    state={v['state_t0']}->{v['state_t1']} pos={v['pos_t0']} ori={v['ori_t0']} yaw_lhs={v['yaw_lhs_deg']}° "
            f"v={v['speed_mps_t0']}m/s disp={v['sample_disp_m']}m ctrl={v['control_t0']}\n"
            f"    最近车道: {ln_str}"
        )

    shared_list = analysis["shared_objects_state_t0"] or analysis["shared_objects_task"]
    lines.append(f"\n[共享任务对象] ({len(shared_list)} 项):")
    for item in shared_list:
        extra_bits = []
        if item["parking_area_id"]:
            extra_bits.append(f"parking_area={item['parking_area_id']}")
        if item["slot_number"]:
            extra_bits.append(f"slot={item['slot_number']}")
        if item["road_ids"]:
            extra_bits.append(f"roads={item['road_ids']}")
        if item["lane_ids"]:
            extra_bits.append(f"lanes={item['lane_ids']}")
        if item["uncertainty_region"]:
            extra_bits.append(f"unc={item['uncertainty_region']}")
        tail = " | " + " ".join(extra_bits) if extra_bits else ""
        lines.append(
            f"  - {item['object_id']} [{item['object_type']}] name={item['display_name']} state={item['state']} "
            f"info={item['information_level']} pos={item['pos']} size={item['size_lwh']} obs={item['obs_count']}{tail}"
        )

    lines.append(
        f"\n[道路拓扑] roads={rs['road_count']} lanes={rs['lane_count']} total_len={rs.get('total_length_m', 0)}m "
        f"bbox={rs.get('bbox')}\n"
        f"  lane_widths={rs.get('lane_widths_m')} | borders={rs.get('border_types')} | "
        f"driving={rs.get('driving_types')} | signs={rs.get('traffic_signs')}\n"
        f"  stop_line_roads={rs.get('stop_line_roads')} | junctions={len(rs.get('junction_roads', []))} | "
        f"dead_ends={len(rs.get('dead_end_roads', []))}"
    )
    for r in rs.get("roads", [])[:80]:
        lines.append(
            f"  - road={r['id']} lanes={r['lane_count']} w={r['lane_widths_m']} len={r['length_m']}m "
            f"{r['begin']}->{r['end']} preds={r['preds']} succs={r['succs']} sign={r['traffic_sign']} stop={r['has_stop_line']}"
        )
    if rs["road_count"] > 80:
        lines.append(f"  ... (共 {rs['road_count']} 条道路，完整几何见 JSON)")

    lines.append(f"\n[固定可碰撞布景 static_objects] (共 {so['count']} 个):")
    for cat, info in so["by_category"].items():
        lines.append(
            f"  * category={cat}: count={info['count']} L={info['length_range_m']} W={info['width_range_m']} "
            f"bbox_xy={info['bbox_xy']} names={info['sample_names']}"
        )
    for item in so["items"][:60]:
        lines.append(
            f"  - {item['id']} [{item['category']}] {item['display_name']} pos={item['pos']} "
            f"ori={item['ori_deg']} size={item['size_lwh']}"
        )
    if so["count"] > 60:
        lines.append(f"  ... (共 {so['count']} 个固定布景，完整列表见 JSON)")

    lines.append("\n[各车初始局部观测 get_observation]:")
    for vid, ob in analysis["observations"].items():
        if ob is None:
            lines.append(f"  - {vid}: <观测获取失败>")
            continue
        lines.append(
            f"  - {vid} (role={ob['role']} phase={ob['phase']} pos={ob['position']}): "
            f"visible_objects={ob['visible_count']} native_obstacles={ob['native_obstacle_count']} sdk_obstacles={ob['sdk_obstacle_count']}"
        )
        for vo in ob["visible_objects"]:
            lines.append(
                f"      [VIS] {vo['object_id']} ({vo['object_type']}) state={vo['state']} d={vo['distance_m']}m "
                f"pos={vo['pos']} rel={vo['rel_pos']} hint={vo['hint']!r} token={vo['observation_token']!r} "
                f"num_id={vo['numeric_id']} size={vo['size_lwh']}"
            )
        for o in ob["obstacles"][:25]:
            lines.append(
                f"      [OBS] [{o['type']:16s}] id={o['id']} d={o['dist_m']}m pos={o['pos']} "
                f"v={o['speed_mps']}m/s disp={o['sample_disp_m']}m size={o['size_lwh']} ori_z={o['ori_z']} extra={o['extra_info']}"
            )
        if len(ob["obstacles"]) > 25:
            lines.append(f"      ... (共 {len(ob['obstacles'])} 个障碍物，完整列表见 JSON)")

    if analysis["observed_speed_limit_signs"]:
        lines.append(f"\n[观测到的限速牌] ({len(analysis['observed_speed_limit_signs'])} 条):")
        for s in analysis["observed_speed_limit_signs"]:
            lines.append(
                f"  - by={s['observer']} id={s['id']} pos={s['pos']} d={s['dist_m']}m extra={s['extra_info']}"
            )

    if analysis["moving_obstacles"]:
        lines.append(f"\n[采样窗内检测到移动障碍物] ({len(analysis['moving_obstacles'])} 条观测):")
        for m in analysis["moving_obstacles"][:30]:
            lines.append(
                f"  - by={m['observer']} [{m['type']}] id={m['id']} pos={m['pos']} v={m['speed_mps']}m/s "
                f"disp={m['sample_disp_m']}m size={m['size_lwh']}"
            )

    lines.append(f"\n[任务事件 get_events] ({len(analysis['events'])} 条):")
    for ev in analysis["events"][:40]:
        lines.append(
            f"  - #{ev['seq']} t={ev['t']}s [{ev['type']}] v={ev['vehicle_id']} obj={ev['object_id']} | {ev['message']}"
        )

    if analysis["extra_raw_keys"]:
        lines.append(f"\n[原始响应附加字段（超出 SDK 0.1.2 模型）] ({len(analysis['extra_raw_keys'])} 项):")
        for k, v in sorted(analysis["extra_raw_keys"].items()):
            lines.append(f"  - {k} = {v}")

    if analysis["errors"]:
        lines.append(f"\n[采集告警/错误] ({len(analysis['errors'])} 项):")
        for k, v in sorted(analysis["errors"].items()):
            lines.append(f"  - {k}: {v}")

    return "\n".join(lines)


def update_comparison_summary(out_dir: Path) -> Path:
    """汇总目录下所有厂仓场景快照，生成横向对比表（便于直接对照 v1/v2/v3 差异）。"""
    rows: list[dict[str, Any]] = []
    for p in sorted(out_dir.glob("*.json")):
        if p.name == "comparison_summary.json":
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        an = data.get("analysis")
        if not isinstance(an, dict):
            continue
        roles = Counter(v.get("role", "") for v in an.get("vehicles", []))
        obj_types = Counter(o.get("object_type", "") for o in (an.get("shared_objects_state_t0") or an.get("shared_objects_task") or []))
        rs = an.get("roads_summary", {})
        so = an.get("static_objects_summary", {})
        rows.append(
            {
                "file": p.name,
                "captured_at": an.get("captured_at", ""),
                "scenario_id": an.get("scenario_id", ""),
                "scenario_name": an.get("scenario_name", ""),
                "seed": an.get("instance_seed", 0),
                "problem_type": an.get("problem_type", ""),
                "api_version": an.get("api_version", ""),
                "coord": an.get("coordinate_system", ""),
                "control_mode": an.get("control_mode", ""),
                "obs_model": an.get("observation_model", ""),
                "vehicles": len(an.get("vehicles", [])),
                "roles": dict(roles),
                "vehicle_ids": [v.get("vehicle_id") for v in an.get("vehicles", [])],
                "objectives": len(an.get("objectives", [])),
                "allowed_actions": an.get("allowed_actions", []),
                "shared_object_types": dict(obj_types),
                "roads": rs.get("road_count", 0),
                "lanes": rs.get("lane_count", 0),
                "bbox": rs.get("bbox"),
                "static_objects": so.get("count", 0),
                "static_categories": {k: v.get("count", 0) for k, v in (so.get("by_category") or {}).items()},
                "moving_obs_hits": len(an.get("moving_obstacles", [])),
                "speed_signs_hits": len(an.get("observed_speed_limit_signs", [])),
                "hz": (an.get("polling") or {}).get("hz", 0.0),
                "extra_keys": sorted((an.get("extra_raw_keys") or {}).keys()),
                "errors": sorted((an.get("errors") or {}).keys()),
            }
        )

    comp_json = out_dir / "comparison_summary.json"
    comp_txt = out_dir / "comparison_summary.txt"
    comp_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [f"=== 厂仓多车场景横向对比汇总（共 {len(rows)} 份快照）==="]
    for idx, r in enumerate(rows, 1):
        lines.append(
            f"\n[{idx}] {r['scenario_id']} | {r['scenario_name']} (seed={r['seed']}) -> {r['file']}\n"
            f"    problem={r['problem_type']} api={r['api_version']} coord={r['coord']} ctrl={r['control_mode']} obs={r['obs_model']} hz={r['hz']}\n"
            f"    车辆({r['vehicles']}): {r['vehicle_ids']} roles={r['roles']}\n"
            f"    目标数={r['objectives']} | allowed_actions={r['allowed_actions']}\n"
            f"    共享对象类型={r['shared_object_types']}\n"
            f"    路网: roads={r['roads']} lanes={r['lanes']} bbox={r['bbox']} | 固定布景={r['static_objects']} {r['static_categories']}\n"
            f"    动态观测命中={r['moving_obs_hits']} | 限速牌命中={r['speed_signs_hits']} | 额外原始字段={r['extra_keys']} | 错误={r['errors']}"
        )
    comp_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return comp_txt


def save_dump(payload: dict[str, Any], out_dir: Path, seq_idx: int) -> tuple[Path, Path, Path]:
    an = payload["analysis"]
    sid = an.get("scenario_id") or ""
    sname = an.get("scenario_name") or ""
    if sid and sname and sid != sname:
        label = f"{sid}_{sname}"
    else:
        label = sid or sname or f"logistics_{seq_idx}"
    stem = sanitize_filename(label)
    seed = an.get("instance_seed", 0)
    ts = time.strftime("%Y%m%d_%H%M%S")

    out_dir.mkdir(parents=True, exist_ok=True)
    base = f"{stem}_seed{seed}_{ts}"
    json_path = out_dir / f"{base}.json"
    # 防止同一秒连续保存重名
    suffix = 1
    while json_path.exists():
        json_path = out_dir / f"{base}_{suffix}.json"
        suffix += 1
    txt_path = json_path.with_name(json_path.stem + "_summary.txt")

    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_txt = format_summary_text(an)
    txt_path.write_text(summary_txt + "\n", encoding="utf-8")
    comp_path = update_comparison_summary(out_dir)
    return json_path, txt_path, comp_path


def close_smartcar() -> None:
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


def _session_key(payload: dict[str, Any]) -> tuple[str, int]:
    an = payload.get("analysis") or {}
    return str(an.get("scenario_id") or an.get("scenario_name") or ""), int(an.get("instance_seed") or 0)


def _is_addr_in_use(exc: BaseException) -> bool:
    cur: BaseException | None = exc
    while cur is not None:
        if isinstance(cur, OSError) and cur.errno in (errno.EADDRINUSE, 10048):
            return True
        if "10048" in str(cur) or "Address already in use" in str(cur):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def run_connect_loop(args: argparse.Namespace) -> int:
    """默认 connect 模式：轮询连接 Player 服务端 (host:port)，自动去重同一打开中的场景。"""
    out_dir = Path(args.out_dir)
    extracted = 0
    last_key: tuple[str, int] | None = None
    saw_disconnect = True
    notified_same = False
    notified_listen_hint = False
    wait_started = time.monotonic()

    print(
        f"[厂仓探针] connect 模式已就绪 ({args.host}:{args.port})，输出目录: {out_dir}\n"
        f"[提示] 请依次在客户端启动厂仓 3 个场景（v1/v2/v3），每局自动只读采样 {args.sample_sec:.1f}s 并归档；按 Ctrl+C 结束。",
        flush=True,
    )

    while True:
        if args.max_scenes > 0 and extracted >= args.max_scenes:
            print(f"\n[全部完成] 已提取 {extracted} 局厂仓场景，汇总见: {out_dir / 'comparison_summary.txt'}", flush=True)
            return 0

        api = CapturingScenarioTaskAPI(
            host=args.host,
            port=args.port,
            timeout=0.4,
            listen=False,
        )
        try:
            # 用短超时试探连接，保证 Ctrl+C 响应灵敏；连上后切回正常 RPC 超时
            api.connect()
            api.timeout = args.timeout
            if api._connection is not None:
                api._connection.settimeout(args.timeout)
        except (ScenarioConnectionError, OSError):
            api.close()
            if not saw_disconnect:
                saw_disconnect = True
                notified_same = False
                wait_started = time.monotonic()
                print("\n[检测到旧场景关闭] 等待下一局厂仓场景启动...", flush=True)
            elif not notified_listen_hint and (time.monotonic() - wait_started) >= 15.0:
                notified_listen_hint = True
                print(
                    f"[提示] 已等待 15s 仍未连上 {args.host}:{args.port}。"
                    "若当前厂仓场景包为主动连接版，请改用 `--listen` 启动本探针。",
                    flush=True,
                )
            time.sleep(0.3)
            continue

        try:
            # 若上一局窗口尚未关闭且仍在同端口服务，检查是否为同一局避免重复落盘
            if last_key is not None and not saw_disconnect:
                try:
                    t_peek = api.get_task()
                    cur_key = (t_peek.scenario_id or t_peek.scenario_name, t_peek.instance_seed)
                except Exception:
                    cur_key = last_key
                if cur_key == last_key:
                    if not notified_same:
                        notified_same = True
                        print(
                            f"[等待切换] {args.host}:{args.port} 仍是上一局 ({cur_key[0]}, seed={cur_key[1]})，"
                            "请关闭旧场景窗口后启动下一局...",
                            flush=True,
                        )
                    time.sleep(0.5)
                    continue

            seq = extracted + 1
            print(f"\n[提取 #{seq}] 已连接 {args.host}:{args.port}，开始只读采样 ({args.sample_sec:.1f}s)...", flush=True)
            payload = extract_scene(api, sample_sec=args.sample_sec, connection_mode="connect")
            json_path, txt_path, comp_path = save_dump(payload, out_dir, seq)
            print(format_summary_text(payload["analysis"]), flush=True)
            print(f"\n[已保存 #{seq}] JSON: {json_path}\n[已保存 #{seq}] 摘要: {txt_path}\n[对比汇总] {comp_path}", flush=True)

            extracted += 1
            last_key = _session_key(payload)
            saw_disconnect = False
            notified_same = False
            notified_listen_hint = False
            wait_started = time.monotonic()

            if args.close_smartcar:
                close_smartcar()
                print("[已关闭] 已按 --close-smartcar 关闭 SmartCar.exe。", flush=True)
            if args.once:
                return 0
        except ScenarioConnectionError as exc:
            print(f"[提取中断] 连接断开 ({exc})，等待下次接入...", flush=True)
            saw_disconnect = True
            time.sleep(0.3)
        finally:
            api.close()


def run_listen_loop(args: argparse.Namespace) -> int:
    """监听模式 (SDK 0.1.2 listen=True)：绑定 host:port，循环接收厂仓场景主动接入。"""
    out_dir = Path(args.out_dir)
    master = CapturingScenarioTaskAPI(
        host=args.host,
        port=args.port,
        timeout=args.timeout,
        listen=True,
        listen_timeout=args.listen_timeout,
    )
    try:
        master.start_listening()
    except ScenarioConnectionError as exc:
        if _is_addr_in_use(exc):
            sys.stderr.write(
                f"[错误] 端口 {args.host}:{args.port} 已被占用（可能已有服务端模式场景窗口打开）。\n"
                "请去掉 --listen 用默认 connect 模式运行，或先关闭已打开的场景窗口再重试。\n"
            )
            return 1
        raise

    extracted = 0
    print(
        f"[厂仓探针] --listen 监听模式已就绪 ({args.host}:{args.port})，输出目录: {out_dir}\n"
        f"[提示] 请先关闭旧场景窗口，再依次在客户端启动厂仓 3 个场景（v1/v2/v3）；按 Ctrl+C 结束。",
        flush=True,
    )
    try:
        while True:
            if args.max_scenes > 0 and extracted >= args.max_scenes:
                print(f"\n[全部完成] 已提取 {extracted} 局厂仓场景，汇总见: {out_dir / 'comparison_summary.txt'}", flush=True)
                return 0
            seq = extracted + 1
            print(f"\n[等待 #{seq}] 监听 {args.host}:{args.port}，等待厂仓场景主动握手接入...", flush=True)
            channel = master.new_channel()
            try:
                channel.connect()
                print(
                    f"[提取 #{seq}] 收到场景握手 (peer={channel.peer_address})，开始只读采样 ({args.sample_sec:.1f}s)...",
                    flush=True,
                )
                payload = extract_scene(channel, sample_sec=args.sample_sec, connection_mode="listen")
                json_path, txt_path, comp_path = save_dump(payload, out_dir, seq)
                print(format_summary_text(payload["analysis"]), flush=True)
                print(f"\n[已保存 #{seq}] JSON: {json_path}\n[已保存 #{seq}] 摘要: {txt_path}\n[对比汇总] {comp_path}", flush=True)

                extracted += 1
                if args.close_smartcar:
                    close_smartcar()
                    print("[已关闭] 已按 --close-smartcar 关闭 SmartCar.exe。", flush=True)
                if args.once:
                    return 0
            except ScenarioConnectionError as exc:
                print(f"[等待/提取中断] {exc}", flush=True)
                if args.once:
                    return 1
            finally:
                channel.close()
    finally:
        master.close()


# ---------------------------------------------------------------------------
# 离线自测（内置 Mock metacar-multiagent/1 协议端，校验 connect + listen 双模式）
# ---------------------------------------------------------------------------

def _mock_roads_json() -> list[dict[str, Any]]:
    pts = [{"x": 0.0, "y": 0.0}, {"x": 20.0, "y": 0.0}]
    border = {"borderType": int(LineType.SIDE_LINE.value), "pathPoint": pts}
    return [
        {
            "id": "road_main_1",
            "beginPos": {"x": 0.0, "y": 0.0, "z": 0.0},
            "endPos": {"x": 20.0, "y": 0.0, "z": 0.0},
            "drivingType": int(DrivingType.MOTOR_VEHICLE_ALLOWED.value),
            "trafficSign": int(TrafficSignType.NO_SIGN.value),
            "stopLine": [],
            "predecessor": [],
            "successor": ["road_main_2"],
            "laneData": [
                {
                    "id": "lane_1",
                    "LeftBorder": border,
                    "RightBorder": border,
                    "leftLane": "",
                    "rightLane": "",
                    "width": 3.75,
                    "pathPoint": pts,
                }
            ],
        }
    ]


def _mock_handle_session(
    conn: socket.socket,
    *,
    scenario_id: str,
    scenario_name: str,
    seed: int,
    map_path: str | None = None,
    send_greeting: bool = False,
) -> None:
    task_dict = {
        "scenario_id": scenario_id,
        "scenario_name": scenario_name,
        "api_version": "0.1.2",
        "problem_type": "factory_warehouse_logistics",
        "instance_seed": seed,
        "coordinate_system": "unity_lhs_z_up",
        "control_mode": "throttle_brake_steer",
        "observation_model": "radius_30m",
        "vehicles": [
            {
                "vehicle_id": "tr1",
                "display_name": "运输车1",
                "role": "transport",
                "length_m": 6.2,
                "width_m": 2.4,
                "height_m": 3.0,
                "maximum_speed_mps": 8.0,
            },
            {
                "vehicle_id": "sig1",
                "display_name": "巡检车1",
                "role": "signal",
                "length_m": 4.5,
                "width_m": 1.9,
                "height_m": 1.5,
                "maximum_speed_mps": 10.0,
            },
        ],
        "objectives": [
            {
                "objective_id": "obj_sig",
                "objective_type": "verify_signal",
                "required_role": "signal",
                "state": "active",
                "description": "核验现场信号",
            }
        ],
        "shared_task_objects": [
            {
                "object_id": "Signal_A",
                "object_type": "signal",
                "parking_area_id": "Zone_1",
                "slot_number": 2,
                "display_name": "信号点A",
                "state": "pending",
                "information_level": "lv1",
                "information_level_index": 1,
                "position": {"x": 12.0, "y": 2.0, "z": 0.0},
                "road_ids": ["road_main_1"],
                "lane_ids": ["lane_1"],
            }
        ],
        "allowed_actions": ["submit_key", "scan", "request_entry", "release", "deliver"],
        "extra_task_meta": {"tier": scenario_id},
    }

    static_payload: dict[str, Any] = {
        "coordinate_system": "unity_lhs_z_up",
        "vehicles": task_dict["vehicles"],
        "static_objects": [
            {
                "id": "wall_01",
                "category": "barrier",
                "display_name": "围墙",
                "position": {"x": 10.0, "y": -5.0, "z": 0.0},
                "orientation_degrees": {"x": 0.0, "y": 0.0, "z": 0.0},
                "length_m": 10.0,
                "width_m": 0.5,
                "height_m": 2.0,
            }
        ],
        "extra_static_hint": "undocumented_field_ok",
    }
    if map_path is None:
        static_payload["roads"] = _mock_roads_json()

    t0 = time.monotonic()
    with conn:
        if send_greeting:
            hello = {"protocol": "metacar-multiagent/1", "task": task_dict}
            conn.sendall((json.dumps(hello, ensure_ascii=False) + "\n").encode("utf-8"))
        reader = conn.makefile("r", encoding="utf-8")
        for line in reader:
            if not line.strip():
                continue
            req = json.loads(line)
            cmd = req.get("command")
            dt = time.monotonic() - t0
            if cmd == "get_scene_static_data":
                resp: dict[str, Any] = {"ok": True, "scene_static_data": static_payload}
                if map_path is not None:
                    resp["map_path"] = map_path
            elif cmd == "get_task":
                resp = {"ok": True, "task": task_dict}
            elif cmd == "get_task_state":
                resp = {
                    "ok": True,
                    "task_state": {
                        "phase": "signal",
                        "instance_seed": seed,
                        "shared_task_objects": task_dict["shared_task_objects"],
                        "verified_signal_count": 0,
                        "total_signal_count": 3,
                        "unlocked_destination_count": 0,
                        "total_destination_count": 2,
                        "roadblock_active": False,
                        "intersection_owner": "",
                        "extra_time_limit_s": 300,
                    },
                }
            elif cmd == "get_vehicles":
                resp = {"ok": True, "vehicle_ids": ["tr1", "sig1"]}
            elif cmd in ("get_all_vehicle_states", "get_vehicle_state"):
                v_list = [
                    {
                        "vehicle_id": "tr1",
                        "state": "Assigned",
                        "position": {"x": 1.0, "y": 0.0, "z": 0.0},
                        "orientation": {"x": 0.0, "y": 0.0, "z": 0.0},
                        "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                        "speed_mps": 0.0,
                        "vehicle_control": {
                            "throttle": 0.0,
                            "brake": 1.0,
                            "steering": 0.0,
                            "gear": int(GearMode.PARKING.value),
                            "left_blinker": False,
                            "right_blinker": False,
                            "double_flash": False,
                            "front_light": False,
                        },
                    },
                    {
                        "vehicle_id": "sig1",
                        "state": "Assigned",
                        "position": {"x": 5.0, "y": 0.0, "z": 0.0},
                        "orientation": {"x": 0.0, "y": 0.0, "z": -90.0},
                        "velocity": {"x": 0.0, "y": 0.0, "z": 0.0},
                        "speed_mps": 0.0,
                        "vehicle_control": {
                            "throttle": 0.0,
                            "brake": 1.0,
                            "steering": 0.0,
                            "gear": int(GearMode.PARKING.value),
                            "left_blinker": False,
                            "right_blinker": False,
                            "double_flash": False,
                            "front_light": False,
                        },
                    },
                ]
                if cmd == "get_vehicle_state":
                    vid = req.get("vehicle_id")
                    chosen = next((v for v in v_list if v["vehicle_id"] == vid), v_list[0])
                    resp = {"ok": True, "vehicle_state": chosen}
                else:
                    resp = {"ok": True, "vehicle_states": v_list}
            elif cmd == "get_observation":
                vid = req.get("vehicle_id", "tr1")
                resp = {
                    "ok": True,
                    "observation": {
                        "vehicle_id": vid,
                        "role": "transport" if vid == "tr1" else "signal",
                        "phase": "signal",
                        "position": {"x": 1.0 if vid == "tr1" else 5.0, "y": 0.0, "z": 0.0},
                        "visible_objects": [
                            {
                                "object_id": "Signal_A",
                                "object_type": "signal",
                                "display_name": "信号点A",
                                "state": "pending",
                                "distance_m": 7.2,
                                "position": {"x": 12.0, "y": 2.0, "z": 0.0},
                                "relative_position": {"x": 7.0, "y": 2.0, "z": 0.0},
                                "hint": "code:TEST99",
                                "numeric_id": 101,
                                "length_m": 1.0,
                                "width_m": 1.0,
                                "height_m": 1.5,
                            }
                        ],
                        "obstacles": [
                            {
                                "id": 501,
                                "type": int(ObstacleType.CAR.value),
                                "posX": 15.0 + 3.0 * dt,
                                "posY": 3.0,
                                "posZ": 0.0,
                                "velX": 3.0,
                                "velY": 0.0,
                                "velZ": 0.0,
                                "oriX": 0.0,
                                "oriY": 0.0,
                                "oriZ": 0.0,
                                "length": 4.6,
                                "width": 1.9,
                                "height": 1.5,
                                "RedundantValue": None,
                            },
                            {
                                "id": 601,
                                "type": int(ObstacleType.SPEED_LIMIT_SIGN.value),
                                "posX": 10.0,
                                "posY": -2.5,
                                "posZ": 0.0,
                                "velX": 0.0,
                                "velY": 0.0,
                                "velZ": 0.0,
                                "oriX": 0.0,
                                "oriY": 0.0,
                                "oriZ": 0.0,
                                "length": 0.4,
                                "width": 0.4,
                                "height": 2.2,
                                "RedundantValue": "SpeedLimit|30",
                            },
                        ],
                        "shared_task_objects": task_dict["shared_task_objects"],
                        "verified_signal_count": 0,
                        "total_signal_count": 3,
                        "unlocked_destination_count": 0,
                        "total_destination_count": 2,
                        "roadblock_active": False,
                        "intersection_owner": "",
                    },
                }
            elif cmd == "get_events":
                after = int(req.get("after_sequence", 0))
                evs = [
                    {
                        "sequence": 1,
                        "elapsed_seconds": 0.1,
                        "event_type": "scenario_started",
                        "message": f"{scenario_id} started",
                        "vehicle_id": "",
                        "object_id": "",
                    }
                ]
                resp = {"ok": True, "events": [e for e in evs if e["sequence"] > after]}
            else:
                resp = {"ok": False, "message": f"unknown command: {cmd}"}
            conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))


def run_self_test() -> int:
    """用本地 Mock 协议端验证 connect 与 --listen 两种模式、map_path 加载、附加字段捕获和对比汇总。"""
    with tempfile.TemporaryDirectory(prefix="logistics_probe_test_") as tmp:
        tmp_dir = Path(tmp)
        out_dir = tmp_dir / "dumps"
        map_file = tmp_dir / "roads_v2.json"
        map_file.write_text(json.dumps(_mock_roads_json(), ensure_ascii=False), encoding="utf-8")

        # 1) 验证 connect 模式 (inline roads + 动态障碍物 + 限速牌 + 额外字段)
        srv = socket.create_server(("127.0.0.1", 0))
        port1 = srv.getsockname()[1]

        def _serve_once() -> None:
            try:
                conn, _ = srv.accept()
                _mock_handle_session(conn, scenario_id="fw_v1", scenario_name="厂仓基础版", seed=101)
            finally:
                srv.close()

        t1 = threading.Thread(target=_serve_once, daemon=True)
        t1.start()
        args1 = argparse.Namespace(
            host="127.0.0.1",
            port=port1,
            timeout=2.0,
            listen=False,
            listen_timeout=5.0,
            once=True,
            max_scenes=1,
            sample_sec=0.35,
            out_dir=str(out_dir),
            close_smartcar=False,
        )
        rc1 = run_connect_loop(args1)
        t1.join(timeout=3.0)
        assert rc1 == 0, f"connect self-test failed rc={rc1}"

        # 2) 验证 --listen 模式（连续接入 2 个场景 + map_path 道路文件加载）
        probe_sock = socket.socket()
        probe_sock.bind(("127.0.0.1", 0))
        port2 = probe_sock.getsockname()[1]
        probe_sock.close()

        def _mock_players() -> None:
            for sid, sname, seed in (("fw_v2", "厂仓进阶版", 202), ("fw_v3", "厂仓专科版", 303)):
                deadline = time.monotonic() + 5.0
                conn = None
                while time.monotonic() < deadline:
                    try:
                        conn = socket.create_connection(("127.0.0.1", port2), timeout=0.5)
                        break
                    except OSError:
                        time.sleep(0.05)
                assert conn is not None, f"mock player failed to connect for {sid}"
                _mock_handle_session(
                    conn,
                    scenario_id=sid,
                    scenario_name=sname,
                    seed=seed,
                    map_path=str(map_file),
                    send_greeting=True,
                )

        t2 = threading.Thread(target=_mock_players, daemon=True)
        t2.start()
        args2 = argparse.Namespace(
            host="127.0.0.1",
            port=port2,
            timeout=2.0,
            listen=True,
            listen_timeout=5.0,
            once=False,
            max_scenes=2,
            sample_sec=0.25,
            out_dir=str(out_dir),
            close_smartcar=False,
        )
        rc2 = run_listen_loop(args2)
        t2.join(timeout=5.0)
        assert rc2 == 0, f"listen self-test failed rc={rc2}"

        # 3) 断言产出完整性（3 个独立场景 + 横向对比汇总 + 额外字段 + 限速牌 + 动态障碍物）
        scene_jsons = [p for p in sorted(out_dir.glob("*.json")) if p.name != "comparison_summary.json"]
        assert len(scene_jsons) == 3, f"expected 3 scene dumps, got {len(scene_jsons)}"
        comp_rows = json.loads((out_dir / "comparison_summary.json").read_text(encoding="utf-8"))
        assert len(comp_rows) == 3, f"expected 3 comparison rows, got {len(comp_rows)}"
        assert {r["scenario_id"] for r in comp_rows} == {"fw_v1", "fw_v2", "fw_v3"}

        for p in scene_jsons:
            d = json.loads(p.read_text(encoding="utf-8"))
            an = d["analysis"]
            assert an["roads_summary"]["road_count"] == 1
            assert len(an["vehicles"]) == 2
            assert an["observed_speed_limit_signs"], f"missing speed limit sign in {p.name}"
            assert an["moving_obstacles"], f"missing moving obstacle in {p.name}"
            assert "task.extra_task_meta" in an["extra_raw_keys"], f"missing extra raw key in {p.name}"
            assert "scene_static.extra_static_hint" in an["extra_raw_keys"]
            assert "scene_static.roads_omitted_count" not in an["extra_raw_keys"]
            assert "task_state_t0.extra_time_limit_s" in an["extra_raw_keys"]
            assert (p.with_name(p.stem + "_summary.txt")).exists()

        print("\n[SELF-TEST PASSED] connect(1 scene) + listen(2 scenes, map_path) + 3-scene comparison OK!", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AIC 厂仓物流多车协同场景只读信息提取探针")
    parser.add_argument("--host", default="127.0.0.1", help="多车服务地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=9100, help="多车服务端口（默认 9100）")
    parser.add_argument("--timeout", type=float, default=3.0, help="单次 RPC 超时秒数（默认 3.0）")
    parser.add_argument(
        "--listen",
        action="store_true",
        help="切换为 SDK 0.1.2 监听模式（Python 监听 9100 等待新版主动连接场景包接入）",
    )
    parser.add_argument("--listen-timeout", type=float, default=600.0, help="监听模式等待接入超时秒数（默认 600）")
    parser.add_argument("--once", action="store_true", help="提取 1 个场景后退出（默认循环等待下一局）")
    parser.add_argument("--max-scenes", type=int, default=0, help="最多提取 N 局后自动退出（0 表示不限，例如设 3）")
    parser.add_argument("--sample-sec", type=float, default=2.5, help="只读动态采样时长秒数（默认 2.5，用于测帧率和动障位移）")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="快照输出目录")
    parser.add_argument("--close-smartcar", action="store_true", help="每局采样完成后自动 taskkill SmartCar.exe（默认不关窗口）")
    parser.add_argument("--self-test", action="store_true", help="运行离线 Mock 自测（不连接仿真器）")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    try:
        if args.listen:
            return run_listen_loop(args)
        return run_connect_loop(args)
    except KeyboardInterrupt:
        print("\n[已停止] 收到 Ctrl+C，厂仓场景探针已安全退出。", flush=True)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
