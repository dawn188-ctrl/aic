"""Standalone entry point for AIC Factory-Warehouse multi-vehicle scenarios (v1/v2/v3+).

Usage:
  python -B main.py                 # Default listen mode, cruise 5.5 m/s
  python -B main.py --cruise 7.0    # Higher cruise target (after dynamics calibration)
  python -B main.py --connect       # Legacy server-listening scene mode
  python -B main.py --hold          # Read-only interface check (vehicles stay parked)
  python -B main.py --calib         # Safe 10 s straight-line throttle/brake dynamics probe
"""

from __future__ import annotations

import argparse
from contextlib import suppress
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Prevent local HTTP/HTTPS proxies from interfering with 127.0.0.1 RPC traffic.
os.environ["NO_PROXY"] = os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
for _proxy_key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
    os.environ.pop(_proxy_key, None)

from scheduler import LogisticsFleet


def _to_dict(model: Any) -> Any:
    if isinstance(model, dict):
        return model
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    return model


def _redact_sample(obj: dict[str, Any]) -> dict[str, Any]:
    """Capture structural schema & kinematics of newly observed object types (preserve hint for diagnostics)."""
    out = dict(obj)
    if out.get("observation_token"):
        out["observation_token"] = "<token>"
    return out


def _run_calibration(
    api: Any,
    control_cls: Any,
    drive_gear: Any,
    ids: list[str],
    info_map: dict[str, dict[str, Any]],
    log: Any,
) -> None:
    """Safe ~10 s straight-line pedal step test (stays within ~14 m of spawn, before first junction)."""
    log("calib_start", vehicles=len(ids))
    t0 = time.monotonic()
    while True:
        step_t0 = time.monotonic()
        now = step_t0 - t0
        states = [_to_dict(s) for s in api.get_vehicle_states()]
        controls: dict[str, Any] = {}
        row: dict[str, Any] = {}
        for s in states:
            vid = str(s["vehicle_id"])
            v = float(s["speed_mps"])
            ctrl = control_cls()
            ctrl.gear = drive_gear
            ctrl.steering = 0.0
            # Phase 1 (0..3.5s): gentle throttle; Phase 2 (3.5..6.5s): 0.25 brake; Phase 3 (6.5..10s): hold.
            if now < 3.5:
                is_cargo = str(info_map[vid].get("role", "")).lower() == "cargo"
                ctrl.throttle = 0.06 if is_cargo else 0.025
                ctrl.brake = 0.0
            elif now < 6.5:
                ctrl.throttle = 0.0
                ctrl.brake = 0.25 if v > 0.1 else 0.14
            else:
                ctrl.throttle = 0.0
                ctrl.brake = 0.14
            controls[vid] = ctrl
            pose = s["pose"]
            row[vid] = {
                "role": info_map[vid].get("role"),
                "xy": [round(pose["pos_x"], 2), round(pose["pos_y"], 2)],
                "v": round(v, 3),
                "thr": ctrl.throttle,
                "brk": ctrl.brake,
            }
        api.set_vehicle_controls(controls)
        log("calib", t=round(now, 3), cars=row)
        if now >= 9.0:
            break
        time.sleep(max(0.0, (1.0 / 15.0) - (time.monotonic() - step_t0)))
    log("calib_done")


def run_session(
    api: Any,
    control_cls: Any,
    drive_gear: Any,
    command_error: type[BaseException],
    log: Any,
    *,
    listen: bool = True,
    hold: bool = False,
    calib: bool = False,
    cruise_mps: float = 5.5,
    reverse_gear: Any = None,
) -> None:
    ids: list[str] = []
    try:
        if listen:
            api.start_listening()
            print("等待厂仓场景主动连接，请在客户端启动训练场景...", flush=True)
        else:
            api.connect()

        task = _to_dict(api.get_task())
        static = _to_dict(api.get_scene_static_data())
        ids = [str(v["vehicle_id"]) for v in (static.get("vehicles") or [])]
        info_map = {str(v["vehicle_id"]): v for v in (static.get("vehicles") or [])}

        if calib:
            _run_calibration(api, control_cls, drive_gear, ids, info_map, log)
            return

        fleet = LogisticsFleet(task, static, cruise_mps=cruise_mps)
        log(
            "start",
            scenario=task.get("scenario_id"),
            seed=task.get("instance_seed"),
            vehicles=len(ids),
            lanes=len(fleet.graph.lanes),
            speed_limit_lanes=sum(1 for ln in fleet.graph.lanes.values() if ln.is_speed_limit),
            lights=len(fleet.graph.lit_roads),
            arms=len(fleet.graph.arms),
            static_closed=len(fleet.graph.static_closed),
            avoid_lanes=len(fleet.graph.avoid_cones),
            short_turns=len(fleet.graph.short_turn_arcs),
            actions=sorted(fleet.allowed_actions),
            cruise_mps=cruise_mps,
            hold=hold,
        )

        aliases = {vid: str(i + 1) for i, vid in enumerate(ids)}
        seen_vis_types: set[str] = set()
        seen_obs_types: set[str] = set()
        seen_key_hints: set[tuple[str, str]] = set()
        seen_task_objs: set[str] = set()

        def interact_cb(vid: str, oid: str, action: str, payload: Any) -> bool:
            try:
                res = _to_dict(api.interact(vid, oid, action, payload))
            except command_error as exc:
                log("rejected", car=aliases.get(vid, vid), action=action, error=str(exc)[:160])
                return False
            sent_info = str((payload or {}).get("key", ""))[:64] if action == "submit_key" else ""
            log(
                "interaction",
                car=aliases.get(vid, vid),
                action=action,
                granted=bool(res.get("granted")),
                obj_state=res.get("object_state", ""),
                sent=sent_info,
                message=str(res.get("message") or "")[:160],
            )
            return bool(res.get("granted"))

        t0 = time.monotonic()
        last_seq = 0
        last_print = -1.0
        last_stage: Any = None

        while True:
            loop_t0 = time.monotonic()
            states = [_to_dict(s) for s in api.get_vehicle_states()]
            obs = {vid: _to_dict(api.get_observation(vid)) for vid in ids}
            task_state = _to_dict(api.get_task_state())

            # Log first-seen structural schema for each dynamic visible_object / native obstacle type.
            for vid, ob in obs.items():
                for vo in ob.get("visible_objects") or []:
                    vtype = str(vo.get("object_type", "unknown"))
                    if vtype not in seen_vis_types:
                        seen_vis_types.add(vtype)
                        log("vis_schema", car=aliases.get(vid, vid), kind=vtype, sample=_redact_sample(vo))
                    if any(k in vtype.lower() for k in ("signal", "roadblock", "berth", "dest")):
                        oid_v = str(vo.get("object_id", ""))
                        pos_v = vo.get("position")
                        if oid_v and pos_v and oid_v not in seen_task_objs:
                            seen_task_objs.add(oid_v)
                            log(
                                "obj_seen",
                                t=round(time.monotonic() - t0, 2),
                                car=aliases.get(vid, vid),
                                oid=oid_v,
                                kind=vtype,
                                name=str(vo.get("display_name", "")),
                                state=str(vo.get("state", "")),
                                xy=[round(float(pos_v["x"]), 2), round(float(pos_v["y"]), 2)],
                                dist=round(float(vo.get("distance_m", 0.0)), 2),
                            )
                    if str(vo.get("state", "")).lower() == "key_visible":
                        hk = (str(vo.get("object_id", "")), str(vo.get("hint", "")))
                        if hk not in seen_key_hints:
                            seen_key_hints.add(hk)
                            log(
                                "key_visible",
                                car=aliases.get(vid, vid),
                                oid=hk[0],
                                hint=hk[1][:120],
                                dist=round(float(vo.get("distance_m", 0.0)), 2),
                            )
                for no in ob.get("obstacles") or []:
                    otype = str(no.get("type", "unknown"))
                    if otype not in seen_obs_types:
                        seen_obs_types.add(otype)
                        log("obs_schema", car=aliases.get(vid, vid), kind=otype, sample=dict(no))

            phase = str(task_state.get("phase", ""))
            if phase.lower() in ("completed", "failed", "finished", "timeout", "ended"):
                log("finish", phase=phase)
                break

            now = time.monotonic() - t0
            try:
                if hold:
                    api.stop_vehicles(ids)
                else:
                    outs = fleet.tick(states, obs, task_state, now, interact_cb)
                    controls = {}
                    for vid, out in outs.items():
                        ctrl = control_cls()
                        ctrl.gear = (
                            reverse_gear
                            if (getattr(out, "reverse", False) and reverse_gear is not None)
                            else drive_gear
                        )
                        ctrl.throttle = float(out.throttle)
                        ctrl.brake = float(out.brake)
                        ctrl.steering = float(out.steering)
                        controls[vid] = ctrl
                    api.set_vehicle_controls(controls)
                    for dec in fleet.drain_decisions():
                        dec_out = dict(dec)
                        if "vid" in dec_out:
                            dec_out["car"] = aliases.get(str(dec_out.pop("vid")), "")
                        log("decision", **dec_out)
            except command_error as exc:
                msg_low = str(exc).lower()
                if any(w in msg_low for w in ("ended", "locked", "finished", "closed")):
                    log("finish", phase=phase or "Ended", detail=str(exc)[:160])
                    break
                raise

            if now - last_print >= 1.0 or fleet.stage_sig != last_stage:
                last_print = now
                last_stage = fleet.stage_sig
                car_rows: dict[str, Any] = {}
                for s in states:
                    vid = str(s["vehicle_id"])
                    p = s["pose"]
                    job = fleet.jobs.get(vid)
                    out = fleet.last_outputs.get(vid)
                    tr = fleet.trackers.get(vid)
                    car_rows[aliases.get(vid, vid)] = {
                        "role": fleet.vehicle_info[vid].get("role"),
                        "xy": [round(p["pos_x"], 2), round(p["pos_y"], 2)],
                        "yaw": round(p["ori_z"], 1),
                        "v": round(s["speed_mps"], 2),
                        "a": round(out.a_meas, 2) if out else 0.0,
                        "cte": round(out.cte, 2) if out else 0.0,
                        "job": job.name if job else "hold",
                        "reason": out.reason if out else "hold",
                        "v_tgt": round(out.target_speed, 2) if out else 0.0,
                        "pedals": [
                            round(out.throttle, 4),
                            round(out.brake, 4),
                            round(out.steering, 3),
                        ]
                        if out
                        else [],
                        "kb_kt_ks": [round(tr.k_brake, 1), round(tr.k_throttle, 1), round(tr.k_steer, 2)] if tr else [],
                        "gear": (2 if tr.in_high_gear else (1 if tr.upshift_phase == "IDLE" else tr.upshift_phase)) if tr else 1,
                        "goal": [round(v, 1) for v in job.path.points[-1]] if job else [],
                        "vis": sorted({str(o.get("object_type", "")) for o in (obs[vid].get("visible_objects") or [])}),
                    }
                log(
                    "frame",
                    t=round(now, 2),
                    phase=phase,
                    verified=task_state.get("verified_signal_count", 0),
                    scanned=fleet.scanned,
                    scan_open=fleet.scan_open,
                    owner=aliases.get(str(task_state.get("intersection_owner") or ""), ""),
                    closed=len(fleet.graph.forbidden_lanes),
                    checks_done=len(fleet.checkpoints_done),
                    passed=len(fleet.passed_cargo),
                    delivered=len(fleet.delivered_cargo),
                    loop_ms=round((time.monotonic() - loop_t0) * 1000.0, 1),
                    cars=car_rows,
                )
                for ev_raw in api.get_events(after_sequence=last_seq):
                    ev = _to_dict(ev_raw)
                    last_seq = max(last_seq, int(ev.get("sequence") or 0))
                    log(
                        "event",
                        seq=last_seq,
                        kind=ev.get("event_type"),
                        car=aliases.get(str(ev.get("vehicle_id") or ""), ""),
                        elapsed=ev.get("elapsed_seconds"),
                        msg=str(ev.get("message") or "")[:160],
                    )

            time.sleep(max(0.0, (1.0 / 15.0) - (time.monotonic() - loop_t0)))
    finally:
        if ids:
            with suppress(Exception):
                api.stop_vehicles(ids)
        with suppress(Exception):
            api.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect", action="store_true", help="主动连接旧版场景服务端模式")
    parser.add_argument("--hold", action="store_true", help="仅验证接口并保持停车")
    parser.add_argument("--calib", action="store_true", help="执行 9 秒直道动力/刹车安全标定")
    parser.add_argument("--cruise", type=float, default=9.0, help="直道目标速度上限 (m/s)，默认 9.0 (约 32 km/h；<=5.5 守 1 挡)")
    parser.add_argument("--port", type=int, default=9100, help="多车通信端口，默认 9100")
    args = parser.parse_args()

    if not (1.5 <= args.cruise <= 14.0):
        parser.error("--cruise 须在 1.5 ~ 14.0 m/s 之间")

    try:
        from metacar import GearMode, VehicleControl
        from metacar_multiagent import ScenarioCommandError, ScenarioTaskAPI
    except ImportError as exc:
        sys.stderr.write(
            f"[错误] 缺少 metacar-multiagent 0.1.4 依赖: {exc}\n"
            "请通过 run_logistics.bat 启动，或在当前环境安装 metacar-multiagent==0.1.4。\n"
        )
        return 2

    log_dir = Path(__file__).resolve().parent.parent / "logs" / "logistics_runs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jsonl"
    print(f"日志文件: {log_path}", flush=True)

    with log_path.open("w", encoding="utf-8") as stream:

        def log(tag: str, **fields: Any) -> None:
            record = {"tag": tag, **fields}
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            stream.flush()
            if tag == "frame":
                brief = " ".join(
                    f"{k}:{r['job']}/{r['reason']} v={r['v']:.1f} cte={r['cte']:+.2f}"
                    for k, r in fields["cars"].items()
                )
                print(
                    f"{fields['t']:6.1f}s {fields['phase']} sig={fields['verified']} "
                    f"scan={int(fields['scanned'])} pass={fields['passed']} deliv={fields['delivered']} | {brief}",
                    flush=True,
                )
            elif tag == "decision":
                if fields.get("kind") in ("high_detour", "signal_milestone"):
                    print("decision", fields, flush=True)
            elif tag not in ("vis_schema", "obs_schema"):
                print(tag, fields, flush=True)

        with suppress(PackageNotFoundError):
            log("sdk", multiagent=version("metacar-multiagent"), metacar=version("metacar"))

        api = ScenarioTaskAPI(host="127.0.0.1", port=args.port, listen=not args.connect, timeout=5.0)
        try:
            run_session(
                api,
                VehicleControl,
                GearMode.DRIVE,
                ScenarioCommandError,
                log,
                listen=not args.connect,
                hold=args.hold,
                calib=args.calib,
                cruise_mps=args.cruise,
                reverse_gear=GearMode.REVERSE,
            )
        except KeyboardInterrupt:
            log("interrupted")
        except Exception as exc:
            log("error", error=type(exc).__name__, detail=str(exc)[:200])
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
