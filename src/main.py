"""入口骨架。

结构分三层，换赛题只改 Policy，不动底层模块：

    PlatformAdapter  —— 和仿真平台打交道（读观测、发控制），SDK 相关代码只放这里
    Policy           —— 决策：算目标速度、目标曲率、要不要停车
    Runner           —— 主循环，控周期、算 dt、记录日志

现在 SDK 还没拿到，所以 Adapter 只写了一个假的 DemoAdapter 用于自测。
拿到赛题包后，照第 1 节的 TODO 补实现即可。
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass, field

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import AppConfig, DEFAULT                      # noqa: E402
from control import Control, LongitudinalController, SpeedGovernor, SteeringController  # noqa: E402
from geometry import Pose, Point, distance, project_on_path  # noqa: E402
from parking import ParkingProgress, ParkingSlot, StopDetector  # noqa: E402
from planning import PurePursuit, PurePursuitConfig, SpeedProfile  # noqa: E402


# ------------------------------------------------------------------ 1. 适配层

@dataclass
class Observation:
    """从平台读到的一帧数据，字段名对齐附件五 7.2。

    真实 SDK 里字段更多，这里只保留决策必需的部分，其余按需扩展。
    """

    pose: Pose = field(default_factory=Pose)
    speed: float = 0.0
    accel: float = 0.0
    gear: int = 1
    used_time: float = 0.0
    time_limit: float = 0.0
    end_point: Point | None = None
    obstacles: list[dict] = field(default_factory=list)
    lights: list[dict] = field(default_factory=list)
    trajectory: list[Point] = field(default_factory=list)


class PlatformAdapter:
    """平台适配接口。TODO: 按赛题包的 SDK 实现 read/write。"""

    def read(self) -> Observation:
        raise NotImplementedError

    def write(self, control: Control) -> None:
        raise NotImplementedError

    def close(self) -> None:
        pass


class DemoAdapter(PlatformAdapter):
    """假平台：一辆车沿 x 轴直行 40 米，用于跑通链路和自测。

    只用运动学单车模型，不追求真实，够验证控制链路就行。
    """

    def __init__(self, target_x: float = 40.0, dt: float = 0.05):
        self.dt = dt
        self.target_x = target_x
        self.pose = Pose(0.0, 0.0, 0.0)
        self.speed = 0.0
        self.accel = 0.0
        self.t = 0.0
        self.ctrl = Control()

    def read(self) -> Observation:
        return Observation(
            pose=Pose(self.pose.x, self.pose.y, self.pose.yaw),
            speed=self.speed,
            accel=self.accel,
            used_time=self.t,
            time_limit=100.0,
            end_point=(self.target_x, 0.0),
            trajectory=[(x, 0.0) for x in range(0, int(self.target_x) + 1, 2)],
        )

    def write(self, control: Control) -> None:
        self.ctrl = control

    def step(self) -> None:
        """推进一帧。油门给正向加速度，刹车给负向，加速度上限 5。"""
        a = (self.ctrl.throttle - self.ctrl.brake) * 5.0
        self.accel = a
        self.speed = max(0.0, self.speed + a * self.dt)
        # 自行车模型：yaw 变化 = v * tan(delta) / L
        steer_angle = self.ctrl.steering * math.radians(35.0)
        self.pose.yaw += self.speed * math.tan(steer_angle) / 2.7 * self.dt
        self.pose.x += self.speed * math.cos(self.pose.yaw) * self.dt
        self.pose.y += self.speed * math.sin(self.pose.yaw) * self.dt
        self.t += self.dt


# ------------------------------------------------------------------ 2. 决策层

class Policy:
    """把底层模块串起来的决策器。

    流程：跟路径 -> 算曲率限速 -> 算纵向控制 -> 判断是否该停。
    后续按赛题细分时，继承这个类重写 decide()，不要改底层模块。
    """

    def __init__(self, cfg: AppConfig | None = None):
        self.cfg = cfg or DEFAULT
        pp = PurePursuitConfig(
            lookahead_min=self.cfg.control.lookahead_min,
            lookahead_gain=self.cfg.control.lookahead_gain,
            lookahead_max=self.cfg.control.lookahead_max,
            wheelbase=self.cfg.vehicle.wheelbase,
        )
        self.pursuit = PurePursuit(pp)
        self.profile = SpeedProfile(
            v_max_kmh=self.cfg.speed_limit_kmh(),
            a_lat_max=self.cfg.control.a_lat_max,
        )
        self.governor = SpeedGovernor(
            v_max_kmh=self.cfg.speed_limit_kmh(),
            a_lat_max=self.cfg.control.a_lat_max,
            follow_gap=self.cfg.control.follow_gap,
        )
        self.longitudinal = LongitudinalController(a_max=self.cfg.limit.accel_comfort)
        self.steering = SteeringController(
            wheelbase=self.cfg.vehicle.wheelbase,
            steer_ratio=self.cfg.vehicle.steer_ratio,
            max_wheel_angle_deg=self.cfg.vehicle.max_wheel_angle_deg,
        )
        self.stop_detector = StopDetector()
        self.parking = ParkingProgress()
        self._path: list[Point] = []
        self._done = False

    # -- 路径 ------------------------------------------------------
    def set_path(self, path: list[Point]) -> None:
        self._path = path

    def _ensure_path(self, obs: Observation) -> list[Point]:
        """优先用平台给的推荐轨迹，没有就用观测里的路线。"""
        if obs.trajectory:
            self._path = obs.trajectory
        return self._path

    # -- 主决策 ----------------------------------------------------
    def decide(self, obs: Observation, dt: float) -> Control:
        control = Control()
        path = self._ensure_path(obs)

        # 到终点就停住，并按剩余距离反推允许速度
        d_goal: float | None = None
        if obs.end_point is not None:
            d_goal = distance((obs.pose.x, obs.pose.y), obs.end_point)
            if d_goal < 1.0 and obs.speed < 0.3:
                control.brake = 1.0
                control.gear = 3  # PARKING
                self._done = True
                return control

        # 路径跟随
        if len(path) >= 2:
            k = self.pursuit.curvature(obs.pose, path, obs.speed)
            target_v = self.profile.at(k)
            control.steering = self.steering.curvature_to_steering(k)
        else:
            target_v = self.cfg.speed_limit_kmh() / 3.6

        # 纵向
        target_v = self.governor.decide(extra_limit=target_v)

        # 终点减速：既限目标速度，也做"来不及就硬刹"的兜底
        if d_goal is not None:
            a_dec = 2.5
            if obs.speed ** 2 > 2.0 * a_dec * max(d_goal - 0.2, 0.0):
                control.brake = 1.0
                control.throttle = 0.0
                return control.clip()
            target_v = min(target_v, math.sqrt(2.0 * a_dec * max(d_goal - 0.3, 0.0)))
        throttle, brake = self.longitudinal.step(target_v, obs.speed, dt)
        control.throttle, control.brake = throttle, brake

        # 停稳判定（供需要保持 5s 的题用）
        self.stop_detector.step(obs.speed, obs.accel, dt)

        return control.clip()

    @property
    def finished(self) -> bool:
        return self._done


# ------------------------------------------------------------------ 3. 主循环

class Runner:
    def __init__(self, adapter: PlatformAdapter, policy: Policy, dt: float = 0.05,
                 max_steps: int = 6000, verbose: bool = False):
        self.adapter = adapter
        self.policy = policy
        self.dt = dt
        self.max_steps = max_steps
        self.verbose = verbose

    def run(self) -> dict:
        for step in range(self.max_steps):
            obs = self.adapter.read()
            control = self.policy.decide(obs, self.dt)
            self.adapter.write(control)
            if hasattr(self.adapter, "step"):
                self.adapter.step()          # DemoAdapter 用；真实平台由平台推进

            if self.verbose and step % 20 == 0:
                print(f"[{step:4d}] x={obs.pose.x:6.2f} v={obs.speed:5.2f} "
                      f"thr={control.throttle:.2f} brk={control.brake:.2f} "
                      f"str={control.steering:+.3f}")

            if self.policy.finished:
                return {"steps": step, "used_time": obs.used_time, "done": True}

        return {"steps": self.max_steps, "done": False}


# ------------------------------------------------------------------ 4. 自测

def selftest() -> int:
    """不依赖 SDK 的自测：直行 40 米，检查能否到点、加速度是否超标。"""
    cfg = AppConfig()
    cfg.mode = "element"
    adapter = DemoAdapter(target_x=40.0, dt=cfg.dt)
    policy = Policy(cfg)
    max_a = 0.0
    max_v = 0.0

    runner = Runner(adapter, policy, dt=cfg.dt, max_steps=4000)
    for step in range(4000):
        obs = adapter.read()
        control = policy.decide(obs, cfg.dt)
        adapter.write(control)
        adapter.step()
        max_a = max(max_a, abs(adapter.accel))
        max_v = max(max_v, adapter.speed)
        if policy.finished:
            break

    print(f"用时      : {adapter.t:.2f} s")
    print(f"终态位置  : x={adapter.pose.x:.2f} y={adapter.pose.y:.2f}")
    print(f"最大加速度: {max_a:.2f} m/s²  (赛规要求 <= 5.0)")
    print(f"最高速度  : {max_v * 3.6:.1f} km/h  (限速 {cfg.speed_limit_kmh():.0f})")

    ok = abs(adapter.pose.x - 40.0) < 0.6 and max_a <= 5.0
    print("结果      :", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="AIC 仿真赛算法入口")
    parser.add_argument("--selftest", action="store_true", help="跑不依赖 SDK 的自测")
    parser.add_argument("--mode", default="element",
                        choices=["element", "continuous", "multimodal", "logistics"])
    args = parser.parse_args(argv)

    if args.selftest:
        return selftest()

    cfg = AppConfig()
    cfg.mode = args.mode
    # TODO: 换成真实 SDK 适配器，例如
    #   from sdk import Client
    #   adapter = SDKAdapter(Client())
    adapter = DemoAdapter()
    policy = Policy(cfg)
    result = Runner(adapter, policy, dt=cfg.dt, verbose=True).run()
    print("结束:", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
