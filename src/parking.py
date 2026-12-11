"""停车判定与停车精度评分。

赛规里所有"停"类任务都要求：速度、加速度均为 0，保持 5s
（附件一 2.2 / 2.4 / 2.16 / 2.21-2.24）。位置误差的扣分公式分两档：
- 100 分题：扣 10 * max(e - 0.2, 0)
- 200 分题：扣 20 * max(e - 0.2, 0)

所以 0.2 米是免费容差，小于它一分不扣。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from geometry import Point, distance


@dataclass
class StopRequirement:
    """停稳判定的阈值，可按赛题微调。"""

    speed_eps: float = 0.05      # m/s
    accel_eps: float = 0.05      # m/s²
    hold_seconds: float = 5.0


class StopDetector:
    """判断"停稳并保持 N 秒"是否达成。"""

    def __init__(self, req: StopRequirement | None = None):
        self.req = req or StopRequirement()
        self._held = 0.0

    def reset(self) -> None:
        self._held = 0.0

    @property
    def held(self) -> float:
        return self._held

    def step(self, speed: float, accel: float, dt: float) -> bool:
        if abs(speed) <= self.req.speed_eps and abs(accel) <= self.req.accel_eps:
            self._held += dt
        else:
            self._held = 0.0
        return self._held >= self.req.hold_seconds

    def remaining(self) -> float:
        return max(0.0, self.req.hold_seconds - self._held)


def parking_position_penalty(error_m: float, full_score: int = 100,
                             free_tolerance: float = 0.2) -> float:
    """按赛规算停车位置扣分。

    full_score=100 时每米扣 10 分，=200 时每米扣 20 分。
    """
    per_meter = 10.0 if full_score <= 100 else 20.0
    return per_meter * max(error_m - free_tolerance, 0.0)


@dataclass
class ParkingSlot:
    """车位几何，用于判断是否真的停进车位里。"""

    center: Point
    yaw: float               # 车位朝向（弧度）
    length: float = 6.0      # 沿车位纵深
    width: float = 2.8       # 横向宽度

    def contains(self, point: Point, margin: float = 0.0) -> bool:
        dx = point[0] - self.center[0]
        dy = point[1] - self.center[1]
        c, s = math.cos(-self.yaw), math.sin(-self.yaw)
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        return (abs(lx) <= self.width / 2 + margin
                and abs(ly) <= self.length / 2 + margin)

    def alignment_error(self, pose_yaw: float) -> float:
        """车头与车位朝向的夹角误差（弧度），倒库时要对齐。"""
        d = pose_yaw - self.yaw
        while d > math.pi:
            d -= 2 * math.pi
        while d <= -math.pi:
            d += 2 * math.pi
        return d


@dataclass
class ParkingProgress:
    """一次泊车任务的阶段状态，供决策层查询。"""

    state: str = "approach"      # approach -> align -> insert -> hold -> done
    hold_time: float = 0.0
    last_error: float = float("inf")
    history: list[float] = field(default_factory=list)

    def update(self, error: float, stopped: bool, dt: float) -> None:
        self.last_error = error
        self.history.append(error)
        if stopped:
            self.hold_time += dt
            self.state = "hold"
        elif self.state == "hold":
            self.hold_time = 0.0
            self.state = "insert"


def parallel_parking_entry(slot: ParkingSlot, start: Point,
                           rear_overhang: float = 1.0) -> list[Point]:
    """平行泊车的一段式入位参考点（两段式圆弧的简化版）。

    TODO: 拿到赛题包的车辆最小转弯半径后，换成精确的两段圆弧几何。
    此处只给出"先斜插、再回正"的三个关键点，供 Pure Pursuit 跟随。
    """
    cx, cy = slot.center
    c, s = math.cos(slot.yaw), math.sin(slot.yaw)
    # 车位中心往前偏移半个车长
    target = (cx + c * (slot.length / 2 - rear_overhang),
              cy + s * (slot.length / 2 - rear_overhang))
    mid = ((start[0] + target[0]) / 2 + (-s) * 1.5,
           (start[1] + target[1]) / 2 + c * 1.5)
    return [start, mid, target]
