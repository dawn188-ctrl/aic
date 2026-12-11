"""轨迹规划与跟随。

赛规里能用上的几种路径来源：
- `route`：场景静态数据给的全局路线（list[Vector3]）
- `trajectory`：仿真动态信息里的推荐轨迹（list[Vector3]）
- `lane_data[*].path_point`：车道中心线（list[Vector2]）

跟随用 Pure Pursuit：横向误差小、参数少、不需要整车模型，赛场上最省调参时间。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

from geometry import Pose, Point, distance, point_at_s, project_on_path, wrap_to_pi


@dataclass
class PurePursuitConfig:
    lookahead_min: float = 4.0      # 最小前视距离（米）
    lookahead_gain: float = 0.6     # 速度越高看得越远
    lookahead_max: float = 15.0
    wheelbase: float = 2.7


class PurePursuit:
    """纯跟踪横向控制器。"""

    def __init__(self, cfg: PurePursuitConfig | None = None):
        self.cfg = cfg or PurePursuitConfig()

    def lookahead(self, speed: float) -> float:
        d = self.cfg.lookahead_min + self.cfg.lookahead_gain * abs(speed)
        return max(self.cfg.lookahead_min, min(self.cfg.lookahead_max, d))

    def curvature(self, pose: Pose, path: Sequence[Point], speed: float) -> float:
        """返回期望曲率 k，交给 SteeringController 转成方向盘。"""
        proj = project_on_path((pose.x, pose.y), path)
        if proj is None:
            return 0.0
        target = point_at_s(path, proj.s + self.lookahead(speed))
        if target is None:
            return 0.0

        # 前视点在自车坐标系下的位置
        dx = target[0] - pose.x
        dy = target[1] - pose.y
        c, s = math.cos(-pose.yaw), math.sin(-pose.yaw)
        lx = dx * c - dy * s
        ly = dx * s + dy * c
        d2 = lx * lx + ly * ly
        if d2 < 1e-6:
            return 0.0
        # 圆弧曲率：k = 2*ly / d^2
        return 2.0 * ly / d2

    def heading_error(self, pose: Pose, path: Sequence[Point]) -> float:
        proj = project_on_path((pose.x, pose.y), path)
        if proj is None:
            return 0.0
        return wrap_to_pi(proj.tangent - pose.yaw)


class SpeedProfile:
    """按曲率生成速度上限，再叠加赛规限速。"""

    def __init__(self, v_max_kmh: float = 60.0, a_lat_max: float = 3.0):
        self.v_max = v_max_kmh / 3.6
        self.a_lat_max = a_lat_max

    def at(self, curvature: float) -> float:
        k = abs(curvature)
        if k < 1e-6:
            return self.v_max
        return min(self.v_max, math.sqrt(self.a_lat_max / k))

    def over_path(self, path: Sequence[Point], window: int = 5) -> list[float]:
        """整条路径的速度剖面，取前方窗口内最小曲率限速，提前减速。"""
        from geometry import curvature_at

        out = []
        for i in range(len(path)):
            k_max = 0.0
            for j in range(i, min(i + window, len(path))):
                k_max = max(k_max, curvature_at(path, j))
            out.append(self.at(k_max))
        return out


def stop_distance(v: float, a_dec: float = 3.0) -> float:
    """当前速度下的刹车距离，判断要不要提前减速。"""
    return v * v / (2.0 * max(a_dec, 1e-3))


def should_start_braking(distance_to_stop_line: float, v: float,
                         a_dec: float = 3.0, margin: float = 2.0) -> bool:
    return distance_to_stop_line <= stop_distance(v, a_dec) + margin
