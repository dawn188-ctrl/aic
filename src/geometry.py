"""几何与坐标工具。

只依赖标准库 math，不引入 numpy，保证在赛场的任何 Python 环境里都能跑。

约定：
- 角度内部一律用 **弧度**，只有和 SDK 交换数据时才用 `deg2rad` / `rad2deg` 转换。
- SDK 的 `ori_x / ori_y / ori_z` 是**角度制**（附件五 3.1），这是最容易踩的坑。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple

Point = Tuple[float, float]


# ---------------------------------------------------------------- 角度

def deg2rad(d: float) -> float:
    return d * math.pi / 180.0


def rad2deg(r: float) -> float:
    return r * 180.0 / math.pi


def wrap_to_pi(angle: float) -> float:
    """把角度归一化到 (-pi, pi]，避免转向角累计超过一圈。"""
    while angle > math.pi:
        angle -= 2.0 * math.pi
    while angle <= -math.pi:
        angle += 2.0 * math.pi
    return angle


# ---------------------------------------------------------------- 位姿

@dataclass
class Pose:
    """平面位姿。x/y 单位米，yaw 单位弧度，yaw=0 指向 +x。"""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    @classmethod
    def from_sdk(cls, pos_x: float, pos_y: float, ori_z_deg: float) -> "Pose":
        """SDK 的 ori_z 是角度制，这里统一转成弧度。"""
        return cls(pos_x, pos_y, deg2rad(ori_z_deg))

    def to_sdk_yaw(self) -> float:
        """输出给 SDK 时如果某个字段要求角度制，用这个。"""
        return rad2deg(self.yaw)


def world_to_ego(point: Point, ego: Pose) -> Point:
    """世界坐标 -> 自车坐标系（自车为原点，车头为 +x）。"""
    dx = point[0] - ego.x
    dy = point[1] - ego.y
    c, s = math.cos(-ego.yaw), math.sin(-ego.yaw)
    return dx * c - dy * s, dx * s + dy * c


def ego_to_world(point: Point, ego: Pose) -> Point:
    """自车坐标 -> 世界坐标。"""
    c, s = math.cos(ego.yaw), math.sin(ego.yaw)
    return ego.x + point[0] * c - point[1] * s, ego.y + point[0] * s + point[1] * c


def distance(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def signed_lateral_offset(point: Point, ego: Pose) -> float:
    """点在自车坐标系下的横向偏移，正为左、负为右（判断压线用）。"""
    return world_to_ego(point, ego)[1]


# ---------------------------------------------------------------- 折线

@dataclass
class Projection:
    """点在折线上的投影结果。"""

    index: int          # 最近点所在线段起点下标
    s: float            # 沿折线的弧长（米）
    lateral: float      # 横向偏移，正左负右
    point: Point        # 投影点世界坐标
    tangent: float      # 该处切向角（弧度）


def cumulative_lengths(path: Sequence[Point]) -> list[float]:
    acc = [0.0]
    for i in range(1, len(path)):
        acc.append(acc[-1] + distance(path[i - 1], path[i]))
    return acc


def project_on_path(point: Point, path: Sequence[Point]) -> Projection | None:
    """把点投影到折线上，返回弧长、横向偏移和切向角。

    折线通常来自车道中心线 `path_point` 或推荐轨迹 `trajectory`。
    """
    if len(path) < 2:
        return None

    lengths = cumulative_lengths(path)
    best = None
    for i in range(len(path) - 1):
        ax, ay = path[i]
        bx, by = path[i + 1]
        vx, vy = bx - ax, by - ay
        seg_len2 = vx * vx + vy * vy
        if seg_len2 < 1e-12:
            continue
        t = ((point[0] - ax) * vx + (point[1] - ay) * vy) / seg_len2
        t = max(0.0, min(1.0, t))
        px, py = ax + t * vx, ay + t * vy
        d = math.hypot(point[0] - px, point[1] - py)
        if best is None or d < best[0]:
            tangent = math.atan2(vy, vx)
            # 叉积判断左右
            cross = vx * (point[1] - ay) - vy * (point[0] - ax)
            lateral = d if cross > 0 else -d
            best = (d, Projection(i, lengths[i] + t * math.sqrt(seg_len2),
                                  lateral, (px, py), tangent))
    return best[1] if best else None


def point_at_s(path: Sequence[Point], s: float) -> Point | None:
    """取折线上弧长 s 处的点，用于 Pure Pursuit 的前视点。"""
    if len(path) < 2:
        return None
    lengths = cumulative_lengths(path)
    if s <= 0:
        return path[0]
    if s >= lengths[-1]:
        return path[-1]
    for i in range(len(path) - 1):
        if lengths[i] <= s <= lengths[i + 1]:
            seg = lengths[i + 1] - lengths[i]
            t = 0.0 if seg < 1e-9 else (s - lengths[i]) / seg
            return (path[i][0] + t * (path[i + 1][0] - path[i][0]),
                    path[i][1] + t * (path[i + 1][1] - path[i][1]))
    return path[-1]


def curvature_at(path: Sequence[Point], index: int) -> float:
    """用相邻三点估算曲率，转弯限速用。"""
    if len(path) < 3:
        return 0.0
    i = max(1, min(index, len(path) - 2))
    a, b, c = path[i - 1], path[i], path[i + 1]
    ab = distance(a, b)
    bc = distance(b, c)
    ca = distance(c, a)
    denom = ab * bc * ca
    if denom < 1e-9:
        return 0.0
    # 海伦公式求三角形面积，再用 4A/(abc) 得曲率
    p = (ab + bc + ca) / 2.0
    area2 = p * (p - ab) * (p - bc) * (p - ca)
    if area2 <= 0:
        return 0.0
    area = math.sqrt(area2)
    return 4.0 * area / denom


def resample(path: Sequence[Point], step: float) -> list[Point]:
    """按固定间距重采样折线，让控制器的前视距离不受原始点密度影响。"""
    if len(path) < 2 or step <= 0:
        return list(path)
    total = cumulative_lengths(path)[-1]
    n = max(2, int(total / step) + 1)
    out = []
    for k in range(n):
        p = point_at_s(path, k * total / (n - 1))
        if p:
            out.append(p)
    return out


def bbox(points: Iterable[Point]) -> tuple[float, float, float, float]:
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return min(xs), min(ys), max(xs), max(ys)
