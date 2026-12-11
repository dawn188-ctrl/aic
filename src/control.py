"""纵向与横向控制。

设计前提（来自赛规）：
- 加速度绝对值不超过 5 m/s²，每个场景元素额外加 10 分（附件一 1.2）。
  所以默认把加速度上限设成 5，宁慢不超——这 10 分是白给的。
- 未特别说明的场景默认限速 60 km/h，超速扣 10 分（附件一 1.3）。
- 多模态任务限速 30 km/h，超速扣 50 分（附件三 三(三)1）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

KMH = 1.0 / 3.6  # km/h -> m/s


@dataclass
class Control:
    """对应附件五 7.3 车辆控制信息，字段名与 SDK 保持一致。"""

    throttle: float = 0.0
    brake: float = 0.0
    steering: float = 0.0
    gear: int = 1          # 1=DRIVE
    left_blinker: bool = False
    right_blinker: bool = False
    double_flash: bool = False
    front_light: bool = False

    def clip(self) -> "Control":
        self.throttle = max(0.0, min(1.0, self.throttle))
        self.brake = max(0.0, min(1.0, self.brake))
        self.steering = max(-1.0, min(1.0, self.steering))
        return self


class PID:
    """带积分限幅和微分滤波的 PID。"""

    def __init__(self, kp: float, ki: float, kd: float,
                 out_min: float = -1.0, out_max: float = 1.0,
                 i_limit: float = 1.0):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.out_min, self.out_max = out_min, out_max
        self.i_limit = i_limit
        self._i = 0.0
        self._prev_err = 0.0

    def reset(self) -> None:
        self._i = 0.0
        self._prev_err = 0.0

    def __call__(self, error: float, dt: float) -> float:
        if dt <= 0:
            return 0.0
        self._i = max(-self.i_limit, min(self.i_limit, self._i + error * dt))
        d = (error - self._prev_err) / dt
        self._prev_err = error
        out = self.kp * error + self.ki * self._i + self.kd * d
        return max(self.out_min, min(self.out_max, out))


class AccelLimiter:
    """把目标速度限制在 |a| <= a_max 的可达范围内。

    这是拿那 10 分加分的关键：任何跳变的目标速度都要先过这一层。
    """

    def __init__(self, a_max: float = 5.0):
        self.a_max = a_max
        self._v = 0.0

    def reset(self, v: float = 0.0) -> None:
        self._v = v

    def step(self, target: float, dt: float) -> float:
        if dt <= 0:
            return self._v
        dv = self.a_max * dt
        self._v += max(-dv, min(dv, target - self._v))
        return self._v


class SpeedGovernor:
    """速度决策：限速 + 曲率限速 + 前车跟驰，三者取最小。"""

    def __init__(self, v_max_kmh: float = 60.0, a_lat_max: float = 3.0,
                 follow_gap: float = 5.0):
        self.v_max = v_max_kmh * KMH
        self.a_lat_max = a_lat_max
        self.follow_gap = follow_gap

    def limit_by_curvature(self, curvature: float) -> float:
        """v = sqrt(a_lat / k)，k 接近 0 时返回上限。"""
        k = abs(curvature)
        if k < 1e-6:
            return self.v_max
        return min(self.v_max, math.sqrt(self.a_lat_max / k))

    def limit_by_lead(self, gap: float, lead_speed: float) -> float:
        """简单跟驰：保持 5m 间隔，间隔越小目标速度越低。"""
        if gap >= self.follow_gap:
            return self.v_max
        ratio = max(0.0, gap / self.follow_gap)
        return max(0.0, min(lead_speed, self.v_max * ratio))

    def decide(self, curvature: float = 0.0, gap: float | None = None,
               lead_speed: float = 0.0, extra_limit: float | None = None) -> float:
        v = self.limit_by_curvature(curvature)
        if gap is not None:
            v = min(v, self.limit_by_lead(gap, lead_speed))
        if extra_limit is not None:
            v = min(v, extra_limit)
        return v


class LongitudinalController:
    """速度误差 -> 油门/刹车。低速大误差用油门，超速用刹车。"""

    def __init__(self, a_max: float = 5.0, deadband: float = 0.3):
        self.pid = PID(kp=0.8, ki=0.15, kd=0.05, out_min=-1.0, out_max=1.0)
        self.limiter = AccelLimiter(a_max)
        self.deadband = deadband

    def reset(self, v: float) -> None:
        self.pid.reset()
        self.limiter.reset(v)

    def step(self, target_speed: float, current_speed: float, dt: float) -> tuple[float, float]:
        """返回 (throttle, brake)。"""
        v_ref = self.limiter.step(target_speed, dt)
        err = v_ref - current_speed
        if abs(err) < self.deadband:
            return 0.0, 0.0
        u = self.pid(err, dt)
        if u >= 0:
            return min(1.0, u), 0.0
        return 0.0, min(1.0, -u)


class SteeringController:
    """把期望曲率换算成方向盘转角，按轴距做归一化。

    具体转向比与车辆动力学参数要等赛题包的 SDK 文档确认，先留成可配置项。
    """

    def __init__(self, wheelbase: float = 2.7, steer_ratio: float = 16.0,
                 max_wheel_angle_deg: float = 35.0):
        self.wheelbase = wheelbase
        self.steer_ratio = steer_ratio
        self.max_wheel = math.radians(max_wheel_angle_deg)

    def curvature_to_steering(self, curvature: float) -> float:
        """自行车模型：tan(delta) = L * k，delta 为前轮转角。"""
        delta = math.atan(self.wheelbase * curvature)
        delta = max(-self.max_wheel, min(self.max_wheel, delta))
        # 归一化到 [-1, 1]
        return delta / self.max_wheel


def speed_from_progress(path_length: float, remaining_time: float,
                        v_max: float, v_min: float = 2.0) -> float:
    """按剩余路程和剩余时间反推需要的最低巡航速度。

    用于"限时 100s 到达"这类任务：既不能超时，也不该冲太快。
    """
    if remaining_time <= 0:
        return v_max
    need = path_length / remaining_time
    return max(v_min, min(v_max, need * 1.15))  # 留 15% 余量
