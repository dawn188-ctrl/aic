"""集中配置。

所有"要调的参数"都放这里，别散在各模块里——赛场上改参数只开一个文件。
标 TODO 的项需要等赛题包或实测后再定。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class VehicleConfig:
    """车辆尺寸与动力学。附件五 3.3 给了 length/width/height 字段。"""

    length: float = 4.6
    width: float = 1.85
    height: float = 1.5
    wheelbase: float = 2.7          # TODO: 按 SDK 文档或实测确认
    max_wheel_angle_deg: float = 35.0
    steer_ratio: float = 16.0       # 方向盘 -> 前轮的角度比


@dataclass
class LimitConfig:
    """赛规里的硬性限速，直接抄自规则，别改。"""

    default_kmh: float = 60.0       # 附件一 1.3：未特别说明默认 60km/h
    multimodal_kmh: float = 30.0    # 附件三：多模态任务 30km/h
    logistics_kmh: float = 30.0     # 附件四：厂仓物流 30km/h
    accel_max: float = 5.0          # 附件一 1.2：|a| <= 5 才加分
    accel_comfort: float = 3.0      # 实际用更保守的值，留余量


@dataclass
class ControlConfig:
    lookahead_min: float = 4.0
    lookahead_gain: float = 0.6
    lookahead_max: float = 15.0
    a_lat_max: float = 3.0
    follow_gap: float = 5.0         # 附件一 2.3：跟车保持 5m
    stop_free_tolerance: float = 0.2  # 停车位置免费容差（米）
    hold_seconds: float = 5.0       # 停稳保持时间


@dataclass
class AppConfig:
    vehicle: VehicleConfig = field(default_factory=VehicleConfig)
    limit: LimitConfig = field(default_factory=LimitConfig)
    control: ControlConfig = field(default_factory=ControlConfig)

    # 当前处于哪类赛题，决定用哪套限速
    mode: str = "element"           # element | continuous | multimodal | logistics
    dt: float = 0.05                # 控制周期（秒），训练端 30 帧时约 0.033

    def speed_limit_kmh(self) -> float:
        if self.mode in ("multimodal", "logistics"):
            return self.limit.multimodal_kmh
        return self.limit.default_kmh


DEFAULT = AppConfig()
