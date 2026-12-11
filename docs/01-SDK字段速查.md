# SDK 字段速查表（附件五 · 智能驾驶仿真单车系统数据模型）

> 来源：竞赛规则 PDF 第 44–48 页。正式赛按题加载字段权限，**未在白名单里的字段读不到**，以赛题包发布的 SDK 版本为准。
> 本表用于赛前熟悉字段名，比赛时以本地导出的这份文件为准。

## 1. 基础数学类型

| 类型 | 说明 |
|---|---|
| `Vector3` | 三维向量，通常表示 x, y, z 坐标 |
| `Vector2` | 二维向量，通常表示 x, y 坐标 |

## 2. 场景与道路

### 2.1 子场景信息 SubSceneInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `sub_scene_name` | str | 子场景名称 |
| `start_point` | Vector3 | 起点 |
| `end_point` | Vector3 | 终点 |

### 2.2 道路线类型 LineType（枚举）

| 名称 | 值 | 说明 |
|---|---|---|
| `MIDDLE_LINE` | 1 | 中线 |
| `SIDE_LINE` | 2 | 侧线 |
| `SOLID_LINE` | 3 | 实线 |
| `STOP_LINE` | 4 | 停止线 |
| `ZEBRA_CROSSING` | 5 | 斑马线 |
| `DASH_LINE` | 6 | 虚线 |

### 2.3 边界信息 BorderInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `border_type` | LineType | 边界类型 |
| `path_point` | list[Vector2] | 组成边界线的点，间隔约 3–5 米 |

### 2.4 车道信息 LaneInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 车道 ID |
| `left_border` | BorderInfo | 左侧边界 |
| `right_border` | BorderInfo | 右侧边界 |
| `left_lane` | str | 左侧车道 ID |
| `right_lane` | str | 右侧车道 ID |
| `width` | float | 车道宽度 |
| `path_point` | list[Vector2] | 车道中心线 |

### 2.5 道路驾驶类型 DrivingType（枚举）

| 名称 | 值 | 说明 |
|---|---|---|
| `MOTOR_VEHICLE_ALLOWED` | 1 | 机动车可行驶 |
| `NON_MOTOR_VEHICLE_ALLOWED` | 2 | 非机动车可行驶 |
| `PEDESTRIAN_ALLOWED` | 3 | 行人可行 |

### 2.6 交通标志类型 TrafficSign（枚举)

| 名称 | 值 | 说明 |
|---|---|---|
| `NO_SIGN` | 0 | 无标志 |
| `SPEED_LIMIT_SIGN` | 1 | 限速标志 |
| `STOP_SIGN` | 2 | 停止标志 |
| `V2X_SIGN` | 3 | V2X 标志 |

### 2.7 道路信息 RoadInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 道路 ID |
| `begin_pos` | Vector3 | 起点 |
| `end_pos` | Vector3 | 终点 |
| `driving_type` | DrivingType | 行驶类型 |
| `traffic_sign` | TrafficSign | 交通标志 |
| `stop_line` | list[Vector2] | 停止线位置 |
| `predecessor` | list[str] | 前驱道路 ID |
| `successor` | list[str] | 后继道路 ID |
| `lane_data` | list[LaneInfo] | 车道信息 |

### 2.8 场景静态数据

| 字段 | 类型 | 说明 |
|---|---|---|
| `route` | list[Vector3] | 路线 |
| `road_lines` | list[RoadInfo] | 道路信息 |
| `sub_scenes` | list[SubSceneInfo] | 子场景信息 |

## 3. 车辆与位置

### 3.1 位姿信息 PoseGnss

| 字段 | 类型 | 说明 |
|---|---|---|
| `pos_x` / `pos_y` / `pos_z` | float | 位置（米） |
| `vel_x` / `vel_y` / `vel_z` | float | 速度 |
| `ori_x` / `ori_y` / `ori_z` | float | 欧拉角（**单位：角度，不是弧度**） |

### 3.2 档位模式 GearMode（枚举）

| 名称 | 值 | 说明 |
|---|---|---|
| `NEUTRAL` | 0 | 空档 |
| `DRIVE` | 1 | 前进档 |
| `REVERSE` | 2 | 倒车档 |
| `PARKING` | 3 | 停车档 |

### 3.3 主车信息 MainVehicleInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `main_vehicle_id` | int | 主车 ID |
| `speed` | float | 车速 |
| `gear` | GearMode | 档位 |
| `throttle` | float | 油门 |
| `brake` | float | 刹车 |
| `steering` | float | 方向盘 |
| `length` / `width` / `height` | float | 尺寸 |
| `signal_light_left_blinker` | bool | 左转向灯 |
| `signal_light_right_blinker` | bool | 右转向灯 |
| `signal_light_double_flash` | bool | 双闪 |
| `signal_light_brake_light` | bool | 刹车灯 |
| `signal_light_front_light` | bool | 前灯 |

## 4. 传感器

### 4.1 摄像头信息 CameraInfo（原文拼作 CamaraInfo）

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 摄像头 ID |
| `position` | Vector3 | 位置 |
| `angle` | EulerAngle | 角度 |
| `fov` | float | 视场角 |
| `intrinsic_matrix` | list[float] | 内参矩阵 |
| `image_w` / `image_h` | int | 图像宽高 |

### 4.2 传感器信息 SensorInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `ego_rgb_cams` | list[CameraInfo] | 主车摄像头 |
| `v2x_cams` | list[CameraInfo] | V2X 摄像头 |

## 5. 障碍物

### 5.1 障碍物类别 ObstacleType（枚举）

| 名称 | 值 | 名称 | 值 |
|---|---|---|---|
| `UNKNOWN` | 0 | `TRUCK` | 18 |
| `PEDESTRIAN` | 4 | `BUS` | 19 |
| `CAR` | 6 | `SPECIAL_VEHICLE` | 20 |
| `STATIC` | 7 | `MOTORCYCLE` | 21 |
| `BICYCLE` | 8 | `DYNAMIC` | 22 |
| `ROAD_MARK` | 12 | `SPEED_LIMIT_SIGN` | 26 |
| `TRAFFIC_SIGN` | 13 | `BICYCLE_STATIC` | 27 |
| `TRAFFIC_LIGHT` | 15 | `ROAD_OBSTACLE` | 29 |
| `RIDER` | 17 | `PAPKING_SLOT`（原文拼写，勿"纠正"） | 30 |

### 5.2 障碍物信息 ObstacleInfo

`id`(int) / `type`(ObstacleType) / `pos_x` `pos_y` `pos_z`(float) / `vel_x` `vel_y` `vel_z`(float)

## 6. 交通灯

### 6.1 交通灯状态 TrafficLightState（枚举）

`RED`=1 / `GREEN`=2 / `YELLOW`=3

### 6.2 交通灯信息 TrafficLightInfo

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 交通灯 ID |
| `position` | Vector3 | 位置 |
| `road_id` | str | 道路 ID |
| `straight_remainder` | float | 直行剩余时间 |
| `straight_state` | TrafficLightState | 直行状态 |
| `turn_left_remainder` | float | 左转剩余时间 |
| `turn_left_state` | TrafficLightState | 左转状态 |
| `turn_right_remainder` | float | 右转剩余时间 |
| `turn_right_state` | TrafficLightState | 右转状态 |

### 6.3 交通灯组信息 TrafficLightGroupInfo

`id`(str) / `traffic_light_state`(list[TrafficLightInfo])

## 7. 场景状态与控制

### 7.1 场景状态 SceneStatus

| 字段 | 类型 | 说明 |
|---|---|---|
| `end_point` | Vector3 | 终点 |
| `sub_scene_name` | str | 子场景名称 |
| `time_limit` | float | 时间限制 |
| `used_time` | float | 已用时间 |

### 7.2 仿真动态信息（单帧主输入）

| 字段 | 类型 | 说明 |
|---|---|---|
| `data_main_vehicle` | MainVehicleInfo | 主车信息 |
| `obstacle_entry_list` | list[ObstacleInfo] | 障碍物信息 |
| `pose_gnss` | PoseGnss | GNSS 数据 |
| `scene_status` | SceneStatus | 场景状态 |
| `sensor` | SensorInfo | 传感器信息 |
| `traffic_light_state_lists` | list[TrafficLightGroupInfo] | 交通灯组 |
| `trajectory` | list[Vector3] | 推荐轨迹 |

### 7.3 车辆控制信息（输出）

| 字段 | 类型 | 取值范围 |
|---|---|---|
| `brake` | float | 0 ~ 1 |
| `throttle` | float | 0 ~ 1 |
| `steering` | float | -1 ~ 1 |
| `gear` | GearMode | 枚举 |
| `left_blinker` / `right_blinker` | bool | 转向灯 |
| `double_flash` | bool | 双闪 |
| `front_light` | bool | 前灯 |

---

## 易错点

1. `ori_x/y/z` 是**角度制**。做三角函数前必须 `radians()`，反过来输出时也不用转弧度。
2. 枚举里 `PAPKING_SLOT`（停车位）原文就是这个拼写，值 30。按原文写，否则 `getattr` 会炸。
3. `traffic_light_state_lists` 是**组**的列表，每组内才是 `traffic_light_state` 列表，别少套一层。
4. 交通灯分直行/左转/右转三套独立状态和剩余时间，右转常绿不代表直行能走。
5. `obstacle_entry_list` 里 `PEDESTRIAN`=4、`CAR`=6 这些值不是连续编号，别用 `range()` 遍历。
