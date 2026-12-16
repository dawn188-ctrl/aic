"""VLA 纯离线视觉感知模块：vla_det.onnx 检测 + 后台异步 RapidOCR + 四路相机针孔反投影。"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

from vla_parser import normalize_sticker_id

# ==================== 视觉核心可调参数 ====================
BASE_DIR = Path(__file__).resolve().parent
DET_MODEL_PATH = BASE_DIR / "models" / "vla_det.onnx"
DET_META_PATH = BASE_DIR / "models" / "vla_det_meta.json"
COCO_DET_MODEL_PATH = BASE_DIR / "models" / "yolox_nano.onnx"

DET_CONF_THRES = 0.35
COCO_DET_CONF_THRES = 0.34
DET_IOU_THRES = 0.45
_COCO_VEHICLE_IDS = (2, 3, 5, 7)  # COCO: car, motorcycle, bus, truck
SIGN_MIN_CONF = 0.40
SIGN_PAD_RATIO = 0.16         # 牌面裁切四周留白比例（防止 PP-OCRv6 紧框漏检）
PLATE_PAD_RATIO = 0.25        # 车贴裁切留白比例
VISION_DETECT_MAX_DIST_M = 24.0  # 车辆检测反投影上限（兼顾远距移动车预警）
VISION_COLOR_DIST_M = 18.0       # 仅在 18 m 内做车身颜色/三轮车配色判别（消除远景紫蓝地面误判）
PLATE_MIN_OCR_W = 18             # 低于 18 px 的远景贴纸直接跳过 OCR
PLATE_FALLBACK_MIN_W = 32        # 仅 >=32 px 的近景大贴纸才允许触发 det+rec 兜底
PLATE_MAX_PER_BATCH = 4          # 每批异步 OCR 最多处理的贴纸数
PLATE_SKIP_LOCKED_M = 3.6        # 已锁定编号轨迹半径 3.6 m 内跳过重复读牌（覆盖 4.6 m 车体多视角）
ROAD_OBS_MAX_DIST_M = 16.0       # 锥桶/水马单目有效投影距离上限 (m)
YELLOW_PLATE_MIN_RATIO = 0.12    # 黄色车顶牌判定阈值（白门贴为 0.00，黄顶牌 0.21~0.40）
_ROAD_OBS_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

# 默认四路相机内参（实车仍优先读取 msg.sensor.ego_rgb_cams 实时字段）
DEFAULT_FX = 184.752075
DEFAULT_FY = 138.564056
DEFAULT_CX = 320.0
DEFAULT_CY = 240.0
DEFAULT_CAM_Z = 1.91
PLATE_HEIGHT_M = 1.05         # 车门/车顶贴纸平均离地高度 (m)
# ========================================================


@dataclass
class Detection:
    cls_name: str
    conf: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def h(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)


@dataclass
class SignReadResult:
    ts: float
    lines: list[str]
    full_text: str
    box_wh: tuple[int, int]
    conf: float
    source: str


@dataclass
class DoorSignHit:
    ts: float
    cam_id: str
    text: str
    u: float
    v: float
    ego_x: float
    ego_y: float
    ego_yaw: float


@dataclass
class PatrolItem:
    cam_id: str
    cls_name: str               # "vehicle" | "tricycle"
    conf: float
    world_xy: tuple[float, float]
    body_color: str
    sticker_id: str | None = None
    sticker_conf: float = 0.0
    sticker_xy: tuple[float, float] | None = None
    plate_w: int = 0
    dist_m: float = 0.0


@dataclass
class PlateReadHit:
    ts: float
    world_xy: tuple[float, float]
    sticker_id: str
    conf: float
    plate_w: int
    ego_x: float
    ego_y: float
    cls_name: str = "vehicle"
    body_color: str = "unknown"


@dataclass
class PatrolSnapshot:
    ts: float
    ego_x: float
    ego_y: float
    ego_yaw: float
    items: list[PatrolItem] = field(default_factory=list)


def _wrap_pi(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _cam_params(cam_info) -> tuple[float, float, float, float, float, float, float, float]:
    """提取 (cam_x, cam_y, cam_z, cam_ori_z, fx, fy, cx, cy)。"""
    if cam_info is None:
        return 1.67, 0.0, DEFAULT_CAM_Z, 0.0, DEFAULT_FX, DEFAULT_FY, DEFAULT_CX, DEFAULT_CY
    k = cam_info.intrinsic_matrix
    fx = float(k[0]) if len(k) >= 9 and k[0] > 1.0 else DEFAULT_FX
    cx = float(k[2]) if len(k) >= 9 and k[2] > 1.0 else DEFAULT_CX
    fy = float(k[4]) if len(k) >= 9 and k[4] > 1.0 else DEFAULT_FY
    cy = float(k[5]) if len(k) >= 9 and k[5] > 1.0 else DEFAULT_CY
    return (
        float(cam_info.position.x),
        float(cam_info.position.y),
        float(cam_info.position.z),
        float(cam_info.orientation.ori_z),
        fx, fy, cx, cy,
    )


def project_pixel_to_world(
    u: float,
    v: float,
    cam_info,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    target_h: float = 0.0,
    max_dist: float = 45.0,
) -> tuple[float, float] | None:
    """将地平线以下像素 (u, v) 按指定离地高度 target_h 反投影到世界坐标 (X, Y)。

    已用实车序列帧（ep02_0026..0030）验证至 0.2 px 精度：
    - ego_yaw = -radians(pose_gnss.ori_z)
    - cam.position 位于车体右手系 (x 前, y 左, z 上)
    - cam_yaw = ego_yaw - radians(cam.orientation.ori_z)（cam1=右, cam2=左, cam3=后）
    """
    cam_x, cam_y, cam_z, cam_ori_z, fx, fy, cx, cy = _cam_params(cam_info)
    dv = v - cy
    dh = cam_z - target_h
    if dv <= 2.5 or dh <= 0.05:
        return None
    d_fwd = fy * dh / dv
    if d_fwd <= 0.3 or d_fwd > max_dist:
        return None
    d_right = d_fwd * (u - cx) / fx

    ef_x, ef_y = math.cos(ego_yaw), math.sin(ego_yaw)
    el_x, el_y = -ef_y, ef_x
    cw_x = ego_x + cam_x * ef_x + cam_y * el_x
    cw_y = ego_y + cam_x * ef_y + cam_y * el_y

    cam_yaw = _wrap_pi(ego_yaw - math.radians(cam_ori_z))
    cf_x, cf_y = math.cos(cam_yaw), math.sin(cam_yaw)
    cr_x, cr_y = cf_y, -cf_x  # 图像 +u 指向相机右侧

    wx = cw_x + d_fwd * cf_x + d_right * cr_x
    wy = cw_y + d_fwd * cf_y + d_right * cr_y
    return wx, wy


def project_ray_to_wall(
    u: float,
    cam_info,
    ego_x: float,
    ego_y: float,
    ego_yaw: float,
    wall_coord: float,
    wall_axis: str = "y",
    max_dist: float = 35.0,
) -> tuple[float, float] | None:
    """将水平像素列 u 对应的相机射线与建筑立面（y=const 或 x=const）求交，用于门牌定位。"""
    cam_x, cam_y, _, cam_ori_z, fx, _, cx, _ = _cam_params(cam_info)
    ef_x, ef_y = math.cos(ego_yaw), math.sin(ego_yaw)
    el_x, el_y = -ef_y, ef_x
    cw_x = ego_x + cam_x * ef_x + cam_y * el_x
    cw_y = ego_y + cam_x * ef_y + cam_y * el_y

    cam_yaw = _wrap_pi(ego_yaw - math.radians(cam_ori_z))
    cf_x, cf_y = math.cos(cam_yaw), math.sin(cam_yaw)
    cr_x, cr_y = cf_y, -cf_x
    du = (u - cx) / fx
    rx = cf_x + du * cr_x
    ry = cf_y + du * cr_y

    if wall_axis == "y":
        if abs(ry) < 0.15:
            return None
        t = (wall_coord - cw_y) / ry
    else:
        if abs(rx) < 0.15:
            return None
        t = (wall_coord - cw_x) / rx
    if t <= 0.5 or t > max_dist:
        return None
    return cw_x + t * rx, cw_y + t * ry


def _padded_crop(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, pad_ratio: float) -> np.ndarray:
    h, w = img.shape[:2]
    pw = int(max(8, (x2 - x1) * pad_ratio))
    ph = int(max(8, (y2 - y1) * pad_ratio))
    nx1 = max(0, x1 - pw)
    ny1 = max(0, y1 - ph)
    nx2 = min(w, x2 + pw)
    ny2 = min(h, y2 + ph)
    return img[ny1:ny2, nx1:nx2]


def is_yellow_roof_plate(crop: np.ndarray) -> bool:
    """判别裁片是否为黄色车顶双面牌（仅黄牌允许触发水平翻转复读，白门贴恒为正字）。"""
    if crop is None or crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    yel = (
        (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 38)
        & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 120)
    )
    return float(yel.mean()) >= YELLOW_PLATE_MIN_RATIO


def classify_body_color(
    img: np.ndarray,
    veh_box: tuple[int, int, int, int],
    plate_box: tuple[int, int, int, int] | list[tuple[int, int, int, int]] | None = None,
) -> str:
    """结合内缩纯漆面 ROI 与车门贴纸周边漆面环带，剥离淡蓝地面后区分红/蓝/橙棕/绿/黄/黑白灰。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = veh_box
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 10:
        return "unknown"
    # 内缩核心车身带（避开顶部车顶黄牌、天空与底部淡蓝地面渗入）
    rx1 = max(0, x1 + int(bw * 0.18))
    rx2 = min(w, x2 - int(bw * 0.18))
    ry1 = max(0, y1 + int(bh * 0.28))
    ry2 = min(h, y2 - int(bh * 0.22))
    if rx2 <= rx1 + 4 or ry2 <= ry1 + 4:
        return "unknown"

    roi = img[ry1:ry2, rx1:rx2]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    valid = np.ones(hsv.shape[:2], dtype=bool)
    pboxes = []
    if plate_box is not None:
        pboxes = plate_box if isinstance(plate_box, list) else [plate_box]
    for px1, py1, px2, py2 in pboxes:
        pad_x = int(max(4, (px2 - px1) * 0.22))
        pad_y = int(max(4, (py2 - py1) * 0.22))
        mx1 = max(0, px1 - pad_x - rx1)
        my1 = max(0, py1 - pad_y - ry1)
        mx2 = min(valid.shape[1], px2 + pad_x - rx1)
        my2 = min(valid.shape[0], py2 + pad_y - ry1)
        if mx2 > mx1 and my2 > my1:
            valid[my1:my2, mx1:mx2] = False

    def _not_blue_floor(hv: np.ndarray) -> np.ndarray:
        # 剔除功能区淡蓝地面及其车身投影阴影（实测中位 H≈113, S≈131-134, V≈110-214；阴影处 S<=165）
        return ~(
            (hv[:, :, 0] >= 102) & (hv[:, :, 0] <= 126)
            & (hv[:, :, 1] >= 75) & (hv[:, :, 1] <= 165)
            & (hv[:, :, 2] >= 110)
        )

    valid &= _not_blue_floor(hsv)
    body_valid = valid & (hsv[:, :, 2] >= 28)
    H = hsv[:, :, 0][body_valid]
    S = hsv[:, :, 1][body_valid]
    V = hsv[:, :, 2][body_valid]
    if H.size < 20:
        H = hsv[:, :, 0][valid]
        S = hsv[:, :, 1][valid]
        V = hsv[:, :, 2][valid]

    # 若存在车门白色贴纸，额外采样贴纸紧邻纯漆面环带（2× 锚定权重，抗地面/车窗干扰）
    ring_h, ring_s, ring_v = [], [], []
    for px1, py1, px2, py2 in pboxes:
        pw, ph = px2 - px1, py2 - py1
        pcy = 0.5 * (py1 + py2)
        if pw < 8 or ph < 6 or pcy < y1 + int(bh * 0.25):
            continue
        p_crop = img[max(0, py1):min(h, py2), max(0, px1):min(w, px2)]
        if is_yellow_roof_plate(p_crop):
            continue
        ox = int(max(10, pw * 0.55))
        oy = int(max(8, ph * 0.60))
        ax1, ay1 = max(max(0, x1), px1 - ox), max(max(0, y1), py1 - oy)
        ax2, ay2 = min(min(w, x2), px2 + ox), min(min(h, y2), py2 + oy)
        if ax2 <= ax1 + 6 or ay2 <= ay1 + 6:
            continue
        r_hsv = cv2.cvtColor(img[ay1:ay2, ax1:ax2], cv2.COLOR_BGR2HSV)
        r_val = _not_blue_floor(r_hsv) & (r_hsv[:, :, 2] >= 28)
        ix1 = max(0, px1 - int(max(3, pw * 0.20)) - ax1)
        iy1 = max(0, py1 - int(max(3, ph * 0.20)) - ay1)
        ix2 = min(r_val.shape[1], px2 + int(max(3, pw * 0.20)) - ax1)
        iy2 = min(r_val.shape[0], py2 + int(max(3, ph * 0.20)) - ay1)
        if ix2 > ix1 and iy2 > iy1:
            r_val[iy1:iy2, ix1:ix2] = False
        if int(r_val.sum()) >= 20:
            ring_h.append(r_hsv[:, :, 0][r_val])
            ring_s.append(r_hsv[:, :, 1][r_val])
            ring_v.append(r_hsv[:, :, 2][r_val])

    if ring_h:
        rh = np.concatenate(ring_h)
        rs = np.concatenate(ring_s)
        rv = np.concatenate(ring_v)
        H = np.concatenate([H, rh, rh]) if H.size else rh
        S = np.concatenate([S, rs, rs]) if S.size else rs
        V = np.concatenate([V, rv, rv]) if V.size else rv

    if H.size < 20:
        return "unknown"

    # 蓝车要求高饱和且高明度 (S>=180, V>=115)，剥离淡蓝地面与深灰/暗影车身反射蓝光
    c_red = int((((H <= 7) | (H >= 155)) & (S >= 110) & (V >= 32)).sum())
    c_org = int(
        (
            ((H >= 8) & (H <= 20) & (S >= 65) & (V >= 35))
            | (((H <= 7) | (H >= 155)) & (S >= 65) & (S < 110) & (V >= 35))
        ).sum()
    )
    c_yel = int(((H >= 21) & (H <= 38) & (S >= 100) & (V >= 70)).sum())
    c_grn = int(((H >= 40) & (H <= 88) & (S >= 80) & (V >= 40)).sum())
    c_blu = int(((H >= 96) & (H <= 128) & (S >= 180) & (V >= 115)).sum())
    counts = {"red": c_red, "orange": c_org, "yellow": c_yel, "green": c_grn, "blue": c_blu}
    best_c, best_n = max(counts.items(), key=lambda kv: kv[1])
    min_ratio = 0.36 if best_c == "blue" else (0.10 if best_c == "orange" else 0.14)
    if best_n >= max(15, int(H.size * min_ratio)):
        return best_c

    mean_v = float(np.mean(V))
    if mean_v >= 175.0:
        return "white"
    if mean_v <= 65.0:
        return "black"
    return "gray"


def is_tuk_tuk_palette(img: np.ndarray, veh_box: tuple[int, int, int, int]) -> bool:
    """辅助判别绿身黄顶三轮车配色（仅作 YOLO tricycle 的多视角补强）。"""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = veh_box
    bw, bh = x2 - x1, y2 - y1
    if bw < 32 or bh < 24:
        return False
    roi = img[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    grn = float(((H >= 42) & (H <= 88) & (S >= 75) & (V >= 40)).mean())
    yel = float(((H >= 18) & (H <= 38) & (S >= 65) & (V >= 130)).mean())
    blu = float(((H >= 96) & (H <= 128) & (S >= 180) & (V >= 115)).mean())
    red = float((((H <= 7) | (H >= 155)) & (S >= 110) & (V >= 35)).mean())
    return grn >= 0.055 and yel >= 0.055 and blu < 0.25 and red < 0.10


def is_road_barrier_box(bgr: np.ndarray, box: tuple[int, int, int, int], cam_info) -> bool:
    """用单目针孔物理顶高 (H_top<=1.32m) + 纯红/橙无车窗轮胎暗区，识别被主模型误框成 vehicle/tricycle 的注水水马。"""
    if cam_info is None:
        return False
    _, _, cam_z, _, _, _, _, cy = _cam_params(cam_info)
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 + 6 or y2 <= y1 + 6 or y2 <= cy + 10.0 or y1 <= cy + 3.0:
        return False
    h_top = cam_z * float(y2 - y1) / max(1.0, float(y2) - cy)
    if h_top > 1.32:
        return False
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return False
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    ro_r = float((((H <= 17) | (H >= 156)) & (S >= 110) & (V >= 35)).mean())
    dk_r = float(((V <= 95) & (S <= 105)).mean())
    return ro_r >= 0.14 and dk_r <= 0.08


def detect_road_obstacles(
    bgr: np.ndarray,
    cam_id: str = "0",
    exclude_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[Detection]:
    """极轻量橙色锥桶与红色水马检测（半分辨率 320x240 地面带，~1~2 ms，排除车辆/牌框与自车机盖）。"""
    h, w = bgr.shape[:2]
    if h < 40 or w < 40:
        return []
    sw, sh = 320, 240
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if (w != sw or h != sh) else bgr
    sx, sy = w / float(sw), h / float(sh)

    y0, y1 = 115, 230
    hsv = cv2.cvtColor(small[y0:y1, :], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # 放宽暗光阴影下的红水马/橙锥桶亮度下限（S>=150, V>=120），召回阴暗面水马且保持楼景低误报
    mask = (((H <= 17) | (H >= 167)) & (S >= 150) & (V >= 120)).astype(np.uint8)

    # 屏蔽已检出的车辆/三轮车/规则牌区域（防红车身或尾灯误报水马）
    if exclude_boxes:
        for bx1, by1, bx2, by2 in exclude_boxes:
            ex1 = max(0, int(bx1 / sx) - 3)
            ex2 = min(sw, int(bx2 / sx) + 3)
            ey1 = max(0, int(by1 / sy) - y0 - 3)
            ey2 = min(y1 - y0, int(by2 / sy) - y0 + 3)
            if ey2 > ey1 and ex2 > ex1:
                mask[ey1:ey2, ex1:ex2] = 0

    if cam_id == "0":
        mask[max(0, 202 - y0):, 65:255] = 0

    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ROAD_OBS_KERNEL)
    num, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    dets: list[Detection] = []
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        bx = int(stats[i, cv2.CC_STAT_LEFT])
        by = int(stats[i, cv2.CC_STAT_TOP]) + y0
        y_bot = by + bh
        if area < 16 or bw < 4 or bh < 5 or y_bot < 122:
            continue
        cls_name = "barrier" if (area >= 170 or bw >= 21) else "cone"
        # 锥桶橙色掩码不含底部黑色方座，向下补偿 0.32*bh 落回真实接地平面，消除 1.5~2.5m 测距偏远
        y_bot_eff = min(float(sh - 1), y_bot + 0.32 * bh) if cls_name == "cone" else float(y_bot)
        conf = min(0.95, 0.55 + area / 500.0)
        dets.append(
            Detection(
                cls_name=cls_name,
                conf=conf,
                x1=max(0, int(round(bx * sx))),
                y1=max(0, int(round(by * sy))),
                x2=min(w, int(round((bx + bw) * sx))),
                y2=min(h, int(round(y_bot_eff * sy))),
            )
        )
    return dets


class VLADetector:
    """本地 CPU onnxruntime 封装（models/vla_det.onnx，4 类目标）。"""

    def __init__(self, model_path: Path = DET_MODEL_PATH, meta_path: Path = DET_META_PATH):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.imgsz = int(meta.get("imgsz", 640))
        self.classes: list[str] = list(meta["classes"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name

    def detect(self, bgr: np.ndarray, conf_thres: float = DET_CONF_THRES) -> list[Detection]:
        h, w = bgr.shape[:2]
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(round(h * r)), int(round(w * r))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        dw, dh = (self.imgsz - nw) // 2, (self.imgsz - nh) // 2
        canvas[dh:dh + nh, dw:dw + nw] = cv2.resize(bgr, (nw, nh))
        inp = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1), dtype=np.float32) / 255.0

        out = self.sess.run(None, {self.in_name: inp[None]})[0][0].T  # (8400, 4+C)
        scores = out[:, 4:]
        cls_ids = scores.argmax(axis=1)
        confs = scores.max(axis=1)
        mask = confs >= conf_thres
        if not np.any(mask):
            return []

        sel_boxes = out[mask, :4]
        sel_cls = cls_ids[mask]
        sel_conf = confs[mask]

        xywh = []
        for cx, cy, bw, bh in sel_boxes:
            x1 = max(0, int((cx - 0.5 * bw - dw) / r))
            y1 = max(0, int((cy - 0.5 * bh - dh) / r))
            x2 = min(w, int((cx + 0.5 * bw - dw) / r))
            y2 = min(h, int((cy + 0.5 * bh - dh) / r))
            xywh.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])

        keep = cv2.dnn.NMSBoxes(xywh, sel_conf.tolist(), conf_thres, DET_IOU_THRES)
        if len(keep) == 0:
            return []

        dets: list[Detection] = []
        for idx in keep.flatten():
            x, y, bw, bh = xywh[idx]
            cname = self.classes[int(sel_cls[idx])]
            # 屏蔽前相机底部自车引擎盖区域，杜绝误检
            if cname in ("vehicle", "tricycle") and y > int(h * 0.80) and (x + 0.5 * bw) > w * 0.25 and (x + 0.5 * bw) < w * 0.75:
                continue
            dets.append(Detection(cname, float(sel_conf[idx]), x, y, x + bw, y + bh))
        return dets


class CocoVehicleDetector:
    """通用 COCO 预训练轻量车辆补盲检测器（Megvii YOLOX-Nano Apache-2.0, 416x416, ~14ms CPU）。

    仅在主模型 vla_det.onnx 漏检（如未知车漆/贴脸截断移动 SUV）时补充 vehicle 框，不触碰车牌/路牌/三轮车头。
    """

    def __init__(self, model_path: Path = COCO_DET_MODEL_PATH):
        self.imgsz = 416
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.in_name = self.sess.get_inputs()[0].name
        grids, strides = [], []
        for s in (8, 16, 32):
            gs = self.imgsz // s
            xv, yv = np.meshgrid(np.arange(gs), np.arange(gs))
            g = np.stack((xv, yv), 2).reshape(1, -1, 2)
            grids.append(g)
            strides.append(np.full((*g.shape[:2], 1), s))
        self._grids = np.concatenate(grids, 1).astype(np.float32)
        self._strides = np.concatenate(strides, 1).astype(np.float32)

    def detect(self, bgr: np.ndarray, conf_thres: float = COCO_DET_CONF_THRES) -> list[Detection]:
        h, w = bgr.shape[:2]
        if h < 32 or w < 32:
            return []
        r = min(self.imgsz / h, self.imgsz / w)
        nh, nw = int(h * r), int(w * r)
        pad = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        pad[:nh, :nw] = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        # 官方 YOLOX ONNX 约定：BGR 0..255 float32，不做 /255 归一化
        inp = np.ascontiguousarray(pad.transpose(2, 0, 1), dtype=np.float32)
        out = self.sess.run(None, {self.in_name: inp[None]})[0]
        out[..., :2] = (out[..., :2] + self._grids) * self._strides
        out[..., 2:4] = np.exp(out[..., 2:4]) * self._strides
        preds = out[0]
        veh_scores = (preds[:, 5:] * preds[:, 4:5])[:, _COCO_VEHICLE_IDS]
        confs = veh_scores.max(axis=1)
        mask = confs >= conf_thres
        if not np.any(mask):
            return []
        sel_boxes = preds[mask, :4]
        sel_conf = confs[mask]
        xywh = []
        for cx, cy, bw, bh in sel_boxes:
            x1 = max(0, int((cx - 0.5 * bw) / r))
            y1 = max(0, int((cy - 0.5 * bh) / r))
            x2 = min(w, int((cx + 0.5 * bw) / r))
            y2 = min(h, int((cy + 0.5 * bh) / r))
            xywh.append([x1, y1, max(1, x2 - x1), max(1, y2 - y1)])
        keep = cv2.dnn.NMSBoxes(xywh, sel_conf.tolist(), conf_thres, DET_IOU_THRES)
        if len(keep) == 0:
            return []
        dets: list[Detection] = []
        for idx in keep.flatten():
            x, y, bw, bh = xywh[idx]
            if bw < 16 or bh < 14:
                continue
            if y > int(h * 0.78) and (x + 0.5 * bw) > w * 0.25 and (x + 0.5 * bw) < w * 0.75:
                continue
            dets.append(Detection("vehicle", float(sel_conf[idx]), x, y, x + bw, y + bh))
        return dets


def _merge_coco_vehicles(main_vehs: list[Detection], coco_vehs: list[Detection]) -> list[Detection]:
    """将通用 COCO 车辆补盲框合入主检测结果：按最高 IoU 匹配，漏检则追加，上半截残框用完整 COCO 下沿补齐接地点。"""
    if not coco_vehs:
        return main_vehs
    merged = list(main_vehs)
    for cv_box in coco_vehs:
        ca = max(1, cv_box.w * cv_box.h)
        best_idx: int | None = None
        best_iou = 0.0
        inside_main = False
        for idx, mv in enumerate(merged):
            ix1, iy1 = max(cv_box.x1, mv.x1), max(cv_box.y1, mv.y1)
            ix2, iy2 = min(cv_box.x2, mv.x2), min(cv_box.y2, mv.y2)
            if ix2 > ix1 and iy2 > iy1:
                inter = (ix2 - ix1) * (iy2 - iy1)
                ma = max(1, mv.w * mv.h)
                iou = inter / float(ca + ma - inter)
                if (inter / float(ca)) >= 0.65:
                    inside_main = True
                    best_idx = idx
                    best_iou = max(best_iou, iou)
                    break
                if iou >= 0.35 and iou > best_iou:
                    best_iou = iou
                    best_idx = idx
        if best_idx is None:
            merged.append(cv_box)
        elif not inside_main:
            mv = merged[best_idx]
            ma = max(1, mv.w * mv.h)
            # 若主模型仅框到贴脸车上半截 (y2 偏高 >=24px 且面积小得多)，合并 COCO 完整包围框避免测距偏远 4~5m
            if cv_box.y2 >= mv.y2 + 24 and ca >= int(1.35 * ma):
                merged[best_idx] = Detection(
                    cls_name=mv.cls_name,
                    conf=max(mv.conf, cv_box.conf),
                    x1=min(mv.x1, cv_box.x1),
                    y1=min(mv.y1, cv_box.y1),
                    x2=max(mv.x2, cv_box.x2),
                    y2=max(mv.y2, cv_box.y2),
                )
    return merged


def _run_ocr_lines(ocr_engine, bgr: np.ndarray, upscale: float = 2.0) -> tuple[list[str], list[float], list[np.ndarray]]:
    """运行 RapidOCR 并按从上到下、从左到右排序返回 (txts, scores, boxes)。"""
    img = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1.0 else bgr
    # RapidOCR 3.10 会在实例上记忆上次 use_det 开关，此处必须显式恢复 det+cls+rec
    res = ocr_engine(img, use_det=True, use_cls=True, use_rec=True)
    if res is None or not getattr(res, "txts", None):
        return [], [], []
    txts = list(res.txts)
    scores = [float(s) for s in (res.scores if getattr(res, "scores", None) is not None else [1.0] * len(txts))]
    boxes = list(res.boxes) if getattr(res, "boxes", None) is not None else [np.zeros((4, 2))] * len(txts)
    # 按行聚类排序（容忍同一行 y 轻微倾斜）
    order = sorted(range(len(txts)), key=lambda i: (round(float(np.mean(boxes[i][:, 1])) / 18.0), float(np.mean(boxes[i][:, 0]))))
    return [txts[i] for i in order], [scores[i] for i in order], [boxes[i] / upscale for i in order]


def create_ocr_engine():
    """创建限核 RapidOCR 实例（显式限制 4 线程，消除默认 -1 拉满 16 核与仿真器抢核抖动）。"""
    from rapidocr import RapidOCR
    return RapidOCR(
        params={
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        }
    )


def _extract_sign_crop_from_dets(
    bgr: np.ndarray, dets: list[Detection]
) -> tuple[np.ndarray | None, tuple[int, int], str, float]:
    """从已有检测结果提取最大指令/规则牌并裁切留白，供同步读牌与异步管线复用（避免重复推理）。"""
    signs = [d for d in dets if d.cls_name == "sign_board" and d.conf >= SIGN_MIN_CONF and d.w >= 40 and d.h >= 20]
    if signs:
        best = max(signs, key=lambda d: d.w * d.h)
        crop = _padded_crop(bgr, best.x1, best.y1, best.x2, best.y2, SIGN_PAD_RATIO)
        scale = 4.0 if best.w < 135 else (3.0 if best.w < 280 else 2.0)
        return crop, (best.w, best.h), "yolo_sign", scale

    # 兜底：HSV 黄色大牌检测（应对全新配色或非常规比例牌面）
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    ym = (hsv[:, :, 0] >= 15) & (hsv[:, :, 0] <= 36) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 120)
    num, _, stats, _ = cv2.connectedComponentsWithStats(ym.astype(np.uint8))
    best_i = None
    best_area = 0
    for i in range(1, num):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area > best_area and stats[i, cv2.CC_STAT_WIDTH] >= 70 and stats[i, cv2.CC_STAT_HEIGHT] >= 30:
            best_area = area
            best_i = i
    if best_i is not None:
        x, y, bw, bh = (int(stats[best_i, k]) for k in range(4))
        crop = _padded_crop(bgr, x, y, x + bw, y + bh, SIGN_PAD_RATIO)
        scale = 2.5 if bw < 170 else 2.0
        return crop, (bw, bh), "hsv_sign", scale

    return None, (0, 0), "none", 2.0


def _extract_sign_crop(detector: VLADetector, bgr: np.ndarray) -> tuple[np.ndarray | None, tuple[int, int], str, float]:
    """检测画面中最大指令/规则牌并裁切留白，供同步读牌与双线程异步管线共用。"""
    dets = detector.detect(bgr, conf_thres=SIGN_MIN_CONF)
    return _extract_sign_crop_from_dets(bgr, dets)


def read_sign_board_sync(detector: VLADetector, ocr_engine, bgr: np.ndarray) -> SignReadResult:
    """同步读取单帧中的最大指令/规则牌（供离线门禁与单测调用）。"""
    now = time.monotonic()
    crop, box_wh, src, scale = _extract_sign_crop(detector, bgr)
    if crop is None:
        return SignReadResult(ts=now, lines=[], full_text="", box_wh=(0, 0), conf=0.0, source="none")
    txts, scores, _ = _run_ocr_lines(ocr_engine, crop, upscale=scale)
    return SignReadResult(
        ts=now,
        lines=txts,
        full_text="".join(txts),
        box_wh=box_wh,
        conf=float(np.mean(scores)) if scores else 0.0,
        source=src,
    )


def _crop_plate_pair(bgr: np.ndarray, p: Detection) -> tuple[np.ndarray, np.ndarray | None]:
    h, w = bgr.shape[:2]
    pad_x = max(2, int(p.w * 0.08))
    pad_y = max(2, int(p.h * 0.08))
    c_tight = bgr[max(0, p.y1 - pad_y):min(h, p.y2 + pad_y), max(0, p.x1 - pad_x):min(w, p.x2 + pad_x)]
    c_pad = _padded_crop(bgr, p.x1, p.y1, p.x2, p.y2, PLATE_PAD_RATIO) if p.w >= PLATE_FALLBACK_MIN_W else None
    return c_tight.copy(), (c_pad.copy() if c_pad is not None else None)


def _rec_only_sticker(ocr_engine, up_img: np.ndarray) -> tuple[str | None, float]:
    res = ocr_engine(up_img, use_det=False, use_cls=False, use_rec=True)
    if res is None or not getattr(res, "txts", None):
        return None, 0.0
    sid = normalize_sticker_id("".join(res.txts))
    conf = float(res.scores[0]) if getattr(res, "scores", None) else 0.0
    return (sid, conf) if sid is not None else (None, 0.0)


def _read_plate_fallback(ocr_engine, c_pad: np.ndarray, is_yellow: bool) -> tuple[str | None, float]:
    best_sid, best_conf = None, 0.0
    txts, scores, _ = _run_ocr_lines(ocr_engine, c_pad, upscale=2.0)
    if txts:
        sid = normalize_sticker_id("".join(txts))
        conf = float(np.mean(scores)) if scores else 0.0
        if sid is not None and conf > best_conf:
            best_sid, best_conf = sid, conf
    if is_yellow and (best_sid is None or best_conf < 0.85):
        txts_f, scores_f, _ = _run_ocr_lines(ocr_engine, cv2.flip(c_pad, 1), upscale=2.0)
        if txts_f:
            sid_f = normalize_sticker_id("".join(txts_f))
            conf_f = float(np.mean(scores_f)) if scores_f else 0.0
            if sid_f is not None and conf_f > best_conf:
                best_sid, best_conf = sid_f, conf_f
    return best_sid, best_conf


def _read_plate_crops(
    ocr_engine,
    c_tight: np.ndarray,
    c_pad: np.ndarray | None,
    plate_w: int,
    allow_fallback: bool = True,
) -> tuple[str | None, float, bool]:
    """返回 (sticker_id, conf, used_fallback)。优先直通 rec_only，仅黄顶牌正读失败/低置信时镜像复读。"""
    if c_tight.size == 0:
        return None, 0.0, False
    sc = max(1.0, min(4.5, 48.0 / max(1, c_tight.shape[0])))
    up_tight = cv2.resize(c_tight, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC)
    best_sid, best_conf = _rec_only_sticker(ocr_engine, up_tight)

    is_yellow = is_yellow_roof_plate(c_tight)
    if is_yellow and (best_sid is None or best_conf < 0.95):
        sid_f, conf_f = _rec_only_sticker(ocr_engine, cv2.flip(up_tight, 1))
        if sid_f is not None and conf_f > best_conf:
            best_sid, best_conf = sid_f, conf_f

    used_fb = False
    if allow_fallback and c_pad is not None and plate_w >= PLATE_FALLBACK_MIN_W and (best_sid is None or best_conf < 0.82):
        used_fb = True
        sid2, conf2 = _read_plate_fallback(ocr_engine, c_pad, is_yellow)
        if sid2 is not None and conf2 > best_conf:
            best_sid, best_conf = sid2, conf2
    return best_sid, best_conf, used_fb


def read_sticker_plate_sync(
    ocr_engine, bgr: np.ndarray, p: Detection, allow_fallback: bool = True
) -> tuple[str | None, float]:
    """双通道读贴纸编号：优先 17ms 直通 rec，仅近景大框 (>=32px) 未命中再回退 det+rec。"""
    c_tight, c_pad = _crop_plate_pair(bgr, p)
    sid, conf, _ = _read_plate_crops(ocr_engine, c_tight, c_pad, p.w, allow_fallback=allow_fallback)
    return sid, conf


def _shift_toward_center(wxy: tuple[float, float], ex: float, ey: float, radial_shift: float = 1.15) -> tuple[float, float]:
    """将车底近侧轮胎接地点沿视线外推半个车宽，还原车辆真实几何中心。"""
    dx, dy = wxy[0] - ex, wxy[1] - ey
    dist = math.hypot(dx, dy)
    if dist < 0.5:
        return wxy
    return wxy[0] + dx / dist * radial_shift, wxy[1] + dy / dist * radial_shift


class AsyncVisionWorker:
    """快慢双线程异步视觉管线：
    - 快车道 (vla-det)：仅跑 YOLO 检测与针孔投影 (~37~74 ms)，绝不被 OCR 阻塞，支撑 12+ Hz 动态避障。
    - 慢车道 (vla-ocr)：独立限核 RapidOCR，按 sign > door > rec_only plates 优先级异步回填文字与贴纸号。
    """

    def __init__(self, model_path: Path = DET_MODEL_PATH, meta_path: Path = DET_META_PATH):
        self._model_path = model_path
        self._meta_path = meta_path
        self._lock = threading.Lock()
        self._init_lock = threading.Lock()
        self._det_event = threading.Event()
        self._ocr_event = threading.Event()
        self._stop = False

        self._det_ready = False
        self._ocr_ready = False
        self.ready = False
        self.init_error: str | None = None
        self.det_busy = False
        self.ocr_busy = False

        self._rr_idx = 0
        self._epoch = 0
        self._pending_det: tuple | None = None
        self._pending_ocr_sign: tuple | None = None
        self._pending_ocr_door: tuple | None = None
        self._pending_ocr_plates: list[tuple] | None = None

        self._latest_sign: SignReadResult | None = None
        self._latest_door: list[DoorSignHit] = []
        self._latest_patrol: PatrolSnapshot | None = None
        self._latest_plates: list[PlateReadHit] = []

        self._det_thread = threading.Thread(target=self._det_loop, name="vla-det", daemon=True)
        self._ocr_thread = threading.Thread(target=self._ocr_loop, name="vla-ocr", daemon=True)
        self._det_thread.start()
        self._ocr_thread.start()

    @property
    def busy(self) -> bool:
        return self.det_busy

    def reset_episode(self):
        """切局/重开时立刻推进 epoch 并清空所有待处理与残留结果，彻底杜绝跨局串台。"""
        with self._lock:
            self._epoch += 1
            self._rr_idx = 0
            self._pending_det = None
            self._pending_ocr_sign = None
            self._pending_ocr_door = None
            self._pending_ocr_plates = None
            self._latest_sign = None
            self._latest_door = []
            self._latest_patrol = None
            self._latest_plates = []

    def stop(self):
        self._stop = True
        self._det_event.set()
        self._ocr_event.set()

    def submit_sign(
        self,
        bgr: np.ndarray,
        cam_info: object | None = None,
        ego_x: float = 0.0,
        ego_y: float = 0.0,
        ego_yaw: float = 0.0,
    ) -> bool:
        with self._lock:
            if not self.ready or self.det_busy:
                return False
            self._pending_det = ("sign", bgr.copy(), cam_info, ego_x, ego_y, ego_yaw)
            self.det_busy = True
        self._det_event.set()
        return True

    def submit_door_sign(
        self, cam_id: str, bgr: np.ndarray, ego_x: float, ego_y: float, ego_yaw: float
    ) -> bool:
        with self._lock:
            if not self.ready or self.ocr_busy:
                return False
            self._pending_ocr_door = (cam_id, bgr.copy(), ego_x, ego_y, ego_yaw)
            self.ocr_busy = True
        self._ocr_event.set()
        return True

    def submit_front_detect(
        self, bgr: np.ndarray, cam_info: object, ego_x: float, ego_y: float, ego_yaw: float
    ) -> bool:
        """单前视快速检测（~37 ms，零 OCR），为任务 1 提供移动障碍车预警。"""
        with self._lock:
            if not self.ready or self.det_busy:
                return False
            self._pending_det = ("front", bgr.copy(), cam_info, ego_x, ego_y, ego_yaw)
            self.det_busy = True
        self._det_event.set()
        return True

    def submit_patrol(
        self,
        cam_imgs: dict[str, np.ndarray],
        cam_infos: dict[str, object],
        ego_x: float,
        ego_y: float,
        ego_yaw: float,
        skip_world_pts: list[tuple[float, float]] | None = None,
        rear_priority: bool = False,
        priority_side: str | None = None,
        use_coco: bool = True,
    ) -> bool:
        """高频巡检检测：每周期必检 cam0（正前防撞）+ 轮询 1 路侧/后相机，支持纯静态模式关闭 COCO 提帧率。"""
        with self._lock:
            if not self.ready or self.det_busy:
                return False
            selected: dict[str, np.ndarray] = {}
            if len(cam_imgs) <= 2:
                for cid, im in cam_imgs.items():
                    selected[cid] = im.copy()
            else:
                if "0" in cam_imgs:
                    selected["0"] = cam_imgs["0"].copy()
                if rear_priority and priority_side in ("1", "2"):
                    other_side = "2" if priority_side == "1" else "1"
                    rr_order = (priority_side, "3", priority_side, "3", other_side)
                elif rear_priority:
                    rr_order = ("1", "3", "2", "3")
                else:
                    rr_order = ("1", "2", "3")
                rr_seq = [c for c in rr_order if c in cam_imgs]
                if rr_seq:
                    pick = rr_seq[self._rr_idx % len(rr_seq)]
                    self._rr_idx = (self._rr_idx + 1) % 60
                    selected[pick] = cam_imgs[pick].copy()
            skips = list(skip_world_pts) if skip_world_pts else []
            self._pending_det = ("patrol", selected, cam_infos, ego_x, ego_y, ego_yaw, skips, bool(use_coco))
            self.det_busy = True
        self._det_event.set()
        return True

    def pop_sign(self) -> SignReadResult | None:
        with self._lock:
            res = self._latest_sign
            self._latest_sign = None
            return res

    def pop_door_hits(self) -> list[DoorSignHit]:
        with self._lock:
            hits = self._latest_door
            self._latest_door = []
            return hits

    def pop_patrol(self) -> PatrolSnapshot | None:
        with self._lock:
            snap = self._latest_patrol
            self._latest_patrol = None
            return snap

    def pop_plate_hits(self) -> list[PlateReadHit]:
        with self._lock:
            hits = self._latest_plates
            self._latest_plates = []
            return hits

    def _det_loop(self):
        try:
            with self._init_lock:
                detector = VLADetector(self._model_path, self._meta_path)
                dummy = np.full((64, 128, 3), 240, dtype=np.uint8)
                detector.detect(dummy, conf_thres=0.9)
                coco_det = CocoVehicleDetector(COCO_DET_MODEL_PATH) if COCO_DET_MODEL_PATH.exists() else None
                if coco_det is not None:
                    coco_det.detect(dummy, conf_thres=0.9)
            with self._lock:
                self._det_ready = True
                self.ready = self._det_ready and self._ocr_ready
        except Exception as exc:
            self.init_error = f"det:{type(exc).__name__}: {exc}"
            return

        while not self._stop:
            self._det_event.wait(timeout=0.05)
            self._det_event.clear()
            with self._lock:
                job = self._pending_det
                self._pending_det = None
                ep = self._epoch
            if job is None:
                continue
            try:
                kind = job[0]
                if kind == "sign":
                    _, bgr, cinfo, ex, ey, eyaw = job
                    dets = detector.detect(bgr, conf_thres=DET_CONF_THRES)
                    crop, box_wh, src, scale = _extract_sign_crop_from_dets(bgr, dets)
                    if crop is None:
                        with self._lock:
                            if self._epoch == ep:
                                self._latest_sign = SignReadResult(
                                    ts=time.monotonic(), lines=[], full_text="", box_wh=(0, 0), conf=0.0, source="none"
                                )
                    else:
                        with self._lock:
                            if self._epoch == ep:
                                self._pending_ocr_sign = (crop.copy(), box_wh, src, scale)
                        self._ocr_event.set()
                    if cinfo is not None:
                        # 读规则牌期间零增量复用同帧主检测+前视 COCO，第一时间捕获入口横穿动态车流方向
                        snap = self._run_fast_detect(
                            detector, {"0": bgr}, {"0": cinfo}, ex, ey, eyaw, [],
                            queue_ocr=False, epoch=ep, coco_detector=coco_det, coco_cams={"0"},
                            pre_dets={"0": dets},
                        )
                        with self._lock:
                            if self._epoch == ep:
                                self._latest_patrol = snap
                elif kind == "front":
                    _, bgr, cinfo, ex, ey, eyaw = job
                    snap = self._run_fast_detect(
                        detector, {"0": bgr}, {"0": cinfo}, ex, ey, eyaw, [],
                        queue_ocr=False, epoch=ep, coco_detector=coco_det, coco_cams={"0"},
                    )
                    with self._lock:
                        if self._epoch == ep:
                            self._latest_patrol = snap
                elif kind == "patrol":
                    cam_imgs, cam_infos, ex, ey, eyaw, skips = job[1:7]
                    use_coco = bool(job[7]) if len(job) >= 8 else True
                    # 动态巡检恒定开启轻量 COCO 补盲（~8.5ms/路）；纯静态巡检关闭 COCO 消假移动并提高检测/OCR 帧率
                    snap = self._run_fast_detect(
                        detector, cam_imgs, cam_infos, ex, ey, eyaw, skips,
                        queue_ocr=True, epoch=ep,
                        coco_detector=(coco_det if use_coco else None),
                        coco_cams=({"0", "1", "2", "3"} if use_coco else set()),
                    )
                    with self._lock:
                        if self._epoch == ep:
                            self._latest_patrol = snap
            except Exception:
                pass
            finally:
                with self._lock:
                    self.det_busy = False

    def _ocr_loop(self):
        try:
            with self._init_lock:
                ocr = create_ocr_engine()
                # 绘制真实字符预热 det + cls + rec 全部 3 个模型，杜绝实车首张贴纸触发 1.1s 懒加载
                warm = np.full((64, 160, 3), 245, dtype=np.uint8)
                cv2.putText(warm, "B-05", (16, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3)
                ocr(warm, use_det=True, use_cls=True, use_rec=True)
                ocr(warm, use_det=False, use_cls=False, use_rec=True)
            with self._lock:
                self._ocr_ready = True
                self.ready = self._det_ready and self._ocr_ready
        except Exception as exc:
            self.init_error = f"ocr:{type(exc).__name__}: {exc}"
            return

        while not self._stop:
            self._ocr_event.wait(timeout=0.05)
            self._ocr_event.clear()
            while not self._stop:
                kind = ""
                payload = None
                with self._lock:
                    ep = self._epoch
                    if self._pending_ocr_sign is not None:
                        kind, payload = "sign", self._pending_ocr_sign
                        self._pending_ocr_sign = None
                        self.ocr_busy = True
                    elif self._pending_ocr_door is not None:
                        kind, payload = "door", self._pending_ocr_door
                        self._pending_ocr_door = None
                        self.ocr_busy = True
                    elif self._pending_ocr_plates is not None:
                        kind, payload = "plates", self._pending_ocr_plates
                        self._pending_ocr_plates = None
                        self.ocr_busy = True
                if payload is None:
                    break
                try:
                    if kind == "sign":
                        crop, box_wh, src, scale = payload
                        txts, scores, _ = _run_ocr_lines(ocr, crop, upscale=scale)
                        res = SignReadResult(
                            ts=time.monotonic(),
                            lines=txts,
                            full_text="".join(txts),
                            box_wh=box_wh,
                            conf=float(np.mean(scores)) if scores else 0.0,
                            source=src,
                        )
                        with self._lock:
                            if self._epoch == ep:
                                self._latest_sign = res
                    elif kind == "door":
                        cam_id, bgr, ex, ey, eyaw = payload
                        hits = self._run_door_sign(ocr, cam_id, bgr, ex, ey, eyaw)
                        if hits:
                            with self._lock:
                                if self._epoch == ep:
                                    self._latest_door.extend(hits)
                    elif kind == "plates":
                        # Pass 1: 先对全部候选贴纸跑 17ms rec_only 并即时流式发布，绝不让已读清贴纸苦等他牌兜底
                        fb_cand = None
                        for wxy, c_tight, c_pad, pw, ex, ey, cname, bcol in payload:
                            sid, sconf, _ = _read_plate_crops(ocr, c_tight, None, pw, allow_fallback=False)
                            if sid is not None and sconf >= 0.68:
                                with self._lock:
                                    if self._epoch == ep:
                                        self._latest_plates.append(
                                            PlateReadHit(time.monotonic(), wxy, sid, sconf, pw, ex, ey, cname, bcol)
                                        )
                            elif fb_cand is None and c_pad is not None and pw >= PLATE_FALLBACK_MIN_W:
                                fb_cand = (wxy, c_tight, c_pad, pw, ex, ey, cname, bcol)
                        # Pass 2: 每批至多对 1 张最大未读清近景贴纸执行 det+rec 兜底（黄牌同步支持镜像复读）
                        if fb_cand is not None:
                            wxy, c_tight, c_pad, pw, ex, ey, cname, bcol = fb_cand
                            sid2, conf2 = _read_plate_fallback(ocr, c_pad, is_yellow_roof_plate(c_tight))
                            if sid2 is not None and conf2 >= 0.68:
                                with self._lock:
                                    if self._epoch == ep:
                                        self._latest_plates.append(
                                            PlateReadHit(time.monotonic(), wxy, sid2, conf2, pw, ex, ey, cname, bcol)
                                        )
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self.ocr_busy = False

    def _run_door_sign(
        self, ocr, cam_id: str, bgr: np.ndarray, ex: float, ey: float, eyaw: float
    ) -> list[DoorSignHit]:
        # 裁取立面门牌高度带 (y∈[80, 280]) 并 2× 上采样，保留周围上下文避免紧框漏检
        y_off = 80
        band = bgr[y_off:280, :]
        txts, _, boxes = _run_ocr_lines(ocr, band, upscale=2.0)
        now = time.monotonic()
        hits: list[DoorSignHit] = []
        for t, box in zip(txts, boxes):
            if any(k in t for k in ("栋", "单元", "门诊", "入口", "楼", "东门", "西门", "南门", "北门", "大门", "正门")):
                u = float(np.mean(box[:, 0]))
                v = float(np.mean(box[:, 1])) + y_off
                hits.append(DoorSignHit(now, cam_id, t, u, v, ex, ey, eyaw))
        return hits

    def _run_fast_detect(
        self,
        detector: VLADetector,
        cam_imgs: dict[str, np.ndarray],
        cam_infos: dict[str, object],
        ex: float,
        ey: float,
        eyaw: float,
        skip_world_pts: list[tuple[float, float]],
        queue_ocr: bool = True,
        epoch: int = 0,
        coco_detector: CocoVehicleDetector | None = None,
        coco_cams: set[str] | None = None,
        pre_dets: dict[str, list[Detection]] | None = None,
    ) -> PatrolSnapshot:
        """快车道：主 YOLO + 通用 COCO 车辆补盲 + 针孔反投影 + 近距车身配色，零阻塞 OCR。"""
        snap = PatrolSnapshot(ts=time.monotonic(), ego_x=ex, ego_y=ey, ego_yaw=eyaw)
        plate_cands: list[tuple[int, tuple[float, float], np.ndarray, np.ndarray | None, int, str, str]] = []

        def _is_locked_near(wxy: tuple[float, float]) -> bool:
            for sx, sy in skip_world_pts:
                if math.hypot(wxy[0] - sx, wxy[1] - sy) <= PLATE_SKIP_LOCKED_M:
                    return True
            return False

        for cid, bgr in cam_imgs.items():
            h, w = bgr.shape[:2]
            cinfo = cam_infos.get(cid)
            dets = pre_dets[cid] if (pre_dets is not None and cid in pre_dets) else detector.detect(bgr, conf_thres=DET_CONF_THRES)
            raw_vehs = [d for d in dets if d.cls_name in ("vehicle", "tricycle")]
            coco_vehs = (
                coco_detector.detect(bgr, conf_thres=COCO_DET_CONF_THRES)
                if (coco_detector is not None and (coco_cams is None or cid in coco_cams))
                else []
            )
            plates = [d for d in dets if d.cls_name == "sticker_plate"]
            vehs: list[Detection] = []
            reclass_barriers: list[Detection] = []
            for d in raw_vehs:
                if d.cls_name in ("vehicle", "tricycle"):
                    coco_hit = any(
                        min(d.x2, c.x2) > max(d.x1, c.x1) and min(d.y2, c.y2) > max(d.y1, c.y1)
                        for c in coco_vehs
                    )
                    pl_hit = any(
                        (d.x1 - 18 <= p.cx <= d.x2 + 18) and (d.y1 - 36 <= p.cy <= d.y2 + 10)
                        for p in plates
                    )
                    if (not coco_hit) and (not pl_hit) and is_road_barrier_box(bgr, (d.x1, d.y1, d.x2, d.y2), cinfo):
                        reclass_barriers.append(d)
                        continue
                vehs.append(d)
            if coco_vehs:
                vehs = _merge_coco_vehicles(vehs, coco_vehs)
            excl_boxes = [(d.x1, d.y1, d.x2, d.y2) for d in vehs] + [
                (d.x1, d.y1, d.x2, d.y2) for d in dets if d.cls_name == "sign_board"
            ]
            used_plates: set[int] = set()

            # 极轻量橙色锥桶与红色水马检测并投影为世界坐标障碍物（同步合入被主模型误判为 vehicle 的红水马）
            obs_pts: list[tuple[float, float]] = []
            for ob in detect_road_obstacles(bgr, cam_id=cid, exclude_boxes=excl_boxes):
                ob_gnd = project_pixel_to_world(
                    ob.cx, float(ob.y2), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=ROAD_OBS_MAX_DIST_M
                )
                if ob_gnd is None:
                    continue
                ob_dist = math.hypot(ob_gnd[0] - ex, ob_gnd[1] - ey)
                obs_pts.append(ob_gnd)
                snap.items.append(
                    PatrolItem(
                        cam_id=cid,
                        cls_name=ob.cls_name,
                        conf=ob.conf,
                        world_xy=ob_gnd,
                        body_color="orange",
                        dist_m=ob_dist,
                    )
                )
            for rb in reclass_barriers:
                rb_gnd = project_pixel_to_world(
                    rb.cx, float(min(rb.y2, h - 1)), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=ROAD_OBS_MAX_DIST_M
                )
                if rb_gnd is None or any(math.hypot(rb_gnd[0] - ox, rb_gnd[1] - oy) <= 1.6 for ox, oy in obs_pts):
                    continue
                rb_dist = math.hypot(rb_gnd[0] - ex, rb_gnd[1] - ey)
                obs_pts.append(rb_gnd)
                snap.items.append(
                    PatrolItem(
                        cam_id=cid,
                        cls_name="barrier",
                        conf=rb.conf,
                        world_xy=rb_gnd,
                        body_color="red",
                        dist_m=rb_dist,
                    )
                )

            for v in vehs:
                gnd = project_pixel_to_world(
                    v.cx, float(min(v.y2, h - 1)), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=VISION_DETECT_MAX_DIST_M
                )
                if gnd is None:
                    continue
                # 贴脸下边逼近/截断大框轮胎已近出画，收紧中心推远量并封顶极近距离，防误判成 4~7m 外导致直撞
                bottom_clipped = ((v.y2 >= h - 8) and (v.h >= int(h * 0.32))) or (
                    (v.y2 >= h - 20) and (v.h >= int(h * 0.45))
                )
                wxy = _shift_toward_center(gnd, ex, ey, radial_shift=0.45 if bottom_clipped else 1.15)
                dist_m = math.hypot(wxy[0] - ex, wxy[1] - ey)
                if bottom_clipped and v.w >= int(w * 0.45) and dist_m > 3.4:
                    scale_d = 3.4 / dist_m
                    wxy = (ex + (wxy[0] - ex) * scale_d, ey + (wxy[1] - ey) * scale_d)
                    dist_m = 3.4

                cand_ps = []
                for pi, p in enumerate(plates):
                    if (v.x1 - 18 <= p.cx <= v.x2 + 18) and (v.y1 - 36 <= p.cy <= v.y2 + 10):
                        cand_ps.append((pi, p))
                pboxes = [(p.x1, p.y1, p.x2, p.y2) for _, p in cand_ps]

                cls_eff = v.cls_name
                if dist_m <= VISION_COLOR_DIST_M:
                    if cls_eff == "vehicle" and is_tuk_tuk_palette(bgr, (v.x1, v.y1, v.x2, v.y2)):
                        cls_eff = "tricycle"
                    color = classify_body_color(bgr, (v.x1, v.y1, v.x2, v.y2), pboxes)
                else:
                    color = "unknown"

                snap.items.append(
                    PatrolItem(
                        cam_id=cid,
                        cls_name=cls_eff,
                        conf=v.conf,
                        world_xy=wxy,
                        body_color=color,
                        dist_m=dist_m,
                    )
                )

                if queue_ocr and not _is_locked_near(wxy):
                    for pi, p in cand_ps:
                        used_plates.add(pi)
                        if p.w < PLATE_MIN_OCR_W:
                            continue
                        c_tight, c_pad = _crop_plate_pair(bgr, p)
                        plate_cands.append((p.w * p.h, wxy, c_tight, c_pad, p.w, cls_eff, color))
                else:
                    for pi, _ in cand_ps:
                        used_plates.add(pi)

            if queue_ocr:
                for pi, p in enumerate(plates):
                    if pi in used_plates or p.w < max(20, PLATE_MIN_OCR_W):
                        continue
                    sxy = project_pixel_to_world(p.cx, p.cy, cinfo, ex, ey, eyaw, target_h=0.90, max_dist=16.0)
                    if sxy is None or _is_locked_near(sxy):
                        continue
                    c_tight, c_pad = _crop_plate_pair(bgr, p)
                    plate_cands.append((p.w * p.h, sxy, c_tight, c_pad, p.w, "plate_only", "unknown"))

        if queue_ocr and plate_cands:
            plate_cands.sort(key=lambda t: t[0], reverse=True)
            batch = [
                (wxy, ct, cp, pw, ex, ey, cname, bcol)
                for _, wxy, ct, cp, pw, cname, bcol in plate_cands[:PLATE_MAX_PER_BATCH]
            ]
            with self._lock:
                if self._epoch == epoch:
                    self._pending_ocr_plates = batch
            self._ocr_event.set()
        return snap
