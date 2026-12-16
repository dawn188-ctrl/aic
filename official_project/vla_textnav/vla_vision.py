"""套二 VLA · 入口3 文本导航专用离线视觉模块。

仅保留：指令牌读牌、建筑侧视门牌精修、前视动态车/摩托车/锥桶/水马检测与针孔反投影。
彻底移除巡检贴纸 OCR、黄顶牌翻转、车身配色与三轮车配色判别；与根目录共享只读 models/ 权重。
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np
import onnxruntime as ort

# ==================== 文本导航视觉核心参数 ====================
BASE_DIR = Path(__file__).resolve().parent.parent
DET_MODEL_PATH = BASE_DIR / "models" / "vla_det.onnx"
DET_META_PATH = BASE_DIR / "models" / "vla_det_meta.json"
COCO_DET_MODEL_PATH = BASE_DIR / "models" / "yolox_nano.onnx"

DET_CONF_THRES = 0.35
COCO_DET_CONF_THRES = 0.34
DET_IOU_THRES = 0.45
_COCO_VEHICLE_IDS = (2, 3, 5, 7)  # COCO: car, motorcycle, bus, truck
SIGN_MIN_CONF = 0.40
SIGN_PAD_RATIO = 0.16             # 指令牌裁切留白比例
VISION_DETECT_MAX_DIST_M = 28.0   # 高速前视动态车反投影上限 (m)
ROAD_OBS_MAX_DIST_M = 18.0        # 锥桶/水马单目有效投影距离上限 (m)
_ROAD_OBS_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

DEFAULT_FX = 184.752075
DEFAULT_FY = 138.564056
DEFAULT_CX = 320.0
DEFAULT_CY = 240.0
DEFAULT_CAM_Z = 1.91
# ============================================================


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
    cls_name: str               # "vehicle" | "tricycle" | "cone" | "barrier"
    conf: float
    world_xy: tuple[float, float]
    dist_m: float = 0.0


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
    """将地平线以下像素 (u, v) 按离地高度 target_h 反投影到世界坐标 (X, Y)。"""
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
    cr_x, cr_y = cf_y, -cf_x

    return cw_x + d_fwd * cf_x + d_right * cr_x, cw_y + d_fwd * cf_y + d_right * cr_y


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
    return img[max(0, y1 - ph):min(h, y2 + ph), max(0, x1 - pw):min(w, x2 + pw)]


def is_road_barrier_box(bgr: np.ndarray, box: tuple[int, int, int, int], cam_info) -> bool:
    """识别被主模型误框成 vehicle/tricycle 的注水水马（顶高 <=1.32m + 红橙色无车窗暗区）。"""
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
    """极轻量橙色锥桶与红色水马检测（320x240 地面带，~1~2 ms）。"""
    h, w = bgr.shape[:2]
    if h < 40 or w < 40:
        return []
    sw, sh = 320, 240
    small = cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA) if (w != sw or h != sh) else bgr
    sx, sy = w / float(sw), h / float(sh)

    y0, y1 = 115, 230
    hsv = cv2.cvtColor(small[y0:y1, :], cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mask = (((H <= 17) | (H >= 167)) & (S >= 150) & (V >= 120)).astype(np.uint8)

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
    """本地 CPU onnxruntime 封装（共享 models/vla_det.onnx）。"""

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

        out = self.sess.run(None, {self.in_name: inp[None]})[0][0].T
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
            if cname in ("vehicle", "tricycle") and y > int(h * 0.80) and (x + 0.5 * bw) > w * 0.25 and (x + 0.5 * bw) < w * 0.75:
                continue
            dets.append(Detection(cname, float(sel_conf[idx]), x, y, x + bw, y + bh))
        return dets


class CocoVehicleDetector:
    """通用 COCO 轻量车辆/摩托车补盲检测器（YOLOX-Nano, 416x416, ~14ms CPU）。"""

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
    img = cv2.resize(bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC) if upscale != 1.0 else bgr
    res = ocr_engine(img, use_det=True, use_cls=True, use_rec=True)
    if res is None or not getattr(res, "txts", None):
        return [], [], []
    txts = list(res.txts)
    scores = [float(s) for s in (res.scores if getattr(res, "scores", None) is not None else [1.0] * len(txts))]
    boxes = list(res.boxes) if getattr(res, "boxes", None) is not None else [np.zeros((4, 2))] * len(txts)
    order = sorted(range(len(txts)), key=lambda i: (round(float(np.mean(boxes[i][:, 1])) / 18.0), float(np.mean(boxes[i][:, 0]))))
    return [txts[i] for i in order], [scores[i] for i in order], [boxes[i] / upscale for i in order]


def create_ocr_engine():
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
    signs = [d for d in dets if d.cls_name == "sign_board" and d.conf >= SIGN_MIN_CONF and d.w >= 40 and d.h >= 20]
    if signs:
        best = max(signs, key=lambda d: d.w * d.h)
        crop = _padded_crop(bgr, best.x1, best.y1, best.x2, best.y2, SIGN_PAD_RATIO)
        scale = 4.0 if best.w < 135 else (3.0 if best.w < 280 else 2.0)
        return crop, (best.w, best.h), "yolo_sign", scale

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
    dets = detector.detect(bgr, conf_thres=SIGN_MIN_CONF)
    return _extract_sign_crop_from_dets(bgr, dets)


def read_sign_board_sync(detector: VLADetector, ocr_engine, bgr: np.ndarray) -> SignReadResult:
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


def _shift_toward_center(wxy: tuple[float, float], ex: float, ey: float, radial_shift: float = 1.15) -> tuple[float, float]:
    dx, dy = wxy[0] - ex, wxy[1] - ey
    dist = math.hypot(dx, dy)
    if dist < 0.5:
        return wxy
    return wxy[0] + dx / dist * radial_shift, wxy[1] + dy / dist * radial_shift


class AsyncVisionWorker:
    """文本导航双线程异步视觉管线：
    - 快车道 (vla-det)：cam0 前视 vla_det + YOLOX-Nano 车辆/水马/锥桶检测与指令牌裁切。
    - 慢车道 (vla-ocr)：指令牌全文 OCR 与建筑立面门牌定位。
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

        self._epoch = 0
        self._pending_det: tuple | None = None
        self._pending_ocr_sign: tuple | None = None
        self._pending_ocr_door: tuple | None = None

        self._latest_sign: SignReadResult | None = None
        self._latest_door: list[DoorSignHit] = []
        self._latest_patrol: PatrolSnapshot | None = None

        self._det_thread = threading.Thread(target=self._det_loop, name="vla-textnav-det", daemon=True)
        self._ocr_thread = threading.Thread(target=self._ocr_loop, name="vla-textnav-ocr", daemon=True)
        self._det_thread.start()
        self._ocr_thread.start()

    @property
    def busy(self) -> bool:
        return self.det_busy

    def reset_episode(self):
        with self._lock:
            self._epoch += 1
            self._pending_det = None
            self._pending_ocr_sign = None
            self._pending_ocr_door = None
            self._latest_sign = None
            self._latest_door = []
            self._latest_patrol = None

    def stop(self):
        self._stop = True
        self._det_event.set()
        self._ocr_event.set()

    def submit_sign(self, bgr: np.ndarray) -> bool:
        with self._lock:
            if not self.ready or self.det_busy:
                return False
            self._pending_det = ("sign", bgr.copy())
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
        """单前视快速检测（vla_det + YOLOX-Nano + 锥桶/水马，零 OCR）。"""
        with self._lock:
            if not self.ready or self.det_busy:
                return False
            self._pending_det = ("front", bgr.copy(), cam_info, ego_x, ego_y, ego_yaw)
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
                    _, bgr = job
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
                elif kind == "front":
                    _, bgr, cinfo, ex, ey, eyaw = job
                    snap = self._run_front_detect(detector, coco_det, bgr, cinfo, ex, ey, eyaw)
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
                warm = np.full((64, 160, 3), 245, dtype=np.uint8)
                cv2.putText(warm, "30km/h", (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (15, 15, 15), 2)
                ocr(warm, use_det=True, use_cls=True, use_rec=True)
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
                except Exception:
                    pass
                finally:
                    with self._lock:
                        self.ocr_busy = False

    def _run_door_sign(
        self, ocr, cam_id: str, bgr: np.ndarray, ex: float, ey: float, eyaw: float
    ) -> list[DoorSignHit]:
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

    def _run_front_detect(
        self,
        detector: VLADetector,
        coco_det: CocoVehicleDetector | None,
        bgr: np.ndarray,
        cinfo: object,
        ex: float,
        ey: float,
        eyaw: float,
    ) -> PatrolSnapshot:
        """前视高速防撞快车道：vla_det + YOLOX-Nano 车辆补盲 + 红水马纠偏 + 锥桶检测。"""
        snap = PatrolSnapshot(ts=time.monotonic(), ego_x=ex, ego_y=ey, ego_yaw=eyaw)
        h, w = bgr.shape[:2]
        dets = detector.detect(bgr, conf_thres=DET_CONF_THRES)
        raw_vehs = [d for d in dets if d.cls_name in ("vehicle", "tricycle")]
        coco_vehs = coco_det.detect(bgr, conf_thres=COCO_DET_CONF_THRES) if coco_det is not None else []
        vehs: list[Detection] = []
        reclass_barriers: list[Detection] = []
        for d in raw_vehs:
            coco_hit = any(
                min(d.x2, c.x2) > max(d.x1, c.x1) and min(d.y2, c.y2) > max(d.y1, c.y1)
                for c in coco_vehs
            )
            if (not coco_hit) and is_road_barrier_box(bgr, (d.x1, d.y1, d.x2, d.y2), cinfo):
                reclass_barriers.append(d)
                continue
            vehs.append(d)
        if coco_vehs:
            vehs = _merge_coco_vehicles(vehs, coco_vehs)
        excl_boxes = [(d.x1, d.y1, d.x2, d.y2) for d in vehs] + [
            (d.x1, d.y1, d.x2, d.y2) for d in dets if d.cls_name == "sign_board"
        ]

        obs_pts: list[tuple[float, float]] = []
        for ob in detect_road_obstacles(bgr, cam_id="0", exclude_boxes=excl_boxes):
            ob_gnd = project_pixel_to_world(
                ob.cx, float(ob.y2), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=ROAD_OBS_MAX_DIST_M
            )
            if ob_gnd is None:
                continue
            obs_pts.append(ob_gnd)
            snap.items.append(
                PatrolItem(
                    cam_id="0",
                    cls_name=ob.cls_name,
                    conf=ob.conf,
                    world_xy=ob_gnd,
                    dist_m=math.hypot(ob_gnd[0] - ex, ob_gnd[1] - ey),
                )
            )
        for rb in reclass_barriers:
            rb_gnd = project_pixel_to_world(
                rb.cx, float(min(rb.y2, h - 1)), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=ROAD_OBS_MAX_DIST_M
            )
            if rb_gnd is None or any(math.hypot(rb_gnd[0] - ox, rb_gnd[1] - oy) <= 1.6 for ox, oy in obs_pts):
                continue
            obs_pts.append(rb_gnd)
            snap.items.append(
                PatrolItem(
                    cam_id="0",
                    cls_name="barrier",
                    conf=rb.conf,
                    world_xy=rb_gnd,
                    dist_m=math.hypot(rb_gnd[0] - ex, rb_gnd[1] - ey),
                )
            )

        for v in vehs:
            gnd = project_pixel_to_world(
                v.cx, float(min(v.y2, h - 1)), cinfo, ex, ey, eyaw, target_h=0.0, max_dist=VISION_DETECT_MAX_DIST_M
            )
            if gnd is None:
                continue
            bottom_clipped = ((v.y2 >= h - 8) and (v.h >= int(h * 0.32))) or (
                (v.y2 >= h - 20) and (v.h >= int(h * 0.45))
            )
            wxy = _shift_toward_center(gnd, ex, ey, radial_shift=0.45 if bottom_clipped else 1.15)
            dist_m = math.hypot(wxy[0] - ex, wxy[1] - ey)
            if bottom_clipped and v.w >= int(w * 0.45) and dist_m > 3.4:
                scale_d = 3.4 / dist_m
                wxy = (ex + (wxy[0] - ex) * scale_d, ey + (wxy[1] - ey) * scale_d)
                dist_m = 3.4
            snap.items.append(
                PatrolItem(
                    cam_id="0",
                    cls_name=v.cls_name,
                    conf=v.conf,
                    world_xy=wxy,
                    dist_m=dist_m,
                )
            )
        return snap
