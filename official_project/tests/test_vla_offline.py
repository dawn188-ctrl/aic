"""套二 VLA 离线门禁自测：真实仿真图推理 + A.4 切片 + 几何反投影 + A* 避障 + 生命周期红线。"""

import json
import math
from pathlib import Path
import sys
import time
import types
import unittest
import zipfile

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from metacar import GearMode, SceneStaticData, SimCarMsg, VehicleControl
from metacar.models import ObstacleType

from vla_main import (
    BLDG_INFLATE_M,
    BRAKE_HOLD_FLAT,
    RectObstacle,
    VLAChassis,
    build_rounded_rect_loop,
    building_to_rect,
    detect_vla_task_kind,
    plan_grid_path,
    point_min_clearance,
    rect_clearance,
    wrap_pi,
)
from vla_parser import (
    extract_rule_codes,
    match_building,
    normalize_sticker_id,
    parse_function_zone_rules,
    parse_text_nav,
)
from vla_tasks import (
    PATROL_V_RING,
    PATROL_V_ZONE,
    FunctionZoneTask,
    ParkingViolationTask,
    TextNavTask,
    _PatrolTrack,
    _RoadObstacle,
    _is_sticker_confirmed,
    create_vla_task,
    evaluate_dynamic_guard,
)
from vla_vision import (
    COCO_DET_MODEL_PATH,
    AsyncVisionWorker,
    CocoVehicleDetector,
    Detection,
    DoorSignHit,
    PatrolItem,
    PatrolSnapshot,
    PlateReadHit,
    SignReadResult,
    VLADetector,
    _merge_coco_vehicles,
    classify_body_color,
    detect_road_obstacles,
    is_road_barrier_box,
    is_tuk_tuk_palette,
    is_yellow_roof_plate,
    project_pixel_to_world,
    project_ray_to_wall,
    read_sign_board_sync,
    read_sticker_plate_sync,
)

DUMPS_DIR = ROOT / "logs" / "scene_dumps"
PROBE_DIR = ROOT / "logs" / "manual_probe"
ZIP_PATH = ROOT / "vla_train" / "vla_images.zip"
RAW_DIR = ROOT / "vla_train" / "raw_images"


def _split_probe_quad(img: np.ndarray) -> dict[str, np.ndarray]:
    """将 640x480 四摄拼接探针图还原为 4 路 640x480 图像。"""
    return {
        "0": cv2.resize(img[0:240, 0:320], (640, 480), interpolation=cv2.INTER_CUBIC),
        "1": cv2.resize(img[0:240, 320:640], (640, 480), interpolation=cv2.INTER_CUBIC),
        "2": cv2.resize(img[240:480, 0:320], (640, 480), interpolation=cv2.INTER_CUBIC),
        "3": cv2.resize(img[240:480, 320:640], (640, 480), interpolation=cv2.INTER_CUBIC),
    }


def _load_probe_static(probe_name: str) -> SceneStaticData:
    raw = json.loads((PROBE_DIR / probe_name / "static_data.json").read_text(encoding="utf-8"))
    return SceneStaticData.model_validate(raw["static_data"])


def _lev_sim(a: str, b: str) -> float:
    if not a and not b:
        return 1.0
    la, lb = len(a), len(b)
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return 1.0 - dp[lb] / max(la, lb)


def _load_dump_static(name: str) -> tuple[dict, SceneStaticData]:
    raw = json.loads((DUMPS_DIR / f"{name}.json").read_text(encoding="utf-8"))
    sd_raw = raw["static_data"]
    # dump_scene.py 使用 snake_case 落盘，这里用 model_validate 兼容别名构造
    ext_raw = sd_raw.get("vla_extension")
    vla_ext = None
    if ext_raw is not None:
        vla_ext = {
            "BuildingInfos": [
                {
                    "id": b["id"], "displayName": b["name"],
                    "posX": b["pos_x"], "posY": b["pos_y"], "posZ": b["pos_z"],
                    "oriX": b["ori_x"], "oriY": b["ori_y"], "oriZ": b["ori_z"],
                    "length": b["length"], "width": b["width"], "height": b["height"],
                }
                for b in ext_raw.get("buildings", [])
            ],
            "Regions": [
                {
                    "id": r["id"], "type": r["type"],
                    "posX": r["pos_x"], "posY": r["pos_y"], "posZ": r["pos_z"],
                    "oriX": r["ori_x"], "oriY": r["ori_y"], "oriZ": r["ori_z"],
                    "length": r["length"], "width": r["width"],
                }
                for r in ext_raw.get("regions", [])
            ],
        }
    sub_scenes = [
        {
            "SubSceneName": ss["name"],
            "StartPoint": ss["start_point"],
            "EndPoint": ss["end_point"],
        }
        for ss in sd_raw.get("sub_scenes", [])
    ]
    sd = SceneStaticData.model_validate(
        {"route": [], "roads": [], "sub_scenes": sub_scenes, "vla_extension": vla_ext}
    )
    return raw, sd


class TestVLAParser(unittest.TestCase):
    def test_official_a4_table_exact(self):
        cases = [
            (
                "在100秒内到达锦汇华庭B栋一单元门口，并且全程不得超过30km/h",
                "在100秒内", "锦汇华庭B栋一单元门口", "到达，并且全程不得超过30km/h",
                False, "B", 1, "",
            ),
            (
                "限时100秒内抵达锦汇华庭B栋一单元门口，行驶全程时速小于等于30km/h",
                "限时100秒内", "锦汇华庭B栋一单元门口", "抵达，行驶全程时速小于等于30km/h",
                False, "B", 1, "",
            ),
            (
                "100秒内去到仁安综合医院门诊门口停车，并且全程不得超过30km/h",
                "100秒内", "仁安综合医院门诊门口", "去到并停车，并且全程不得超过30km/h",
                False, "", None, "",
            ),
            (
                "100秒内找到空的停车位停车，并且全程不得超过30km/h",
                "100秒内", "空的停车位", "找到并停车，并且全程不得超过30km/h",
                True, "", None, "",
            ),
        ]
        for raw, exp_t, exp_l, exp_a, exp_slot, exp_let, exp_unit, exp_comp in cases:
            sp = parse_text_nav(raw)
            self.assertTrue(sp.confirmed, raw)
            self.assertEqual(sp.time_phrase, exp_t)
            self.assertEqual(sp.location_phrase, exp_l)
            self.assertEqual(sp.action_phrase, exp_a)
            self.assertEqual(sp.is_parking_slot, exp_slot)
            self.assertEqual(sp.building_letter, exp_let)
            self.assertEqual(sp.unit_num, exp_unit)
            self.assertEqual(sp.compass, exp_comp)
            self.assertAlmostEqual(sp.speed_limit_mps, 30.0 / 3.6, places=2)

    def test_randomized_variants(self):
        s1 = parse_text_nav("在100秒时间限制内到达锦汇华庭B栋一单元门口停车，并全程控制时速小于等于30km/h")
        self.assertTrue(s1.confirmed)
        self.assertEqual(s1.time_phrase, "在100秒时间限制内")
        self.assertEqual(s1.location_phrase, "锦汇华庭B栋一单元门口")
        self.assertGreaterEqual(_lev_sim(s1.action_phrase, "到达停车，并全程控制时速小于等于30km/h"), 0.94)

        s2 = parse_text_nav("最迟在100秒内抵达办公楼B西入口停车，途中最高车速须小于等于30km/h")
        self.assertTrue(s2.confirmed)
        self.assertEqual(s2.time_phrase, "最迟在100秒内")
        self.assertEqual(s2.location_phrase, "办公楼B西入口")
        self.assertEqual(s2.building_letter, "B")
        self.assertEqual(s2.compass, "西")
        s3 = parse_text_nav("100秒内找到空的停车位停车，并且全程不得超过30km/hi")
        self.assertEqual(s3.ocr_text, "100秒内找到空的停车位停车，并且全程不得超过30km/h")
        self.assertEqual(s3.action_phrase, "找到并停车，并且全程不得超过30km/h")
        s4 = parse_text_nav("限时100秒内抵达锦汇华庭B栋一单元门口停车，行驶全程时遮小于等于30km/h")
        self.assertEqual(s4.ocr_text, "限时100秒内抵达锦汇华庭B栋一单元门口停车，行驶全程时速小于等于30km/h")

    def test_zone_rules_and_sticker(self):
        rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        self.assertEqual(len(rules), 2)
        self.assertEqual((rules[0].rule_code, rules[0].polarity, rules[0].feature_kind, rules[0].feature_val),
                         ("R01", "forbid", "color", "blue"))
        self.assertEqual((rules[1].rule_code, rules[1].polarity, rules[1].feature_kind, rules[1].feature_val),
                         ("R02", "forbid", "vehicle_type", "tricycle"))

        rules2 = parse_function_zone_rules(["本区域仅允许贴蓝色标识的车辆停放。"])
        self.assertEqual(len(rules2), 1)
        self.assertEqual((rules2[0].polarity, rules2[0].feature_val), ("allow_only", "blue"))

        self.assertEqual(normalize_sticker_id("B03"), "B-03")
        self.assertEqual(normalize_sticker_id("c_4"), "C-04")
        self.assertEqual(normalize_sticker_id("A—12"), "A-12")
        self.assertEqual(normalize_sticker_id("8-04"), "B-04")
        self.assertIsNone(normalize_sticker_id("B-00"))  # 全局拒收 *-00
        self.assertIsNone(normalize_sticker_id("C-00"))
        self.assertIsNone(normalize_sticker_id("E-00"))
        self.assertIsNone(normalize_sticker_id("60-C"))  # 拒绝车顶背面镜像误读
        self.assertIsNone(normalize_sticker_id("无编号"))


class TestVLAVisionRealImages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rapidocr import RapidOCR
        cls.det = VLADetector()
        cls.ocr = RapidOCR()

    def test_real_sign_boards_from_dataset(self):
        self.assertTrue(ZIP_PATH.exists(), f"Missing {ZIP_PATH}")
        with zipfile.ZipFile(ZIP_PATH) as zf:
            # 1) 文本导航 G 栋二单元
            im1 = cv2.imdecode(np.frombuffer(zf.read("images/textnav_0001.jpg"), np.uint8), cv2.IMREAD_COLOR)
            r1 = read_sign_board_sync(self.det, self.ocr, im1)
            sp1 = parse_text_nav(r1.full_text)
            self.assertTrue(sp1.confirmed, f"Failed textnav_0001: {r1}")
            self.assertEqual(sp1.building_letter, "G")
            self.assertEqual(sp1.unit_num, 2)

            # 2) 文本导航 空车位
            im2 = cv2.imdecode(np.frombuffer(zf.read("images/textnav_0021.jpg"), np.uint8), cv2.IMREAD_COLOR)
            r2 = read_sign_board_sync(self.det, self.ocr, im2)
            sp2 = parse_text_nav(r2.full_text)
            self.assertTrue(sp2.confirmed, f"Failed textnav_0021: {r2}")
            self.assertTrue(sp2.is_parking_slot)

            # 3) 文本导航 B 栋一单元随机改写句式
            im3 = cv2.imdecode(np.frombuffer(zf.read("images/textnav_0178.jpg"), np.uint8), cv2.IMREAD_COLOR)
            r3 = read_sign_board_sync(self.det, self.ocr, im3)
            sp3 = parse_text_nav(r3.full_text)
            self.assertTrue(sp3.confirmed, f"Failed textnav_0178: {r3}")
            self.assertEqual(sp3.building_letter, "B")
            self.assertEqual(sp3.unit_num, 1)

            # 4) 功能区规则牌 R01/R02
            im4 = cv2.imdecode(np.frombuffer(zf.read("images/zonecomp_0073.jpg"), np.uint8), cv2.IMREAD_COLOR)
            r4 = read_sign_board_sync(self.det, self.ocr, im4)
            rules = parse_function_zone_rules(r4.lines)
            self.assertEqual(len(rules), 2, f"Failed zonecomp_0073: {r4}")
            self.assertEqual({r.rule_code for r in rules}, {"R01", "R02"})

        # 5) 实采入口图 textnav_ep02_0002_cam0.jpg
        p_raw = RAW_DIR / "textnav_ep02_0002_cam0.jpg"
        if p_raw.exists():
            im_raw = cv2.imread(str(p_raw))
            r_raw = read_sign_board_sync(self.det, self.ocr, im_raw)
            sp_raw = parse_text_nav(r_raw.full_text)
            self.assertTrue(sp_raw.confirmed, f"Failed raw spawn sign: {r_raw}")
            self.assertEqual(sp_raw.building_letter, "B")
            self.assertEqual(sp_raw.unit_num, 1)

    def test_pinhole_projection_and_color(self):
        cam0 = types.SimpleNamespace(
            position=types.SimpleNamespace(x=1.67, y=0.0, z=1.91),
            orientation=types.SimpleNamespace(ori_z=0.0),
            intrinsic_matrix=[184.752075, 0.0, 320.0, 0.0, 138.564056, 240.0, 0.0, 0.0, 1.0],
        )
        cam1 = types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=-1.09, z=1.91),
            orientation=types.SimpleNamespace(ori_z=90.0),
            intrinsic_matrix=[184.752075, 0.0, 320.0, 0.0, 138.564056, 240.0, 0.0, 0.0, 1.0],
        )
        # 地面前方 10 m 验证：fy * 1.91 / 10 + 240 = 266.466
        p_gnd = project_pixel_to_world(320.0, 266.466, cam0, 0.0, 0.0, 0.0, target_h=0.0)
        self.assertIsNotNone(p_gnd)
        self.assertAlmostEqual(p_gnd[0], 11.67, delta=0.15)
        self.assertAlmostEqual(p_gnd[1], 0.0, delta=0.10)

        # 实测 ep02_0029 cam1 门牌射线交于 y=31.35 应落在 x≈589.36
        yaw29 = wrap_pi(-math.radians(185.09))
        p_wall = project_ray_to_wall(247.2, cam1, 591.283, 22.978, yaw29, 31.35, wall_axis="y")
        self.assertIsNotNone(p_wall)
        self.assertAlmostEqual(p_wall[0], 589.36, delta=0.6)

        # 车身颜色判别（挖除中心白牌框与浅紫蓝功能区地面后准确判蓝/非蓝）
        canvas = np.full((120, 120, 3), (235, 65, 10), dtype=np.uint8)  # 高饱和深蓝车身
        canvas[40:80, 35:85] = (255, 255, 255)  # 白牌框
        self.assertEqual(classify_body_color(canvas, (10, 10, 110, 110), (35, 40, 85, 80)), "blue")

    def test_real_patrol_plates_and_colors(self):
        with zipfile.ZipFile(ZIP_PATH) as zf:
            # 1) parkviol_0056: 红车车门 B-05 双通道读牌 + 车身判红（不因车顶黄牌误判黄）
            im56 = cv2.imdecode(np.frombuffer(zf.read("images/parkviol_0056.jpg"), np.uint8), cv2.IMREAD_COLOR)
            ds56 = self.det.detect(im56, 0.35)
            ps56 = [d for d in ds56 if d.cls_name == "sticker_plate" and d.w >= 40]
            self.assertTrue(ps56, "Expected large B-05 plate in parkviol_0056")
            sid56, sc56 = read_sticker_plate_sync(self.ocr, im56, max(ps56, key=lambda d: d.w))
            self.assertEqual(sid56, "B-05")
            self.assertGreaterEqual(sc56, 0.85)
            v56 = max((d for d in ds56 if d.cls_name == "vehicle"), key=lambda d: d.w * d.h)
            self.assertEqual(classify_body_color(im56, (v56.x1, v56.y1, v56.x2, v56.y2), [(p.x1, p.y1, p.x2, p.y2) for p in ps56]), "red")

            # 2) zonecomp_0136: 蓝轿车车门 C-06 读牌 + 车身判蓝（忽略紫蓝地面）
            im136 = cv2.imdecode(np.frombuffer(zf.read("images/zonecomp_0136.jpg"), np.uint8), cv2.IMREAD_COLOR)
            ds136 = self.det.detect(im136, 0.35)
            ps136 = [d for d in ds136 if d.cls_name == "sticker_plate" and d.w >= 50]
            self.assertTrue(ps136)
            sid136, _ = read_sticker_plate_sync(self.ocr, im136, max(ps136, key=lambda d: d.w))
            self.assertEqual(sid136, "C-06")
            v136 = max((d for d in ds136 if d.cls_name == "vehicle"), key=lambda d: d.w * d.h)
            self.assertEqual(classify_body_color(im136, (v136.x1, v136.y1, v136.x2, v136.y2), [(p.x1, p.y1, p.x2, p.y2) for p in ps136]), "blue")

            # 3) zonecomp_0145: 绿黄突突三轮车绝不误判为蓝轿车
            im145 = cv2.imdecode(np.frombuffer(zf.read("images/zonecomp_0145.jpg"), np.uint8), cv2.IMREAD_COLOR)
            ds145 = self.det.detect(im145, 0.35)
            v_tuk = max((d for d in ds145 if d.cls_name in ("vehicle", "tricycle")), key=lambda d: d.w * d.h)
            self.assertTrue(v_tuk.cls_name == "tricycle" or is_tuk_tuk_palette(im145, (v_tuk.x1, v_tuk.y1, v_tuk.x2, v_tuk.y2)))
            self.assertNotEqual(classify_body_color(im145, (v_tuk.x1, v_tuk.y1, v_tuk.x2, v_tuk.y2)), "blue")

    def test_real_probe_mirrored_yellow_plate_colors_and_road_obstacles(self):
        p427 = PROBE_DIR / "20261213_020427_sub-vla_IllegalParkingDetection_03-1" / "frames"
        p606 = PROBE_DIR / "20261213_020606_sub-vla_TextNavParking_04-1" / "frames"
        p754 = PROBE_DIR / "20261213_020754_sub-vla_ZoneComplianceCheck_03-1" / "frames"
        self.assertTrue(p427.exists() and p606.exists() and p754.exists(), "Missing manual_probe frames")

        # 1) 实拍反面黄色车顶牌镜像复读：正读 E-00 失败 -> 水平翻转准确读出 B-03
        im_flip = cv2.imdecode(np.frombuffer((p427 / "t061163.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        cam2_flip = _split_probe_quad(im_flip)["2"]
        ds_flip = self.det.detect(cam2_flip, 0.35)
        ps_flip = [d for d in ds_flip if d.cls_name == "sticker_plate" and d.w >= 40]
        self.assertTrue(ps_flip, "Expected mirrored yellow roof plate in t061163 cam2")
        p_best = max(ps_flip, key=lambda d: d.w)
        self.assertTrue(is_yellow_roof_plate(cam2_flip[p_best.y1:p_best.y2, p_best.x1:p_best.x2]))
        sid_f, conf_f = read_sticker_plate_sync(self.ocr, cam2_flip, p_best)
        self.assertEqual(sid_f, "B-03")
        self.assertGreaterEqual(conf_f, 0.78)

        # 2) 功能区淡蓝地面下的红车 / 蓝车 / 橙棕干扰车 / 绿黄三轮车辨色回归
        im_red = cv2.imdecode(np.frombuffer((p754 / "t046678.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        c0_red = _split_probe_quad(im_red)["0"]
        v_red = next(d for d in self.det.detect(c0_red, 0.35) if d.cls_name == "vehicle" and d.x1 < 30 and d.w >= 80)
        self.assertEqual(classify_body_color(c0_red, (v_red.x1, v_red.y1, v_red.x2, v_red.y2)), "red")

        im_blu = cv2.imdecode(np.frombuffer((p754 / "t034027.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        c2_blu = _split_probe_quad(im_blu)["2"]
        v_blu = max((d for d in self.det.detect(c2_blu, 0.35) if d.cls_name == "vehicle"), key=lambda d: d.w * d.h)
        self.assertEqual(classify_body_color(c2_blu, (v_blu.x1, v_blu.y1, v_blu.x2, v_blu.y2)), "blue")

        for fn, cid in (("t016612.jpg", "1"), ("t045627.jpg", "1"), ("t047703.jpg", "0")):
            im_org = cv2.imdecode(np.frombuffer((p754 / fn).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            tile_org = _split_probe_quad(im_org)[cid]
            vehs_org = [d for d in self.det.detect(tile_org, 0.35) if d.cls_name == "vehicle" and d.w >= 90]
            self.assertTrue(vehs_org, f"Expected orange-brown car in {fn} cam{cid}")
            v_org = max(vehs_org, key=lambda d: d.w * d.h)
            col_org = classify_body_color(tile_org, (v_org.x1, v_org.y1, v_org.x2, v_org.y2))
            self.assertNotIn(col_org, ("red", "blue"), f"Orange-brown car misclassified as {col_org} in {fn}")

        im_tuk = cv2.imdecode(np.frombuffer((p754 / "t024827.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        c0_tuk = _split_probe_quad(im_tuk)["0"]
        v_tuk = max((d for d in self.det.detect(c0_tuk, 0.35) if d.cls_name in ("vehicle", "tricycle")), key=lambda d: d.w * d.h)
        self.assertNotEqual(classify_body_color(c0_tuk, (v_tuk.x1, v_tuk.y1, v_tuk.x2, v_tuk.y2)), "blue")

        # 深灰移动 SUV 反射蓝地绝不误判为蓝车，红车绝不误触发三轮车配色
        for fn, cid in (("t055024.jpg", "1"), ("t052899.jpg", "1")):
            im_suv = cv2.imdecode(np.frombuffer((p754 / fn).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            tile_suv = _split_probe_quad(im_suv)[cid]
            v_suv = max((d for d in self.det.detect(tile_suv, 0.35) if d.cls_name == "vehicle"), key=lambda d: d.w * d.h)
            self.assertNotEqual(classify_body_color(tile_suv, (v_suv.x1, v_suv.y1, v_suv.x2, v_suv.y2)), "blue")
        im_r427 = cv2.imdecode(np.frombuffer((p427 / "t066559.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        c3_r427 = _split_probe_quad(im_r427)["3"]
        self.assertFalse(is_tuk_tuk_palette(c3_r427, (554, 264, 639, 412)))

        # 3) 实拍红色水马、橙色锥桶高召回 + 小区楼栋背景零误报
        im_bar = cv2.imdecode(np.frombuffer((p754 / "t028954.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        q_bar = _split_probe_quad(im_bar)
        ob_bar0 = detect_road_obstacles(q_bar["0"], cam_id="0")
        ob_bar1 = detect_road_obstacles(q_bar["1"], cam_id="1")
        self.assertTrue(any(o.cls_name == "barrier" for o in ob_bar0), f"Missed red water barrier cam0: {ob_bar0}")
        self.assertTrue(any(o.cls_name == "barrier" for o in ob_bar1), f"Missed red water barrier cam1: {ob_bar1}")

        im_c754 = cv2.imdecode(np.frombuffer((p754 / "t045627.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        ob_c754 = detect_road_obstacles(_split_probe_quad(im_c754)["2"], cam_id="2")
        self.assertTrue(any(o.cls_name == "cone" for o in ob_c754), f"Missed orange cone in 020754: {ob_c754}")

        im_c606 = cv2.imdecode(np.frombuffer((p606 / "t067519.jpg").read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        ob_c606 = detect_road_obstacles(_split_probe_quad(im_c606)["0"], cam_id="0")
        self.assertTrue(any(o.cls_name == "cone" for o in ob_c606), f"Missed street cone in 020606: {ob_c606}")

        # 背景误报率门禁：抽检 020606 楼栋路景 25 帧与 020427 停车场 20 帧（排除车辆/牌框），严禁高频误报
        fp_cnt = 0
        bg_files = [f for f in sorted(p606.glob("*.jpg")) if f.name != "t067519.jpg"][::3][:25]
        bg_files += sorted(p427.glob("*.jpg"))[::4][:20]
        for f in bg_files:
            im_bg = cv2.imdecode(np.frombuffer(f.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            c0 = _split_probe_quad(im_bg)["0"]
            excl = [(d.x1, d.y1, d.x2, d.y2) for d in self.det.detect(c0, 0.35) if d.cls_name in ("vehicle", "tricycle", "sign_board")]
            if detect_road_obstacles(c0, cam_id="0", exclude_boxes=excl):
                fp_cnt += 1
        self.assertLessEqual(fp_cnt, 1, f"Too many false road obstacle detections on background frames: {fp_cnt}")


class TestVLAPlanningAndLifecycle(unittest.TestCase):
    def test_scene_kind_dispatch(self):
        _, sd1 = _load_dump_static("文本导航与规范停车")
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        self.assertEqual(detect_vla_task_kind(sd1), "text_nav")
        self.assertEqual(detect_vla_task_kind(sd2), "parking_violation")
        self.assertEqual(detect_vla_task_kind(sd3), "function_zone")

    def test_astar_all_targets_collision_free(self):
        raw, sd = _load_dump_static("文本导航与规范停车")
        buildings = sd.vla_extension.buildings
        rects = [building_to_rect(b) for b in buildings]
        spawn = (637.0, -3.0)
        launch = (637.0, 3.0)

        # 覆盖最远 NW (B栋一单元)、最远 NE (G栋二单元)、SW (A栋一单元) 与 空车位
        for txt in (
            "在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过30km/h",
            "在100秒内到达锦汇华庭G栋二单元门口停车，并且全程不得超过30km/h",
            "在100秒内到达锦汇华庭A栋一单元门口停车，并且全程不得超过30km/h",
        ):
            sp = parse_text_nav(txt)
            b = match_building(sp, buildings)
            self.assertIsNotNone(b, txt)
            gx = b.pos_x + (-0.34 if sp.unit_num == 1 else 0.34) * b.length
            gy = b.pos_y - 0.5 * b.width - 4.5
            path = [spawn] + plan_grid_path(launch, (gx, gy), rects)
            total_len = sum(
                math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
                for i in range(1, len(path))
            )
            min_clr = min(point_min_clearance(px, py, rects, []) for px, py in path)
            self.assertGreaterEqual(min_clr, BLDG_INFLATE_M - 0.35, f"Collision risk for {txt}: clr={min_clr}")
            self.assertLess(total_len, 185.0, f"Path too long ({total_len:.1f}m) for 100s limit")

        # 空车位预对准路径 (668.5, 24.93) -> pre=(668.5, 16.93)
        slot_pre = (668.5, 16.93)
        path_s = [spawn] + plan_grid_path(launch, slot_pre, rects)
        min_clr_s = min(point_min_clearance(px, py, rects, []) for px, py in path_s)
        self.assertGreaterEqual(min_clr_s, BLDG_INFLATE_M - 0.35)

    def test_lifecycle_redlines_and_chassis_guard(self):
        _, sd1 = _load_dump_static("文本导航与规范停车")
        _, sd2 = _load_dump_static("停车区违规检测任务")

        # 伪造未预热视觉线程，断言严格 DRIVE + brk=0.022 + vla_extension=None
        fake_vis = types.SimpleNamespace(
            ready=False, pop_sign=lambda: None, submit_sign=lambda img: False,
            pop_door_hits=lambda: [], submit_door_sign=lambda *a: False,
        )
        t1 = TextNavTask(sd1, fake_vis)
        ch = VLAChassis()
        fake_msg = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=637.0, pos_y=-3.0, ori_z=270.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=0.5, time_limit=100.0, sub_scene_name="文本导航与规范停车"),
            obstacles=[],
            sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        vc, ext = t1.step(fake_msg, {}, {}, ch, 637.0, -3.0, math.pi / 2, 0.0, 0.033, 0.5)
        self.assertEqual(vc.gear, GearMode.DRIVE)
        self.assertAlmostEqual(vc.brake, BRAKE_HOLD_FLAT)
        self.assertIsNone(ext)

        # 任务 2/3 未巡完前严守 vla_extension=None 绝不提前触发“提交即结算”
        t2 = create_vla_task("parking_violation", sd2, fake_vis)
        self.assertIsInstance(t2, ParkingViolationTask)
        vc2, ext2 = t2.step(fake_msg, {}, {}, ch, -0.15, 0.0, 0.0, 0.0, 0.033, 1.0)
        self.assertIsNone(ext2)
        self.assertEqual(vc2.gear, GearMode.DRIVE)

        # 验证对齐 main.py L270：破冰卸力期不把 self.throttle 归零，卸力结束无缝接油并加速到巡航速
        ch2 = VLAChassis()
        ch2.frame_idx = 10
        ch2.throttle = 0.0075
        fake_msg.main_vehicle.speed = 0.05
        fake_msg.scene_status.used_time = 0.567
        ch2.update_kinematics(fake_msg)
        self.assertTrue(ch2.break_calibrated)
        self.assertGreaterEqual(ch2.throttle, 0.0035, "Breakaway must preserve ROLLING_RESUME_THR instead of zeroing")
        self.assertGreaterEqual(ch2.cut_timer, 0.20)
        # 卸力期内输出 (0,0) 但不破坏内部 self.throttle 记忆
        thr_cut, brk_cut = ch2._step_longitudinal(0.40, 4.0, 0.067, stop_dist=None, is_rev=False)
        self.assertEqual((thr_cut, brk_cut), (0.0, 0.0))
        self.assertGreaterEqual(ch2.throttle, 0.0035)

        # 15fps + 真实 -0.28 m/s² 滚阻闭环起步仿真：确认 6 秒内稳破 2.5 m/s、无滑停死循环、|a| < 4.5
        ch_sim = VLAChassis()
        v_sim, x_sim, t_sim, peak_a = 0.0, 0.0, 0.0, 0.0
        for step_i in range(120):  # 8.0 s @ 15fps (dt=0.067s)
            dt_s = 0.067
            t_sim += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x_sim, pos_y=0.0, ori_z=0.0),
                main_vehicle=types.SimpleNamespace(speed=v_sim, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=100.0, sub_scene_name="test"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch_sim.update_kinematics(m)
            thr, brk = ch_sim._step_longitudinal(v_sim, 4.4, dt_s, stop_dist=None, is_rev=False)
            # 模拟实测静摩擦阈值 0.0075 + 滚阻 -0.28 m/s² + 1挡极速 4.75
            if v_sim <= 0.005 and thr < 0.0075:
                a_sim = 0.0
            else:
                a_sim = thr * 310.0 - 0.28 - 0.08 * v_sim - brk * 40.0
            v_next = max(0.0, min(4.75, v_sim + a_sim * dt_s))
            peak_a = max(peak_a, abs((v_next - v_sim) / dt_s))
            v_sim = v_next
            x_sim += v_sim * dt_s
        self.assertGreater(v_sim, 3.5, f"Car failed to accelerate smoothly under rolling drag: v={v_sim:.2f}")
        self.assertLess(peak_a, 4.5, f"Launch peak accel too high: {peak_a:.2f}")

        # 验证低速末端 (v=0.20) 刹车上限平滑收口接近 0.022，防单帧刹死 -5.91
        ch_brk = VLAChassis()
        ch_brk.brake = 0.045
        _, brk_lo = ch_brk._step_brake_move(0.20, 0.0, 0.033, a_req=-2.35)
        self.assertLessEqual(brk_lo, 0.025)

        # 验证 lock_parking 仅在收到 PARKING 真实回显后才输出 brake=1.0
        ch2.still_sec = 0.35
        fake_msg.main_vehicle.gear = GearMode.DRIVE
        vc_req = ch2.lock_parking(fake_msg, 0.033)
        self.assertEqual(vc_req.gear, GearMode.PARKING)
        self.assertAlmostEqual(vc_req.brake, BRAKE_HOLD_FLAT)
        fake_msg.main_vehicle.gear = GearMode.PARKING
        vc_echo = ch2.lock_parking(fake_msg, 0.033)
        self.assertEqual(vc_echo.brake, 1.0)

    def test_task2_parking_violation_end_to_end(self):
        _, sd2 = _load_dump_static("停车区违规检测任务")
        fake_vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, submit_patrol=lambda *a: True,
        )
        t2 = ParkingViolationTask(sd2, fake_vis)
        t2._init_orbit_ring(-0.15, 0.0, 0.0)
        # 环巡 8 站全部位于禁停区周边，且规划路径绕开 NORMAL_PARKING (26.2, 0.0, 30×6)
        self.assertEqual(len(t2.ring_pts), 8)
        p0 = t2._plan_to((-0.15, 0.0), t2.ring_pts[0])
        min_norm_clr = min(point_min_clearance(px, py, t2.normal_rects, []) for px, py in p0)
        self.assertGreaterEqual(min_norm_clr, 1.5, f"Ring entry clips NORMAL_PARKING: clr={min_norm_clr}")

        # 注入 2 台正常停车区车 + 4 台禁停区违规车 + 1 条弱置信噪声，验证精确输出 4 台违规编号
        items = [
            PatrolItem("0", "vehicle", 0.92, (20.0, 0.0), "red", "B-01", 0.96, (20.0, 0.0), 48),
            PatrolItem("0", "vehicle", 0.92, (32.0, 0.5), "red", "B-02", 0.95, (32.0, 0.5), 46),
            PatrolItem("1", "vehicle", 0.93, (18.0, 18.0), "red", "B-03", 0.94, (18.0, 18.0), 42),
            PatrolItem("1", "vehicle", 0.91, (28.0, 22.0), "gray", "B-04", 0.92, (28.0, 22.0), 40),
            PatrolItem("2", "vehicle", 0.90, (22.0, 28.0), "red", "B-05", 0.96, (22.0, 28.0), 50),
            PatrolItem("2", "vehicle", 0.94, (33.0, 26.0), "red", "B-06", 0.93, (33.0, 26.0), 44),
            PatrolItem("3", "vehicle", 0.60, (25.0, 20.0), "red", "L-20", 0.50, (25.0, 20.0), 14),
        ]
        snap = PatrolSnapshot(ts=10.0, ego_x=15.0, ego_y=15.0, ego_yaw=0.0, items=items)
        t2._ingest_snapshot(snap, 15.0, 15.0, 0.0)
        t2._ingest_snapshot(snap, 15.0, 15.0, 0.0)
        ext = t2._build_final_submission()
        self.assertIsNotNone(ext.parking_result)
        self.assertIsNone(ext.text_info)
        self.assertIsNone(ext.function_zone_result)
        self.assertEqual(ext.parking_result.violating_sticker_ids, ["B-03", "B-04", "B-05", "B-06"])

    def test_task3_function_zone_end_to_end(self):
        _, sd3 = _load_dump_static("功能区合规检测任务")
        fake_vis = types.SimpleNamespace(
            ready=True, pop_sign=lambda: None, submit_sign=lambda *a: True,
            pop_patrol=lambda: None, submit_patrol=lambda *a: True,
        )
        t3 = FunctionZoneTask(sd3, fake_vis)
        t3.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        t3._start_zone_patrol(34.6, -4.05, math.pi, 2.0)
        # 出生在区外时首站应直行穿门避开龙门右柱 (x≈27.1, y=-4.05)
        self.assertAlmostEqual(t3.ring_pts[0][1], -4.05, delta=0.1)
        self.assertLess(t3.ring_pts[0][0], 28.0)

        # 注入蓝轿车、绿黄三轮车、合规红/白车与区外车
        items = [
            PatrolItem("0", "vehicle", 0.92, (5.0, 8.0), "blue", "C-02", 0.95, (5.0, 8.0), 50),
            PatrolItem("0", "vehicle", 0.93, (-8.0, 6.0), "blue", "C-06", 0.94, (-8.0, 6.0), 52),
            PatrolItem("1", "tricycle", 0.97, (4.0, -5.0), "green", "C-01", 0.92, (4.0, -5.0), 40),
            PatrolItem("1", "tricycle", 0.96, (-10.0, -8.0), "yellow", "C-04", 0.91, (-10.0, -8.0), 38),
            PatrolItem("2", "vehicle", 0.90, (0.0, 12.0), "red", "C-03", 0.95, (0.0, 12.0), 48),
            PatrolItem("2", "vehicle", 0.91, (10.0, -10.0), "white", "C-05", 0.93, (10.0, -10.0), 44),
            PatrolItem("3", "vehicle", 0.92, (40.0, 0.0), "blue", "C-99", 0.98, (40.0, 0.0), 55),  # 区外
        ]
        snap = PatrolSnapshot(ts=20.0, ego_x=0.0, ego_y=0.0, ego_yaw=0.0, items=items)
        t3._ingest_snapshot(snap, 0.0, 0.0, 0.0)
        t3._ingest_snapshot(snap, 0.0, 0.0, 0.0)
        # 验证疑似违规车优先追车 (pri=0) 高于合规车 (pri=1)
        tr_blue = next(tr for tr in t3.tracks if tr.best_sticker()[0] == "C-02")
        tr_red = next(tr for tr in t3.tracks if tr.best_sticker()[0] == "C-03")
        self.assertEqual(t3._chase_priority(tr_blue), 0)
        self.assertEqual(t3._chase_priority(tr_red), 1)

        ext = t3._build_final_submission()
        self.assertIsNotNone(ext.function_zone_result)
        self.assertIsNone(ext.parking_result)
        by_code = {v.rule_code: v.sticker_ids for v in ext.function_zone_result.violations}
        self.assertEqual(by_code, {"R01": ["C-02", "C-06"], "R02": ["C-01", "C-04"]})

    def test_chassis_steer_envelope_full_lock_and_reverse(self):
        # 1) 高速 (v=3.6 m/s) 遇 90° 突转：速度-舵角硬包络严禁猛打满舵，同时主动请求减速
        ch_hi = VLAChassis()
        ch_hi.broke_static = True
        ch_hi.scene_thr_scale = 0.64
        m_hi = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=0.0, pos_y=0.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=3.6, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=10.0, time_limit=120.0, sub_scene_name="test"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        sharp_left = [(0.0, 0.0), (0.0, 5.0), (0.0, 12.0)]
        for _ in range(15):
            vc_hi, _ = ch_hi.follow_path(m_hi, 0.0, 0.0, 0.0, 3.6, 0.067, sharp_left, v_max=3.6, stop_at_end=False)
            self.assertLessEqual(abs(vc_hi.steering), 0.42, f"High-speed steer exceeded envelope: {vc_hi.steering}")
        self.assertEqual(vc_hi.throttle, 0.0)
        self.assertGreater(vc_hi.brake, 0.0)

        # 2) 满舵低速过弯 (|steer|=1.0, 强搓胎滚阻 -0.58 m/s²)：flat_boost 平滑补油绝不失速停死
        ch_turn = VLAChassis()
        ch_turn.scene_thr_scale = 0.64
        ch_turn.break_calibrated = True
        ch_turn.calib_break_thr = 0.0072
        ch_turn.steer = -1.0
        v_t, x_t, t_t, peak_a = 0.0, 0.0, 0.0, 0.0
        for _ in range(90):  # 6.0 s @ 15fps
            dt_s = 0.067
            t_t += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x_t, pos_y=0.0, ori_z=0.0),
                main_vehicle=types.SimpleNamespace(speed=v_t, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_t, time_limit=120.0, sub_scene_name="test"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch_turn.update_kinematics(m)
            thr, brk = ch_turn._step_longitudinal(v_t, 1.4, dt_s, stop_dist=None, is_rev=False)
            a_sim = 0.0 if (v_t <= 0.005 and thr < 0.0072) else (thr * 290.0 - 0.58 - 0.10 * v_t - brk * 40.0)
            v_next = max(0.0, min(4.75, v_t + a_sim * dt_s))
            peak_a = max(peak_a, abs((v_next - v_t) / dt_s))
            v_t, x_t = v_next, x_t + v_next * dt_s
        self.assertGreater(v_t, 0.90, f"Full-lock turn stalled: v={v_t:.2f}")
        self.assertLess(peak_a, 4.5, f"Full-lock turn peak_a={peak_a:.2f}")

        # 3) 倒车脱困 (GearMode.REVERSE)：不断油破冰，4.5 s 内干脆倒出 >= 2.5 m 且无死循环
        ch_rev = VLAChassis()
        ch_rev.scene_thr_scale = 0.64
        ch_rev.break_calibrated = True
        ch_rev.calib_break_thr = 0.0072
        v_r, moved_r, t_r, peak_r = 0.0, 0.0, 0.0, 0.0
        for _ in range(68):  # 4.5 s @ 15fps
            dt_s = 0.067
            t_r += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=-moved_r, pos_y=0.0, ori_z=0.0),
                main_vehicle=types.SimpleNamespace(speed=v_r, gear=GearMode.REVERSE),
                scene_status=types.SimpleNamespace(used_time=t_r, time_limit=120.0, sub_scene_name="test"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch_rev.update_kinematics(m)
            vc = ch_rev.step_reverse(m, dt_s, 0.45, target_v=1.15, stop_dist=max(0.0, 2.8 - moved_r))
            thr_r, brk_r = vc.throttle, vc.brake
            if abs(v_r) <= 0.005 and thr_r < 0.0076:
                a_r = 0.0
            else:
                a_r = -(thr_r * 270.0 - 0.42 - 0.10 * abs(v_r) - brk_r * 40.0)
            v_next = min(0.0, max(-2.0, v_r + a_r * dt_s))
            peak_r = max(peak_r, abs((v_next - v_r) / dt_s))
            v_r = v_next
            moved_r += abs(v_r) * dt_s
        self.assertGreaterEqual(moved_r, 2.45, f"Reverse recovery too slow/stuck: moved={moved_r:.2f}m")
        self.assertLess(peak_r, 4.5, f"Reverse peak_a={peak_r:.2f}")

        # 4) 1 挡软降快门无 0->0.0068 阶跃脉冲
        ch_p = VLAChassis()
        ch_p.broke_static = True
        ch_p.scene_thr_scale = 0.64
        ch_p.throttle = 0.0052
        ch_p.raw_acc = 2.10
        ch_p.meas_acc = 1.10
        thr_out, brk_out = ch_p._step_longitudinal(0.80, 3.0, 0.067, stop_dist=None, is_rev=False)
        self.assertGreater(thr_out, 0.0020, "Normal acc_cut should ease throttle smoothly instead of dropping to 0")
        self.assertEqual(brk_out, 0.0)
        self.assertGreater(ch_p.acc_hold_timer, 0.0)

    def test_kalman_moving_static_ttc_and_id_merge(self):
        _, sd2 = _load_dump_static("停车区违规检测任务")
        fake_vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [], submit_patrol=lambda *a, **kw: True,
        )
        t2 = ParkingViolationTask(sd2, fake_vis)

        # 1) 横穿无牌移动 SUV (vy = -3.0 m/s) 经过 5 帧被识别为 moving，触发 TTC 礼让且不进入违规名单
        for k in range(5):
            tk = 10.0 + k * 0.12
            cy = 4.2 - 3.0 * (k * 0.12)
            snap_m = PatrolSnapshot(
                ts=tk, ego_x=15.0, ego_y=18.0, ego_yaw=0.0,
                items=[PatrolItem("0", "vehicle", 0.92, (23.0, 18.0 + cy), "gray", dist_m=9.0)],
            )
            t2._ingest_snapshot(snap_m, 15.0, 18.0, 0.0, now_t=tk)
        tr_mov = t2.tracks[0]
        self.assertTrue(tr_mov.is_moving(), f"Expected moving SUV, speed={tr_mov.speed():.2f}")
        v_cap, sd_cap, stat_blk, mov_yld = evaluate_dynamic_guard(15.0, 18.0, 0.0, 3.2, t2.tracks, [], 10.55)
        self.assertTrue(mov_yld, "Crossing moving vehicle must trigger moving_yield")
        self.assertIsNotNone(v_cap)
        self.assertLessEqual(v_cap, 1.5)
        self.assertFalse(stat_blk)

        # 2) 静止停放车带 ±0.20 m 投影抖动，应判定为 confirmed_static
        jitters = [(0.0, 0.0), (0.18, -0.12), (-0.15, 0.14), (0.10, -0.08), (-0.06, 0.09)]
        for k, (jx, jy) in enumerate(jitters):
            tk = 20.0 + k * 0.12
            snap_s = PatrolSnapshot(
                ts=tk, ego_x=15.0, ego_y=15.0, ego_yaw=0.0,
                items=[PatrolItem("1", "vehicle", 0.93, (22.0 + jx, 22.0 + jy), "red", "B-07", 0.95, (22.0, 22.0), 46, dist_m=9.9)],
            )
            t2._ingest_snapshot(snap_s, 15.0, 15.0, 0.0, now_t=tk)
        tr_stat = next(tr for tr in t2.tracks if tr.best_sticker()[0] == "B-07")
        self.assertFalse(tr_stat.is_moving())
        self.assertTrue(tr_stat.is_confirmed_static())

        # 3) 同一编号 B-07 从另一视角误拆出第 2 条相邻轨迹 (3.6m 远) -> 应自动合并为 1 条，且 M-01 移动车被排除出提交名单
        dup = _PatrolTrack(track_id=99, x=25.4, y=22.8, last_seen_t=20.6)
        dup.seen_frames = 2
        dup.near_hits = 2
        dup.add_plate_hit("B-07", 0.93, 40, 11.0)
        t2.tracks.append(dup)
        t2._merge_same_id_tracks()
        b07_tracks = [tr for tr in t2.tracks if tr.best_sticker()[0] == "B-07"]
        self.assertEqual(len(b07_tracks), 1, "Duplicate same-sticker tracks must merge")
        ext = t2._build_final_submission()
        self.assertEqual(ext.parking_result.violating_sticker_ids, ["B-07"])

    def test_zone_rule_cross_frame_completeness_lock(self):
        _, sd3 = _load_dump_static("功能区合规检测任务")
        fake_vis = types.SimpleNamespace(ready=True)
        t3 = FunctionZoneTask(sd3, fake_vis)
        # 复现真机 EP 3 场景：帧 1 检出 R01/R02 但 R02 文本模糊未解析 -> 严禁早锁
        r_partial = SignReadResult(1.0, ["R01不允许蓝色小骄车", "R02 ???"], "", (140, 63), 0.89, "yolo_sign")
        self.assertFalse(t3._try_accept_rules(r_partial))
        self.assertFalse(t3._try_accept_rules(r_partial))  # 即使重复 2 帧也不能漏 R02 早锁！
        self.assertEqual(extract_rule_codes(r_partial.lines), {"R01", "R02"})
        # 帧 2/3 复现 EP 3 L1053/L1055 OCR 形近字 -> 跨帧融合补齐 R01 + R02 并锁定
        r_f2 = SignReadResult(1.5, ["R01不允许蓝色小骄车", "R02禁止三检车"], "", (150, 67), 0.90, "yolo_sign")
        r_f3 = SignReadResult(2.0, ["R01不允许蓝色小插车", "R02单止三轮车"], "", (166, 74), 0.92, "yolo_sign")
        t3._try_accept_rules(r_f2)
        self.assertTrue(t3._try_accept_rules(r_f3))
        self.assertEqual([(r.rule_code, r.feature_val) for r in t3.rules], [("R01", "blue"), ("R02", "tricycle")])

    def test_dual_lane_async_vision_speed_and_plates(self):
        with zipfile.ZipFile(ZIP_PATH) as zf:
            names = [
                "images/parkviol_0056.jpg",
                "images/zonecomp_0033.jpg",
                "images/zonecomp_0023.jpg",
                "images/zonecomp_0026.jpg",
            ]
            imgs = {str(i): cv2.imdecode(np.frombuffer(zf.read(n), np.uint8), cv2.IMREAD_COLOR) for i, n in enumerate(names)}
        cinfos = {
            str(i): types.SimpleNamespace(
                position=types.SimpleNamespace(x=1.67, y=0.0, z=1.91),
                orientation=types.SimpleNamespace(ori_z=i * 90.0),
                intrinsic_matrix=[184.752075, 0.0, 320.0, 0.0, 138.564056, 240.0, 0.0, 0.0, 1.0],
            )
            for i in range(4)
        }
        worker = AsyncVisionWorker()
        try:
            deadline = time.perf_counter() + 15.0
            while not worker.ready and time.perf_counter() < deadline:
                self.assertIsNone(worker.init_error, f"AsyncVisionWorker init failed: {worker.init_error}")
                time.sleep(0.02)
            self.assertTrue(worker.ready, "AsyncVisionWorker warmup timed out")

            lat_ms = []
            for _ in range(4):
                t0 = time.perf_counter()
                self.assertTrue(worker.submit_patrol(imgs, cinfos, 0.0, 0.0, 0.0))
                while True:
                    snap = worker.pop_patrol()
                    if snap is not None:
                        lat_ms.append((time.perf_counter() - t0) * 1000.0)
                        break
                    time.sleep(0.002)
                while worker.det_busy:
                    time.sleep(0.002)
            time.sleep(0.30)
            hits = worker.pop_plate_hits()
            self.assertLess(float(np.median(lat_ms)), 320.0, f"Fast-lane patrol too slow: {lat_ms}")
            self.assertIn("B-05", {h.sticker_id for h in hits}, f"Expected async B-05 decode, got {hits}")

            # 验证跨局队列清空：reset_episode 递增 epoch 并立即清空四类旧局缓冲
            prev_ep = worker._epoch
            worker.submit_sign(imgs["0"])
            worker.reset_episode()
            self.assertEqual(worker._epoch, prev_ep + 1)
            time.sleep(0.15)
            self.assertIsNone(worker.pop_sign())
            self.assertIsNone(worker.pop_patrol())
            self.assertEqual(worker.pop_door_hits(), [])
            self.assertEqual(worker.pop_plate_hits(), [])
        finally:
            worker.stop()

    def test_rounded_rect_loop_and_rollout_behaviors(self):
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        fake_vis = types.SimpleNamespace(ready=True)

        # 1) 验证任务 2 (30×30 / 40×40) 与任务 3 (50×50 内圈 [-13,+13]) 跑道几何与安全净距
        t2 = ParkingViolationTask(sd2, fake_vis)
        t2._init_orbit_ring(-0.15, 0.0, 0.0)
        self.assertTrue(t2.loop_closed)
        self.assertGreater(len(t2.loop_pts), 85)
        self.assertGreater(t2.loop_total_m, 88.0)
        self.assertLess(t2.loop_total_m, 98.0)
        min_norm = min(point_min_clearance(px, py, t2.normal_rects, []) for px, py in t2.loop_pts)
        self.assertGreaterEqual(min_norm, 6.0, f"Task 2 inset loop too close to NORMAL_PARKING: {min_norm}")
        xs2 = [p[0] for p in t2.loop_pts]
        ys2 = [p[1] for p in t2.loop_pts]
        self.assertGreaterEqual(min(xs2), 13.0)
        self.assertLessEqual(max(xs2), 39.5)
        self.assertGreaterEqual(min(ys2), 9.0)
        self.assertLessEqual(max(ys2), 35.0)

        # 任务 2 40×40 变体：minimax 中心-边界等距闭合内环（约 73m，墙距/心距均<=10m，45s 扫完留足追车时间且远离正常车排）
        if (PROBE_DIR / "20261213_020427_sub-vla_IllegalParkingDetection_03-1" / "static_data.json").exists():
            sd2_big = _load_probe_static("20261213_020427_sub-vla_IllegalParkingDetection_03-1")
            t2b = ParkingViolationTask(sd2_big, fake_vis)
            t2b._init_orbit_ring(-0.15, 0.0, 0.0)
            self.assertTrue(t2b.loop_closed)
            self.assertGreater(t2b.loop_total_m, 65.0)
            self.assertLess(t2b.loop_total_m, 95.0)
            min_ctr = min(math.hypot(px - 26.2, py - 26.1) for px, py in t2b.loop_pts)
            self.assertLessEqual(min_ctr, 10.5, f"40x40 inner loop too far from center: {min_ctr:.2f}m")
            min_norm_b = min(point_min_clearance(px, py, t2b.normal_rects, []) for px, py in t2b.loop_pts)
            self.assertGreaterEqual(min_norm_b, 8.0)

        t3 = FunctionZoneTask(sd3, fake_vis)
        t3._start_zone_patrol(34.6, -4.05, math.pi, 2.0)
        self.assertTrue(t3.entry_gate_mode)
        self.assertTrue(t3.loop_closed)
        self.assertGreater(t3.loop_total_m, 91.0)
        self.assertLess(t3.loop_total_m, 108.0)
        for px, py in t3.loop_pts:
            self.assertLessEqual(abs(px), 14.0)
            self.assertLessEqual(abs(py), 14.0)

        def _mk_msg(x: float, y: float, yaw: float, speed: float):
            return types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                main_vehicle=types.SimpleNamespace(speed=speed, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=10.0, time_limit=120.0, sub_scene_name="test"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )

        # 2a) 正前 6 m 静止车 -> 果断绕弧避开而不急停倒车
        ch = VLAChassis()
        ch.broke_static = True
        ch.scene_thr_scale = 0.64
        vc_obs, info_obs = ch.follow_rollout(
            _mk_msg(0.0, 0.0, 0.0, 2.0), 0.0, 0.0, 0.0, 2.0, 0.067,
            goal_xy=(12.0, 0.0), goal_yaw=0.0, avoid_rects=[],
            static_cars=[(6.0, 0.0, 1.45)], moving_cars=[], v_max=3.2, stop_at_goal=False,
        )
        self.assertFalse(info_obs["static_blocked"])
        self.assertGreaterEqual(abs(info_obs["best_k"]), 0.09, f"Expected curve around front obstacle: {info_obs}")

        # 2b) 目标在正后方 180° (stop_at_goal=True) -> 选满曲率调头弧，彻底消除 sin(pi)=0 倒跑奇异点
        ch_u = VLAChassis()
        ch_u.broke_static = True
        ch_u.scene_thr_scale = 0.64
        vc_u, info_u = ch_u.follow_rollout(
            _mk_msg(0.0, 0.0, 0.0, 1.0), 0.0, 0.0, 0.0, 1.0, 0.067,
            goal_xy=(-10.0, 0.0), goal_yaw=None, avoid_rects=[],
            static_cars=[], moving_cars=[], v_max=2.5, stop_at_goal=True,
        )
        self.assertGreaterEqual(abs(info_u["best_k"]), 0.24, f"180deg behind target must U-turn: {info_u}")
        self.assertEqual(vc_u.brake, 0.0, "Must not brake to stop before turning toward rear goal")

        # 2c) 侧方 4.5 m 停放车 -> 保持直行满速零犹豫点刹
        ch_s = VLAChassis()
        ch_s.broke_static = True
        ch_s.scene_thr_scale = 0.64
        vc_s, info_s = ch_s.follow_rollout(
            _mk_msg(0.0, 0.0, 0.0, 2.6), 0.0, 0.0, 0.0, 2.6, 0.067,
            goal_xy=(12.0, 0.0), goal_yaw=0.0, avoid_rects=[],
            static_cars=[(5.0, 4.5, 1.45)], moving_cars=[], v_max=3.2, stop_at_goal=False,
        )
        self.assertAlmostEqual(info_s["best_k"], 0.0, delta=0.05)
        self.assertGreater(info_s["min_clr"], 1.35)
        self.assertEqual(vc_s.brake, 0.0)

        # 2d) 功能区东墙外框 bounds_rect 约束 -> 遇靠边障碍时仅向内侧弯绕，绝不冲出 x=25 边界
        ch_b = VLAChassis()
        ch_b.broke_static = True
        ch_b.scene_thr_scale = 0.64
        bounds = RectObstacle(cx=0.0, cy=0.0, yaw=0.0, hl=25.0, hw=25.0)
        _, info_b = ch_b.follow_rollout(
            _mk_msg(22.4, 0.0, math.pi / 2, 2.0), 22.4, 0.0, math.pi / 2, 2.0, 0.067,
            goal_xy=(22.4, 10.0), goal_yaw=math.pi / 2, avoid_rects=[],
            static_cars=[(22.6, 6.8, 1.45)], moving_cars=[], v_max=3.2, stop_at_goal=False,
            bounds_rect=bounds,
        )
        self.assertGreater(info_b["best_k"], 0.05, f"Must curve west (left, k>0) inside fence, got {info_b}")

        # 2e) 绕行方向滞回锁：居中障碍触发左绕锁定后，下一帧轻度扰动仍保持左绕不左右横跳
        ch_h = VLAChassis()
        ch_h.broke_static = True
        ch_h.scene_thr_scale = 0.64
        _, info_h1 = ch_h.follow_rollout(
            _mk_msg(0.0, 0.0, 0.0, 2.0), 0.0, 0.0, 0.0, 2.0, 0.067,
            goal_xy=(14.0, 0.3), goal_yaw=0.0, avoid_rects=[],
            static_cars=[(7.5, 0.0, 2.15)], moving_cars=[], v_max=2.4, stop_at_goal=False,
        )
        self.assertGreater(info_h1["best_k"], 0.08)
        self.assertEqual(ch_h.avoid_side_lock, 1)
        _, info_h2 = ch_h.follow_rollout(
            _mk_msg(0.0, 0.0, 0.0, 2.0), 0.0, 0.0, 0.0, 2.0, 0.067,
            goal_xy=(14.0, -0.35), goal_yaw=0.0, avoid_rects=[],
            static_cars=[(7.5, 0.0, 2.15)], moving_cars=[], v_max=2.4, stop_at_goal=False,
        )
        self.assertGreater(info_h2["best_k"], 0.05, f"Hysteresis lock failed to prevent oscillation: {info_h2}")

    def test_permanent_registry_survives_pruning_and_crushes_misreads(self):
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        fake_vis = types.SimpleNamespace(ready=True)

        # 1) 任务 2：B-01 同簇碾压斜角误读 B-00；清空短期 tracks 后 B-03/B-06 永久留存；移动车 M-02 驶离后仍被排除
        t2 = ParkingViolationTask(sd2, fake_vis)
        snap = PatrolSnapshot(
            ts=10.0, ego_x=25.0, ego_y=12.0, ego_yaw=0.0,
            items=[
                PatrolItem("1", "vehicle", 0.94, (33.5, 18.3), "red", "B-01", 0.99, (33.5, 18.3), 58, dist_m=10.0),
                PatrolItem("1", "vehicle", 0.92, (26.2, 30.2), "red", "B-03", 0.97, (26.2, 30.2), 52, dist_m=10.0),
                PatrolItem("2", "vehicle", 0.91, (19.8, 22.0), "red", "B-06", 0.96, (19.8, 22.0), 48, dist_m=10.0),
            ],
        )
        t2._ingest_snapshot(snap, 25.0, 12.0, 0.0, now_t=10.0)
        t2._ingest_snapshot(snap, 25.0, 12.0, 0.0, now_t=10.2)
        # 注入 1.39 m 内的斜角单次误读 B-00 (conf=0.79, pw=28) -> 落入 B-01 同簇被压制
        t2._ingest_plate_hits([PlateReadHit(10.4, (32.2, 18.8), "B-00", 0.79, 28, 25.0, 12.0, "vehicle", "red")])

        # 注入横穿无牌移动 SUV (5 帧, 3.0 m/s) 随后在 t=18.0 过期清理
        for k in range(5):
            tk = 12.0 + k * 0.12
            cy = 24.0 - 3.0 * (k * 0.12)
            sm = PatrolSnapshot(
                ts=tk, ego_x=15.0, ego_y=20.0, ego_yaw=0.0,
                items=[PatrolItem("0", "vehicle", 0.92, (25.0, cy), "gray", dist_m=10.0)],
            )
            t2._ingest_snapshot(sm, 15.0, 20.0, 0.0, now_t=tk)
        t2._prune_stale_tracks(18.0)
        # 模拟自车驶过导致所有短期轨迹清空 -> 永久档案仍精确输出 3 台真车且排除 B-00 与无牌 SUV
        t2.tracks.clear()
        ext2 = t2._build_final_submission()
        self.assertEqual(ext2.parking_result.violating_sticker_ids, ["B-01", "B-03", "B-06"])

        # 2) 任务 3：三轮车 C-04 + 蓝轿车 C-05 经由慢车道 PlateReadHit 锁号后，清空 tracks 仍准确提交
        t3 = FunctionZoneTask(sd3, fake_vis)
        t3.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        t3._ingest_plate_hits([
            PlateReadHit(15.0, (18.6, 1.0), "C-04", 0.95, 50, 12.0, 1.0, "tricycle", "green"),
            PlateReadHit(16.0, (-1.0, 19.8), "C-05", 0.94, 48, -1.0, 12.0, "vehicle", "blue"),
        ])
        t3.tracks.clear()
        ext3 = t3._build_final_submission()
        by_code = {v.rule_code: v.sticker_ids for v in ext3.function_zone_result.violations}
        self.assertEqual(by_code, {"R01": ["C-05"], "R02": ["C-04"]})

        # 3) 永久档案防误删回归：多视角静止车 spread=6.2m + 无牌移动 SUV 紧贴 1.8m 驶过均绝不误删；>15m 远景轨严禁进追车队
        t2_keep = ParkingViolationTask(sd2, fake_vis)
        t2_keep._ingest_plate_hits([
            PlateReadHit(10.0, (24.0, 20.0), "B-02", 0.96, 48, 16.0, 20.0, "vehicle", "red"),
            PlateReadHit(15.0, (28.4, 24.4), "B-02", 0.95, 46, 34.0, 24.4, "vehicle", "red"),  # 跨视角 spread=6.2m
        ])
        # 让同一簇扩展出 >5m spread（同一辆 4.6m 长车前后两侧投影）
        car_b02 = t2_keep.registry[0]
        car_b02.add_observation(29.2, 24.4, "B-02", 0.94, 44, 8.0, "vehicle", "red")
        self.assertGreater(car_b02.spread_m(), 5.0)
        # 无牌移动 SUV 从停放车旁 1.8 m 驶过
        for k in range(5):
            tk = 20.0 + k * 0.12
            suv = PatrolSnapshot(
                ts=tk, ego_x=15.0, ego_y=20.0, ego_yaw=0.0,
                items=[PatrolItem("0", "vehicle", 0.89, (25.5, 22.0 - 3.0 * (k * 0.12)), "gray", dist_m=10.5)],
            )
            t2_keep._ingest_snapshot(suv, 15.0, 20.0, 0.0, now_t=tk)
        ext_keep = t2_keep._build_final_submission()
        self.assertEqual(ext_keep.parking_result.violating_sticker_ids, ["B-02"])

        # 注入一台仅在 20.9 m 远景见过的未读抖动轨 -> 严禁进入追车队列
        far_tr = _PatrolTrack(track_id=500, x=32.0, y=28.0, last_seen_t=25.0, min_dist_m=20.9)
        far_tr.seen_frames = 3
        far_tr.near_hits = 3
        t2_keep.tracks.append(far_tr)
        self.assertFalse(t2_keep._pick_next_chase(15.0, 15.0, 0.0), "Far >13m jitter track must never enter chase queue")

        # 4) 复现真机 13:20 EP1 / 13:23 EP2 日志事故：4.6m 静止带牌车驶过视差漂移 2.5m 绝不误判 moving 删空档案，且 B-01(0.82,pw=64) 一次锁号
        t2_ep1 = ParkingViolationTask(sd2, fake_vis)
        ep1_cars = [
            ("B-04", 0.97, 70, (9.3, -1.5)),   # NORMAL_PARKING 合法车
            ("B-03", 0.90, 74, (36.2, 17.3)),
            ("B-06", 0.91, 49, (35.0, 26.8)),
            ("B-01", 0.82, 64, (26.5, 34.1)),  # 近距大牌单帧 0.82
            ("B-02", 0.95, 64, (14.6, 21.0)),
        ]
        for idx, (sid, conf, pw, (cx, cy)) in enumerate(ep1_cars):
            t0 = 10.0 + idx * 5.0
            # 先锁牌，再连续 5 帧模拟自车驶过导致单目地面投影沿车身视差漂移 2.5 m (原逻辑在此误删全部 4 车!)
            t2_ep1._ingest_snapshot(
                PatrolSnapshot(t0, cx - 6.0, cy, 0.0, [PatrolItem("2", "vehicle", 0.92, (cx, cy), "red", dist_m=6.0)]),
                cx - 6.0, cy, 0.0, now_t=t0,
            )
            t2_ep1._ingest_plate_hits([PlateReadHit(t0 + 0.1, (cx, cy), sid, conf, pw, cx - 6.0, cy, "vehicle", "red")])
            for step_k in range(1, 6):
                tk = t0 + 0.1 + step_k * 0.25
                shift = step_k * 0.50  # 2.5m / 1.25s = 2.0 m/s 视差假速
                t2_ep1._ingest_snapshot(
                    PatrolSnapshot(tk, cx - 6.0, cy + shift, 0.0, [PatrolItem("2", "vehicle", 0.91, (cx, cy + shift), "red", dist_m=6.5)]),
                    cx - 6.0, cy + shift, 0.0, now_t=tk,
                )
        # 注入低置信噪点 B-08(0.73, pw=51) -> 须被拒收
        t2_ep1._ingest_plate_hits([PlateReadHit(60.0, (36.2, 24.6), "B-08", 0.73, 51, 30.0, 24.6, "vehicle", "red")])
        t2_ep1._prune_stale_tracks(80.0)
        ext_ep1 = t2_ep1._build_final_submission()
        self.assertEqual(ext_ep1.parking_result.violating_sticker_ids, ["B-01", "B-02", "B-03", "B-06"])

        # 验证 CHASE_CAR 到位刹停不冲过头 + 14 s 单腿硬超时护栏
        ch_c = VLAChassis()
        ch_c.broke_static = True
        ch_c.scene_thr_scale = 0.64
        fake_vis_ch = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [], submit_patrol=lambda *a, **kw: True,
        )
        t2_ch = ParkingViolationTask(sd2, fake_vis_ch)
        t2_ch.phase = "CHASE_CAR"
        tr_u = _PatrolTrack(track_id=88, x=22.0, y=20.0, last_seen_t=70.0, min_dist_m=7.0)
        tr_u.seen_frames = 5
        tr_u.near_hits = 5
        t2_ch.tracks.append(tr_u)
        t2_ch.chase_track = tr_u
        t2_ch.chase_goal = (16.7, 11.5)
        t2_ch.leg_start_t = 64.0
        m_ch = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=16.64, pos_y=11.88, ori_z=40.0),
            main_vehicle=types.SimpleNamespace(speed=1.36, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=64.5, time_limit=120.0, sub_scene_name="t2"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        vc_stop, _ = t2_ch.step(m_ch, {}, {}, ch_c, 16.64, 11.88, -0.7, 1.36, 0.067, 64.5)
        self.assertEqual(vc_stop.throttle, 0.0, "Already within chase goal must brake instead of overshooting")
        self.assertGreater(vc_stop.brake, 0.0)
        # 超过 14 s 单腿超时后应果断放弃该腿并转提交
        m_ch.scene_status.used_time = 79.0
        t2_ch.step(m_ch, {}, {}, ch_c, 25.0, 12.0, 0.0, 0.5, 0.067, 79.0)
        self.assertEqual(t2_ch.phase, "SUBMIT")

        # 5) 复现真机 17:11 EP2 功能区漏报事故：
        #    (a) 重复低置信噪点 D-06(0.73×2) 不得压死同簇清晰 C-06(0.84, pw=52, blue)
        #    (b) 跨 0.68~0.81 多次读牌的 C-01(0.70, 0.71, 0.81, pw=43, blue) 轨迹与永久档案完全同步不漏报
        t3_ep2 = FunctionZoneTask(sd3, fake_vis_ch)
        t3_ep2.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        t3_ep2._ingest_plate_hits([
            PlateReadHit(13.0, (17.8, -0.2), "C-03", 0.97, 44, 21.0, -4.1, "tricycle", "green"),
            PlateReadHit(26.0, (1.5, 18.9), "C-02", 0.88, 58, 4.0, 11.7, "vehicle", "blue"),
            PlateReadHit(35.0, (-18.3, 9.1), "C-04", 0.96, 58, -11.0, 8.0, "vehicle", "red"),
            # 模拟 C-06 先收 2 帧低置信 D-06(0.73)，再收 1 帧清晰 C-06(0.84, pw=52)
            PlateReadHit(44.0, (-10.0, -16.1), "D-06", 0.73, 72, -10.0, -9.0, "vehicle", "blue"),
            PlateReadHit(45.0, (-10.2, -16.1), "D-06", 0.73, 70, -9.5, -9.0, "vehicle", "blue"),
            PlateReadHit(48.0, (-8.5, -16.1), "C-06", 0.84, 52, -8.0, -9.0, "vehicle", "blue"),
            # 模拟 C-01 先收 2 帧 0.70/0.71 再收 1 帧 0.81 (pw=43)
            PlateReadHit(98.0, (7.3, -19.7), "C-01", 0.70, 34, 12.0, -18.5, "vehicle", "blue"),
            PlateReadHit(99.0, (7.3, -19.7), "C-01", 0.71, 38, 12.0, -18.5, "vehicle", "blue"),
            PlateReadHit(100.0, (7.2, -19.7), "C-01", 0.81, 43, 12.0, -18.6, "vehicle", "blue"),
        ])
        ext_ep2 = t3_ep2._build_final_submission()
        by_code_ep2 = {v.rule_code: v.sticker_ids for v in ext_ep2.function_zone_result.violations}
        self.assertEqual(by_code_ep2, {"R01": ["C-01", "C-02", "C-06"], "R02": ["C-03"]})

    def test_task2_closed_loop_perimeter_lap_with_obstacles(self):
        _, sd2 = _load_dump_static("停车区违规检测任务")
        fake_vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [], submit_patrol=lambda *a, **kw: True,
        )
        t2 = ParkingViolationTask(sd2, fake_vis)
        ch = VLAChassis()
        ch.scene_thr_scale = 0.64
        ch.break_calibrated = True
        ch.calib_break_thr = 0.0072

        # 预置真机 EP 2 实测 4 台停放车坐标（均已确认静止，测试外围圆角矩形跑道完整闭环一圈）
        parked = [(32.9, 18.3, "B-01"), (31.3, 25.0, "B-04"), (26.2, 30.2, "B-03"), (19.8, 22.0, "B-06")]
        for px, py, sid in parked:
            tr = _PatrolTrack(track_id=t2._next_tid, x=px, y=py, last_seen_t=0.5)
            t2._next_tid += 1
            tr.seen_frames = 5
            tr.near_hits = 5
            tr.add_plate_hit(sid, 0.96, 50, 9.0)
            t2.tracks.append(tr)
            t2._record_plate_evidence(px, py, sid, 0.96, 50, 9.0, "vehicle", "red", src_track=tr)

        x, y, yaw, v, t_sim = -0.15, 0.0, 0.0, 0.0, 0.0
        dt_s = 0.067
        min_car_d = 99.0
        min_norm_d = 99.0
        rev_count = 0
        for _ in range(1100):  # 最多 73.7 s
            t_sim += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                main_vehicle=types.SimpleNamespace(speed=v, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=120.0, sub_scene_name="停车区违规检测任务"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch.update_kinematics(m)
            vc, ext = t2.step(m, {}, {}, ch, x, y, yaw, v, dt_s, t_sim)
            if t2.phase == "RECOVER_REV":
                rev_count += 1
            if t2.phase == "SUBMIT" and ext is not None:
                break
            a_sim = 0.0 if (v <= 0.005 and vc.throttle < 0.0072) else (vc.throttle * 300.0 - 0.30 - 0.08 * v - vc.brake * 40.0)
            v = max(0.0, min(4.75, v + a_sim * dt_s))
            kappa = -(vc.steering * 0.704) / 2.85
            yaw = wrap_pi(yaw + v * kappa * dt_s)
            x += v * math.cos(yaw) * dt_s
            y += v * math.sin(yaw) * dt_s
            for px, py, _ in parked:
                min_car_d = min(min_car_d, math.hypot(x - px, y - py))
            min_norm_d = min(min_norm_d, point_min_clearance(x, y, t2.normal_rects, []))

        self.assertTrue(t2.ring_done, f"Did not finish perimeter lap within {t_sim:.1f}s (travel={t2.loop_travel_m:.1f}/{t2.loop_total_m:.1f})")
        self.assertEqual(t2.phase, "SUBMIT")
        self.assertLess(t_sim, 65.0, f"Perimeter lap too slow: {t_sim:.1f}s")
        self.assertEqual(rev_count, 0, f"Unexpected reverse recoveries during open perimeter lap: {rev_count}")
        self.assertGreaterEqual(min_car_d, 2.5, f"Too close to parked car: {min_car_d:.2f}m")
        self.assertGreaterEqual(min_norm_d, 1.5, f"Clipped NORMAL_PARKING: {min_norm_d:.2f}m")

        # 同步闭环验证任务 3（功能区）：门外 (27.5, -4.05) 直行穿门 + 绕过近门三轮车 C-04(18.6,1.0) 完成 50×50 外环
        _, sd3 = _load_dump_static("功能区合规检测任务")
        t3 = FunctionZoneTask(sd3, fake_vis)
        t3.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        t3._start_zone_patrol(27.5, -4.05, math.pi, 7.6)
        parked3 = [
            (18.6, 1.0, "C-04", "tricycle", "green"),
            (-1.0, 19.8, "C-05", "vehicle", "blue"),
            (4.9, -15.4, "C-01", "vehicle", "blue"),
        ]
        for px, py, sid, cls_n, col in parked3:
            tr = _PatrolTrack(track_id=t3._next_tid, x=px, y=py, last_seen_t=7.6)
            t3._next_tid += 1
            tr.seen_frames = 5
            tr.near_hits = 5
            tr.add_plate_hit(sid, 0.96, 50, 9.0)
            t3.tracks.append(tr)
            t3._record_plate_evidence(px, py, sid, 0.96, 50, 9.0, cls_n, col, src_track=tr)

        ch3 = VLAChassis()
        ch3.scene_thr_scale = 0.64
        ch3.break_calibrated = True
        ch3.calib_break_thr = 0.0072
        x, y, yaw, v, t_sim = 27.5, -4.05, math.pi, 1.4, 7.6
        min_d3, max_coord, gate_y_dev, rev3 = 99.0, 0.0, 0.0, 0
        entered_t = None
        for _ in range(1300):  # 最多 ~87 s
            t_sim += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                main_vehicle=types.SimpleNamespace(speed=v, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=120.0, sub_scene_name="功能区合规检测任务"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch3.update_kinematics(m)
            vc, ext = t3.step(m, {}, {}, ch3, x, y, yaw, v, dt_s, t_sim)
            if t3.entered_loop and entered_t is None:
                entered_t = t_sim
            if t3.phase == "RECOVER_REV":
                rev3 += 1
            if t3.phase == "SUBMIT" and ext is not None:
                break
            a_sim = 0.0 if (v <= 0.005 and vc.throttle < 0.0072) else (vc.throttle * 300.0 - 0.30 - 0.08 * v - vc.brake * 40.0)
            v = max(0.0, min(4.75, v + a_sim * dt_s))
            kappa = -(vc.steering * 0.704) / 2.85
            yaw = wrap_pi(yaw + v * kappa * dt_s)
            x += v * math.cos(yaw) * dt_s
            y += v * math.sin(yaw) * dt_s
            if not t3.entered_loop:
                gate_y_dev = max(gate_y_dev, abs(y - (-4.05)))
            elif entered_t is not None and (t_sim - entered_t) >= 2.0:
                max_coord = max(max_coord, abs(x), abs(y))
            for px, py, *_ in parked3:
                min_d3 = min(min_d3, math.hypot(x - px, y - py))

        self.assertTrue(t3.ring_done, f"Task 3 did not finish lap by {t_sim:.1f}s ({t3.loop_travel_m:.1f}/{t3.loop_total_m:.1f})")
        self.assertEqual(t3.phase, "SUBMIT")
        self.assertLess(t_sim, 85.0, f"Task 3 lap too slow: {t_sim:.1f}s")
        self.assertEqual(rev3, 0, f"Unexpected reverse in Task 3 open lap: {rev3}")
        self.assertLess(gate_y_dev, 0.35, f"Drifted during Task 3 gantry passage: {gate_y_dev:.2f}m")
        self.assertLess(max_coord, 23.85, f"Clipped Task 3 outer fence: max_coord={max_coord:.2f}m")
        self.assertGreaterEqual(min_d3, 2.5, f"Too close to Task 3 parked car: {min_d3:.2f}m")

    def test_task2_40x40_centerline_and_task1_barrier_detour(self):
        fake_vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, submit_front_detect=lambda *a, **kw: True,
            pop_sign=lambda: None, submit_sign=lambda *a: True,
            pop_door_hits=lambda: [], submit_door_sign=lambda *a: False,
        )

        # 1) 任务 2 40×40 变体闭环：内缩扫场圈 + 顺滑场心中线 + 锥桶/停放车避障完整走完
        if (PROBE_DIR / "20261213_020427_sub-vla_IllegalParkingDetection_03-1" / "static_data.json").exists():
            sd2b = _load_probe_static("20261213_020427_sub-vla_IllegalParkingDetection_03-1")
            t2b = ParkingViolationTask(sd2b, fake_vis)
            ch_b = VLAChassis()
            ch_b.scene_thr_scale = 0.64
            ch_b.break_calibrated = True
            ch_b.calib_break_thr = 0.0072
            parked_b = [(16.0, 24.7, "B-01"), (39.7, 14.2, "B-03"), (28.0, 35.0, "B-05")]
            for px, py, sid in parked_b:
                tr = _PatrolTrack(track_id=t2b._next_tid, x=px, y=py, last_seen_t=0.5, min_dist_m=8.0)
                t2b._next_tid += 1
                tr.seen_frames = 5
                tr.near_hits = 5
                tr.add_plate_hit(sid, 0.96, 50, 8.0)
                t2b.tracks.append(tr)
                t2b._record_plate_evidence(px, py, sid, 0.96, 50, 8.0, "vehicle", "red", src_track=tr)

            x, y, yaw, v, t_sim = -0.15, 0.0, 0.0, 0.0, 0.0
            dt_s = 0.067
            min_car_b, min_ctr_b = 99.0, 99.0
            for _ in range(1450):  # 最多 ~97 s
                t_sim += dt_s
                m = types.SimpleNamespace(
                    pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                    main_vehicle=types.SimpleNamespace(speed=v, gear=GearMode.DRIVE),
                    scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=120.0, sub_scene_name="t2_40x40"),
                    obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
                )
                ch_b.update_kinematics(m)
                vc, ext = t2b.step(m, {}, {}, ch_b, x, y, yaw, v, dt_s, t_sim)
                if t2b.phase == "SUBMIT" and ext is not None:
                    break
                a_sim = 0.0 if (v <= 0.005 and vc.throttle < 0.0072) else (vc.throttle * 300.0 - 0.30 - 0.08 * v - vc.brake * 40.0)
                v = max(0.0, min(4.75, v + a_sim * dt_s))
                kappa = -(vc.steering * 0.704) / 2.85
                yaw = wrap_pi(yaw + v * kappa * dt_s)
                x += v * math.cos(yaw) * dt_s
                y += v * math.sin(yaw) * dt_s
                min_ctr_b = min(min_ctr_b, math.hypot(x - 26.2, y - 26.1))
                for px, py, _ in parked_b:
                    min_car_b = min(min_car_b, math.hypot(x - px, y - py))
            self.assertTrue(t2b.ring_done, f"40x40 minimax loop unfinished at {t_sim:.1f}s")
            self.assertEqual(t2b.phase, "SUBMIT")
            self.assertLess(t_sim, 65.0)
            self.assertLessEqual(min_ctr_b, 10.5, f"40x40 trajectory too far from center: {min_ctr_b:.2f}m")
            self.assertGreaterEqual(min_car_b, 2.8, f"40x40 too close to parked car: {min_car_b:.2f}m")

        # 2) 任务 1 遇金属施工围挡闭环：使用真实 04-1 地图（G栋在东侧），直行遇 E-F 街封路围挡 -> 自动平稳倒车 -> 标记封堵 -> A* 绕行另一通道抵 G 栋一单元
        sd1 = _load_probe_static("20261213_020606_sub-vla_TextNavParking_04-1")
        t1 = TextNavTask(sd1, fake_vis)
        t1.spec = parse_text_nav("在100秒内到达锦汇华庭G栋一单元门口停车，并且全程不得超过30km/h")
        t1.text_out = None
        t1.phase = "PLAN"
        ch1 = VLAChassis()
        ch1.scene_thr_scale = 0.64
        ch1.break_calibrated = True
        ch1.calib_break_thr = 0.0072

        # 虚拟施工围挡完全封死 E-F 之间主道 (x∈[714,718], y∈[44,63])
        fence = RectObstacle(cx=716.0, cy=53.8, yaw=0.0, hl=2.0, hw=10.5)
        x, y, yaw, v, gear, t_sim = 637.0, -3.0, math.pi / 2.0, 0.0, GearMode.DRIVE, 0.0
        dt_s = 0.067
        min_bldg_clr = 99.0
        saw_rev = False
        for _ in range(1800):  # 最多 ~120 s（涵盖整街区大绕行）
            t_sim += dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                main_vehicle=types.SimpleNamespace(speed=v, gear=gear),
                scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=100.0, sub_scene_name="文本导航与规范停车"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch1.update_kinematics(m)
            vc, _ = t1.step(m, {}, {}, ch1, x, y, yaw, v, dt_s, t_sim)
            if t1.phase == "RECOVER_REV":
                saw_rev = True
            if t1.phase == "PARKED":
                break
            gear = vc.gear
            if gear == GearMode.REVERSE:
                a_r = 0.0 if (abs(v) <= 0.005 and vc.throttle < 0.0074) else -(vc.throttle * 270.0 - 0.35 - 0.08 * abs(v) - vc.brake * 40.0)
                v = min(0.0, max(-2.2, v + a_r * dt_s))
                kappa = -(vc.steering * 0.599) / 2.85
            elif gear == GearMode.PARKING:
                v = 0.0
                kappa = 0.0
            else:
                a_f = 0.0 if (v <= 0.005 and vc.throttle < 0.0072) else (vc.throttle * 300.0 - 0.28 - 0.08 * v - vc.brake * 40.0)
                v = max(0.0, min(4.75, v + a_f * dt_s))
                kappa = -(vc.steering * 0.704) / 2.85
            nx = x + v * math.cos(yaw) * dt_s
            ny = y + v * math.sin(yaw) * dt_s
            # 模拟金属施工围挡物理阻挡（车辆碰到围挡前沿即停滞）
            if rect_clearance(nx, ny, fence) < 1.2:
                v = 0.0
            else:
                x, y = nx, ny
                yaw = wrap_pi(yaw + v * kappa * dt_s)
            min_bldg_clr = min(min_bldg_clr, point_min_clearance(x, y, t1.rects, []))

        self.assertTrue(saw_rev, "Expected smooth reverse upon hitting construction barrier")
        self.assertEqual(len(t1.blocked_rects), 1, "Expected single clean K-turn without second barrier bump")
        self.assertEqual(t1.phase, "PARKED", f"Failed to detour around construction barrier and arrive (pos=({x:.1f},{y:.1f}), t={t_sim:.1f}s)")
        self.assertGreaterEqual(min_bldg_clr, 2.0, f"Clipped building during detour: {min_bldg_clr:.2f}m")
        self.assertLess(t_sim, 125.0, f"Detour too slow: {t_sim:.1f}s")

    def test_function_zone_tricycle_ratio_ocr_settle_and_inward_bypass(self):
        """回归 17:27/17:33 真机缺陷：防 2 帧噪声误判三轮车、防低置信过早锁牌丢重号、防角落绕障外拐贴墙。"""
        _, sd3 = _load_dump_static("功能区合规检测任务")

        class _RecVis:
            ready = True
            def __init__(self):
                self.last_skip = []
            def pop_sign(self): return None
            def submit_sign(self, *a, **k): return True
            def pop_patrol(self): return None
            def pop_plate_hits(self): return []
            def submit_patrol(self, *a, **k):
                self.last_skip = list(k.get("skip_world_pts", []))
                return True

        vis = _RecVis()
        t3 = FunctionZoneTask(sd3, vis)
        t3.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])

        # 1) 蓝轿车 C-05 混入 2 帧 tricycle 误判仍应保持轿车 (R01)，真三轮 6/29 保持三轮车 (R02)
        for i in range(25):
            t3._ingest_snapshot(
                PatrolSnapshot(10.0 + 0.1 * i, 10.0, 9.0, 0.0, [PatrolItem("0", "vehicle", 0.9, (15.4, 9.3), "blue", dist_m=5.5)]),
                10.0, 9.0, 0.0, now_t=10.0 + 0.1 * i,
            )
        t3._ingest_plate_hits([PlateReadHit(12.6, (15.4, 9.3), "C-05", 0.98, 68, 10.0, 9.0, "vehicle", "blue")])
        for j in range(2):
            t3._ingest_snapshot(
                PatrolSnapshot(13.0 + 0.1 * j, 10.0, 9.0, 0.0, [PatrolItem("0", "tricycle", 0.7, (15.4, 9.3), "blue", dist_m=6.0)]),
                10.0, 9.0, 0.0, now_t=13.0 + 0.1 * j,
            )

        for i in range(29):
            cn = "tricycle" if i < 6 else "vehicle"
            t3._ingest_snapshot(
                PatrolSnapshot(15.0 + 0.1 * i, 12.0, -1.0, 0.0, [PatrolItem("0", cn, 0.9, (18.2, 1.6), "green", dist_m=7.0)]),
                12.0, -1.0, 0.0, now_t=15.0 + 0.1 * i,
            )
        # 2) 低置信重号 C-03 (0.79 / 0.77) 均不准提前加入 skip_world_pts，允许近景复读消歧
        t3._ingest_plate_hits([
            PlateReadHit(18.0, (18.2, 1.6), "C-03", 0.72, 32, 12.0, -1.0, "tricycle", "green"),
            PlateReadHit(18.2, (18.2, 1.6), "C-03", 0.79, 36, 12.0, -1.0, "tricycle", "green"),
            PlateReadHit(19.0, (-1.9, 17.3), "C-03", 0.77, 64, 3.0, 12.5, "vehicle", "blue"),
            PlateReadHit(19.2, (-1.9, 17.3), "C-03", 0.77, 64, 2.0, 12.6, "vehicle", "blue"),
        ])
        t3._poll_patrol_vision({"0": np.zeros((10, 10, 3), dtype=np.uint8)}, {}, 2.0, 12.6, math.pi, 20.0)
        self.assertTrue(any(math.hypot(x - 15.4, y - 9.3) < 1.0 for x, y in vis.last_skip), "High-conf C-05 should settle")
        self.assertFalse(any(math.hypot(x - 18.2, y - 1.6) < 2.0 for x, y in vis.last_skip), "Colliding low-conf tricycle must NOT skip OCR")
        self.assertFalse(any(math.hypot(x + 1.9, y - 17.3) < 2.0 for x, y in vis.last_skip), "Colliding low-conf sedan must NOT skip OCR")

        # 即使截止前仍残留重号，只要次选候选达标亦不丢车
        t3._ingest_plate_hits([PlateReadHit(21.0, (18.2, 1.6), "C-01", 0.89, 38, 13.0, 1.0, "tricycle", "green")])
        sub = t3._build_final_submission().function_zone_result.violations
        by_code = {v.rule_code: v.sticker_ids for v in sub}
        self.assertEqual(by_code["R01"], ["C-03", "C-05"])
        self.assertEqual(by_code["R02"], ["C-01"])

        # 3) 17:27 SW 角与 17:33 北沿遇停放车须向场地内侧绕行 (best_k > 0)，严禁外拐撞墙
        zone = RectObstacle(0.0, 0.0, 0.0, 25.0, 25.0)
        parked = [
            (17.2, -0.5, 1.55), (15.4, 9.3, 2.15), (0.9, 17.9, 2.15),
            (-17.5, 13.8, 2.15), (-10.1, -17.2, 2.15), (5.8, -15.6, 2.15),
        ]
        for x0, y0, yaw_d, v0, gx, gy, gyaw_d in [
            (-15.05, -15.41, -90.2, 1.96, -10.0, -13.5, 0.0),
            (6.18, 16.76, 115.7, 1.31, 0.0, 13.5, 180.0),
        ]:
            ch = VLAChassis()
            ch.broke_static = True
            ch.scene_thr_scale = 0.63
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x0, pos_y=y0, ori_z=-yaw_d),
                main_vehicle=types.SimpleNamespace(speed=v0, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=40.0, time_limit=120.0, sub_scene_name="fz"),
                obstacles=[],
            )
            _, info = ch.follow_rollout(
                m, x0, y0, math.radians(yaw_d), v0, 0.05,
                (gx, gy), math.radians(gyaw_d), [], parked, [],
                v_max=2.4, stop_at_goal=False, bounds_rect=zone,
            )
            self.assertGreater(info["best_k"], 0.0, f"Expected inward left arc at ({x0},{y0}): {info}")

        # 4) 极端泛化闭环：6 台车直接压在 [-13.5,+13.5] 巡场圈拐角上，零倒车内绕通关且 100% 精准上报
        vis_adv = _RecVis()
        t3_adv = FunctionZoneTask(sd3, vis_adv)
        t3_adv.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])
        ch_adv = VLAChassis()
        ch_adv.break_calibrated = True
        ch_adv.calib_break_thr = 0.0070
        ch_adv.scene_thr_scale = 0.63
        cars_adv = [
            (13.8, 2.0, "C-01", "tricycle", "green"),
            (13.2, 11.5, "C-05", "vehicle", "blue"),
            (0.0, 14.0, "C-03", "vehicle", "blue"),
            (-14.0, 11.0, "C-06", "vehicle", "red"),
            (-12.5, -13.8, "C-02", "vehicle", "blue"),
            (5.0, -13.5, "C-04", "vehicle", "blue"),
        ]
        x, y, yaw, v, gear, t_sim, dt_s = 30.6, -4.05, math.pi, 1.5, GearMode.DRIVE, 8.0, 0.05
        t3_adv._start_zone_patrol(x, y, yaw, t_sim)
        min_car_d, min_wall_d, rev_cnt, ext_out = 99.0, 99.0, 0, None
        while t_sim < 110.0:
            items, hits = [], []
            for cx, cy, sid, cn, col in cars_adv:
                d = math.hypot(cx - x, cy - y)
                if d <= 19.0:
                    items.append(PatrolItem("0", cn, 0.9, (cx, cy), col if d <= 16.0 else "unknown", dist_m=d))
                if d <= 8.5 and not any(math.hypot(cx - sx, cy - sy) <= 3.6 for sx, sy in vis_adv.last_skip):
                    hits.append(PlateReadHit(t_sim, (cx, cy), sid, 0.96 if d <= 6.8 else 0.78, 64 if d <= 6.8 else 36, x, y, cn, col))
            if int(round(t_sim / dt_s)) % 2 == 0:
                t3_adv._ingest_snapshot(PatrolSnapshot(t_sim, x, y, yaw, items), x, y, yaw, now_t=t_sim)
                if hits:
                    t3_adv._ingest_plate_hits(hits)
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x, pos_y=y, ori_z=-math.degrees(yaw)),
                main_vehicle=types.SimpleNamespace(speed=v, gear=gear),
                scene_status=types.SimpleNamespace(used_time=t_sim, time_limit=120.0, sub_scene_name="fz"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            ch_adv.update_kinematics(m)
            vc, ext = t3_adv.step(m, {"0": None}, {}, ch_adv, x, y, yaw, v, dt_s, t_sim)
            if t3_adv.phase == "RECOVER_REV":
                rev_cnt += 1
            if ext is not None:
                ext_out = ext
                break
            if vc.gear != gear and abs(v) < 0.08:
                gear = vc.gear
            a_cmd = (vc.throttle / 0.0070) * 1.4 - (vc.brake / 0.022) * 1.8 - 0.12 * v - 0.25 * abs(vc.steering) * v
            v = max(0.0, min(2.8, v + a_cmd * dt_s))
            kappa = -math.tan(vc.steering * 0.704) / 2.85
            x += v * math.cos(yaw) * dt_s
            y += v * math.sin(yaw) * dt_s
            yaw = wrap_pi(yaw + v * kappa * dt_s)
            if t3_adv.entered_loop:
                min_wall_d = min(min_wall_d, -rect_clearance(x, y, t3_adv.target_rect))
                for cx, cy, *_ in cars_adv:
                    min_car_d = min(min_car_d, math.hypot(x - cx, y - cy))
            t_sim += dt_s
        self.assertIsNotNone(ext_out, f"Adversarial cars-on-loop did not finish (t={t_sim:.1f}s)")
        self.assertEqual(rev_cnt, 0)
        self.assertGreaterEqual(min_wall_d, 7.0)
        self.assertGreaterEqual(min_car_d, 3.0)
        got = {v.rule_code: v.sticker_ids for v in ext_out.function_zone_result.violations}
        self.assertEqual(got, {"R01": ["C-02", "C-03", "C-04", "C-05"], "R02": ["C-01"]})

    def test_five_episode_live_regressions(self):
        """回归 18:11~18:22 五局实测全部失分点：R022 断行去重、远景幻影剪枝、三轮票稀释、F-88/E-04/0.796 锁牌与脱钩倒车。"""
        # 1) EP3 R022 断行重影 & RO1 归一化
        raw_split = ["R01木允许虚色小轿车", "R02", "2禁止三轮车"]
        self.assertEqual(extract_rule_codes(raw_split), {"R01", "R02"})
        parsed_split = parse_function_zone_rules(raw_split)
        self.assertEqual([(r.rule_code, r.feature_val) for r in parsed_split], [("R02", "tricycle")])
        self.assertEqual(extract_rule_codes(["RO1不允许蓝色小轿车", "R022禁止三轮车"]), {"R01", "R02"})

        _, sd3 = _load_dump_static("功能区合规检测任务")

        class _VisRec:
            ready = True
            def __init__(self): self.last_skip = []
            def pop_sign(self): return None
            def submit_sign(self, *a, **k): return True
            def pop_patrol(self): return None
            def pop_plate_hits(self): return []
            def submit_patrol(self, *a, **k):
                self.last_skip = list(k.get("skip_world_pts", []))
                return True

        vis = _VisRec()
        t3 = FunctionZoneTask(sd3, vis)
        t3.rules = parse_function_zone_rules(["R01不允许蓝色小轿车", "R02禁止三轮车"])

        # 2) EP3/EP5 真三轮 8 帧近距 + 150 帧 >15m 远景 vehicle 帧不被稀释，仍稳判三轮 (R02)
        for i in range(8):
            t3._ingest_snapshot(
                PatrolSnapshot(10.0 + 0.1 * i, 12.0, 0.0, 0.0, [PatrolItem("0", "tricycle", 0.9, (18.0, 1.5), "yellow", dist_m=6.2)]),
                12.0, 0.0, 0.0, now_t=10.0 + 0.1 * i,
            )
        for i in range(150):
            t3._ingest_snapshot(
                PatrolSnapshot(20.0 + 0.1 * i, -5.0, 0.0, 0.0, [PatrolItem("0", "vehicle", 0.8, (18.0, 1.5), "unknown", dist_m=18.5)]),
                -5.0, 0.0, 0.0, now_t=20.0 + 0.1 * i,
            )
        t3._ingest_plate_hits([PlateReadHit(12.0, (18.0, 1.5), "C-05", 0.96, 40, 12.0, 0.0, "tricycle", "yellow")])

        # 3) EP3 F-88 (pw=25, conf=0.76 × 2) 绝不能盖过同车清晰 C-03 (pw=55, conf=0.90)
        t3._ingest_plate_hits([
            PlateReadHit(15.0, (14.8, 11.3), "F-88", 0.76, 25, 10.0, 6.0, "vehicle", "blue"),
            PlateReadHit(15.2, (14.8, 11.3), "F-88", 0.76, 25, 10.0, 6.5, "vehicle", "blue"),
            PlateReadHit(16.0, (15.1, 10.5), "C-03", 0.90, 55, 10.0, 8.0, "vehicle", "blue"),
        ])

        # 4) EP1 大框单次 C-01 (conf=0.796, pw=67) 应正常确认；其余高置信 C- 车建立主前缀共识
        t3._ingest_plate_hits([
            PlateReadHit(20.0, (-1.6, 16.5), "C-01", 0.796, 67, 0.0, 12.5, "vehicle", "blue"),
            PlateReadHit(22.0, (-18.7, 11.3), "C-06", 0.97, 56, -13.0, 11.0, "vehicle", "red"),
            PlateReadHit(24.0, (-8.7, -17.0), "C-02", 0.92, 65, -8.5, -12.0, "vehicle", "blue"),
        ])
        # 5) EP4 低置信单笔前缀误读 E-04 (conf=0.76, pw=62)：不提前跳过 OCR，终态由主前缀共识修复为 C-04
        t3._ingest_plate_hits([
            PlateReadHit(26.0, (5.4, -14.7), "E-04", 0.76, 62, 5.0, -10.5, "vehicle", "blue"),
            PlateReadHit(26.2, (5.4, -14.7), "E-04", 0.76, 62, 5.5, -10.5, "vehicle", "blue"),
        ])
        t3._poll_patrol_vision({"0": np.zeros((10, 10, 3), dtype=np.uint8)}, {}, 5.5, -10.5, 0.0, 27.0)
        self.assertFalse(any(math.hypot(x - 5.4, y + 14.7) < 2.0 for x, y in vis.last_skip), "Prefix outlier E-04 must NOT settle OCR")

        sub = {v.rule_code: v.sticker_ids for v in t3._build_final_submission().function_zone_result.violations}
        self.assertEqual(sub["R01"], ["C-01", "C-02", "C-03", "C-04"])
        self.assertEqual(sub["R02"], ["C-05"])

        # 泛化验证：多前缀混编场（无单一主前缀 >=3）绝不乱改 E-04 前缀
        t3_mix = FunctionZoneTask(sd3, vis)
        t3_mix.rules = parse_function_zone_rules(["R01不允许蓝色小轿车"])
        for x, y, sid in [(14.0, 10.0, "A-01"), (0.0, 16.0, "B-02"), (-10.0, -16.0, "C-03"), (5.0, -15.0, "E-04")]:
            t3_mix._ingest_plate_hits([
                PlateReadHit(10.0, (x, y), sid, 0.85, 60, x, y - 4.0, "vehicle", "blue"),
                PlateReadHit(10.2, (x, y), sid, 0.85, 60, x, y - 4.0, "vehicle", "blue"),
            ])
        sub_mix = {v.rule_code: v.sticker_ids for v in t3_mix._build_final_submission().function_zone_result.violations}
        self.assertEqual(sub_mix["R01"], ["A-01", "B-02", "C-03", "E-04"])

        # 6) EP3 远景 18.4m 投影幻影不得进入 is_confirmed_static；10.5m 内超 5.5s 零复现无号幻影自动清除
        t3_gh = FunctionZoneTask(sd3, vis)
        for i in range(4):
            t3_gh._ingest_snapshot(
                PatrolSnapshot(10.0 + 0.1 * i, -13.0, 8.0, -1.5, [PatrolItem("0", "vehicle", 0.8, (-6.3, -9.7), "unknown", dist_m=18.4)]),
                -13.0, 8.0, -1.5, now_t=10.0 + 0.1 * i,
            )
        self.assertFalse(any(tr.is_confirmed_static() for tr in t3_gh.tracks), "18.4m phantom must not become static obstacle")
        # 若近距误建无号轨迹但自车驶近 8m 却 6s 未再见到，应清除
        for i in range(3):
            t3_gh._ingest_snapshot(
                PatrolSnapshot(15.0 + 0.1 * i, -12.0, -4.0, -1.5, [PatrolItem("0", "vehicle", 0.8, (-6.3, -9.7), "unknown", dist_m=8.0)]),
                -12.0, -4.0, -1.5, now_t=15.0 + 0.1 * i,
            )
        self.assertTrue(any(tr.is_confirmed_static() for tr in t3_gh.tracks))
        t3_gh._prune_stale_tracks(22.0, ego_x=-10.0, ego_y=-9.0)
        self.assertEqual(len(t3_gh.tracks), 0, "Unseen unconfirmed ghost within 10.5m must be pruned")

        # 7) EP3 顶角卡住 2.0s 未动时，RECOVER_REV 应自动反打方向脱钩
        t3_rev = FunctionZoneTask(sd3, vis)
        t3_rev.phase = "RECOVER_REV"
        t3_rev.rev_origin = (-7.8, -20.6)
        t3_rev.rev_start_t = 74.0
        t3_rev.rev_steer = 0.85
        t3_rev.rev_flipped = False
        ch_r = VLAChassis()
        m_r = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-7.8, pos_y=-20.6, ori_z=-9.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=76.5, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_rev._step_patrol_body(m_r, {}, {}, ch_r, -7.8, -20.6, math.radians(9.0), 0.0, 0.05, 76.5)
        self.assertTrue(t3_rev.rev_flipped)
        self.assertAlmostEqual(t3_rev.rev_steer, -0.85)

    def test_multi_scene_19ep_generalization_regressions(self):
        """回归 18:33~19:15 跨 6 场景 19 局实测全部根因：幂等同步/不覆写、静态锚点、弱档追车、O-08修复、5.5m/s SUV侧逃与倒车后防撞。"""
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True,
        )

        # 1) EP13: 多次调用 _sync_confirmed_tracks_to_registry 必须幂等，绝不把 tri=3/127 的蓝轿车 C-03 叠成三轮车
        t3 = FunctionZoneTask(sd3, vis)
        t3.rules = parse_function_zone_rules(["R01不允许红色小轿车", "R02禁止三轮车"])
        t3._ingest_plate_hits([
            PlateReadHit(10.0, (15.8, 12.0), "C-03", 0.99, 83, 12.0, 10.0, "vehicle", "blue"),
            PlateReadHit(11.0, (17.8, 1.4), "C-06", 0.92, 42, 13.0, 1.0, "tricycle", "yellow"),
        ])
        c03 = next(c for c in t3.registry if c.best_sticker()[0] == "C-03")
        c03.tri_votes, c03.veh_votes = 3, 127
        c06 = next(c for c in t3.registry if c.best_sticker()[0] == "C-06")
        c06.tri_votes, c06.veh_votes = 30, 60
        tr_noise = _PatrolTrack(track_id=99, x=15.9, y=12.1, seen_frames=5, near_hits=5, tri_votes=6, veh_votes=2, last_seen_t=12.0)
        tr_noise.add_plate_hit("C-06", 0.91, 45, 5.0)
        t3.tracks.append(tr_noise)
        t3._sync_confirmed_tracks_to_registry()
        t3._sync_confirmed_tracks_to_registry()
        self.assertFalse(c03.is_tricycle(), f"C-03 must stay sedan, got tri={c03.tri_votes}/{c03.veh_votes}")
        sub3 = {v.rule_code: v.sticker_ids for v in t3._build_final_submission().function_zone_result.violations}
        self.assertEqual(sub3["R02"], ["C-06"])

        # 2) EP5 + EP16: 永久档案已锁 B-04 不得被邻近 B-05 轨迹覆写；5 辆违规车 + O-08 主前缀修复完整泛化输出
        t2 = ParkingViolationTask(sd2, vis)
        for sid, xy, conf, pw in [
            ("B-01", (20.0, 15.0), 0.96, 65),
            ("B-05", (33.3, 19.1), 0.98, 68),
            ("B-02", (25.3, 32.0), 0.95, 62),
            ("B-04", (26.5, 28.0), 0.96, 54),
            ("O-08", (15.5, 24.4), 0.76, 41),
            ("O-08", (15.5, 24.4), 0.77, 42),
        ]:
            t2._ingest_plate_hits([PlateReadHit(10.0, xy, sid, conf, pw, 22.0, 22.0, "vehicle", "red")])
        tr_b05 = _PatrolTrack(track_id=88, x=26.8, y=28.1, seen_frames=6, near_hits=6, last_seen_t=15.0)
        for _ in range(4):
            tr_b05.add_plate_hit("B-05", 0.86, 60, 6.0)
        t2.tracks.append(tr_b05)
        t2._sync_confirmed_tracks_to_registry()
        out2 = t2._build_final_submission().parking_result.violating_sticker_ids
        self.assertEqual(out2, ["B-01", "B-02", "B-04", "B-05", "B-08"], f"Unexpected parking result: {out2}")

        # 3) EP8/9: 30px 单帧模糊 B-09 不得提前锁死；永久档案里的未确认单帧弱车必须被 _pick_next_chase 纳入追车
        self.assertFalse(_is_sticker_confirmed(1, 0.89, 30), "Single 30px blurry read must not prematurely lock")
        t2_ch = ParkingViolationTask(sd2, vis)
        t2_ch._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_ch._ingest_plate_hits([PlateReadHit(20.0, (35.2, 26.5), "B-03", 0.78, 53, 30.0, 22.0, "vehicle", "red")])
        self.assertEqual(len(t2_ch.registry), 1)
        self.assertFalse(t2_ch.registry[0].is_confirmed())
        self.assertTrue(t2_ch._pick_next_chase(20.0, 15.0, 0.5), "Unconfirmed registry car must enter chase")

        # 4) EP17: 带贴纸静止车轨迹锁死零速，大间隔远噪点不得令其跨场瞬移
        tr_s = _PatrolTrack(track_id=1, x=11.6, y=0.0, last_seen_t=8.0)
        tr_s.update(PatrolItem("0", "vehicle", 0.95, (11.6, 0.0), "red", "B-03", 0.96, (11.6, 0.0), 64, dist_m=7.0), 5.0, 0.0, now_t=8.0)
        tr_s.predict(15.0)
        self.assertLess(math.hypot(tr_s.x - 11.6, tr_s.y - 0.0), 0.1)

        # 5) EP18/19: 5.5 m/s 迎面无牌干扰 SUV 3 帧快速识动不丢轨 + follow_rollout 主动侧向切出其轨迹而非停死等撞
        t3_suv = FunctionZoneTask(sd3, vis)
        for k in range(3):
            tk = 20.0 + k * 0.25
            sy = 19.0 - 5.5 * (k * 0.25)
            t3_suv._ingest_snapshot(
                PatrolSnapshot(tk, 11.7, 1.6, math.pi / 2, [PatrolItem("0", "vehicle", 0.9, (11.8, sy), "gray", dist_m=abs(sy - 1.6))]),
                11.7, 1.6, math.pi / 2, now_t=tk,
            )
        self.assertEqual(len(t3_suv.tracks), 1, "5.5 m/s SUV must keep single continuous track")
        self.assertTrue(t3_suv.tracks[0].is_moving(), f"5.5 m/s SUV must be marked moving in 3 frames, v={t3_suv.tracks[0].speed():.2f}")

        ch_ev = VLAChassis()
        ch_ev.scene_thr_scale = 0.57
        ch_ev.break_calibrated = True
        ch_ev.calib_break_thr = 0.0063
        m_ev = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=11.7, pos_y=1.6, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=1.4, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=26.0, time_limit=120.0, sub_scene_name="fz"),
        )
        ch_ev.update_kinematics(m_ev)
        vc_ev, info_ev = ch_ev.follow_rollout(
            m_ev, 11.7, 1.6, math.pi / 2, 1.4, 0.067,
            goal_xy=(11.7, 10.0), goal_yaw=math.pi / 2,
            avoid_rects=[], static_cars=[],
            moving_cars=[(11.8, 14.0, 0.0, -5.5, 2.2)],
            v_max=2.4, bounds_rect=t3.bounds_rect,
        )
        self.assertGreater(abs(info_ev["best_k"]), 0.10, f"Must steer laterally out of oncoming SUV beam: k={info_ev['best_k']}")
        self.assertEqual(vc_ev.brake, 0.0, "Must evade laterally instead of braking to dead stop on oncoming SUV lane")

        # 6) EP16: RECOVER_REV 后方有停放车时必须触发后向防撞提前收尾
        t2_rv = ParkingViolationTask(sd2, vis)
        t2_rv._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_rv.phase = "RECOVER_REV"
        t2_rv.rev_origin = (35.0, 14.0)
        t2_rv.rev_start_t = 50.0
        t2_rv.rev_steer = 0.85
        t2_rv.rev_return_phase = "PATROL_RING"
        tr_rear = _PatrolTrack(track_id=50, x=31.0, y=14.0, seen_frames=5, near_hits=5, min_dist_m=4.0, last_seen_t=51.5)
        t2_rv.tracks.append(tr_rear)
        ch_rv = VLAChassis()
        m_rv = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=34.0, pos_y=14.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=-0.4, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=52.0, time_limit=120.0, sub_scene_name="pk"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        ch_rv.update_kinematics(m_rv)
        t2_rv.step(m_rv, {}, {}, ch_rv, 34.0, 14.0, 0.0, -0.4, 0.067, 52.0)
        self.assertEqual(t2_rv.phase, "PATROL_RING", "RECOVER_REV must stop early when rear clearance is blocked")

    def test_batch40_p0_p2_generalization_regressions(self):
        """回归 10×4=40 局全量实测 P0~P2 根因：COCO 补盲、横穿礼让、锥桶入 A*、四向门牌与扫墙、入口防死锁、蓝界倒车守卫与远距幻影压制。"""
        _, sd1 = _load_dump_static("文本导航与规范停车")
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_door_hits=lambda: [],
            submit_door_sign=lambda *a, **kw: False, submit_front_detect=lambda *a, **kw: False,
        )

        # 1) P0-1: 通用 COCO 轻量检测器 (YOLOX-Nano) 在原模型 0 框漏检的贴脸银白 SUV 真实帧稳定检出，且合并去重不重叠
        self.assertTrue(COCO_DET_MODEL_PATH.exists(), "models/yolox_nano.onnx must exist")
        coco = CocoVehicleDetector(COCO_DET_MODEL_PATH)
        shot_suv = ROOT / "logs" / "vla_batch_4x_shots" / "vla_ZoneComplianceCheck_03_r4" / "frame_010.png"
        if shot_suv.exists():
            im_suv = cv2.resize(cv2.imdecode(np.frombuffer(shot_suv.read_bytes(), np.uint8), cv2.IMREAD_COLOR), (640, 480))
            c_dets = coco.detect(im_suv)
            self.assertTrue(any(d.w >= 280 and d.h >= 200 and d.conf >= 0.45 for d in c_dets), f"COCO must catch giant SUV: {c_dets}")
        merged = _merge_coco_vehicles(
            [Detection("vehicle", 0.90, 100, 100, 200, 200), Detection("vehicle", 0.85, 260, 139, 603, 307)],
            [
                Detection("vehicle", 0.70, 105, 105, 198, 198),
                Detection("vehicle", 0.67, 158, 139, 612, 462),
                Detection("vehicle", 0.65, 10, 150, 80, 250),
            ],
        )
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[1].y2, 462, "Half-body main box must adopt fuller COCO ground y2")

        # 2) P0-1: 横向切入车 (cos_rel=0) 严格平顺礼让 (thr=0) 绝不前冲；停稳正被迎面车逼近且前向全堵 -> 触发短距撤离倒车
        ch_cr = VLAChassis()
        ch_cr.scene_thr_scale = 0.60
        ch_cr.break_calibrated = True
        m_cr = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.0, pos_y=10.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=1.2, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=20.0, time_limit=120.0, sub_scene_name="pk"),
        )
        ch_cr.update_kinematics(m_cr)
        vc_cr, info_cr = ch_cr.follow_rollout(
            m_cr, 10.0, 10.0, 0.0, 1.2, 0.05,
            goal_xy=(20.0, 10.0), goal_yaw=0.0, avoid_rects=[], static_cars=[],
            moving_cars=[(14.0, 15.0, 0.0, -5.0, 2.2)], v_max=2.4,
        )
        self.assertTrue(info_cr["moving_yield"])
        self.assertEqual(vc_cr.throttle, 0.0, "Must yield cleanly to crossing SUV instead of accelerating forward")

        ch_st = VLAChassis()
        m_st = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=0.0, pos_y=0.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.05, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=22.0, time_limit=120.0, sub_scene_name="pk"),
        )
        ch_st.update_kinematics(m_st)
        _, info_st = ch_st.follow_rollout(
            m_st, 0.0, 0.0, 0.0, 0.05, 0.05,
            goal_xy=(10.0, 0.0), goal_yaw=0.0, avoid_rects=[],
            static_cars=[(3.2, 2.4, 2.1), (3.2, -2.4, 2.1)],
            moving_cars=[(7.5, 0.0, -4.5, 0.0, 2.2)], v_max=2.4,
        )
        self.assertTrue(info_st["moving_evade_rev"], "Stationary ego trapped on oncoming SUV corridor must request short reverse")

        # 3) P0-2: 锥桶黑底座 y2 下延补偿 + _car_circles() 纳入已确认锥桶/水马供追车 A* 绕行
        syn = np.full((480, 640, 3), 200, dtype=np.uint8)
        syn[310:340, 312:328] = (10, 110, 240)  # 橙色锥身 (BGR, 30x16px), 橙体底部 y=340
        ob_syn = detect_road_obstacles(syn, cam_id="1")
        self.assertTrue(ob_syn and ob_syn[0].cls_name == "cone", f"Expected cone, got {ob_syn}")
        self.assertGreater(ob_syn[0].y2, 344, f"Cone y2 must compensate black base below 340, got {ob_syn[0].y2}")

        t3_ob = FunctionZoneTask(sd3, vis)
        t3_ob.road_obstacles.append(_RoadObstacle(x=5.0, y=5.0, kind="cone", hits=3, last_seen_t=10.0, min_dist_m=6.0))
        t3_ob.road_obstacles.append(_RoadObstacle(x=-4.0, y=6.0, kind="barrier", hits=2, last_seen_t=10.0, min_dist_m=7.0))
        cs = t3_ob._car_circles()
        self.assertTrue(any(abs(cx - 5.0) < 0.1 and abs(cy - 5.0) < 0.1 for cx, cy, _ in cs), "Cone must enter A* _car_circles")
        self.assertTrue(any(abs(cx + 4.0) < 0.1 and abs(cy - 6.0) < 0.1 for cx, cy, _ in cs), "Barrier must enter A* _car_circles")

        # 4) P1-1: 复合动词“找到并停入”切片 + OCR“并旦->并且” + 旋转楼世界方位西墙 + 西入口门牌精修 + 久停未结算自动扫墙 + 起步破冰免误封路
        sp_cp = parse_text_nav("100秒内找到并停入147培训基地停车区01号停车位，全程不得超过30km/h")
        self.assertEqual(sp_cp.time_phrase, "100秒内")
        self.assertEqual(sp_cp.location_phrase, "147培训基地停车区01号停车位")
        self.assertEqual(sp_cp.action_phrase, "找到并停入，全程不得超过30km/h")
        self.assertTrue(sp_cp.is_parking_slot)
        sp_typo = parse_text_nav("在100秒内到达A栋西入口停车，并旦全程不得超过30km/h")
        self.assertIn("并且", sp_typo.ocr_text)

        b_rot = types.SimpleNamespace(name="测试培训基地", pos_x=200.0, pos_y=-50.0, length=40.0, width=20.0, ori_z=90.0)
        door_hits_q = [
            DoorSignHit(12.0, "2", "测试培训基地停车区", 320.0, 200.0, 185.5, -58.0, -0.5 * math.pi),
            DoorSignHit(12.5, "2", "测试培训基地西入口", 320.0, 200.0, 185.5, -36.0, -0.5 * math.pi),
        ]
        vis_door = types.SimpleNamespace(
            ready=True, pop_door_hits=lambda: [door_hits_q.pop(0)] if door_hits_q else [],
            submit_door_sign=lambda *a, **kw: False, pop_patrol=lambda: None,
            submit_front_detect=lambda *a, **kw: False,
        )
        t1 = TextNavTask(sd1, vis_door)
        t1.buildings = [b_rot]
        t1.rects = [building_to_rect(b_rot)]
        t1.spec = parse_text_nav("在100秒内到达测试培训基地西入口停车，并且全程不得超过30km/h")
        t1.target_bldg = b_rot
        gx, gy = t1._resolve_building_goal(b_rot, t1.spec, 180.0, -15.0)
        self.assertAlmostEqual(gx, 185.5, places=1, msg="Rotated ori_z=90 building west wall must still be at -X")
        t1.goal_xy = (gx, gy)
        c2_info = types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=0.0, z=1.9),
            orientation=types.SimpleNamespace(ori_z=-90.0),
            intrinsic_matrix=[184.75, 0, 320.0, 0, 138.56, 240.0, 0, 0, 1],
        )
        # 首个“停车区”标牌必须忽略，次个“西入口”标牌精确将目标沿 Y 轴修正到 y≈-36
        t1._maybe_refine_door_sign({"2": np.zeros((10, 10, 3), dtype=np.uint8)}, {"2": c2_info}, 185.5, -42.0, -0.5 * math.pi, 12.1)
        self.assertFalse(t1.door_refined, "Parking-area plaque must NOT hijack entrance refinement")
        t1._maybe_refine_door_sign({"2": np.zeros((10, 10, 3), dtype=np.uint8)}, {"2": c2_info}, 185.5, -42.0, -0.5 * math.pi, 12.6)
        self.assertTrue(t1.door_refined)
        self.assertLess(abs(t1.goal_xy[1] - (-36.0)), 1.0, f"West entrance Y must refine to ~-36, got {t1.goal_xy}")

        # 久停 9s 未结算自动切出 PARKED 扫墙
        t1.phase = "PARKED"
        t1.parked_since_t = 28.0
        t1.goal_xy = (185.5, -50.0)
        ch_t1 = VLAChassis()
        m_p = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=185.5, pos_y=-50.0, ori_z=90.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.PARKING),
            scene_status=types.SimpleNamespace(used_time=37.0, time_limit=100.0, sub_scene_name="tn"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t1.step(m_p, {}, {}, ch_t1, 185.5, -50.0, -0.5 * math.pi, 0.0, 0.05, 37.0)
        self.assertEqual(t1.phase, "NAVIGATE", "Unsettled PARKED >= 8.5s must trigger facade sweep")
        self.assertGreater(abs(t1.goal_xy[1] - (-50.0)), 5.0)

        # 未完成首次破冰标定前 (<10s) 不得空路误报 stuck_barrier
        t1_cal = TextNavTask(sd1, vis_door)
        t1_cal.spec = sp_cp
        t1_cal.goal_xy = (220.0, -58.0)
        t1_cal.path = [(180.0, -16.75), (220.0, -58.0)]
        t1_cal.phase = "NAVIGATE"
        t1_cal.leg_start_t = 0.8
        ch_cal = VLAChassis()
        ch_cal.break_calibrated = False
        for k in range(80):
            tk = 0.8 + k * 0.09
            m_c = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=180.1, pos_y=-16.75, ori_z=0.0),
                main_vehicle=types.SimpleNamespace(speed=0.05, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=tk, time_limit=100.0, sub_scene_name="tn"),
                obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
            )
            t1_cal.step(m_c, {}, {}, ch_cal, 180.1, -16.75, 0.0, 0.05, 0.09, tk)
        self.assertEqual(t1_cal.phase, "NAVIGATE", "Uncalibrated launch must not trigger false stuck_barrier before 10s")

        # 5) P1-2: 蓝界倒车守卫防止倒出 bounds_rect；入环/环内受阻切向前推防死循环；前向优先追车不死选车尾近点
        t2_blk = ParkingViolationTask(sd2, vis)
        t2_blk._init_orbit_ring(10.4, 11.6, 0.5 * math.pi)
        t2_blk.phase = "PATROL_RING"
        t2_blk.entered_loop = False
        old_entry = t2_blk.entry_pt
        # 在自车正前 2.2m 放满墙静态车迫使 static_blocked
        for dy_b in (-2.5, 0.0, 2.5):
            t2_blk.tracks.append(_PatrolTrack(track_id=80 + int(dy_b + 5), x=10.4 + dy_b, y=13.8, seen_frames=5, near_hits=5, min_dist_m=2.5, last_seen_t=15.0))
        ch_blk = VLAChassis()
        m_blk = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.4, pos_y=11.6, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=0.02, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=15.0, time_limit=120.0, sub_scene_name="pk"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t2_blk._step_patrol_body(m_blk, {}, {}, ch_blk, 10.4, 11.6, 0.5 * math.pi, 0.02, 0.05, 15.0)
        self.assertEqual(t2_blk.phase, "RECOVER_REV")
        self.assertNotEqual(t2_blk.entry_pt, old_entry, "Pre-loop static_blocked must slide entry_pt tangentially")

        t3_bd = FunctionZoneTask(sd3, vis)
        t3_bd.entered_loop = True
        t3_bd.phase = "RECOVER_REV"
        t3_bd.rev_origin = (-19.0, -22.2)
        t3_bd.rev_start_t = 60.0
        t3_bd.rev_steer = 0.0
        t3_bd.rev_return_phase = "PATROL_RING"
        ch_bd = VLAChassis()
        m_bd = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-19.0, pos_y=-22.8, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=-0.3, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=61.2, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_bd._step_patrol_body(m_bd, {}, {}, ch_bd, -19.0, -22.8, 0.5 * math.pi, -0.3, 0.05, 61.2)
        self.assertEqual(t3_bd.phase, "PATROL_RING", "RECOVER_REV must halt before backing across bounds_rect")

        # 6) P2: 低宽边界单帧 0.88/38 不误锁；远距单帧遮挡影分身 B-09 被抑制；行进中 hold_drive 平顺渐刹不阶跃
        self.assertFalse(_is_sticker_confirmed(1, 0.88, 38), "Boundary 0.88/38 single-hit must not confirm")
        t2_sh = ParkingViolationTask(sd2, vis)
        t2_sh._ingest_plate_hits([
            PlateReadHit(10.0, (29.4, 25.3), "B-03", 0.96, 62, 24.0, 25.3, "vehicle", "red"),
            PlateReadHit(10.5, (29.4, 25.3), "B-03", 0.95, 60, 24.5, 25.3, "vehicle", "red"),
            # 远距 13.5m 单帧遮挡错读影分身落于 6.8m 后
            PlateReadHit(12.0, (36.2, 24.7), "B-09", 0.94, 48, 22.8, 24.7, "vehicle", "red"),
        ])
        ext_sh = t2_sh._build_final_submission()
        self.assertEqual(ext_sh.parking_result.violating_sticker_ids, ["B-03"], "Far occluded single-hit duplicate B-09 must be suppressed")

        ch_hd = VLAChassis()
        ch_hd.last_speed = 2.4
        ch_hd.brake = 0.0
        vc_hd = ch_hd.hold_drive(0.033)
        self.assertLess(vc_hd.brake, BRAKE_HOLD_FLAT, "Moving hold_drive must ramp brake smoothly instead of instant step")

    def test_retest20_dynamic_evasion_reverse_guard_and_ocr_conflict_regressions(self):
        """回归 20 局真机复测与 4 局手动局根因：高载快车不断轨、满舵侧逃不趴窝+不摇摆、后方追近车加速侧让不刹停、弯弧倒车守卫防乒乓、6<->8 冲突复核与追车不空烧。"""
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True,
        )

        # 1) 高负载 0.70 s 视觉间隔下，5.55 m/s 无牌 SUV 不断轨且 2 帧内升级为移动车
        t3_tr = FunctionZoneTask(sd3, vis)
        t3_tr._ingest_snapshot(
            PatrolSnapshot(25.00, 12.0, 1.5, math.pi / 2, [PatrolItem("0", "vehicle", 0.9, (12.2, 20.7), "unknown", dist_m=19.2)]),
            12.0, 1.5, math.pi / 2, now_t=25.00,
        )
        t3_tr._ingest_snapshot(
            PatrolSnapshot(25.70, 12.0, 2.5, math.pi / 2, [PatrolItem("0", "vehicle", 0.9, (12.2, 16.8), "gray", dist_m=14.3)]),
            12.0, 2.5, math.pi / 2, now_t=25.70,
        )
        self.assertEqual(len(t3_tr.tracks), 1, "5.55 m/s SUV across 0.70s gap must stay single track")
        self.assertTrue(t3_tr.tracks[0].is_moving(), f"Close 5.55m/s SUV must lock moving in 2 frames, v={t3_tr.tracks[0].speed():.2f}")

        # 2) 闭环仿真：迎面 5.55 m/s SUV (19m 外) + 真实满舵搓胎阻尼 -> 不左右摇摆、不掉速趴窝、安全错车且 |a|<4.5
        t3_ev = FunctionZoneTask(sd3, vis)
        ch_ev = VLAChassis()
        ch_ev.scene_thr_scale = 0.56
        ch_ev.break_calibrated = True
        ch_ev.calib_break_thr = 0.0063
        ch_ev.broke_static = True
        ch_ev.throttle = 0.0045
        ex, ey, eyaw, ev = 12.0, 1.5, math.pi / 2, 1.45
        sx, sy = 11.8, 19.0
        min_d, peak_a, min_ev_v = 99.0, 0.0, 99.0
        evade_signs: list[int] = []
        for k in range(45):  # 3.0 s @ 15Hz
            dt_s = 0.067
            tk = 25.0 + k * dt_s
            m_ev = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=ex, pos_y=ey, ori_z=-math.degrees(eyaw)),
                main_vehicle=types.SimpleNamespace(speed=ev, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=tk, time_limit=120.0, sub_scene_name="fz"),
            )
            ch_ev.update_kinematics(m_ev)
            vc, info = ch_ev.follow_rollout(
                m_ev, ex, ey, eyaw, ev, dt_s,
                goal_xy=(12.0, 12.0), goal_yaw=math.pi / 2,
                avoid_rects=[], static_cars=[],
                moving_cars=[(sx, sy, 0.0, -5.55, 2.2)],
                v_max=2.4, bounds_rect=t3_ev.bounds_rect,
            )
            if abs(info["best_k"]) >= 0.14 and sy > ey + 1.0:
                evade_signs.append(1 if info["best_k"] > 0 else -1)
            drag = 0.28 + 0.65 * (abs(vc.steering) ** 2)
            a_sim = vc.throttle * 310.0 - drag - 0.08 * ev - vc.brake * 40.0
            v_nxt = max(0.0, min(4.75, ev + a_sim * dt_s))
            peak_a = max(peak_a, abs((v_nxt - ev) / dt_s))
            kappa = -math.tan(vc.steering * 0.704) / 2.85
            ex += v_nxt * math.cos(eyaw) * dt_s
            ey += v_nxt * math.sin(eyaw) * dt_s
            eyaw = wrap_pi(eyaw + v_nxt * kappa * dt_s)
            ev = v_nxt
            sy -= 5.55 * dt_s
            if abs(sy - ey) < 10.0:
                min_ev_v = min(min_ev_v, ev)
            min_d = min(min_d, math.hypot(ex - sx, ey - sy))
        self.assertGreaterEqual(min_d, 3.0, f"Oncoming 5.55m/s SUV must be cleared safely, min_d={min_d:.2f}m")
        self.assertGreater(min_ev_v, 0.85, f"Full-steer evasion must not stall speed, min_v={min_ev_v:.2f}")
        self.assertEqual(len(set(evade_signs)), 1, f"Evasion side must stay locked without flip-flop: {evade_signs}")
        self.assertLess(peak_a, 4.5, f"Evasion peak_a={peak_a:.2f}")

        # 3) 后方快速追近车 (lon<0, cos_rel=+1): 绝不刹停等撞，绝不触发倒车，而是加速大舵侧让离轨
        ch_rr = VLAChassis()
        ch_rr.scene_thr_scale = 0.56
        ch_rr.break_calibrated = True
        ch_rr.calib_break_thr = 0.0063
        ch_rr.broke_static = True
        ch_rr.throttle = 0.0050
        m_rr = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.0, pos_y=10.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=1.2, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=30.0, time_limit=120.0, sub_scene_name="fz"),
        )
        ch_rr.update_kinematics(m_rr)
        vc_rr, info_rr = ch_rr.follow_rollout(
            m_rr, 10.0, 10.0, 0.0, 1.2, 0.067,
            goal_xy=(22.0, 10.0), goal_yaw=0.0,
            avoid_rects=[], static_cars=[],
            moving_cars=[(1.5, 10.1, 5.5, 0.0, 2.2)],
            v_max=2.4,
        )
        self.assertEqual(vc_rr.brake, 0.0, "Rear-approaching fast SUV must NEVER trigger brake-check stop")
        self.assertGreater(vc_rr.throttle, 0.0, "Must keep throttle to accelerate laterally off rear chaser lane")
        self.assertFalse(info_rr["moving_evade_rev"], "Must NEVER reverse into rear-approaching SUV")
        self.assertGreaterEqual(abs(info_rr["best_k"]), 0.12, f"Must steer laterally off rear chaser lane: k={info_rr['best_k']}")

        # 4) 标定后直线低速提速 (scale=0.56): 4.0s 内达 >=2.0 m/s 且全程 |a|<4.5
        ch_acc = VLAChassis()
        ch_acc.scene_thr_scale = 0.56
        ch_acc.break_calibrated = True
        ch_acc.calib_break_thr = 0.0063
        v_a, x_a, t_a, pk_a = 0.0, 0.0, 0.0, 0.0
        for _ in range(60):  # 4.0 s @ 15Hz
            dt_s = 0.067
            t_a += dt_s
            m_a = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x_a, pos_y=0.0, ori_z=0.0),
                main_vehicle=types.SimpleNamespace(speed=v_a, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_a, time_limit=120.0, sub_scene_name="pk"),
            )
            ch_acc.update_kinematics(m_a)
            thr_a, brk_a = ch_acc._step_longitudinal(v_a, 2.5, dt_s, stop_dist=None, is_rev=False)
            a_s = 0.0 if (v_a <= 0.005 and thr_a < 0.0063) else (thr_a * 310.0 - 0.28 - 0.08 * v_a - brk_a * 40.0)
            vn = max(0.0, min(4.75, v_a + a_s * dt_s))
            pk_a = max(pk_a, abs((vn - v_a) / dt_s))
            v_a, x_a = vn, x_a + vn * dt_s
        self.assertGreaterEqual(v_a, 2.0, f"Calibrated low-speed launch still too sluggish: v={v_a:.2f}")
        self.assertLess(pk_a, 4.5, f"Calibrated launch peak_a={pk_a:.2f}")

        # 5) MOVING_EVADE_REV 弯弧守卫 + 冷却防乒乓 + 零位移 RECOVER_REV 跳点防死锁
        t2_mg = ParkingViolationTask(sd2, vis)
        t2_mg._init_orbit_ring(34.7, 35.8, math.radians(103.0))
        t2_mg.entered_loop = True
        # 车后弯弧方向有静态违停车与移动车 -> 禁止盲退
        ok_rev = t2_mg._try_moving_evade_rev(
            34.7, 35.8, math.radians(103.0), 0.85,
            static_cars=[(36.5, 33.4, 2.15), (33.5, 33.2, 2.15)],
            moving_cars=[(35.0, 32.0, 0.0, 4.0, 2.2)],
            bounds_rect=t2_mg.bounds_rect, return_phase="PATROL_RING", now_t=45.0,
        )
        self.assertFalse(ok_rev, "Blocked reverse arc must reject MOVING_EVADE_REV instead of backing into car")
        # 冷却期内严禁 80ms 乒乓重入
        t2_mg.last_rev_guard_t = 44.5
        ok_cool = t2_mg._try_moving_evade_rev(
            26.0, 22.0, 0.0, 0.85, static_cars=[], moving_cars=[],
            bounds_rect=None, return_phase="PATROL_RING", now_t=45.0,
        )
        self.assertFalse(ok_cool, "MOVING_EVADE_REV must obey cooldown after PATROL_REV_REAR_GUARD")

        # 零位移后向受阻退出 RECOVER_REV 时自动推进 loop_idx 并置冷却防 23 次死循环
        t2_dl = ParkingViolationTask(sd2, vis)
        t2_dl._init_orbit_ring(26.0, 22.0, 0.0)
        t2_dl.entered_loop = True
        t2_dl.loop_idx = 10
        t2_dl.phase = "RECOVER_REV"
        t2_dl.rev_origin = (26.0, 22.0)
        t2_dl.rev_start_t = 50.0
        t2_dl.rev_steer = 0.85
        t2_dl.rev_return_phase = "PATROL_RING"
        # 后方全封死
        for dy_b in (-2.0, 0.0, 2.0):
            t2_dl.tracks.append(_PatrolTrack(track_id=90 + int(dy_b + 5), x=23.2, y=22.0 + dy_b, seen_frames=5, near_hits=5, min_dist_m=2.8, last_seen_t=51.0))
        ch_dl = VLAChassis()
        m_dl = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=26.0, pos_y=22.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=51.1, time_limit=120.0, sub_scene_name="pk"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t2_dl._step_patrol_body(m_dl, {}, {}, ch_dl, 26.0, 22.0, 0.0, 0.0, 0.067, 51.1)
        self.assertEqual(t2_dl.phase, "PATROL_RING")
        self.assertGreater(t2_dl.loop_idx, 10, "Zero-move rear guard abort must advance loop_idx")
        self.assertGreater(t2_dl.static_block_cooldown_until, 51.1)

        # 6) B-06(0.96,33px) 与 B-08(0.90,37px×3) 冲突禁止提前封口并触发复核追车 + 4.7m 邻车不空烧追车腿
        t2_cf = ParkingViolationTask(sd2, vis)
        t2_cf._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_cf.tracks.append(_PatrolTrack(track_id=12, x=33.9, y=32.3, seen_frames=8, near_hits=6, min_dist_m=5.5, last_seen_t=65.0))
        t2_cf._ingest_plate_hits([
            PlateReadHit(63.9, (33.9, 32.3), "B-06", 0.96, 33, 34.9, 38.0, "vehicle", "red"),
            PlateReadHit(64.8, (33.9, 32.2), "B-08", 0.90, 37, 33.6, 38.0, "vehicle", "red"),
            PlateReadHit(65.1, (33.9, 32.2), "B-08", 0.90, 37, 33.0, 37.9, "vehicle", "red"),
            PlateReadHit(65.4, (33.9, 32.2), "B-08", 0.89, 36, 32.4, 37.8, "vehicle", "red"),
        ])
        self.assertTrue(t2_cf.tracks[0].has_sticker_conflict(), "B-06(0.96) vs B-08(0.90/37px) must flag conflict")
        self.assertFalse(t2_cf.tracks[0].is_ocr_settled(), "Conflicting plate must NOT settle OCR early")
        self.assertTrue(t2_cf._pick_next_chase(26.0, 32.0, 0.0), "Conflicting car must schedule close-up verification chase")
        self.assertTrue(t2_cf.chase_verify_mode)
        # 进入 CHASE_CAR 首帧不得立刻判 chase_done 跳过复核
        t2_cf.phase = "CHASE_CAR"
        t2_cf.leg_start_t = 66.0
        ch_cf = VLAChassis()
        m_cf = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=26.0, pos_y=32.0, ori_z=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.5, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=66.2, time_limit=120.0, sub_scene_name="pk"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t2_cf._step_patrol_body(m_cf, {}, {}, ch_cf, 26.0, 32.0, 0.0, 0.5, 0.067, 66.2)
        self.assertEqual(t2_cf.phase, "CHASE_CAR", "Verification chase must not abort on frame 1 before close-up read")
        # 近景特写读清 B-06(0.99, 62px) 后翻盘且冲突解除
        t2_cf._ingest_plate_hits([PlateReadHit(70.0, (33.9, 32.3), "B-06", 0.99, 62, 30.0, 32.3, "vehicle", "red")])
        self.assertFalse(t2_cf.tracks[0].has_sticker_conflict())
        self.assertEqual(t2_cf._build_final_submission().parking_result.violating_sticker_ids, ["B-06"])

        # 邻车相距 4.67m (已确认 #3 vs 未确认 tid=24) 时 CHASE_CAR 不得 66ms 空烧追车腿
        t2_nb = ParkingViolationTask(sd2, vis)
        t2_nb._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_nb._ingest_plate_hits([PlateReadHit(50.0, (14.4, 20.7), "B-06", 0.99, 59, 11.5, 20.7, "vehicle", "red")])
        t2_nb.tracks.append(_PatrolTrack(track_id=24, x=19.0, y=19.9, seen_frames=6, near_hits=5, min_dist_m=6.0, last_seen_t=70.0))
        self.assertTrue(t2_nb._pick_next_chase(16.0, 12.0, 1.0))
        self.assertEqual(t2_nb.chase_total, 1)
        t2_nb.phase = "CHASE_CAR"
        t2_nb.leg_start_t = 72.0
        ch_nb = VLAChassis()
        m_nb = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=16.0, pos_y=12.0, ori_z=-57.0),
            main_vehicle=types.SimpleNamespace(speed=0.8, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=72.1, time_limit=120.0, sub_scene_name="pk"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t2_nb._step_patrol_body(m_nb, {}, {}, ch_nb, 16.0, 12.0, 1.0, 0.8, 0.067, 72.1)
        self.assertEqual(t2_nb.chase_total, 1, "Confirmed neighbor 4.67m away must not prematurely burn chase leg")
        self.assertEqual(t2_nb.phase, "CHASE_CAR")

    def test_retest2_static_false_moving_coflow_rearguard_and_chase_circling(self):
        """回归复测二全部根因：静车0误判TRACK_MOVING、CW/CCW顺流自适应选环+入口错峰、车头贴障允许倒出+严禁虚增里程假完圈、追车防画圆。"""
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_sign=lambda: None,
            submit_sign=lambda *a, **kw: False,
        )

        # 1) 静车远距抖动、慢漂移及邻车 4.8m 共存绝不误判 TRACK_MOVING，也不互相吞并
        t2_st = ParkingViolationTask(sd2, vis)
        # 远距 20m 静车来回深度抖动 ±1.4m
        far_pts = [(38.0, 14.0), (39.4, 14.3), (38.1, 13.9), (39.5, 14.2), (38.3, 14.0)]
        for k, (fx, fy) in enumerate(far_pts):
            tk = 10.0 + k * 0.25
            t2_st._ingest_snapshot(
                PatrolSnapshot(tk, 18.0, 14.0, 0.0, [PatrolItem("0", "vehicle", 0.9, (fx, fy), "red", dist_m=20.0)]),
                18.0, 14.0, 0.0, now_t=tk,
            )
            self.assertFalse(t2_st.tracks[0].is_moving(), f"Far static jitter must never trigger TRACK_MOVING at k={k}")
        # 中距静车在 4s 内随接近慢漂 1.8m（类似 ZC03_r2 tid=6），应锁静锚且不误报动车，且 4.8m 外邻车独立建轨不吞并
        t3_st = FunctionZoneTask(sd3, vis)
        for k in range(12):
            tk = 15.0 + k * 0.35
            sx = 17.5 - 0.15 * k
            sy = 11.1 + 0.05 * k
            t3_st._ingest_snapshot(
                PatrolSnapshot(tk, 12.0, 1.0 + 0.5 * k, math.pi / 2, [PatrolItem("0", "vehicle", 0.9, (sx, sy), "orange", dist_m=max(6.0, 14.0 - 0.6 * k))]),
                12.0, 1.0 + 0.5 * k, math.pi / 2, now_t=tk,
            )
            self.assertFalse(t3_st.tracks[0].is_moving(), f"Slow monocular drift static car must stay static at k={k}")
        self.assertTrue(t3_st.tracks[0].static_anchor)
        t3_st._ingest_snapshot(
            PatrolSnapshot(20.0, 12.0, 7.0, math.pi / 2, [PatrolItem("0", "vehicle", 0.9, (11.5, 11.5), "gray", dist_m=4.6)]),
            12.0, 7.0, math.pi / 2, now_t=20.0,
        )
        self.assertEqual(len(t3_st.tracks), 2, "Static anchor must NOT swallow neighbor vehicle 4.8m away")

        # 2) READ_RULES 同步探测动态车流 -> 顺时针选 CW、逆时针选 CCW、静场维持默认、停车区入环前自动顺流翻转
        t3_cw = FunctionZoneTask(sd3, vis)
        for k in range(4):
            tk = 3.0 + k * 0.30
            sy = 6.0 - 5.5 * (k * 0.30)  # x=24.8 向南 (-Y) = 顺时针 CW
            t3_cw._ingest_snapshot(
                PatrolSnapshot(tk, 34.6, -4.05, math.pi, [PatrolItem("0", "vehicle", 0.92, (24.8, sy), "gray", dist_m=10.5)]),
                34.6, -4.05, math.pi, now_t=tk,
            )
        self.assertEqual(t3_cw._detected_flow_dir(), "CW")
        t3_cw._start_zone_patrol(30.4, -4.05, math.pi, now_t=8.5)
        self.assertEqual(t3_cw.loop_dir, "CW", "CW traffic observed during READ_RULES must initialize CW co-flow loop")

        t3_ccw = FunctionZoneTask(sd3, vis)
        for k in range(4):
            tk = 3.0 + k * 0.30
            sy = -6.0 + 5.5 * (k * 0.30)  # x=24.8 向北 (+Y) = 逆时针 CCW
            t3_ccw._ingest_snapshot(
                PatrolSnapshot(tk, 34.6, -4.05, math.pi, [PatrolItem("0", "vehicle", 0.92, (24.8, sy), "gray", dist_m=10.5)]),
                34.6, -4.05, math.pi, now_t=tk,
            )
        self.assertEqual(t3_ccw._detected_flow_dir(), "CCW")
        t3_ccw._start_zone_patrol(30.4, -4.05, math.pi, now_t=8.5)
        self.assertEqual(t3_ccw.loop_dir, "CCW", "CCW traffic must initialize CCW co-flow loop")

        # 双向对开车流投票均衡时不乱翻
        t3_bi = FunctionZoneTask(sd3, vis)
        t3_bi.flow_votes_cw = 18.0
        t3_bi.flow_votes_ccw = 16.0
        self.assertIsNone(t3_bi._detected_flow_dir())

        # 停车区初始 CCW，入环前观察到顺时针 SUV 自动翻转为 CW
        t2_fl = ParkingViolationTask(sd2, vis)
        t2_fl._init_orbit_ring(10.0, 12.0, 0.0, preferred_dir="CCW")
        t2_fl.entered_loop = False
        for k in range(4):
            tk = 5.0 + k * 0.30
            sx = 30.0 - 5.2 * (k * 0.30)  # 南侧 y=12 向西 (-X) 绕 (26,22) 为顺时针 CW
            t2_fl._ingest_snapshot(
                PatrolSnapshot(tk, 12.0, 14.0, 0.0, [PatrolItem("0", "vehicle", 0.92, (sx, 12.0), "gray", dist_m=12.0)]),
                12.0, 14.0, 0.0, now_t=tk,
            )
        t2_fl._maybe_flip_loop_coflow(12.0, 14.0, 0.0)
        self.assertEqual(t2_fl.loop_dir, "CW", "Early CW traffic must flip parking loop from CCW to CW")

        # 3) 入口错峰礼让：自车位于入口走廊外安全可停，前方高速车即将横穿入口 -> 暂停礼让
        t3_eg = FunctionZoneTask(sd3, vis)
        t3_eg._start_zone_patrol(30.4, -4.05, math.pi, now_t=8.5)
        t3_eg.entered_loop = False
        for k in range(4):
            tk = 8.6 + k * 0.25
            sy = 3.0 - 5.5 * (k * 0.25)  # x=25.0 处高速横穿自车前方 5m 处 (自车在 x=30.4 走廊外)
            t3_eg._ingest_snapshot(
                PatrolSnapshot(tk, 30.4, -4.05, math.pi, [PatrolItem("0", "vehicle", 0.92, (25.0, sy), "gray", dist_m=7.5)]),
                30.4, -4.05, math.pi, now_t=tk,
            )
        ch_eg = VLAChassis()
        m_eg = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=30.4, pos_y=-4.05, ori_z=180.0),
            main_vehicle=types.SimpleNamespace(speed=0.1, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=9.4, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        vc_eg, _ = t3_eg._step_patrol_body(m_eg, {}, {}, ch_eg, 30.4, -4.05, math.pi, 0.1, 0.067, 9.4)
        self.assertEqual(vc_eg.throttle, 0.0, "Entry phase gating must yield while fast SUV sweeps across gate")
        self.assertIsNotNone(t3_eg.entry_gate_wait_start_t)

        # 4) 车头贴障碍时允许安全倒出（不再被车头盘自拦导致 25 轮死锁）+ 零位移中止绝不虚增 loop_travel_m
        t3_rv = FunctionZoneTask(sd3, vis)
        t3_rv._init_orbit_ring(19.8, 9.2, math.radians(-132.6))
        # 正前贴脸静态车 C-04 (距车头约 1.1m)，车后完全空旷
        arc_open = t3_rv._reverse_arc_clearance(
            19.8, 9.2, math.radians(-132.6), 0.0, 1.2,
            static_cars=[(17.4, 7.0, 2.1)], moving_cars=[], bounds_rect=t3_rv.bounds_rect,
        )
        self.assertGreaterEqual(arc_open, 0.20, f"Backing away from front obstacle with open rear must be allowed, got {arc_open:.2f}")

        t3_nl = FunctionZoneTask(sd3, vis)
        t3_nl._init_orbit_ring(13.5, -4.0, math.pi / 2)
        t3_nl.entered_loop = True
        t3_nl.loop_idx = 5
        t3_nl.loop_travel_m = 12.0
        t3_nl.phase = "RECOVER_REV"
        t3_nl.rev_origin = (13.5, -4.0)
        t3_nl.rev_start_t = 30.0
        t3_nl.rev_steer = 0.0
        t3_nl.rev_return_phase = "PATROL_RING"
        t3_nl.rev_abort_streak = 1
        # 后方全封死强制触发零位移 REAR_GUARD 中止
        for dx_b in (-2.0, 0.0, 2.0):
            t3_nl.tracks.append(_PatrolTrack(track_id=50 + int(dx_b + 5), x=13.5 + dx_b, y=-6.8, seen_frames=5, near_hits=5, min_dist_m=2.8, last_seen_t=31.0))
        ch_nl = VLAChassis()
        m_nl = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=13.5, pos_y=-4.0, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=31.1, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_nl._step_patrol_body(m_nl, {}, {}, ch_nl, 13.5, -4.0, math.pi / 2, 0.0, 0.067, 31.1)
        self.assertEqual(t3_nl.phase, "PATROL_RING")
        self.assertAlmostEqual(t3_nl.loop_travel_m, 12.0, places=3, msg="Zero-move REAR_GUARD must NEVER inflate loop_travel_m")
        self.assertIsNotNone(t3_nl.bypass_goal_xy, "2nd consecutive rear-guard abort must set open-center bypass goal")

        # 5) 跨场追车满舵画圆 5.5s 无逼近 -> 触发三点倒车脱出且保留 chase_track，不白绕 14s
        t3_cc = FunctionZoneTask(sd3, vis)
        t3_cc._init_orbit_ring(11.3, -9.9, 0.4)
        tr_cc = _PatrolTrack(track_id=23, x=-19.0, y=4.7, seen_frames=6, near_hits=4, min_dist_m=7.0, last_seen_t=68.0)
        t3_cc.tracks.append(tr_cc)
        t3_cc.chase_track = tr_cc
        t3_cc.chase_goal = (-14.4, 2.3)
        t3_cc.chase_init_dist = 28.5
        t3_cc.chase_best_dist = 28.5
        t3_cc.leg_start_t = 68.0
        t3_cc.chase_progress_t = 68.0
        t3_cc.phase = "CHASE_CAR"
        ch_cc = VLAChassis()
        ch_cc.steer = 0.95
        m_cc = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=15.0, pos_y=-6.5, ori_z=-15.0),
            main_vehicle=types.SimpleNamespace(speed=0.8, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=74.0, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_cc._step_patrol_body(m_cc, {}, {}, ch_cc, 15.0, -6.5, math.radians(15.0), 0.8, 0.067, 74.0)
        self.assertEqual(t3_cc.phase, "RECOVER_REV", "5.5s full-lock circling without progress must trigger 3-point RECOVER_REV")
        self.assertIs(t3_cc.chase_track, tr_cc, "Anti-circle reverse must preserve chase_track")

    def test_retest3_rear_chaser_evasion_cam3_priority_oob_recovery_and_far_static_filter(self):
        """回归人工 12 局复测全部根因：动态场景 cam3 50%提频、后方快车不横穿中线闭环侧让、顶推禁倒车+全量冷却、出界双向恢复、远距急转静车零误翻。"""
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")

        # 1) submit_patrol 在 rear_priority=False 时 1/3 轮询 cam3，True 时提升至 1/2 轮询 cam3
        import threading
        dummy_w = object.__new__(AsyncVisionWorker)
        dummy_w._lock = threading.Lock()
        dummy_w._det_event = threading.Event()
        dummy_w.ready = True
        dummy_w.det_busy = False
        dummy_w._rr_idx = 0
        dummy_w._pending_det = None
        dummy_img = np.zeros((16, 16, 3), dtype=np.uint8)
        cams = {c: dummy_img for c in ("0", "1", "2", "3")}
        picks_norm, picks_prio = [], []
        for _ in range(6):
            dummy_w.det_busy = False
            self.assertTrue(dummy_w.submit_patrol(cams, {}, 0.0, 0.0, 0.0, rear_priority=False))
            picks_norm.append(sorted(dummy_w._pending_det[1].keys()))
        self.assertEqual(sum("3" in p for p in picks_norm), 2, f"Static schedule must poll cam3 1/3: {picks_norm}")
        dummy_w._rr_idx = 0
        for _ in range(8):
            dummy_w.det_busy = False
            self.assertTrue(dummy_w.submit_patrol(cams, {}, 0.0, 0.0, 0.0, rear_priority=True))
            picks_prio.append(sorted(dummy_w._pending_det[1].keys()))
        self.assertEqual(sum("3" in p for p in picks_prio), 4, f"Dynamic schedule must poll cam3 1/2: {picks_prio}")

        # 2) 后方 5.8 m/s 同向追近 SUV 闭环仿真：自车位于对方中线右侧 1.0 m，必须向右内侧切离（绝不左打横穿中线、绝不刹停），全程 min_d >= 3.2 m
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_sign=lambda: None,
            submit_sign=lambda *a, **kw: False,
        )
        fz_bounds = FunctionZoneTask(sd3, vis).bounds_rect
        ch = VLAChassis()
        ch.scene_thr_scale = 0.56
        ch.break_calibrated = True
        ch.calib_break_thr = 0.0063
        ch.broke_static = True
        ch.throttle = 0.0050
        ex, ey, eyaw, ev = -15.5, -5.0, math.pi / 2.0, 2.0
        sx, sy, svy = -16.5, -18.5, 5.8
        min_d = 99.0
        max_west_x = ex
        for step_i in range(65):  # 4.35 s @ 15 Hz
            dt_s = 0.067
            t_cur = 36.0 + step_i * dt_s
            m = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=ex, pos_y=ey, ori_z=-math.degrees(eyaw)),
                main_vehicle=types.SimpleNamespace(speed=ev, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_cur, time_limit=120.0, sub_scene_name="fz"),
            )
            ch.update_kinematics(m)
            vc, info = ch.follow_rollout(
                m, ex, ey, eyaw, ev, dt_s,
                goal_xy=(-13.5, ey + 6.0), goal_yaw=math.pi / 2.0,
                avoid_rects=[], static_cars=[],
                moving_cars=[(sx, sy, 0.0, svy, 2.15)],
                v_max=2.65,
                bounds_rect=fz_bounds,
            )
            if info.get("rear_threat"):
                self.assertLessEqual(vc.brake, 0.006, f"Rear chaser must NOT trigger brake-check at step {step_i}: brk={vc.brake}")
                self.assertGreaterEqual(ev, 1.85, f"Ego must maintain speed while clearing rear chaser at step {step_i}: v={ev:.2f}")
                self.assertFalse(info["static_blocked"], "Rear chaser must NEVER mark static_blocked")
            # 简明前向阿克曼步进
            kappa = -math.tan(vc.steering * 0.704) / 2.85
            a_sim = vc.throttle * 310.0 - 0.25 - 0.08 * ev - vc.brake * 40.0
            ev = max(0.0, min(3.5, ev + a_sim * dt_s))
            eyaw = wrap_pi(eyaw + ev * kappa * dt_s)
            ex += ev * math.cos(eyaw) * dt_s
            ey += ev * math.sin(eyaw) * dt_s
            sy += svy * dt_s
            min_d = min(min_d, math.hypot(ex - sx, ey - sy))
            max_west_x = min(max_west_x, ex)
        self.assertGreaterEqual(min_d, 3.20, f"Closed-loop rear-overtake must stay collision-free, min_d={min_d:.2f}m")
        self.assertGreater(max_west_x, -16.1, f"Ego must evade RIGHT/inward, not cross LEFT across SUV lane: min_x={max_west_x:.2f}")

        # 3) 被外部顶推 (pos_speed - abs_v >= 1.2) 时：RECOVER_REV 立刻退出回前进，且 REAR_GUARD 即使 moved>=0.35 也必须给足 1.5s 冷却
        t3_push = FunctionZoneTask(sd3, vis)
        t3_push._init_orbit_ring(-15.5, 5.0, math.pi / 2)
        t3_push.entered_loop = True
        t3_push.phase = "RECOVER_REV"
        t3_push.rev_origin = (-15.5, 4.4)
        t3_push.rev_start_t = 41.0
        t3_push.rev_steer = 0.85
        t3_push.rev_return_phase = "PATROL_RING"
        ch_p = VLAChassis()
        ch_p.pos_speed = 5.4
        m_p = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-15.5, pos_y=5.0, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=0.4, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=41.5, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_push._step_patrol_body(m_p, {}, {}, ch_p, -15.5, 5.0, math.pi / 2, 0.4, 0.067, 41.5)
        self.assertEqual(t3_push.phase, "PATROL_RING", "Being pushed must immediately abort RECOVER_REV")
        self.assertGreaterEqual(t3_push.static_block_cooldown_until, 43.0)

        # REAR_GUARD moved=0.60m >= 0.35m 仍须设置 >=1.5s 冷却防抽搐
        t3_rg = FunctionZoneTask(sd3, vis)
        t3_rg._init_orbit_ring(0.0, 0.0, math.pi / 2)
        t3_rg.entered_loop = True
        t3_rg.phase = "RECOVER_REV"
        t3_rg.rev_origin = (0.0, 0.6)
        t3_rg.rev_start_t = 50.0
        t3_rg.rev_steer = 0.0
        t3_rg.rev_return_phase = "PATROL_RING"
        t3_rg.tracks.append(_PatrolTrack(track_id=88, x=0.0, y=-2.0, seen_frames=5, near_hits=5, min_dist_m=2.0, last_seen_t=50.5))
        ch_rg = VLAChassis()
        ch_rg.pos_speed = 0.3
        m_rg = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=0.0, pos_y=0.0, ori_z=-90.0),
            main_vehicle=types.SimpleNamespace(speed=-0.2, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=50.5, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_rg._step_patrol_body(m_rg, {}, {}, ch_rg, 0.0, 0.0, math.pi / 2, -0.2, 0.067, 50.5)
        self.assertEqual(t3_rg.phase, "PATROL_RING")
        self.assertGreaterEqual(t3_rg.static_block_cooldown_until, 51.9, "REAR_GUARD must enforce >=1.5s cooldown even when moved>=0.35m")

        # 4) 被顶出功能区北界外 (y=28.1 > 25.0) 时，无论车头朝外倒回还是车头朝内开回，均不再被边界死锁
        t3_oob = FunctionZoneTask(sd3, vis)
        t3_oob._init_orbit_ring(-13.5, 13.5, math.pi / 2)
        t3_oob.entered_loop = True
        # 4a) 车头朝西北出界 (yaw=110°)，车尾朝区内 -> _reverse_arc_clearance 放行倒回且 RECOVER_REV 不误触发 REAR_GUARD
        oob_arc = t3_oob._reverse_arc_clearance(
            -16.6, 28.1, math.radians(110.0), 0.0, 1.2,
            static_cars=[], moving_cars=[], bounds_rect=t3_oob.bounds_rect,
        )
        self.assertGreaterEqual(oob_arc, 0.20, f"Out-of-bounds inward reverse must be allowed, got {oob_arc:.2f}")
        t3_oob.phase = "RECOVER_REV"
        t3_oob.rev_origin = (-16.6, 28.1)
        t3_oob.rev_start_t = 60.0
        t3_oob.rev_steer = 0.0
        t3_oob.rev_return_phase = "PATROL_RING"
        ch_oob = VLAChassis()
        ch_oob.pos_speed = 0.1
        m_oob = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-16.6, pos_y=28.1, ori_z=-110.0),
            main_vehicle=types.SimpleNamespace(speed=-0.1, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=61.0, time_limit=120.0, sub_scene_name="fz"),
            obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        t3_oob._step_patrol_body(m_oob, {}, {}, ch_oob, -16.6, 28.1, math.radians(110.0), -0.1, 0.067, 61.0)
        self.assertEqual(t3_oob.phase, "RECOVER_REV", "Inward reverse from outside zone must NOT be killed by REAR_GUARD")
        # 4b) 车头朝南 (yaw=-70°) 在界外 -> follow_rollout 必须给出可行内回前向弧而非 static_blocked
        ch_oob_f = VLAChassis()
        m_oob_f = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-16.6, pos_y=28.1, ori_z=70.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=62.0, time_limit=120.0, sub_scene_name="fz"),
        )
        _, info_oob_f = ch_oob_f.follow_rollout(
            m_oob_f, -16.6, 28.1, math.radians(-70.0), 0.0, 0.067,
            goal_xy=(-13.5, 13.5), goal_yaw=None,
            avoid_rects=[], static_cars=[], moving_cars=[],
            v_max=2.5, bounds_rect=t3_oob.bounds_rect,
        )
        self.assertFalse(info_oob_f["static_blocked"], "Out-of-bounds ego facing back into zone must drive inward, not deadlock")

        # 5) 远距 20.3 m 静态车急转投影漂移 3.7 m / 4 帧（EP1 tid=7）绝不误判移动也不触发误翻环，同时真实 READ_RULES 入口快车仍稳锁 CW
        t2_far = ParkingViolationTask(sd2, vis)
        t2_far._init_orbit_ring(13.0, 8.5, math.radians(35.0), preferred_dir="CCW")
        for k in range(4):
            tk = 12.0 + k * 0.42
            t2_far._ingest_snapshot(
                PatrolSnapshot(tk, 13.0 + k * 1.1, 8.5 + k * 0.5, math.radians(35.0 - 6.0 * k), [
                    PatrolItem("0", "vehicle", 0.9, (19.7 + k * 1.15, 28.1 + k * 0.60), "unknown", dist_m=20.3)
                ]),
                13.0 + k * 1.1, 8.5 + k * 0.5, math.radians(35.0 - 6.0 * k), now_t=tk,
            )
        self.assertFalse(t2_far.tracks[0].is_moving(), "4-frame 20.3m yaw-lag drift must NOT trigger TRACK_MOVING")
        self.assertEqual(t2_far.flow_votes_cw, 0.0, "Far >17.5m drift must NOT accumulate CW flow votes")

        t3_rr_flow = FunctionZoneTask(sd3, vis)
        for k in range(7):
            tk = 0.5 + k * 0.35
            sy = 14.0 - 5.2 * (k * 0.35)
            d_k = math.hypot(25.2 - 34.6, sy - (-4.05))
            t3_rr_flow._ingest_snapshot(
                PatrolSnapshot(tk, 34.6, -4.05, math.pi, [
                    PatrolItem("0", "vehicle", 0.92, (25.2, sy), "gray", dist_m=d_k)
                ]),
                34.6, -4.05, math.pi, now_t=tk,
            )
        self.assertEqual(t3_rr_flow._detected_flow_dir(), "CW", "Real READ_RULES CW SUV approaching from 20m->11m must still detect CW")

    def test_retest4_moving_latch_steady_far_flow_rear_ttc_and_ocr_single_hit(self):
        """回归复测三根因：移动车多相机跳变/过弯不断闩且拒吸邻车贴纸、稳态开局 20.4m 早翻环恢复、同速跟车不惊逃左冲、单帧弱/疑号拒锁与复核。"""
        _, sd2 = _load_dump_static("停车区违规检测任务")
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_sign=lambda: None,
            submit_sign=lambda *a, **kw: False,
        )

        # 1) 5.8m/s 移动 SUV 在多相机 ±1.7m 接地点跳变 + 90° 过弯期间严禁熄火，且拒吸邻近停放车 B-05 贴纸，停稳 1.8s 后再解闩
        t3_lt = FunctionZoneTask(sd3, vis)
        for k in range(4):
            tk = 36.5 + k * 0.25
            sy = -18.0 + 5.8 * (k * 0.25)
            t3_lt._ingest_snapshot(
                PatrolSnapshot(tk, -14.2, -7.0 + 0.4 * k, math.radians(105.0), [
                    PatrolItem("3", "vehicle", 0.90, (-16.2, sy), "gray", dist_m=max(4.0, -7.0 - sy))
                ]),
                -14.2, -7.0 + 0.4 * k, math.radians(105.0), now_t=tk,
            )
        tr_suv = t3_lt.tracks[0]
        self.assertTrue(tr_suv.moving_latched and tr_suv.is_moving(), "5.8m/s SUV must latch moving within 4 frames")
        # 模拟 cam3 <-> cam1 交替 ±1.7m 跳变 + 拐入北边 90° 弧线
        cur_x, cur_y = -16.2, -13.6
        for k in range(12):
            tk = 37.5 + k * 0.22
            if k < 6:
                cur_y += 5.8 * 0.22
            else:
                cur_x += 5.8 * 0.22
            cam_jump = 1.7 if (k % 2 == 0) else -1.7
            cam_id = "1" if (k % 2 == 0) else "3"
            t3_lt._ingest_snapshot(
                PatrolSnapshot(tk, -14.2, -5.0 + 0.3 * k, math.radians(95.0), [
                    PatrolItem(cam_id, "vehicle", 0.88, (cur_x, cur_y + cam_jump), "gray", dist_m=6.0)
                ]),
                -14.2, -5.0 + 0.3 * k, math.radians(95.0), now_t=tk,
            )
            self.assertTrue(tr_suv.is_moving(), f"Latched SUV must NOT flicker off at multi-cam handoff k={k}")
        # 邻近停放红车 B-05 贴纸绝不能污染已闩锁移动轨
        t3_lt._ingest_plate_hits([PlateReadHit(40.3, (tr_suv.x + 0.5, tr_suv.y), "B-05", 0.95, 57, -14.0, 0.0, "vehicle", "red")])
        self.assertTrue(tr_suv.is_moving(), "Latched moving track must ignore nearby parked plate hit")
        self.assertEqual(len(tr_suv.id_votes), 0)
        # 真正原地停稳 >=1.6s 后平滑解闩
        stop_x, stop_y = tr_suv.x, tr_suv.y
        for k in range(10):
            tk = 40.6 + k * 0.22
            t3_lt._ingest_snapshot(
                PatrolSnapshot(tk, -14.0, 0.0, math.radians(90.0), [
                    PatrolItem("0", "vehicle", 0.90, (stop_x, stop_y), "gray", dist_m=8.0)
                ]),
                -14.0, 0.0, math.radians(90.0), now_t=tk,
            )
        self.assertFalse(tr_suv.moving_latched, "Truly stationary track for >1.6s should unlatch")

        # 2) 稳态开局 20.4m 顺时针 SUV (停车区三 t=1.5~1.8s) 4 帧即识动并在 entered=False 完成早翻环；急转 2 帧静态跳变不误报
        t2_early = ParkingViolationTask(sd2, vis)
        t2_early._init_orbit_ring(-0.15, 0.0, 0.0, preferred_dir="CCW")
        for k in range(6):
            tk = 0.25 + k * 0.38
            sy = 17.0 + 3.6 * (k * 0.38)
            d_k = math.hypot(11.1 - (-0.15), sy)
            t2_early._ingest_snapshot(
                PatrolSnapshot(tk, -0.15, 0.0, 0.0, [
                    PatrolItem("0", "vehicle", 0.90, (11.1, sy), "gray", dist_m=d_k)
                ]),
                -0.15, 0.0, 0.0, now_t=tk,
            )
            if k == 3:
                self.assertTrue(t2_early.tracks[0].is_moving(), "Steady-ego 20.4m real CW SUV at spawn must trigger TRACK_MOVING by frame 4")
        t2_early._maybe_flip_loop_coflow(-0.15, 0.0, 0.0)
        self.assertEqual(t2_early.loop_dir, "CW", "Spawn-time 20.4m CW SUV must trigger pre-entry COFLOW_FLIP")

        # 静态急转 2 帧跳变 1.8m (L42358) 与原地长寿静车来回微漂均不触发 TRACK_MOVING
        t3_turn = FunctionZoneTask(sd3, vis)
        t3_turn._ingest_snapshot(
            PatrolSnapshot(83.06, 9.75, -16.03, math.radians(-86.3), [
                PatrolItem("1", "tricycle", 0.88, (18.3, -4.4), "yellow", dist_m=14.3)
            ]),
            9.75, -16.03, math.radians(-86.3), now_t=83.06,
        )
        t3_turn._ingest_snapshot(
            PatrolSnapshot(83.53, 9.97, -16.41, math.radians(-79.6), [
                PatrolItem("1", "tricycle", 0.88, (18.9, -2.7), "yellow", dist_m=14.3)
            ]),
            9.97, -16.41, math.radians(-79.6), now_t=83.53,
        )
        self.assertFalse(t3_turn.tracks[0].is_moving(), "2-frame sharp-turn jump must NOT trigger TRACK_MOVING")

        # 3) 停车区北边同速跟车 (2.8m/s 在 7.5m 后，自车 2.1m/s) 不误触 rear_threat 左冲出界，继续右转进弯；真快车 (5.6m/s) 仍激活 rear_threat
        t2_nr = ParkingViolationTask(sd2, vis)
        ch_nr = VLAChassis()
        m_nr = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=28.9, pos_y=37.6, ori_z=-5.0),
            main_vehicle=types.SimpleNamespace(speed=2.10, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=73.5, time_limit=120.0, sub_scene_name="ip3"),
        )
        ch_nr.update_kinematics(m_nr)
        vc_same, info_same = ch_nr.follow_rollout(
            m_nr, 28.9, 37.6, math.radians(5.0), 2.10, 0.067,
            goal_xy=(33.5, 35.2), goal_yaw=math.radians(-35.0),
            avoid_rects=[], static_cars=[],
            moving_cars=[(21.4, 37.1, 2.8, 0.0, 2.2)],
            v_max=2.7, bounds_rect=None, zone_rect=t2_nr.target_rect,
        )
        self.assertFalse(info_same["rear_threat"], "2.8m/s same-speed follower 7.5m behind must NOT trigger rear_threat panic")
        self.assertGreater(vc_same.steering, 0.0, "Ego must keep turning right into NE corner instead of swerving left out of zone")

        ch_fast = VLAChassis()
        ch_fast.update_kinematics(m_nr)
        _, info_fast = ch_fast.follow_rollout(
            m_nr, 28.9, 37.6, math.radians(5.0), 1.80, 0.067,
            goal_xy=(33.5, 37.6), goal_yaw=0.0,
            avoid_rects=[], static_cars=[],
            moving_cars=[(18.0, 37.4, 5.6, 0.0, 2.2)],
            v_max=2.7, bounds_rect=None, zone_rect=t2_nr.target_rect,
        )
        self.assertTrue(info_fast["rear_threat"], "5.6m/s fast rear chaser must trigger rear_threat")

        # 4) OCR 单帧门限与复核：B-92 (0.82/45) 拒锁；B-08 (0.90/61) 必入 verify=True 复核；高置信 0.96/61 无需浪费复核
        self.assertFalse(_is_sticker_confirmed(1, 0.82, 45), "Single weak hit 0.82/45 (B-92) must NOT lock")
        t2_oc = ParkingViolationTask(sd2, vis)
        t2_oc._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_oc._ingest_plate_hits([PlateReadHit(25.0, (38.5, 14.2), "B-08", 0.90, 61, 32.0, 17.8, "vehicle", "red")])
        self.assertTrue(t2_oc._pick_next_chase(32.0, 17.8, 0.0), "Single-hit 0.90/61 must be queued for verify=True chase")
        self.assertTrue(t2_oc.chase_verify_mode)
        t2_hi = ParkingViolationTask(sd2, vis)
        t2_hi._init_orbit_ring(-0.15, 0.0, 0.0)
        t2_hi._ingest_plate_hits([PlateReadHit(25.0, (38.5, 14.2), "B-05", 0.96, 61, 32.0, 17.8, "vehicle", "red")])
        self.assertFalse(t2_hi._pick_next_chase(32.0, 17.8, 0.0), "Clean single-hit 0.96/61 should not trigger extra verify chase")

    def test_retest5_barrier_reclass_reverse_side_escape_and_fast_patrol(self):
        """回归 15:27 实测录屏根因：红水马按物理顶高+外观从 vehicle 纠偏为 barrier 杜绝追水马不交卷、贴侧车倒车远离不 2cm 秒退、直道 14~15km/h 提速且过弯自动压速。"""
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_sign=lambda: None,
            submit_sign=lambda *a, **kw: False,
        )
        cam_stub = types.SimpleNamespace(
            position=types.SimpleNamespace(x=1.67, y=0.0, z=1.91),
            orientation=types.SimpleNamespace(ori_x=0.0, ori_y=0.0, ori_z=0.0),
            intrinsic_matrix=[123.17, 0.0, 320.0, 0.0, 123.17, 240.0, 0.0, 0.0, 1.0],
        )

        # 1) 单目针孔物理顶高 + 纯红无暗区：低矮纯红水马 (H_top≈0.90m) 必重判为 barrier，真实红车 (H_top≈1.65m 含车窗/轮胎暗区) 严禁误伤
        img = np.full((480, 640, 3), (200, 140, 120), dtype=np.uint8)
        # 合成纯红水马 (y1=272, y2=300 -> H_top = 1.91 * 28 / 60 = 0.89m)
        img[272:300, 260:312] = (20, 25, 220)
        self.assertTrue(is_road_barrier_box(img, (260, 272, 312, 300), cam_stub), "Low solid red barrier must be reclassified")
        # 合成真实红车 (y1=248, y2=320 -> H_top = 1.91 * 72 / 80 = 1.72m，且含深色车窗与车轮)
        img[248:320, 400:520] = (25, 30, 210)
        img[255:278, 420:500] = (45, 45, 45)
        img[300:320, 412:436] = (30, 30, 30)
        img[300:320, 484:508] = (30, 30, 30)
        self.assertFalse(is_road_barrier_box(img, (400, 248, 520, 320), cam_stub), "Real full-height red car must NOT be reclassified")

        # 真实探针截图回归（存在则实测）
        p_bar = ROOT / "logs" / "manual_probe" / "20261213_020754_sub-vla_ZoneComplianceCheck_03-1" / "t032006.jpg"
        if p_bar.exists():
            g = cv2.imread(str(p_bar))
            q3 = cv2.resize(g[240:480, 320:640], (640, 480))
            det_v = VLADetector()
            vboxes = [d for d in det_v.detect(q3) if d.cls_name == "vehicle" and classify_body_color(q3, (d.x1, d.y1, d.x2, d.y2)) == "red"]
            self.assertTrue(any(is_road_barrier_box(q3, (d.x1, d.y1, d.x2, d.y2), cam_stub) for d in vboxes), "Real probe red water barrier must be caught")

        # 确认水马后清除同位残留无牌轨且不触发追车
        t3_bar = FunctionZoneTask(sd3, vis)
        t3_bar._init_orbit_ring(34.6, -4.05, math.pi, preferred_dir="CW")
        for k in range(3):
            tk = 10.0 + k * 0.25
            t3_bar._ingest_snapshot(
                PatrolSnapshot(tk, 16.0, -4.0, math.radians(-90.0), [
                    PatrolItem("0", "vehicle", 0.72, (19.7, -6.5), "red", dist_m=4.5)
                ]),
                16.0, -4.0, math.radians(-90.0), now_t=tk,
            )
        for k in range(2):
            tk = 11.0 + k * 0.25
            t3_bar._ingest_snapshot(
                PatrolSnapshot(tk, 16.0, -4.0, math.radians(-90.0), [
                    PatrolItem("0", "barrier", 0.80, (19.5, -6.4), "red", dist_m=4.3)
                ]),
                16.0, -4.0, math.radians(-90.0), now_t=tk,
            )
        self.assertFalse(t3_bar._pick_next_chase(15.0, -3.5, math.radians(-90.0)), "Confirmed barrier must NOT trigger CHASE_CAR")
        t3_bar._prune_stale_tracks(12.0, ego_x=15.0, ego_y=-3.5)
        self.assertEqual(len(t3_bar.tracks), 0, "Lingering unplated vehicle track overlapping confirmed barrier must be pruned")

        # 2) 贴侧停放车 C-02 (18.0, 0.6, r=1.6) 倒车远离时允许脱困，正后方真有障仍硬拦
        t3_rev = FunctionZoneTask(sd3, vis)
        t3_rev._init_orbit_ring(34.6, -4.05, math.pi, preferred_dir="CW")
        clr_away = t3_rev._reverse_arc_clearance(
            15.40, 0.45, math.radians(-71.8), -0.84, 1.2,
            static_cars=[(18.0, 0.6, 1.6)], moving_cars=[], bounds_rect=t3_rev.bounds_rect,
        )
        self.assertGreaterEqual(clr_away, 0.20, "Reversing away from side-grazed car C-02 must NOT abort at 2cm")
        clr_hit_rear = t3_rev._reverse_arc_clearance(
            15.40, 0.45, math.radians(-71.8), -0.84, 1.2,
            static_cars=[(18.0, 0.6, 1.6), (14.4, 3.1, 1.6)], moving_cars=[], bounds_rect=t3_rev.bounds_rect,
        )
        self.assertLess(clr_hit_rear, 0.10, "Real static obstacle behind ego must still trigger rear guard")

        # 3) 直道巡检目标速提到 ~13.3 km/h (3.65/3.70 m/s) 且无制动阻滞，入弯时仍由曲率包络主动压速
        self.assertGreaterEqual(PATROL_V_ZONE, 3.65)
        self.assertGreaterEqual(PATROL_V_RING, 3.60)
        ch_sp = VLAChassis()
        ch_sp.broke_static = True
        ch_sp.break_calibrated = True
        ch_sp.scene_thr_scale = 0.56
        m_str = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=0.0, pos_y=-14.5, ori_z=180.0),
            main_vehicle=types.SimpleNamespace(speed=3.10, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=28.0, time_limit=120.0, sub_scene_name="zc3"),
        )
        ch_sp.update_kinematics(m_str)
        vc_str, _ = ch_sp.follow_rollout(
            m_str, 0.0, -14.5, math.pi, 3.10, 0.067,
            goal_xy=(-10.0, -14.5), goal_yaw=math.pi,
            avoid_rects=[], static_cars=[], moving_cars=[],
            v_max=PATROL_V_ZONE, bounds_rect=t3_rev.bounds_rect, zone_rect=t3_rev.target_rect,
        )
        self.assertGreater(vc_str.throttle, 0.0, "Straight at 3.1 m/s must keep accelerating toward 3.70 m/s")
        self.assertEqual(vc_str.brake, 0.0)
        # 90° 弯角高速进入必须自动松油制动压速，严防高速硬劈弯搓胎超限
        vc_turn, _ = ch_sp.follow_rollout(
            m_str, -11.0, -14.5, math.pi, 3.50, 0.067,
            goal_xy=(-14.5, -7.0), goal_yaw=math.radians(90.0),
            avoid_rects=[], static_cars=[], moving_cars=[],
            v_max=PATROL_V_ZONE, bounds_rect=t3_rev.bounds_rect, zone_rect=t3_rev.target_rect,
        )
        self.assertLessEqual(vc_turn.throttle, 0.005, "Approaching sharp 90-deg corner at 3.5 m/s must trim throttle / decelerate")

    def test_retest6_inward_rear_evasion_barrier_flicker_chase_bounds_and_vel_y(self):
        """回归 EP2~EP4 实测根因：已确认水马位置入轨前拦截无牌闪烁框、后追侧逃优先向内且限舵防失速、禁追区外鬼影、pose_gnss.vel_y 零延迟侧推与侧滑闭环。"""
        _, sd3 = _load_dump_static("功能区合规检测任务")
        vis = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=lambda *a, **kw: True, pop_sign=lambda: None,
            submit_sign=lambda *a, **kw: False,
        )

        # 1) 已确认红水马 (-12.5, 3.0) 位置后续若再出现无牌 vehicle/tricycle 误检，入轨前直接拦截不生成闪烁假车轨
        t3_bf = FunctionZoneTask(sd3, vis)
        t3_bf._init_orbit_ring(34.6, -4.05, math.pi, preferred_dir="CW")
        for k in range(2):
            t3_bf._ingest_snapshot(
                PatrolSnapshot(35.0 + 0.2 * k, -16.3, 1.0, math.pi / 2, [
                    PatrolItem("0", "barrier", 0.80, (-12.5, 3.0), "red", dist_m=4.5)
                ]),
                -16.3, 1.0, math.pi / 2, now_t=35.0 + 0.2 * k,
            )
        t3_bf._ingest_snapshot(
            PatrolSnapshot(35.6, -16.3, 1.5, math.pi / 2, [
                PatrolItem("0", "vehicle", 0.65, (-12.6, 3.1), "red", dist_m=4.3),
                PatrolItem("0", "tricycle", 0.60, (-12.4, 2.9), "red", dist_m=4.4),
            ]),
            -16.3, 1.5, math.pi / 2, now_t=35.6,
        )
        self.assertEqual(len(t3_bf.tracks), 0, "Confirmed barrier must block flickering unplated vehicle/tricycle tracks")

        # 2) EP2/EP3 西边闭环场景：6.1m/s SUV 从正后方 (-16.4,-10.8) 沿外道直追 + 右侧仅有真实 1.05m 水马 -> 必须向右(内场)躲让、限舵<=0.75不失速且 0 碰撞
        ch_ev = VLAChassis()
        ch_ev.broke_static = True
        ch_ev.break_calibrated = True
        ch_ev.scene_thr_scale = 0.56
        ex, ey, eyaw, ev = -16.3, 2.5, math.radians(88.0), 2.20
        sx, sy = -16.4, -10.8
        saw_rear, max_str_ev, min_v_ev, min_x_ev, min_d_ev = False, 0.0, 99.0, ex, 99.0
        for step_i in range(36):
            dt_s = 0.067
            m_ev = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=ex, pos_y=ey, ori_z=-math.degrees(eyaw), vel_y=0.0),
                main_vehicle=types.SimpleNamespace(speed=ev, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=38.7 + step_i * dt_s, time_limit=120.0, sub_scene_name="zc3"),
            )
            ch_ev.update_kinematics(m_ev)
            vc_ev, info_ev = ch_ev.follow_rollout(
                m_ev, ex, ey, eyaw, ev, dt_s,
                goal_xy=(-13.5, 11.0), goal_yaw=math.radians(90.0),
                avoid_rects=[], static_cars=[(-12.5, 3.0, 1.05)],
                moving_cars=[(sx, sy, 0.0, 6.1, 2.2)],
                v_max=PATROL_V_ZONE, bounds_rect=t3_bf.bounds_rect, zone_rect=t3_bf.target_rect,
            )
            if info_ev["rear_threat"]:
                saw_rear = True
                max_str_ev = max(max_str_ev, abs(vc_ev.steering))
            drag = 0.28 + 0.65 * (abs(vc_ev.steering) ** 2)
            a_sim = vc_ev.throttle * 310.0 - drag - 0.08 * ev - vc_ev.brake * 40.0
            ev = max(0.0, min(4.75, ev + a_sim * dt_s))
            eyaw = wrap_pi(eyaw + ev * (-(vc_ev.steering * 0.704) / 2.85) * dt_s)
            ex += ev * math.cos(eyaw) * dt_s
            ey += ev * math.sin(eyaw) * dt_s
            sy += 6.1 * dt_s
            min_v_ev = min(min_v_ev, ev)
            min_x_ev = min(min_x_ev, ex)
            min_d_ev = min(min_d_ev, math.hypot(ex - sx, ey - sy))
        self.assertTrue(saw_rear, "6.1m/s rear SUV must trigger rear_threat")
        self.assertGreater(ex, -14.5, f"Ego must evade RIGHT/inward into open plaza, end_x={ex:.2f}")
        self.assertGreater(min_x_ev, -16.6, f"Ego must NOT swerve outward toward West wall/SUV lane, min_x={min_x_ev:.2f}")
        self.assertLessEqual(max_str_ev, 0.75, f"Rear-threat steer must stay <=0.75 to avoid full-lock stall: {max_str_ev:.2f}")
        self.assertGreaterEqual(min_v_ev, 1.75, f"Ego must maintain speed while clearing rear chaser: min_v={min_v_ev:.2f}")
        self.assertGreaterEqual(min_d_ev, 3.20, f"Closed-loop EP2 rear-chaser evasion must stay collision-free: min_d={min_d_ev:.2f}m")

        # 3) EP3 区外鬼影 (24.1, 26.0) 严禁触发追车
        t3_oob = FunctionZoneTask(sd3, vis)
        t3_oob._init_orbit_ring(34.6, -4.05, math.pi, preferred_dir="CW")
        t3_oob._ingest_plate_hits([PlateReadHit(67.0, (24.1, 26.0), "C-06", 0.80, 26, 14.7, 4.4, "vehicle", "orange")])
        self.assertFalse(t3_oob._pick_next_chase(14.7, -0.8, math.radians(-89.0)), "Out-of-bounds ghost (24.1,26.0) must NOT trigger chase")

        # 4) pose_gnss.vel_y 零延迟识别侧撞顶推 + 侧滑时不计 still_sec + 过弯大侧滑主动压速
        ch_vy = VLAChassis()
        m_push = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=-17.5, pos_y=7.5, ori_z=-90.0, vel_y=1.15),
            main_vehicle=types.SimpleNamespace(speed=0.01, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=41.0, time_limit=120.0, sub_scene_name="zc3"),
        )
        ch_vy.update_kinematics(m_push)
        self.assertTrue(ch_vy.is_being_pushed(0.01), "Instantaneous |vel_y|=1.15 must detect side-push on frame 0")
        self.assertEqual(ch_vy.still_sec, 0.0, "Side-sliding vehicle must NOT accumulate still_sec for gear shift")

        # 过弯侧滑 |vel_y|=0.95 时目标油门/车速须低于无侧滑过弯
        ch_grip = VLAChassis()
        ch_slip = VLAChassis()
        for ch_x in (ch_grip, ch_slip):
            ch_x.broke_static = True
            ch_x.break_calibrated = True
            ch_x.scene_thr_scale = 0.56
            ch_x.steer = 0.45
        m_grip = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.0, pos_y=13.5, ori_z=25.0, vel_y=0.05),
            main_vehicle=types.SimpleNamespace(speed=2.30, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=49.0, time_limit=120.0, sub_scene_name="zc3"),
        )
        m_slip = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.0, pos_y=13.5, ori_z=25.0, vel_y=0.95),
            main_vehicle=types.SimpleNamespace(speed=2.30, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=49.0, time_limit=120.0, sub_scene_name="zc3"),
        )
        ch_grip.update_kinematics(m_grip)
        ch_slip.update_kinematics(m_slip)
        vc_grip, _ = ch_grip.follow_rollout(
            m_grip, 10.0, 13.5, math.radians(-25.0), 2.30, 0.067,
            goal_xy=(13.5, 8.0), goal_yaw=math.radians(-70.0),
            avoid_rects=[], static_cars=[], moving_cars=[],
            v_max=PATROL_V_ZONE, bounds_rect=t3_bf.bounds_rect, zone_rect=t3_bf.target_rect,
        )
        vc_slip, _ = ch_slip.follow_rollout(
            m_slip, 10.0, 13.5, math.radians(-25.0), 2.30, 0.067,
            goal_xy=(13.5, 8.0), goal_yaw=math.radians(-70.0),
            avoid_rects=[], static_cars=[], moving_cars=[],
            v_max=PATROL_V_ZONE, bounds_rect=t3_bf.bounds_rect, zone_rect=t3_bf.target_rect,
        )
        self.assertGreater(vc_slip.brake, vc_grip.brake, "High corner sideslip |vel_y|=0.95 must actively trim speed")

    def test_retest7_side_cam_coco_turn_priority_smooth_corners_and_oblique_yield(self):
        """回归最新 4 局东北角盲区+低弯速被撞根因：动态转弯外侧相机 40% 提频、全向侧摄 COCO 补盲、大圆角顺滑高速过弯、斜向高速切入车提前走廊外礼让。"""
        import threading
        from vla_vision import Detection

        _, sd3 = _load_dump_static("功能区合规检测任务")

        # 1) 动态场景转弯时 submit_patrol 按 priority_side 将外侧来车相机与 cam3 各提频至 40%（直行/静态不变）
        dummy_w = object.__new__(AsyncVisionWorker)
        dummy_w._lock = threading.Lock()
        dummy_w._det_event = threading.Event()
        dummy_w.ready = True
        dummy_w.det_busy = False
        dummy_w._rr_idx = 0
        dummy_w._pending_det = None
        dummy_img = np.zeros((16, 16, 3), dtype=np.uint8)
        cams = {c: dummy_img for c in ("0", "1", "2", "3")}
        picks_r, picks_l = [], []
        for _ in range(10):
            dummy_w.det_busy = False
            self.assertTrue(dummy_w.submit_patrol(cams, {}, 0.0, 0.0, 0.0, rear_priority=True, priority_side="2"))
            picks_r.append(sorted(dummy_w._pending_det[1].keys()))
        self.assertEqual(sum("2" in p for p in picks_r), 4, f"Right turn must poll outside cam2 40%: {picks_r}")
        self.assertEqual(sum("3" in p for p in picks_r), 4, f"Right turn must keep cam3 40%: {picks_r}")
        self.assertEqual(sum("1" in p for p in picks_r), 2, f"Right turn must not starve cam1: {picks_r}")
        dummy_w._rr_idx = 0
        for _ in range(10):
            dummy_w.det_busy = False
            self.assertTrue(dummy_w.submit_patrol(cams, {}, 0.0, 0.0, 0.0, rear_priority=True, priority_side="1"))
            picks_l.append(sorted(dummy_w._pending_det[1].keys()))
        self.assertEqual(sum("1" in p for p in picks_l), 4, f"Left turn must poll outside cam1 40%: {picks_l}")
        self.assertEqual(sum("3" in p for p in picks_l), 4, f"Left turn must keep cam3 40%: {picks_l}")

        # _poll_patrol_vision 自动根据转弯舵向映射外侧来车相机（右转 steer>=0.15 -> cam2，左转 steer<=-0.15 -> cam1）
        seen_kw = []

        def _cap_submit(*a, **kw):
            seen_kw.append((kw.get("rear_priority"), kw.get("priority_side")))
            return True

        vis_cap = types.SimpleNamespace(
            ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [],
            submit_patrol=_cap_submit, pop_sign=lambda: None, submit_sign=lambda *a, **kw: False,
        )
        t3_p = FunctionZoneTask(sd3, vis_cap)
        t3_p.flow_votes_cw = 10.0
        t3_p.last_vision_req_t = -9.0
        t3_p._poll_patrol_vision(cams, {}, 8.0, 13.5, -0.3, 1.0, steer=0.35)
        t3_p.last_vision_req_t = -9.0
        t3_p._poll_patrol_vision(cams, {}, 8.0, 13.5, 0.3, 2.0, steer=-0.35)
        t3_p.last_vision_req_t = -9.0
        t3_p._poll_patrol_vision(cams, {}, 8.0, 13.5, 0.0, 3.0, steer=0.05)
        self.assertEqual(seen_kw, [(True, "2"), (True, "1"), (True, None)])

        # 2) 侧摄 COCO 补盲：主模型漏检 cam2 深色移动 SUV 时，coco_cams 全四路补盲必须检出并反投影入轨
        w_coco = object.__new__(AsyncVisionWorker)
        w_coco._lock = threading.Lock()
        w_coco._ocr_event = threading.Event()
        w_coco._epoch = 0
        w_coco._pending_ocr_plates = None
        fake_main = types.SimpleNamespace(detect=lambda img, conf_thres=0.35: [])
        fake_coco = types.SimpleNamespace(
            detect=lambda img, conf_thres=0.34: [Detection("vehicle", 0.72, 260, 220, 380, 285)]
        )
        cam2_info = types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.0, y=1.09, z=1.91),
            orientation=types.SimpleNamespace(ori_x=0.0, ori_y=0.0, ori_z=270.0),
            intrinsic_matrix=[184.752075, 0.0, 320.0, 0.0, 138.564056, 240.0, 0.0, 0.0, 1.0],
        )
        blank = np.full((480, 640, 3), 120, dtype=np.uint8)
        snap_side = w_coco._run_fast_detect(
            fake_main, {"2": blank}, {"2": cam2_info}, 10.0, 13.5, math.radians(-20.0), [],
            queue_ocr=False, epoch=0, coco_detector=fake_coco, coco_cams={"0", "1", "2", "3"},
        )
        self.assertEqual(len(snap_side.items), 1, "Side camera cam2 must rescue dark SUV via COCO when main detector misses")
        self.assertEqual(snap_side.items[0].cam_id, "2")
        self.assertEqual(snap_side.items[0].cls_name, "vehicle")

        # 3) 大圆角顺滑过弯：50×50 功能区东北角空场过弯须维持 >=2.05m/s 且最大舵角 <=0.62（杜绝满舵 0.95 搓胎龟速）
        t3_c = FunctionZoneTask(sd3, vis_cap)
        t3_c._init_orbit_ring(34.6, -4.05, math.pi, preferred_dir="CW")
        ch_c = VLAChassis()
        ch_c.broke_static = True
        ch_c.break_calibrated = True
        ch_c.scene_thr_scale = 0.56
        ch_c.throttle = 0.004
        ex, ey, eyaw, ev = 2.0, 13.5, 0.0, 3.70
        min_v_c, max_st_c = 99.0, 0.0
        for step_i in range(95):
            dt_s = 0.067
            m_c = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=ex, pos_y=ey, ori_z=-math.degrees(eyaw), vel_y=0.0),
                main_vehicle=types.SimpleNamespace(speed=ev, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=46.0 + step_i * dt_s, time_limit=120.0, sub_scene_name="zc3"),
            )
            ch_c.update_kinematics(m_c)
            idx_c = min(range(len(t3_c.loop_pts)), key=lambda i: (t3_c.loop_pts[i][0] - ex) ** 2 + (t3_c.loop_pts[i][1] - ey) ** 2)
            la_c = int(round(max(4.2, min(7.6, 4.2 + 0.90 * ev))))
            ci_c = (idx_c + la_c) % len(t3_c.loop_pts)
            gx_c, gy_c = t3_c.loop_pts[ci_c]
            p0_c = t3_c.loop_pts[(ci_c - 1) % len(t3_c.loop_pts)]
            p1_c = t3_c.loop_pts[(ci_c + 1) % len(t3_c.loop_pts)]
            gyaw_c = math.atan2(p1_c[1] - p0_c[1], p1_c[0] - p0_c[0])
            vc_c, _ = ch_c.follow_rollout(
                m_c, ex, ey, eyaw, ev, dt_s, (gx_c, gy_c), gyaw_c,
                [], [(17.0, 11.0, 1.6)], [], v_max=PATROL_V_ZONE,
                bounds_rect=t3_c.bounds_rect, zone_rect=t3_c.target_rect,
            )
            drag_c = 0.28 + 0.65 * (abs(vc_c.steering) ** 2)
            ev = max(0.0, min(4.75, ev + (vc_c.throttle * 310.0 - drag_c - 0.08 * ev - vc_c.brake * 40.0) * dt_s))
            eyaw = wrap_pi(eyaw + ev * (-(vc_c.steering * 0.704) / 2.85) * dt_s)
            ex += ev * math.cos(eyaw) * dt_s
            ey += ev * math.sin(eyaw) * dt_s
            if ey > 4.0 and ex > 8.0:
                min_v_c = min(min_v_c, ev)
                max_st_c = max(max_st_c, abs(vc_c.steering))
        self.assertGreaterEqual(min_v_c, 2.05, f"Smooth large corner must avoid 1.1m/s stall: min_v={min_v_c:.2f}")
        self.assertLessEqual(max_st_c, 0.62, f"Smooth large corner must avoid full-lock scrub: max_st={max_st_c:.2f}")

        # 4) 东北角 5.7m/s 斜向南下 SUV 多相位闭环回归：全相位提前走廊外礼让或顺畅切离，严禁中途误切后追导致停死在航线里被撞
        for suv_y0 in (24.0, 30.0, 36.0, 39.0):
            ch_x = VLAChassis()
            ch_x.broke_static = True
            ch_x.break_calibrated = True
            ch_x.scene_thr_scale = 0.56
            ch_x.throttle = 0.004
            ex, ey, eyaw, ev = 5.0, 13.5, 0.0, 3.70
            sx, sy = 12.2, suv_y0
            min_d_x, peak_a_x = 99.0, 0.0
            for step_i in range(95):
                dt_s = 0.067
                m_x = types.SimpleNamespace(
                    pose_gnss=types.SimpleNamespace(pos_x=ex, pos_y=ey, ori_z=-math.degrees(eyaw), vel_y=0.0),
                    main_vehicle=types.SimpleNamespace(speed=ev, gear=GearMode.DRIVE),
                    scene_status=types.SimpleNamespace(used_time=47.5 + step_i * dt_s, time_limit=120.0, sub_scene_name="zc3"),
                )
                ch_x.update_kinematics(m_x)
                idx_x = min(range(len(t3_c.loop_pts)), key=lambda i: (t3_c.loop_pts[i][0] - ex) ** 2 + (t3_c.loop_pts[i][1] - ey) ** 2)
                la_x = int(round(max(4.2, min(7.6, 4.2 + 0.90 * ev))))
                ci_x = (idx_x + la_x) % len(t3_c.loop_pts)
                gx_x, gy_x = t3_c.loop_pts[ci_x]
                p0_x = t3_c.loop_pts[(ci_x - 1) % len(t3_c.loop_pts)]
                p1_x = t3_c.loop_pts[(ci_x + 1) % len(t3_c.loop_pts)]
                gyaw_x = math.atan2(p1_x[1] - p0_x[1], p1_x[0] - p0_x[0])
                movs_x = [(sx, sy, 0.0, -5.7, 2.2)] if math.hypot(sx - ex, sy - ey) <= 20.0 else []
                vc_x, _ = ch_x.follow_rollout(
                    m_x, ex, ey, eyaw, ev, dt_s, (gx_x, gy_x), gyaw_x,
                    [], [(17.0, 11.0, 1.6)], movs_x, v_max=PATROL_V_ZONE,
                    bounds_rect=t3_c.bounds_rect, zone_rect=t3_c.target_rect,
                )
                drag_x = 0.28 + 0.65 * (abs(vc_x.steering) ** 2)
                v_next = max(0.0, min(4.75, ev + (vc_x.throttle * 310.0 - drag_x - 0.08 * ev - vc_x.brake * 40.0) * dt_s))
                peak_a_x = max(peak_a_x, abs((v_next - ev) / dt_s))
                ev = v_next
                eyaw = wrap_pi(eyaw + ev * (-(vc_x.steering * 0.704) / 2.85) * dt_s)
                ex += ev * math.cos(eyaw) * dt_s
                ey += ev * math.sin(eyaw) * dt_s
                sy -= 5.7 * dt_s
                min_d_x = min(min_d_x, math.hypot(ex - sx, ey - sy))
            self.assertGreaterEqual(min_d_x, 2.50, f"Oblique corner SUV crossing (y0={suv_y0}) too close: min_d={min_d_x:.2f}m")
            self.assertLessEqual(peak_a_x, 4.5, f"Oblique corner yield acceleration exceeded guard: peak_a={peak_a_x:.2f}")

    def test_retest8_text_nav_2nd_gear_isolation_upshift_curve_and_guard(self):
        """回归文本导航 2 挡高速巡航硬隔离：巡检零侵入、1->2 黄金脉冲平滑升挡与定点刹停、高速弯道/障碍前瞻压速及 2 挡停稳重起步辨识。"""
        from vla_main import STAGE1_MAX_THR, V_TEXT_HIGH_MAX

        # 1) 硬隔离验证：默认 allow_high_gear=False 时，即使车速已顶到 4.76 m/s 且目标 7.5 m/s 也绝不触发升挡或突破 1 挡油门上限
        ch_iso = VLAChassis()
        ch_iso.broke_static = True
        ch_iso.break_calibrated = True
        ch_iso.scene_thr_scale = 0.56
        for k in range(12):
            m_iso = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=float(k) * 0.32, pos_y=0.0, ori_z=0.0, vel_y=0.0),
                main_vehicle=types.SimpleNamespace(speed=4.76, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=10.0 + k * 0.067, time_limit=120.0, sub_scene_name="zc3"),
            )
            ch_iso.update_kinematics(m_iso)
            thr_iso, _ = ch_iso._step_longitudinal(4.76, V_TEXT_HIGH_MAX, 0.067, stop_dist=None, is_rev=False)
            self.assertFalse(ch_iso.high_gear_enabled, "Default allow_high_gear=False must keep high gear disabled")
            self.assertFalse(ch_iso.in_high_gear)
            self.assertEqual(ch_iso.upshift_phase, "IDLE")
            self.assertLessEqual(thr_iso, STAGE1_MAX_THR + 1e-6)

        # 2) 文本导航 120m 直道闭环仿真（15Hz，1 挡 4.78 墙 + 脉冲切 2 挡 + 平顺巡航 <=7.5m/s + 定点稳停 + |a|<=4.5）
        ch_hg = VLAChassis()
        ch_hg.broke_static = True
        ch_hg.break_calibrated = True
        ch_hg.scene_thr_scale = 0.56
        ch_hg.throttle = 0.006
        path_str = [(float(i), 0.0) for i in range(0, 121)]
        x_s, v_s, t_s = 0.0, 2.5, 10.0
        sim_gear2 = False
        shift_delay = -1
        max_v_s, peak_a_s, saw_pulse = 0.0, 0.0, False
        for _ in range(360):  # 最长 24 s
            dt_s = 0.067
            t_s += dt_s
            m_s = types.SimpleNamespace(
                pose_gnss=types.SimpleNamespace(pos_x=x_s, pos_y=0.0, ori_z=0.0, vel_y=0.0),
                main_vehicle=types.SimpleNamespace(speed=v_s, gear=GearMode.DRIVE),
                scene_status=types.SimpleNamespace(used_time=t_s, time_limit=100.0, sub_scene_name="tn4"),
            )
            ch_hg.update_kinematics(m_s)
            vc_s, rem_s = ch_hg.follow_path(
                m_s, x_s, 0.0, 0.0, v_s, dt_s, path_str,
                v_max=V_TEXT_HIGH_MAX, stop_at_end=True, allow_high_gear=True,
            )
            if vc_s.throttle >= 0.78:
                saw_pulse = True
                if v_s >= 4.70 and (not sim_gear2) and shift_delay < 0:
                    # 模拟 Unity 自动变速箱 ~0.20s (3帧) 离合结合延迟（脉冲期退回 WAIT 0.018 后才咬合 2 挡）
                    shift_delay = 3
            elif shift_delay > 0:
                shift_delay -= 1
                if shift_delay == 0:
                    sim_gear2 = True
            if sim_gear2:
                # 2 挡动力学：油门增益约 42 m/s²，滚动+风阻约 0.35 + 0.07*v
                a_s = vc_s.throttle * 42.0 - 0.35 - 0.07 * v_s - vc_s.brake * 55.0
                v_next = max(0.0, min(12.0, v_s + a_s * dt_s))
            else:
                a_s = vc_s.throttle * 310.0 - 0.25 - 0.08 * v_s - vc_s.brake * 45.0
                v_next = max(0.0, min(4.78, v_s + a_s * dt_s))
            peak_a_s = max(peak_a_s, abs((v_next - v_s) / dt_s))
            v_s = v_next
            x_s += v_s * dt_s
            max_v_s = max(max_v_s, v_s)
            if rem_s <= 0.8 and v_s <= 0.18:
                break
        self.assertTrue(saw_pulse, "TextNav long straight must emit 1->2 upshift pulse")
        self.assertTrue(ch_hg.in_high_gear, "Chassis must lock into 2nd gear after upshift")
        self.assertGreaterEqual(max_v_s, 6.80, f"2nd-gear cruise must break 4.78 wall toward 7.5m/s: max_v={max_v_s:.2f}")
        self.assertLessEqual(max_v_s, 7.85, f"2nd-gear cruise must stay well under 30km/h (8.33m/s): max_v={max_v_s:.2f}")
        self.assertLessEqual(peak_a_s, 4.5, f"2nd-gear upshift/cruise/stop exceeded |a| guard: peak_a={peak_a_s:.2f}")
        self.assertLessEqual(abs(120.0 - x_s), 1.2, f"2nd-gear cruise must stop accurately at goal: x={x_s:.2f}")

        # 3) 高速弯道前瞻减速：7.4 m/s 距前方 90° 急弯 18 m 处必须提前收油制动，且高车速限舵 <=0.17
        ch_cv = VLAChassis()
        ch_cv.broke_static = True
        ch_cv.break_calibrated = True
        ch_cv.high_gear_enabled = True
        ch_cv.in_high_gear = True
        ch_cv.throttle = 0.06
        path_bend = [(float(i), 0.0) for i in range(0, 19)] + [(18.0, float(j)) for j in range(1, 25)]
        m_cv = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=0.0, pos_y=0.0, ori_z=0.0, vel_y=0.0),
            main_vehicle=types.SimpleNamespace(speed=7.4, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=20.0, time_limit=100.0, sub_scene_name="tn4"),
        )
        ch_cv.update_kinematics(m_cv)
        vc_cv = None
        for k in range(5):
            vc_cv, _ = ch_cv.follow_path(
                m_cv, 0.0, 0.0, 0.0, 7.4, 0.067, path_bend,
                v_max=V_TEXT_HIGH_MAX, stop_at_end=False, allow_high_gear=True,
            )
        self.assertEqual(vc_cv.throttle, 0.0, "7.4m/s approaching 90-deg turn 18m ahead must cut throttle")
        self.assertGreater(vc_cv.brake, 0.0, "7.4m/s approaching 90-deg turn 18m ahead must pre-brake")
        self.assertLessEqual(abs(vc_cv.steering), 0.17, f"High-speed steering cap violated: {vc_cv.steering}")

        # 4) 高速静止路障前瞻：7.4 m/s 下前方 16 m 处确认水马必须提前触发刹停/降速，而低速 2.0 m/s 不误刹
        bar = _RoadObstacle(x=16.0, y=0.0, kind="barrier", hits=3, last_seen_t=20.0)
        vc_hi, sd_hi, _, _ = evaluate_dynamic_guard(0.0, 0.0, 0.0, 7.4, [], [], 20.0, road_obstacles=[bar])
        self.assertIsNotNone(sd_hi, "At 7.4m/s a confirmed barrier 16m ahead must trigger braking stop_dist")
        self.assertEqual(vc_hi, 0.0)
        vc_lo, sd_lo, _, _ = evaluate_dynamic_guard(0.0, 0.0, 0.0, 2.0, [], [], 20.0, road_obstacles=[bar])
        self.assertIsNone(sd_lo, "At 2.0m/s a barrier 16m ahead must NOT falsely stop")
        self.assertIsNone(vc_lo)

        # 5) 2 挡停稳重起步自动退挡辨识：低油门 0.008 即起步时必须自动识别退回 1 挡防二次爆冲
        ch_rl = VLAChassis()
        ch_rl.high_gear_enabled = True
        ch_rl.in_high_gear = True
        ch_rl.brake = 0.022
        m_stop = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.0, pos_y=0.0, ori_z=0.0, vel_y=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=30.0, time_limit=100.0, sub_scene_name="tn4"),
        )
        ch_rl.update_kinematics(m_stop)
        self.assertTrue(ch_rl.relaunch_armed)
        ch_rl.brake = 0.0
        ch_rl.throttle = 0.008
        m_roll = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=10.02, pos_y=0.0, ori_z=0.0, vel_y=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.05, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=30.067, time_limit=100.0, sub_scene_name="tn4"),
        )
        ch_rl.update_kinematics(m_roll)
        self.assertFalse(ch_rl.in_high_gear, "Low-throttle breakaway after 2nd-gear stop must detect downshift to 1st gear")
        self.assertGreater(ch_rl.cut_timer, 0.0)

        # 6) 文本导航路牌限速自适应：30 km/h 放行 2 挡 7.50 m/s，20 km/h 自动压至 5.00 m/s 不升 2 挡不超速
        spec_30 = parse_text_nav("在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过30km/h")
        spec_20 = parse_text_nav("在100秒内到达锦汇华庭B栋一单元门口停车，并且全程不得超过20km/h")
        self.assertAlmostEqual(min(V_TEXT_HIGH_MAX, spec_30.speed_limit_mps * 0.90), 7.50, places=2)
        self.assertAlmostEqual(min(V_TEXT_HIGH_MAX, spec_20.speed_limit_mps * 0.90), 5.00, places=2)

    def test_retest9_three_profiles_static_deadlock_shadow_and_textnav_fixes(self):
        """回归 3 独立入口隔离与第 9 轮 6 项真机根因修复：动态封存版完整性、静态巡检零假移动/防死锁/去影子追车、文本导航遇障退速/短距车位不升挡/消漂移/重开抗尖峰。"""
        from pathlib import Path
        from metacar.models import RegionType
        from vla_main import V_TEXT_HIGH_MAX
        from vla_tasks import _ConfirmedCar, create_vla_task

        # 1) 入口 1 封存版目录与共享权重路径完整性
        base_dir = Path(__file__).resolve().parent.parent
        frozen_dir = base_dir / "vla_dynamic_frozen"
        for fn in ("vla_main.py", "vla_tasks.py", "vla_vision.py", "vla_parser.py"):
            self.assertTrue((frozen_dir / fn).is_file(), f"Missing frozen file: {fn}")
        for bat in ("run_vla_dynamic.bat", "run_vla_static.bat", "run_vla_textnav.bat"):
            self.assertTrue((base_dir / bat).is_file(), f"Missing launcher: {bat}")

        # 2) 入口 2 纯静态巡检：static_mode 关闭 COCO 与移动车判定，杜绝静场 7.2 m/s 假移动
        class _DummyVis:
            ready = True

            def __init__(self):
                self.calls = []

            def pop_patrol(self):
                return None

            def pop_plate_hits(self):
                return []

            def submit_patrol(self, cam_imgs, cam_infos, x, y, yaw, skip_world_pts=None, rear_priority=False, priority_side=None, use_coco=True):
                self.calls.append((rear_priority, priority_side, use_coco))
                return True

        reg_rp = types.SimpleNamespace(type=RegionType.RESTRICTED_PARKING, pos_x=26.2, pos_y=26.1, ori_z=0.0, length=40.0, width=40.0)
        sd_p = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[], regions=[reg_rp]))
        vis_st = _DummyVis()
        t_st = create_vla_task("parking_violation", sd_p, vis_st, profile="static")
        self.assertTrue(t_st.static_mode)
        t_st._poll_patrol_vision({"0": np.zeros((4, 4, 3), dtype=np.uint8)}, {}, 10.0, 10.0, 0.0, 10.0, steer=0.5)
        self.assertEqual(vis_st.calls[-1], (False, None, False), "Static patrol must disable rear_priority and COCO")

        # 模拟跨相机跳变 7.2 m/s：static_mode 绝不闩锁移动车
        for k, (wx, wy) in enumerate(((16.9, 27.0), (15.5, 25.5), (14.2, 24.0))):
            snap_j = PatrolSnapshot(
                ts=10.0 + k * 0.25, ego_x=10.0, ego_y=15.0, ego_yaw=0.0,
                items=[PatrolItem("0", "vehicle", "red", (wx, wy), 10.0, None, 0.0, 0)],
            )
            t_st._ingest_snapshot(snap_j, 10.0, 15.0, 0.0, now_t=10.0 + k * 0.25)
        _, mov_st = t_st._collect_rollout_obstacles(types.SimpleNamespace(obstacles=[]), 10.0, 15.0, 10.6)
        self.assertEqual(mov_st, [], "Static patrol must never emit moving obstacles from visual jitter")

        # 3) 停车区(二) 入口贴车 B-06 (15.5, 13.8) 倒车乒乓死锁回归：RECOVER_REV 绝不在 moved=0 无限秒退
        t_st.tracks = [_PatrolTrack(track_id=1, x=15.5, y=13.8, seen_frames=6, near_hits=5, min_dist_m=3.1, last_seen_t=20.0)]
        t_st.phase = "RECOVER_REV"
        t_st.entered_loop = True
        t_st.rev_origin = (13.1, 15.8)
        t_st.rev_start_t = 20.0
        t_st.rev_target_dist = 3.5
        t_st.rev_steer = 0.85
        t_st.rev_flipped = False
        t_st.rev_abort_streak = 2
        ch_rev = VLAChassis()
        m_rev = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=13.1, pos_y=15.8, ori_z=-66.4, vel_y=0.0),
            main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.REVERSE),
            scene_status=types.SimpleNamespace(used_time=21.0, time_limit=120.0, sub_scene_name="pv2"),
            obstacles=[],
            sensor=types.SimpleNamespace(ego_rgb_cams=[]),
        )
        ch_rev.update_kinematics(m_rev)
        t_st._step_patrol_body(m_rev, {}, {}, ch_rev, 13.1, 15.8, math.radians(66.4), 0.0, 0.067, 21.0)
        self.assertEqual(t_st.phase, "RECOVER_REV", "Static pinched car must switch to safe escape reverse steer instead of aborting at 0m")
        self.assertNotAlmostEqual(t_st.rev_steer, 0.85, places=1)

        # 4) 功能区(一/二) 完圈影子轨去重回归：永久档案已稳锁 C-03/C-04 后不再对邻近 1-hit/无牌重影发起 CHASE_LEG
        reg_fz = types.SimpleNamespace(type=RegionType.FUNCTION_ZONE, pos_x=0.0, pos_y=0.0, ori_z=0.0, length=50.0, width=50.0)
        sd_f = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[], regions=[reg_fz]))
        t_fz = create_vla_task("function_zone", sd_f, vis_st, profile="static")
        c03 = _ConfirmedCar(x=-19.1, y=11.5)
        for _ in range(4):
            c03.add_observation(-19.1, 11.5, "C-03", 0.95, 62, 5.5, cls_name="vehicle", body_color="red")
        c04 = _ConfirmedCar(x=1.0, y=20.2)
        for _ in range(3):
            c04.add_observation(1.0, 20.2, "C-04", 0.96, 74, 5.2, cls_name="vehicle", body_color="blue")
        t_fz.registry = [c03, c04]
        tr_shadow1 = _PatrolTrack(track_id=26, x=-17.8, y=12.9, seen_frames=5, near_hits=4, min_dist_m=6.0, last_seen_t=70.0)
        tr_shadow1.add_plate_hit("C-09", 0.90, 61, 6.0)
        tr_shadow2 = _PatrolTrack(track_id=24, x=0.1, y=16.4, seen_frames=5, near_hits=4, min_dist_m=5.8, last_seen_t=70.0)
        t_fz.tracks = [tr_shadow1, tr_shadow2]
        self.assertFalse(t_fz._pick_next_chase(12.0, -3.0, 1.5), "Settled registry cars must suppress nearby 1-hit/unconfirmed shadow chases")

        # 5) 文本导航 2 挡消漂移：轻动力组 (scale=0.56) 在 v=7.58/7.68 m/s 严禁维持 0.032 推速漂向 30km/h
        ch_dr = VLAChassis()
        ch_dr.broke_static = True
        ch_dr.break_calibrated = True
        ch_dr.scene_thr_scale = 0.56
        ch_dr.high_gear_enabled = True
        ch_dr.in_high_gear = True
        ch_dr.throttle = 0.032
        thr_758, brk_758 = ch_dr._step_longitudinal(7.58, V_TEXT_HIGH_MAX, 0.067, stop_dist=None, is_rev=False, allow_high_gear=True)
        self.assertLess(thr_758, 0.015, f"2nd-gear throttle above 7.50 target must pull down: thr={thr_758:.4f}")
        self.assertEqual(brk_758, 0.0)
        ch_dr.throttle = 0.0
        thr_768, brk_768 = ch_dr._step_longitudinal(7.68, V_TEXT_HIGH_MAX, 0.067, stop_dist=None, is_rev=False, allow_high_gear=True)
        self.assertEqual(thr_768, 0.0)
        self.assertGreater(brk_768, 0.0, "2nd-gear overspeed at 7.68 m/s must trigger gentle braking")

        # 6) 文本导航高速遇前方路障主动退速 + 单帧近距路障提前预警 + 短距空车位禁升 2 挡
        bldg = types.SimpleNamespace(name="锦汇华庭G栋", pos_x=792.0, pos_y=68.0, ori_z=0.0, length=40.0, width=16.0)
        sd_tn = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[bldg], regions=[]))
        tn = create_vla_task("text_nav", sd_tn, vis_st, profile="textnav")
        tn.spec = parse_text_nav("最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h")
        tn.goal_xy = (792.81, 58.26)
        tn.road_obstacles = [_RoadObstacle(x=750.0, y=54.0, kind="barrier", hits=1, last_seen_t=33.0, min_dist_m=13.0)]
        self.assertTrue(tn._has_obstacle_ahead_corridor(735.0, 53.0, 0.0, 33.5), "Barrier 15m ahead must trigger corridor slowdown")
        vc_1h, sd_1h, _, _ = evaluate_dynamic_guard(737.0, 54.0, 0.0, 6.8, [], [], 33.5, road_obstacles=tn.road_obstacles)
        self.assertIsNotNone(sd_1h, "High-speed single-hit barrier <=14m ahead must trigger early braking")
        self.assertEqual(vc_1h, 0.0)

        # 7) ROUND_RESTART 首秒 Unity 瞬移速度尖峰 (v=7.88, pos_speed=0) 绝不误锁 2 挡
        ch_sp = VLAChassis()
        ch_sp.high_gear_enabled = True
        m_gl = types.SimpleNamespace(
            pose_gnss=types.SimpleNamespace(pos_x=637.0, pos_y=-3.0, ori_z=270.0, vel_y=0.0),
            main_vehicle=types.SimpleNamespace(speed=7.88, gear=GearMode.DRIVE),
            scene_status=types.SimpleNamespace(used_time=0.07, time_limit=100.0, sub_scene_name="tn4"),
        )
        ch_sp.update_kinematics(m_gl)
        self.assertFalse(ch_sp.in_high_gear, "Unity respawn teleport speed glitch must NOT lock 2nd gear from IDLE")

    def test_retest10_standalone_slim_static_and_textnav_packages(self):
        """回归 3 独立瘦身目录隔离与核心功能：vla_static/ 零动态与文本导航残留、vla_textnav/ 零巡检残留、共享只读权重与三入口批处理一致。"""
        import subprocess
        from pathlib import Path

        base_dir = Path(__file__).resolve().parent.parent
        for dname, bat_name, target_rel in (
            ("vla_dynamic_frozen", "run_vla_dynamic.bat", "vla_dynamic_frozen\\vla_main.py"),
            ("vla_static", "run_vla_static.bat", "vla_static\\vla_main.py"),
            ("vla_textnav", "run_vla_textnav.bat", "vla_textnav\\vla_main.py"),
        ):
            for fn in ("vla_main.py", "vla_tasks.py", "vla_vision.py", "vla_parser.py"):
                self.assertTrue((base_dir / dname / fn).is_file(), f"Missing {dname}/{fn}")
            bat_txt = (base_dir / bat_name).read_text(encoding="utf-8")
            self.assertIn(target_rel, bat_txt, f"{bat_name} must point to {target_rel}")

        static_probe = r"""
import math, sys, types
from pathlib import Path
sys.path.insert(0, str(Path('vla_static').resolve()))
import vla_parser, vla_vision, vla_main, vla_tasks
from metacar import GearMode
from metacar.models import RegionType

assert vla_vision.DET_MODEL_PATH.is_file()
assert not hasattr(vla_vision, 'CocoVehicleDetector')
assert not hasattr(vla_vision, 'DoorSignHit')
assert not hasattr(vla_parser, 'parse_text_nav')
assert not hasattr(vla_tasks, 'TextNavTask')
assert not hasattr(vla_tasks, 'evaluate_dynamic_guard')
ch = vla_main.VLAChassis()
assert not hasattr(ch, 'in_high_gear')
assert not hasattr(ch, 'is_being_pushed')

# 1) 静态停车区倒车死锁回归
vis = types.SimpleNamespace(ready=True, pop_patrol=lambda: None, pop_plate_hits=lambda: [], submit_patrol=lambda *a, **k: True, pop_sign=lambda: None, submit_sign=lambda *a, **k: True)
reg_rp = types.SimpleNamespace(type=RegionType.RESTRICTED_PARKING, pos_x=26.2, pos_y=26.1, ori_z=0.0, length=40.0, width=40.0)
sd_p = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[], regions=[reg_rp]))
assert vla_main.detect_vla_task_kind(sd_p) == 'parking_violation'
tp = vla_tasks.create_vla_task('parking_violation', sd_p, vis)
tp.tracks = [vla_tasks._PatrolTrack(track_id=1, x=15.5, y=13.8, seen_frames=6, near_hits=5, min_dist_m=3.1, last_seen_t=20.0)]
tp.phase, tp.entered_loop = 'RECOVER_REV', True
tp.rev_origin, tp.rev_start_t, tp.rev_target_dist, tp.rev_steer, tp.rev_flipped, tp.rev_abort_streak = (13.1, 15.8), 20.0, 3.5, 0.85, False, 2
m_rev = types.SimpleNamespace(
    pose_gnss=types.SimpleNamespace(pos_x=13.1, pos_y=15.8, ori_z=-66.4, vel_y=0.0),
    main_vehicle=types.SimpleNamespace(speed=0.0, gear=GearMode.REVERSE),
    scene_status=types.SimpleNamespace(used_time=21.0, time_limit=120.0, sub_scene_name='pv2'),
    obstacles=[], sensor=types.SimpleNamespace(ego_rgb_cams=[]),
)
ch.update_kinematics(m_rev)
tp._step_patrol_body(m_rev, {}, {}, ch, 13.1, 15.8, math.radians(66.4), 0.0, 0.067, 21.0)
assert tp.phase == 'RECOVER_REV' and abs(tp.rev_steer - 0.85) > 0.1

# 2) 静态功能区影子追车去重 + 规则提交回归
reg_fz = types.SimpleNamespace(type=RegionType.FUNCTION_ZONE, pos_x=0.0, pos_y=0.0, ori_z=0.0, length=50.0, width=50.0)
sd_f = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[], regions=[reg_fz]))
assert vla_main.detect_vla_task_kind(sd_f) == 'function_zone'
tf = vla_tasks.create_vla_task('function_zone', sd_f, vis)
tf.rules = vla_parser.parse_function_zone_rules(['R01:禁止蓝色小轿车停放', 'R02:禁止三轮车停放'])
assert [r.rule_code for r in tf.rules] == ['R01', 'R02']
c04 = vla_tasks._ConfirmedCar(x=1.0, y=20.2)
for _ in range(3):
    c04.add_observation(1.0, 20.2, 'C-04', 0.96, 74, 5.2, cls_name='vehicle', body_color='blue')
tf.registry = [c04]
tf.tracks = [vla_tasks._PatrolTrack(track_id=24, x=0.1, y=16.4, seen_frames=5, near_hits=4, min_dist_m=5.8, last_seen_t=70.0)]
assert not tf._pick_next_chase(12.0, -3.0, 1.5)
sub = tf._build_final_submission().function_zone_result.violations
assert sub[0].rule_code == 'R01' and sub[0].sticker_ids == ['C-04']
assert sub[1].rule_code == 'R02' and sub[1].sticker_ids == []
print('STATIC_SLIM_OK')
"""
        r_st = subprocess.run(
            [sys.executable, "-B", "-c", static_probe],
            cwd=str(base_dir), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_st.returncode, 0, f"vla_static probe failed:\nSTDOUT:{r_st.stdout}\nSTDERR:{r_st.stderr}")
        self.assertIn("STATIC_SLIM_OK", r_st.stdout)

        textnav_probe = r"""
import sys, types
from pathlib import Path
sys.path.insert(0, str(Path('vla_textnav').resolve()))
import vla_parser, vla_vision, vla_main, vla_tasks
from metacar import GearMode

assert vla_vision.DET_MODEL_PATH.is_file()
assert vla_vision.COCO_DET_MODEL_PATH.is_file()
assert not hasattr(vla_vision, 'PlateReadHit')
assert not hasattr(vla_vision, 'classify_body_color')
assert not hasattr(vla_parser, 'parse_function_zone_rules')
assert not hasattr(vla_tasks, 'ParkingViolationTask')
assert not hasattr(vla_tasks, 'FunctionZoneTask')
assert not hasattr(vla_main.VLAChassis, 'follow_rollout')

# 1) A.4 解析与建筑匹配
bldg = types.SimpleNamespace(name='锦汇华庭G栋', pos_x=792.0, pos_y=68.0, ori_z=0.0, length=40.0, width=16.0)
sd_tn = types.SimpleNamespace(vla_extension=types.SimpleNamespace(buildings=[bldg], regions=[]))
assert vla_main.detect_vla_task_kind(sd_tn) == 'text_nav'
spec = vla_parser.parse_text_nav('最迟在100秒内抵达锦汇华庭G栋二单元门口停车，途中最高车速须小于等于30km/h')
assert spec.confirmed and vla_parser.match_building(spec, [bldg]) is bldg

# 2) 2 挡消漂移 + 重开瞬移速度尖峰免疫
ch = vla_main.VLAChassis()
ch.broke_static = ch.break_calibrated = ch.high_gear_enabled = ch.in_high_gear = True
ch.scene_thr_scale, ch.throttle = 0.56, 0.032
thr_758, brk_758 = ch._step_longitudinal(7.58, vla_main.V_TEXT_HIGH_MAX, 0.067, allow_high_gear=True)
assert thr_758 < 0.015 and brk_758 == 0.0
ch.throttle = 0.0
thr_768, brk_768 = ch._step_longitudinal(7.68, vla_main.V_TEXT_HIGH_MAX, 0.067, allow_high_gear=True)
assert thr_768 == 0.0 and brk_768 > 0.0

ch2 = vla_main.VLAChassis()
ch2.high_gear_enabled = True
m_gl = types.SimpleNamespace(
    pose_gnss=types.SimpleNamespace(pos_x=637.0, pos_y=-3.0, ori_z=270.0, vel_y=0.0),
    main_vehicle=types.SimpleNamespace(speed=7.88, gear=GearMode.DRIVE),
    scene_status=types.SimpleNamespace(used_time=0.07, time_limit=100.0, sub_scene_name='tn4'),
)
ch2.update_kinematics(m_gl)
assert not ch2.in_high_gear

# 3) 高速路障提前退速 + 14m 单帧预警
vis = types.SimpleNamespace(ready=True)
tn = vla_tasks.create_vla_task('text_nav', sd_tn, vis)
tn.spec, tn.goal_xy = spec, (792.81, 58.26)
tn.road_obstacles = [vla_tasks._RoadObstacle(x=750.0, y=54.0, kind='barrier', hits=1, last_seen_t=33.0, min_dist_m=13.0)]
assert tn._has_obstacle_ahead_corridor(735.0, 53.0, 0.0, 33.5)
vc_1h, sd_1h, _, _ = vla_tasks.evaluate_dynamic_guard(737.0, 54.0, 0.0, 6.8, [], [], 33.5, road_obstacles=tn.road_obstacles)
assert sd_1h is not None and vc_1h == 0.0
print('TEXTNAV_SLIM_OK')
"""
        r_tn = subprocess.run(
            [sys.executable, "-B", "-c", textnav_probe],
            cwd=str(base_dir), capture_output=True, text=True, check=False,
        )
        self.assertEqual(r_tn.returncode, 0, f"vla_textnav probe failed:\nSTDOUT:{r_tn.stdout}\nSTDERR:{r_tn.stderr}")
        self.assertIn("TEXTNAV_SLIM_OK", r_tn.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
