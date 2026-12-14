"""VLA 指令与规则确定性解析模块（文本导航 A.4 逐字切片 + 功能区规则 + 贴纸号归一化）。"""

from dataclasses import dataclass
import re

# ==================== 解析规则与映射常量 ====================
DEFAULT_TIME_LIMIT_S = 100.0
DEFAULT_SPEED_LIMIT_MPS = 30.0 / 3.6

_CN_DIGIT = {
    "一": 1, "1": 1, "①": 1,
    "二": 2, "2": 2, "②": 2, "两": 2,
    "三": 3, "3": 3, "③": 3,
    "四": 4, "4": 4, "④": 4,
    "五": 5, "5": 5, "⑤": 5,
    "六": 6, "6": 6, "⑥": 6,
}

# A.4 时间短语前缀：覆盖“在100秒内 / 最迟在100秒内 / 限时100秒内 / 在100秒时间限制内 / 100秒内”等随机改写
_TIME_RE = re.compile(
    r"^(?:(?:最迟|最多|请在|请于|须在|需在|限时|限|在|于)?(?:在|于)?"
    r"\d+(?:\.\d+)?(?:秒钟?|分钟?)(?:时间)?(?:限制)?(?:以?内|之内|之前|前))"
)
# 动作主引导动词（位于时间短语之后、地点之前，兼容“找到并停入/寻找并泊入”等复合动作）
_VERB_RE = re.compile(
    r"^((?:找到|寻找|到达|抵达|去到|前往|驶往|驶向|开到|开往|驶入|开入|进入)"
    r"(?:并(?:停入|停靠在|停靠于|停到|泊入|驶入|进入|停放在|停放于))?"
    r"|停靠在|停靠于|停到|停入|泊入|驶入|开入)"
)
# 地点末尾被后置的动作词（需归还给 ActionText，例如“...门口停车，...”）
_TAIL_ACT_RE = re.compile(r"(规范停车|规范泊车|停车|泊车|停稳|停放|驻车)$")
# 地点与后半句约束的切分点
_CLAUSE_SEP_RE = re.compile(
    r"(?=[，,。；;]|并且|并全程|并将|并控制|全程|行驶全程|途中|最高车速|时速|车速)"
)
_SPEED_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(?:km\s*/?\s*h|公里/小时|千米/小时)", re.IGNORECASE)
_TIME_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(秒|分钟?)")
_PARKING_SLOT_KEYWORDS = ("停车位", "空车位", "车位")

# 贴纸编号：如 B-03、C04、A_1 -> B-03、C-04、A-01
_STICKER_RE = re.compile(r"([A-Za-z])\s*[-_—–·.]?\s*(\d{1,2})")

# 功能区颜色与车型关键词表
_COLOR_MAP = {
    "蓝": "blue",
    "红": "red",
    "橙": "orange",
    "棕": "orange",
    "黄": "yellow",
    "绿": "green",
    "白": "white",
    "黑": "black",
    "灰": "gray",
}
_RULE_CODE_RE = re.compile(r"(?<![A-Za-z0-9])(R[0O]\d{1,2}|R\d{2,3})(?!\d)", re.IGNORECASE)


def _normalize_rule_code(raw_code: str) -> str | None:
    """将规则编号归一化为两位 Rxx（如 RO1->R01、断行重影 R022->R02），拒收无效 3 位噪声。"""
    c = raw_code.upper().replace("O", "0")
    m = re.match(r"^R(\d+)$", c)
    if not m:
        return None
    digits = m.group(1)
    if len(digits) == 3 and digits[-1] == digits[-2]:
        digits = digits[:2]
    if len(digits) != 2 or digits == "00":
        return None
    return f"R{digits}"
# ===========================================================


@dataclass
class TextNavSpec:
    """文本导航任务四字段（A.4 逐字切片）及结构化执行参数。"""

    ocr_text: str
    time_phrase: str
    location_phrase: str
    action_phrase: str
    time_limit_s: float
    speed_limit_mps: float
    is_parking_slot: bool
    building_query: str
    building_letter: str
    unit_num: int | None
    compass: str
    confirmed: bool


@dataclass
class ZoneRule:
    """功能区单条合规规则。"""

    rule_code: str
    polarity: str       # "forbid" | "allow_only"
    feature_kind: str   # "color" | "vehicle_type"
    feature_val: str    # "blue"/"red"/... 或 "tricycle"/"vehicle"
    raw_text: str


def normalize_ocr_text(raw_text: str) -> str:
    """去除空白并统一常见全角字符，严格保留原文中文标点与字序。"""
    if not raw_text:
        return ""
    s = raw_text.translate(
        str.maketrans(
            "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ"
            "ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ／",
            "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz/",
        )
    )
    s = re.sub(r"\s+", "", s)
    # 修正极少数 OCR 把逗号/斜杠、边框竖线或驾驶高频形近字误认的小瑕疵，不改写词句
    s = s.replace(",", "，").replace("km/n", "km/h").replace("Km/h", "km/h").replace("KM/H", "km/h")
    s = s.replace("时遮", "时速").replace("车遮", "车速").replace("超遮", "超速")
    s = s.replace("并旦", "并且").replace("井且", "并且").replace("井旦", "并且")
    s = re.sub(r"km/h[iIl|1]+$", "km/h", s)
    return s


def _extract_location_meta(loc: str) -> tuple[bool, str, str, int | None, str]:
    is_slot = any(k in loc for k in _PARKING_SLOT_KEYWORDS)
    if is_slot:
        return True, "", "", None, ""

    unit_num: int | None = None
    m_unit = re.search(r"([一二三四五六两1-6①-⑥])单元", loc)
    if m_unit:
        unit_num = _CN_DIGIT.get(m_unit.group(1))

    compass = ""
    m_comp = re.search(r"([东西南北])(?:入口|出口|门口|门|侧)", loc)
    if m_comp:
        compass = m_comp.group(1)

    # 提取楼栋字母（如“B栋”“办公楼B”）
    building_letter = ""
    m_let = re.search(r"([A-Za-z])栋", loc)
    if not m_let:
        m_let = re.search(r"(?:楼|馆|区|座)([A-Za-z])", loc)
    if m_let:
        building_letter = m_let.group(1).upper()

    # 提取建筑主体名（剥离“一单元门口 / 西入口 / 门诊门口 / 门口”）
    bq = loc
    bq = re.sub(r"[一二三四五六两1-6①-⑥]单元.*$", "", bq)
    bq = re.sub(r"[东西南北]?(?:入口|出口|门口|大门|正门|门诊门口|门诊)$", "", bq)
    bq = bq.strip()
    return False, bq, building_letter, unit_num, compass


def parse_text_nav(raw_text: str) -> TextNavSpec:
    """严格按赛规附录 A.4 对文本导航牌面做逐字切片与结构化解析。"""
    ocr = normalize_ocr_text(raw_text)
    if not ocr:
        return TextNavSpec(
            ocr_text="", time_phrase="", location_phrase="", action_phrase="",
            time_limit_s=DEFAULT_TIME_LIMIT_S, speed_limit_mps=DEFAULT_SPEED_LIMIT_MPS,
            is_parking_slot=False, building_query="", building_letter="",
            unit_num=None, compass="", confirmed=False,
        )

    # 1) 时间短语
    time_phrase = ""
    rest = ocr
    m_time = _TIME_RE.match(ocr)
    if m_time:
        time_phrase = m_time.group(0)
        rest = ocr[m_time.end():]
    else:
        # 兜底：匹配首个“...秒/分钟内”
        m_t2 = re.search(r".{0,6}?\d+(?:\.\d+)?(?:秒钟?|分钟?)(?:时间)?(?:限制)?(?:以?内|之内)", ocr)
        if m_t2 and m_t2.start() <= 4:
            time_phrase = m_t2.group(0)
            rest = ocr[m_t2.end():]

    # 2) 主动词
    verb = ""
    m_verb = _VERB_RE.match(rest)
    if m_verb:
        verb = m_verb.group(1)
        after_verb = rest[m_verb.end():]
    else:
        after_verb = rest

    # 3) 切出地点段与后半句约束
    m_sep = _CLAUSE_SEP_RE.search(after_verb)
    if m_sep:
        loc_raw = after_verb[:m_sep.start()]
        tail_clause = after_verb[m_sep.start():]
    else:
        loc_raw = after_verb
        tail_clause = ""

    # 若地点段末尾紧跟“停车/泊车/停稳”，剥离回动作段（对应 A.4 表第 3/4 行）
    tail_act = ""
    m_ta = _TAIL_ACT_RE.search(loc_raw)
    if m_ta:
        tail_act = m_ta.group(1)
        loc_phrase = loc_raw[:m_ta.start()]
    else:
        loc_phrase = loc_raw

    # 4) 组装 ActionText（严格对齐附录 A.4：有后置停车则“去到并停车，...”，无则“到达，...”）
    if verb and tail_act and ("停" not in verb) and ("泊" not in verb):
        action_phrase = f"{verb}并{tail_act}{tail_clause}"
    else:
        action_phrase = f"{verb}{tail_act}{tail_clause}"

    # 5) 数值与结构化字段
    time_limit_s = DEFAULT_TIME_LIMIT_S
    m_tn = _TIME_NUM_RE.search(time_phrase or ocr)
    if m_tn:
        val = float(m_tn.group(1))
        time_limit_s = val * 60.0 if m_tn.group(2).startswith("分") else val

    speed_limit_mps = DEFAULT_SPEED_LIMIT_MPS
    m_sp = _SPEED_RE.search(ocr)
    if m_sp:
        kmh = float(m_sp.group(1))
        if 5.0 <= kmh <= 120.0:
            speed_limit_mps = kmh / 3.6

    is_slot, bq, b_letter, unit_num, compass = _extract_location_meta(loc_phrase)
    confirmed = (
        len(ocr) >= 12
        and bool(time_phrase)
        and bool(loc_phrase)
        and (is_slot or len(loc_phrase) >= 3)
        and bool(action_phrase)
    )
    return TextNavSpec(
        ocr_text=ocr,
        time_phrase=time_phrase,
        location_phrase=loc_phrase,
        action_phrase=action_phrase,
        time_limit_s=time_limit_s,
        speed_limit_mps=speed_limit_mps,
        is_parking_slot=is_slot,
        building_query=bq,
        building_letter=b_letter,
        unit_num=unit_num,
        compass=compass,
        confirmed=confirmed,
    )


def match_building(spec: TextNavSpec, buildings: list):
    """将解析出的目标地点匹配到 static_data.vla_extension.buildings 中最吻合的建筑。"""
    if not buildings or spec.is_parking_slot:
        return None

    loc = spec.location_phrase
    bq = spec.building_query

    # 1) 精确子串匹配（最稳）
    exact = [b for b in buildings if b.name and (b.name in loc or (bq and bq in b.name))]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return max(exact, key=lambda b: len(b.name))

    # 2) 按楼栋字母 + 共享字符数打分（容忍 1~2 字 OCR 误差，如“锦江华庭B栋”->“锦汇华庭B栋”）
    best_b = None
    best_score = -1.0
    for b in buildings:
        name = b.name or ""
        score = 0.0
        if spec.building_letter:
            if f"{spec.building_letter}栋" in name.upper() or name.upper().endswith(spec.building_letter):
                score += 10.0
            else:
                score -= 4.0
        common = sum(1 for ch in set(bq or loc) if ch in name)
        score += common / max(1, len(name)) * 5.0
        if score > best_score:
            best_score = score
            best_b = b
    return best_b if best_score > 1.0 else None


def normalize_sticker_id(raw: str) -> str | None:
    """将 OCR 读出的贴纸编号统一归一化为 'X-NN'（如 'B03' / 'B-3' / '8-04' -> 'B-03'/'B-04'）。"""
    if not raw:
        return None
    s = normalize_ocr_text(raw).upper()
    # 常见单字形近修复：贴纸号必以字母开头，仅修复孤立的 '8-NN' -> 'B-NN'
    s = re.sub(r"(?<![A-Z0-9])8(?=[-_—–]\d{1,2}\b)", "B", s)
    m = _STICKER_RE.search(s)
    if not m:
        return None
    letter = m.group(1).upper()
    num = int(m.group(2))
    # 场内不存在 *-00 车辆，全局拒收车顶背面镜像误读产出的 B-00/C-00
    if num <= 0 or num > 99:
        return None
    return f"{letter}-{num:02d}"


def extract_rule_codes(lines: list[str]) -> set[str]:
    """提取规则牌原始文本中出现的所有有效两位 Rxx 编号（用于防止只解出 R01 就早锁漏掉 R02）。"""
    codes: set[str] = set()
    for raw in lines:
        s = normalize_ocr_text(raw)
        for m in _RULE_CODE_RE.finditer(s):
            nc = _normalize_rule_code(m.group(1))
            if nc is not None:
                codes.add(nc)
    return codes


def parse_function_zone_rules(lines: list[str]) -> list[ZoneRule]:
    """解析功能区入口规则牌多行文本（如 ['R01不允许蓝色小轿车', 'R02禁止三轮车']）。"""
    rules: list[ZoneRule] = []
    # 先合并没有 Rxx 前缀的续行（去重断行处重复数字，如 'R02' + '2禁止三轮车' -> 'R02禁止三轮车'）
    merged: list[str] = []
    for raw in lines:
        s = normalize_ocr_text(raw)
        if not s:
            continue
        if _RULE_CODE_RE.search(s) or not merged:
            merged.append(s)
        else:
            if merged[-1] and s[0].isdigit() and merged[-1][-1] == s[0] and _RULE_CODE_RE.fullmatch(merged[-1]):
                s = s[1:]
            merged[-1] += s

    for idx, line in enumerate(merged, 1):
        m_code = _RULE_CODE_RE.search(line)
        norm_code = _normalize_rule_code(m_code.group(1)) if m_code else None
        code = norm_code if norm_code is not None else f"R{idx:02d}"
        body = line[m_code.end():] if m_code else line

        # 极性判定：仅允许 / 只允许 vs 禁止 / 不允许 / 不得（含实测高频形近字兜底）
        if any(k in body for k in ("仅允许", "只允许", "仅限", "只限")):
            polarity = "allow_only"
        elif any(k in body for k in ("禁止", "不允许", "不得", "禁停", "严禁", "不准", "单止", "量止", "禁正", "不充许")):
            polarity = "forbid"
        else:
            continue

        # 车型特征优先（三轮车，含实测 OCR 形近字兜底）
        if any(k in body for k in ("三轮", "突突", "摩的", "三检车", "三单车", "三轻车", "三转车", "三枪车", "三论车")):
            rules.append(ZoneRule(code, polarity, "vehicle_type", "tricycle", line))
            continue

        # 颜色特征
        matched_color = ""
        for cn, en in _COLOR_MAP.items():
            if cn in body:
                matched_color = en
                break
        if matched_color:
            rules.append(ZoneRule(code, polarity, "color", matched_color, line))
    return rules
