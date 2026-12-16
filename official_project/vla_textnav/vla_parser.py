"""套二 VLA · 入口3 文本导航专用指令解析模块（赛规附录 A.4 逐字切片 + 目标建筑匹配）。"""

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

# A.4 时间短语前缀：覆盖“在100秒内 / 最迟在100秒内 / 限时100秒内 / 在100秒时间限制内 / 100秒内”等改写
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

    building_letter = ""
    m_let = re.search(r"([A-Za-z])栋", loc)
    if not m_let:
        m_let = re.search(r"(?:楼|馆|区|座)([A-Za-z])", loc)
    if m_let:
        building_letter = m_let.group(1).upper()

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

    time_phrase = ""
    rest = ocr
    m_time = _TIME_RE.match(ocr)
    if m_time:
        time_phrase = m_time.group(0)
        rest = ocr[m_time.end():]
    else:
        m_t2 = re.search(r".{0,6}?\d+(?:\.\d+)?(?:秒钟?|分钟?)(?:时间)?(?:限制)?(?:以?内|之内)", ocr)
        if m_t2 and m_t2.start() <= 4:
            time_phrase = m_t2.group(0)
            rest = ocr[m_t2.end():]

    verb = ""
    m_verb = _VERB_RE.match(rest)
    if m_verb:
        verb = m_verb.group(1)
        after_verb = rest[m_verb.end():]
    else:
        after_verb = rest

    m_sep = _CLAUSE_SEP_RE.search(after_verb)
    if m_sep:
        loc_raw = after_verb[:m_sep.start()]
        tail_clause = after_verb[m_sep.start():]
    else:
        loc_raw = after_verb
        tail_clause = ""

    tail_act = ""
    m_ta = _TAIL_ACT_RE.search(loc_raw)
    if m_ta:
        tail_act = m_ta.group(1)
        loc_phrase = loc_raw[:m_ta.start()]
    else:
        loc_phrase = loc_raw

    if verb and tail_act and ("停" not in verb) and ("泊" not in verb):
        action_phrase = f"{verb}并{tail_act}{tail_clause}"
    else:
        action_phrase = f"{verb}{tail_act}{tail_clause}"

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

    exact = [b for b in buildings if b.name and (b.name in loc or (bq and bq in b.name))]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return max(exact, key=lambda b: len(b.name))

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
