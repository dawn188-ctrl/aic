"""纯静态巡检专用解析模块：功能区规则牌解析 + 车辆贴纸编号归一化。"""

from dataclasses import dataclass
import re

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
    return re.sub(r"\s+", "", s)


def normalize_sticker_id(raw: str) -> str | None:
    """将 OCR 读出的贴纸编号统一归一化为 'X-NN'（如 'B03' / 'B-3' / '8-04' -> 'B-03'/'B-04'）。"""
    if not raw:
        return None
    s = normalize_ocr_text(raw).upper()
    s = re.sub(r"(?<![A-Z0-9])8(?=[-_—–]\d{1,2}\b)", "B", s)
    m = _STICKER_RE.search(s)
    if not m:
        return None
    letter = m.group(1).upper()
    num = int(m.group(2))
    if num <= 0 or num > 99:
        return None
    return f"{letter}-{num:02d}"


def extract_rule_codes(lines: list[str]) -> set[str]:
    """提取规则牌原始文本中出现的所有有效两位 Rxx 编号（防只解出 R01 早锁漏掉 R02）。"""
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

        if any(k in body for k in ("仅允许", "只允许", "仅限", "只限")):
            polarity = "allow_only"
        elif any(k in body for k in ("禁止", "不允许", "不得", "禁停", "严禁", "不准", "单止", "量止", "禁正", "不充许")):
            polarity = "forbid"
        else:
            continue

        if any(k in body for k in ("三轮", "突突", "摩的", "三检车", "三单车", "三轻车", "三转车", "三枪车", "三论车")):
            rules.append(ZoneRule(code, polarity, "vehicle_type", "tricycle", line))
            continue

        matched_color = ""
        for cn, en in _COLOR_MAP.items():
            if cn in body:
                matched_color = en
                break
        if matched_color:
            rules.append(ZoneRule(code, polarity, "color", matched_color, line))
    return rules
