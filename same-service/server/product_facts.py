"""Compare explicit product facts before accepting visually similar candidates."""
import re
import unicodedata


def normalized(value):
    return "".join(c for c in unicodedata.normalize("NFKD", str(value or "").lower())
                   if not unicodedata.combining(c))


PRODUCT_TYPES = {
    "手机夹": r"\b(?:soportes? (?:de|para) (?:telefonos?|celulares?|moviles?)|phone (?:clamps?|mounts?|holders?)|smartphone (?:clamps?|mounts?|holders?))\b|手机夹|手机支架",
    "三脚架": r"\b(?:tripodes?|tripods?)\b|三脚架|三角架",
    "随身酒壶": r"\b(?:petacas?|matraz|hip flask|liquor bottle)\b|随身酒壶|便携酒壶|扁酒壶",
    "玻璃桌防撞吸盘": r"\b(?:ventosas?(?: de| para)? (?:mesa|tablero)(?: de| para)? vidrio|glass table suction cups?)\b|玻璃桌.{0,8}吸盘|桌面防撞吸盘",
    "金属吸盘支架": r"\b(?:metal suction mounts?|metal suction cup holders?)\b|金属吸盘",
    "吸盘支架": r"\b(?:ventosas?|suction cup|suction mount)\b|吸盘",
    "切割打磨片": r"\b(?:discos? de corte|cutting discs?|cut-off wheels?|grinding discs?)\b|切割片|打磨片",
    "垫圈": r"\b(?:arandelas?|rondanas?|flat washers?)\b|垫圈|垫片",
    "雨刷": r"\b(?:limpiaparabrisas|wiper blades?)\b|雨刷|刮水器",
    "漏斗": r"\b(?:embudos?|funnels?)\b|漏斗",
    "阀门": r"\b(?:valvulas?|valves?)\b|阀门|球阀",
    "保险丝": r"\b(?:fusibles?|fuses?)\b|保险丝",
    "注射器": r"\b(?:jeringas?|syringes?)\b|注射器",
    "披萨切刀": r"\b(?:cortadores? de pizza|pizza cutters?)\b|披萨刀|披萨切刀",
    "转子": r"\b(?:rotores?|armaduras?|armatures?)\b|转子|电枢",
}
PURPOSES = {
    "装酒": r"\b(?:licor|whisky|whiskey|bebidas alcoholicas)\b|装酒|装烈酒",
    "吸附固定": r"\b(?:montaje por succion|suction mount)\b|吸附固定|吸盘支架",
}
MEASURES = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(ml|litros?|liters?|fl\s*oz|mm|cm|kg|g|v|w|pulgadas?)\b")
UNITS = {
    "ml": ("容量", 1), "litro": ("容量", 1000), "liter": ("容量", 1000),
    "floz": ("容量", 29.5735), "mm": ("尺寸", 1), "cm": ("尺寸", 10),
    "pulgada": ("尺寸", 25.4), "g": ("重量", 1), "kg": ("重量", 1000),
    "v": ("电压", 1), "w": ("功率", 1),
}


def facts(title, details=()):
    name = normalized(title)
    text = " ".join([name, *(normalized(line) for line in details)])
    types = [(hit.start(), label) for label, pattern in PRODUCT_TYPES.items()
             if (hit := re.search(pattern, name))]
    product_type = {min(types, key=lambda hit: hit[0])[1]} if types else set()
    uses = {label for label, pattern in PURPOSES.items() if re.search(pattern, text)}
    metrics = {}
    for number, unit in MEASURES.findall(text):
        key = unit.replace(" ", "")
        field, scale = UNITS.get(key, UNITS.get(key.rstrip("s"), ("", 0)))
        if field:
            metrics.setdefault(field, set()).add(round(float(number.replace(",", ".")) * scale, 2))
    return product_type, uses, metrics


def compare_facts(query, reference):
    query_types, query_uses, query_metrics = query
    library_types, library_uses, library_metrics = reference
    suction_types = {"吸盘支架", "玻璃桌防撞吸盘", "金属吸盘支架"}
    broad_suction_overlap = ("吸盘支架" in query_types | library_types
                             and bool(query_types & suction_types and library_types & suction_types))
    if query_types and library_types and query_types.isdisjoint(library_types) and not broad_suction_overlap:
        return "conflict", "产品类型不同"
    if query_uses and library_uses and query_uses.isdisjoint(library_uses):
        return "conflict", "用途不同"
    notes = []
    if query_types & library_types and not broad_suction_overlap:
        notes.append("已识别品类相符")
    if query_uses & library_uses:
        notes.append("用途一致")
    for field in sorted(query_metrics.keys() & library_metrics.keys()):
        left, right = query_metrics[field], library_metrics[field]
        aligned = any(abs(a - b) <= max(a, b) * 0.12 for a in left for b in right)
        if aligned:
            notes.append(field + "相近")
        elif field in {"容量", "电压", "功率"} and len(left) == len(right) == 1:
            return "conflict", field + "不同"
    return ("supported" if notes else "unknown"), "、".join(notes) or "图库资料不足"
