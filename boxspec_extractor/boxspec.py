# -*- coding: utf-8 -*-
"""
箱规 / 规格提取器  boxspec.py
来源：融合 GitHub 模型
  - amazon_ml_challenge (Qwen2-VL 微调方案，正则基线 item_weight/item_volume)
  - SpecForge (pint 单位归一、确定性级联)
  - product_attribute_extraction_from_images (VLM 从商品图提取属性)
功能：从 商品标题 / 1688 规格文本 / OCR 文本 中提取 重量·体积·尺寸·外箱·装箱数，
      归一为 kg / cm / cm3，并算配重比 AO，直接替代 9.21 管线里"按重量开三次方反推体积"的估算。
注意：仅做规则解析 + 单位归一，不猜测；缺字段返回 None，由上层标"待确认"。
"""
import re
import pint

UREG = pint.UnitRegistry()
UREG.autoconvert_offset_to_baseunit = True

# ---- 正则（源自 amazon_ml_challenge 基线，已扩展中文/尺寸）----
RE_WEIGHT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:kg|千克|公斤|g|克|lb|oz|lbs)", re.I)
RE_WEIGHT_PAIR = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|千克|公斤|g|克|lb|oz|lbs)", re.I)
RE_VOLUME = re.compile(r"(\d+(?:\.\d+)?)\s*(ml|l|毫升|升|L)", re.I)
# 尺寸: 12.6x12.6x12.6 cm / 12.6*12.6*12.6cm / 长12.6宽12.6高12.6cm / 12.6×12.6×12.6
RE_DIMS_X = re.compile(r"(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(cm|毫米|mm|厘米|m|米|inch|英寸)?", re.I)
RE_DIMS_CN = re.compile(r"长\s*(\d+(?:\.\d+)?)\s*[x×*]?\s*宽\s*(\d+(?:\.\d+)?)\s*[x×*]?\s*高\s*(\d+(?:\.\d+)?)\s*(cm|毫米|mm|厘米|m|米)?", re.I)
# 外箱 / 装箱: 外箱尺寸 50*40*30cm / 装箱: 50pcs/箱 / 50件/箱 / 1箱装50个
RE_CARTON = re.compile(r"(?:外箱|箱子|包装箱)\s*(?:尺寸)?\s*[:：]?\s*(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*[x×*]\s*(\d+(?:\.\d+)?)\s*(cm|毫米|mm|厘米)?", re.I)
RE_PACK = re.compile(r"(\d+(?:\.\d+)?)\s*(?:pcs|件|个|只|支)?\s*/?\s*(?:箱|carton|ctn|box)", re.I)
RE_PACK_CN = re.compile(r"(?:每箱|装箱|1箱装|箱装)\s*(\d+(?:\.\d+)?)\s*(?:pcs|件|个|只|支|个/箱)?", re.I)


def _to_kg(value, unit):
    unit = unit.lower()
    q = UREG(f"{value} { {'kg':'kg','千克':'kg','公斤':'kg','g':'g','克':'g','lb':'lb','lbs':'lb','oz':'oz'}.get(unit, unit) }")
    return q.to('kg').magnitude


def _to_cm(value, unit):
    unit = (unit or 'cm').lower()
    mp = {'cm':'cm','厘米':'cm','毫米':'mm','mm':'mm','m':'m','米':'m','inch':'inch','英寸':'inch'}
    q = UREG(f"{value} {mp.get(unit, 'cm')}")
    return q.to('cm').magnitude


def extract_boxspec(text, title=""):
    """输入一段规格文本(可含标题)，返回结构化箱规 dict。缺失字段为 None。"""
    src = f"{title}\n{text}" if text else title
    out = {
        "weight_kg": None, "vol_cm3": None,
        "l_cm": None, "w_cm": None, "h_cm": None,
        "carton_l_cm": None, "carton_w_cm": None, "carton_h_cm": None,
        "pack_qty": None, "ao": None, "source": src.strip()[:200],
    }
    # 重量
    m = RE_WEIGHT_PAIR.search(src)
    if m:
        try: out["weight_kg"] = round(_to_kg(float(m.group(1)), m.group(2)), 4)
        except Exception: pass
    # 容量（液体，转 cm3）
    m = RE_VOLUME.search(src)
    if m:
        try:
            v = float(m.group(1)); u = m.group(2).lower()
            out["vol_cm3"] = round(UREG(f"{v} { 'ml' if u in ('ml','毫升') else 'liter'}").to('milliliter').magnitude, 1)
        except Exception: pass
    # 产品尺寸
    for rx in (RE_DIMS_X, RE_DIMS_CN):
        m = rx.search(src)
        if m:
            try:
                vals = [float(m.group(i)) for i in (1, 2, 3)]
                unit = m.group(4)
                out["l_cm"], out["w_cm"], out["h_cm"] = [round(_to_cm(v, unit), 2) for v in vals]
            except Exception: pass
            break
    # 外箱尺寸
    m = RE_CARTON.search(src)
    if m:
        try:
            vals = [float(m.group(i)) for i in (1, 2, 3)]
            unit = m.group(4)
            out["carton_l_cm"], out["carton_w_cm"], out["carton_h_cm"] = [round(_to_cm(v, unit), 2) for v in vals]
        except Exception: pass
    # 装箱数
    for rx in (RE_PACK, RE_PACK_CN):
        m = rx.search(src)
        if m:
            try: out["pack_qty"] = int(float(m.group(1)))
            except Exception: pass
            break
    # 体积（优先产品实尺寸，否则用外箱×装箱数，否则容量）
    if out["l_cm"] and out["w_cm"] and out["h_cm"]:
        out["vol_cm3"] = round(out["l_cm"] * out["w_cm"] * out["h_cm"], 1)
    elif out["carton_l_cm"] and out["carton_w_cm"] and out["carton_h_cm"] and out["pack_qty"]:
        out["vol_cm3"] = round(out["carton_l_cm"] * out["carton_w_cm"] * out["carton_h_cm"] / out["pack_qty"], 1)
    # 配重比 AO = 重量(kg) / 体积(m3)
    if out["weight_kg"] and out["vol_cm3"]:
        out["ao"] = round(out["weight_kg"] / (out["vol_cm3"] / 1e6), 1)
    return out


if __name__ == "__main__":
    samples = [
        ("折叠平板支架", "重量 0.33kg 尺寸 12.6x12.6x12.6cm 外箱 50*40*30cm 装箱 50件/箱"),
        ("Deli 激光测距仪", "净重160g 尺寸 9.9*9.9*9.9 cm 每箱装 100个"),
        ("战术手电筒", "商品重量 0.2 千克 长10.6宽10.6高10.6厘米"),
        ("冰箱收纳盒14只装", "容量 2L 尺寸 20x15x10cm 1箱装 14个"),
        ("98件工具组", "毛重 3.5kg 外箱尺寸 45×32×22cm 装箱 4箱/件"),  # 反例: 重货
    ]
    print(f"{'品名':<16} {'重量kg':>8} {'尺寸cm':>16} {'外箱cm':>16} {'装箱':>5} {'体积cm3':>10} {'AO':>8}")
    for name, txt in samples:
        r = extract_boxspec(txt, name)
        dims = f"{r['l_cm']}x{r['w_cm']}x{r['h_cm']}" if r['l_cm'] else "-"
        cart = f"{r['carton_l_cm']}x{r['carton_w_cm']}x{r['carton_h_cm']}" if r['carton_l_cm'] else "-"
        print(f"{name:<14} {str(r['weight_kg']):>8} {dims:>16} {cart:>16} {str(r['pack_qty']):>5} {str(r['vol_cm3']):>10} {str(r['ao']):>8}")
