# -*- coding: utf-8 -*-
"""
cost_model.py — 产地→莆田运费计入采购价 成本模型（2026-10-16 用户确认方案）
================================================================================
逐件算法链路（与用户 6 点确认一致）：

1. 售卖/采购单位：由美客多怎么卖 + 1688 链接单选/多选决定（上层传入 unit_count）。
2. 箱规：
   - 厂家/1688 详情有箱规(外箱尺寸+装箱数) -> 直接用，除数=实际装箱数。
   - 没有 -> 按单件尺寸估 50 件/箱外箱（排布假设 5×5×2，标"估算"）。
3. 单件体积 / 体积重：
   - 单件体积 = 外箱体积 ÷ 实际装箱数。
   - 体积重   = 单件体积 ÷ vol_divisor（按厂家实际运输方式：陆运/快递，
     不默认空运6000；抓不到方式时默认 6000 并标"待确认/可改"）。
4. 产地→莆田每件运费（理解C）：
   - 优先：1688 页面写的"发莆田运费" ÷ 实际箱数 = 每件运费。
   - 兜底：页面没写 -> 用厂家实际运输方式/费率 × 体积重估算，标"待确认"。
5. 落进采购价：T = 1688 单件价 + 产地→莆田每件运费（国际段 R/S 另列）。
6. 重算：用新 T 重算投产比/毛利；用单件体积重算配重比 AO（≤1000 红线）。

注意：本沙箱出网被 MLM/1688 403 拦，本模块供【用户本机】跑（采集器 mlmx_collector_v2.py 调用）。
      所有缺失输入一律返回 None 并标"待确认"，绝不编造。
"""
import sys
sys.path.insert(0, r"D:\ai-tools\boxspec_extractor")
import boxspec as bx


def resolve_boxspec(single_dims, manufacturer_boxspec=None, est_pack=50, est_arr=(5, 5, 2)):
    """
    解析箱规。
    single_dims: (l,w,h) cm 单件尺寸，或 None。
    manufacturer_boxspec: dict{'carton_l_cm','carton_w_cm','carton_h_cm','pack_qty'} 或 None。
    返回 dict: carton_l/w/h_cm, pack_qty, per_unit_vol_cm3, source, estimated(bool)
    """
    out = {"carton_l_cm": None, "carton_w_cm": None, "carton_h_cm": None,
           "pack_qty": None, "per_unit_vol_cm3": None, "source": "", "estimated": False}
    if manufacturer_boxspec and manufacturer_boxspec.get("carton_l_cm") \
            and manufacturer_boxspec.get("pack_qty"):
        out["carton_l_cm"] = manufacturer_boxspec["carton_l_cm"]
        out["carton_w_cm"] = manufacturer_boxspec["carton_w_cm"]
        out["carton_h_cm"] = manufacturer_boxspec["carton_h_cm"]
        out["pack_qty"] = manufacturer_boxspec["pack_qty"]
        out["source"] = "厂家/1688箱规"
        # 单件体积 = 外箱体积 ÷ 装箱数
        cv = out["carton_l_cm"] * out["carton_w_cm"] * out["carton_h_cm"]
        out["per_unit_vol_cm3"] = round(cv / out["pack_qty"], 1)
    elif single_dims and all(single_dims):
        l, w, h = single_dims
        a, b, c = est_arr  # 默认 5×5×2 = 50 件
        out["carton_l_cm"] = round(l * a, 1)
        out["carton_w_cm"] = round(w * b, 1)
        out["carton_h_cm"] = round(h * c, 1)
        out["pack_qty"] = est_pack
        out["source"] = f"按单件尺寸估{est_pack}/箱(排布{a}×{b}×{c}，估算)"
        out["estimated"] = True
        cv = out["carton_l_cm"] * out["carton_w_cm"] * out["carton_h_cm"]
        out["per_unit_vol_cm3"] = round(cv / est_pack, 1)
    else:
        out["source"] = "无箱规且无单件尺寸->待确认"
    return out


def unit_volume_weight(per_unit_vol_cm3, vol_divisor=6000, divisor_assumed=True):
    """
    单件体积重(kg) = 单件体积(cm3) ÷ vol_divisor。
    vol_divisor 按厂家实际运输方式：陆运/快递（不默认空运6000）；
    抓不到方式时默认 6000 并 divisor_assumed=True（标待确认）。
    """
    if not per_unit_vol_cm3:
        return None, divisor_assumed
    return round(per_unit_vol_cm3 / vol_divisor, 4), divisor_assumed


def unit_freight_putian(page_freight_to_putian, pack_qty, vol_weight=None,
                        manufacturer_rate_per_kg=None, method="陆运/快递(默认)"):
    """
    产地→莆田每件运费（理解C）：
    - page_freight_to_putian 已知（1688页面发莆田运费，单位：元/箱或元/订单） ->
      每件 = page_freight ÷ 实际装箱数。  【优先，不标待确认】
    - 否则 -> 体积重 × 厂家费率 兜底；费率未知则默认估算并标"待确认"。
    返回 (unit_freight, note)
    """
    if pack_qty and page_freight_to_putian not in (None, 0):
        uf = round(page_freight_to_putian / pack_qty, 3)
        return uf, f"页面运费{page_freight_to_putian}元÷{pack_qty}箱={uf}元/件(优先)"
    # 兜底
    if vol_weight and manufacturer_rate_per_kg not in (None, 0):
        uf = round(vol_weight * manufacturer_rate_per_kg, 3)
        return uf, f"兜底:体积重{vol_weight}kg×费率{manufacturer_rate_per_kg}元/kg={uf}元/件(待确认)"
    if vol_weight:
        return None, f"兜底:体积重{vol_weight}kg，但厂家费率未知->每件运费待确认(需补费率)"
    return None, "无页面运费且无体积重->每件运费待确认"


def landed_procurement(offer_price_each, unit_freight, freight_note=""):
    """
    T(预计采购价) = 1688单件价 + 产地→莆田单件运费。
    若 unit_freight 为 None，则 T=单件价，运费标待确认。
    """
    if unit_freight is None:
        return round(offer_price_each, 2), f"{freight_note}；T=单件价(运费待确认)"
    T = round(offer_price_each + unit_freight, 2)
    return T, f"{freight_note}；T={offer_price_each}+{unit_freight}={T}"


def recompute_ao(single_weight_kg, per_unit_vol_cm3):
    """配重比 AO = 实重(kg) ÷ 单件体积(m3)。超300/1000 判重货（按模板红线）。"""
    if not (single_weight_kg and per_unit_vol_cm3):
        return None
    ao = round(single_weight_kg / (per_unit_vol_cm3 / 1e6), 1)
    return ao


def compute_cost(item):
    """
    汇总单件成本模型。item 字段：
      offer_price_each, single_dims(l,w,h), single_weight_kg,
      manufacturer_boxspec(dict|None), page_freight_to_putian,
      manufacturer_rate_per_kg, vol_divisor, commission_rate, ml_price_mxn, mxn_to_cny
    返回结构化 dict（含 T、AO、单件运费、各步备注）。
    """
    bs = resolve_boxspec(item.get("single_dims"), item.get("manufacturer_boxspec"))
    vw, div_assumed = unit_volume_weight(bs["per_unit_vol_cm3"],
                                         item.get("vol_divisor", 6000),
                                         item.get("divisor_assumed", True))
    uf, fnote = unit_freight_putian(item.get("page_freight_to_putian"),
                                    bs["pack_qty"], vw,
                                    item.get("manufacturer_rate_per_kg"))
    T, tnote = landed_procurement(item.get("offer_price_each", 0), uf, fnote)
    ao = recompute_ao(item.get("single_weight_kg"), bs["per_unit_vol_cm3"])
    return {
        "boxspec": bs,
        "vol_weight_kg": vw,
        "vol_divisor_assumed": div_assumed,
        "unit_freight": uf,
        "freight_note": fnote,
        "T_landed_procurement": T,
        "T_note": tnote,
        "AO": ao,
    }


# ============================================================================
# 2026-10-19 新增：按快递分区价估算「产地 → 莆田(福建)」运费
# ----------------------------------------------------------------------------
# 莆田属福建。以下为 2026 年三通一达公开发布的分区价（寄往福建到件价），单位 元/kg。
# 数据来源：物通网《2026 快递收费标准》（中通/申通/韵达/圆通）。
# 说明：1688 详情页的 ship_fee 是发往买家默认地址的费，≠发莆田；故这里按真实分区价重估。
#       所有结果均标"估算"，实际以承运商给的协议价为准（用户授权 AI 预估）。
CARRIER_TO_FUJIAN = {
    "中通": (10, 7),    # (首重1kg, 续重/kg)
    "申通": (8, 4),
    "韵达": (9, 4),
    "圆通": (15, 12),
}
PACK_WEIGHT_KG = 0.4        # 每箱纸箱+填充约 0.4kg
EST_PACK_QTY = 50           # 默认 50 件/箱
EST_SHIP_DENSITY = 250.0    # 装箱密度 kg/m³（用于体积重与 AO 估算，典型汽配小件）


def estimate_box(origin_prov, unit_weight_g, pack_qty=EST_PACK_QTY, pack_w=PACK_WEIGHT_KG):
    """整箱实重(kg) = 单件重×件数 + 包装。返回 (box_kg, note)。"""
    box_kg = (unit_weight_g or 0) / 1000.0 * pack_qty + pack_w
    return round(box_kg, 3), f"{pack_qty}件×{unit_weight_g}g+包装{pack_w}kg={box_kg:.2f}kg"


def estimate_putian_freight(origin_prov, box_kg, carrier="中通", dest="福建"):
    """
    按分区价估算整箱 产地→莆田 运费（元）。取「实重」与「体积重」之大者计费。
    体积重（抛比6000）：箱体积≈实重/装箱密度。
    返回 dict: {carrier, box_freight, per_unit_freight, chargeable_kg, vol_weight_kg, note}
    """
    import math
    if box_kg is None or box_kg <= 0:
        return None
    vol_m3 = box_kg / EST_SHIP_DENSITY
    vol_weight = round(vol_m3 * 1e6 / 6000, 3)      # 体积重 kg
    chargeable = max(box_kg, vol_weight)
    first, add = CARRIER_TO_FUJIAN.get(carrier, CARRIER_TO_FUJIAN["中通"])
    add_units = math.ceil(chargeable - 1) if chargeable > 1 else 0
    freight = first + add * add_units
    pu = round(freight / EST_PACK_QTY, 3)
    note = (f"{carrier}寄{dest} 首重{first}+续重{add}×{add_units}kg(计重{chargeable:.2f}kg,"
            f"实重{box_kg:.2f}/体积重{vol_weight:.2f})={freight}元/箱,{pu}元/件(估算)")
    return {"carrier": carrier, "box_freight": freight, "per_unit_freight": pu,
            "chargeable_kg": round(chargeable, 2), "vol_weight_kg": vol_weight, "note": note}


def estimate_ao_from_density(unit_weight_kg, density=EST_SHIP_DENSITY):
    """AO 配重比估算：装箱密度≈ 实重/体积 → AO≈密度。标估算，待箱规实测。"""
    return round(density, 1) if unit_weight_kg else None


if __name__ == "__main__":
    print("=== 成本模型自测（2026-10-16 确认方案）===\n")
    # 例1：页面有运费（理解A优先）本田马达头类，1688单件25，厂家箱规50/箱，页面发莆田运费¥30
    ex1 = {
        "offer_price_each": 25.0,
        "single_dims": None,
        "single_weight_kg": 0.5,
        "manufacturer_boxspec": {"carton_l_cm": 40, "carton_w_cm": 30,
                                  "carton_h_cm": 25, "pack_qty": 50},
        "page_freight_to_putian": 30.0,
        "manufacturer_rate_per_kg": None,
        "vol_divisor": 6000, "divisor_assumed": True,
    }
    r1 = compute_cost(ex1)
    print("[例1] 页面有运费(理解A优先): 1688¥25 + 运费¥30÷50")
    print(f"  外箱={r1['boxspec']['carton_l_cm']}x{r1['boxspec']['carton_w_cm']}x{r1['boxspec']['carton_h_cm']}cm "
          f"装箱={r1['boxspec']['pack_qty']} 单件体积={r1['boxspec']['per_unit_vol_cm3']}cm3")
    print(f"  单件运费={r1['unit_freight']}元  运费备注={r1['freight_note']}")
    print(f"  T(采购价)={r1['T_landed_procurement']}元  AO={r1['AO']}\n")

    # 例2：页面没写运费，兜底用体积重×厂家费率
    ex2 = dict(ex1); ex2["page_freight_to_putian"] = None; ex2["manufacturer_rate_per_kg"] = 2.0
    r2 = compute_cost(ex2)
    print("[例2] 页面没运费(理解B兜底): 体积重×¥2/kg")
    print(f"  单件体积重={r2['vol_weight_kg']}kg  单件运费={r2['unit_freight']}元(待确认)")
    print(f"  T(采购价)={r2['T_landed_procurement']}元  AO={r2['AO']}\n")

    # 例3：啥都没有 -> 全待确认（守不编造）
    ex3 = {"offer_price_each": 25.0, "single_dims": None, "single_weight_kg": None,
           "manufacturer_boxspec": None, "page_freight_to_putian": None,
           "manufacturer_rate_per_kg": None}
    r3 = compute_cost(ex3)
    print("[例3] 无任何箱规/运费 -> 守不编造，运费待确认")
    print(f"  单件运费={r3['unit_freight']}  T={r3['T_landed_procurement']}  AO={r3['AO']} 箱规={r3['boxspec']['source']}")
