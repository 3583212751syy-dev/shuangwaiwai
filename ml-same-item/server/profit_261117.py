#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
墨西哥选品-26.11.17版 利润公式精确复刻（逐字对齐表内公式，勿改写）

表内公式（Sheet1，第7行起，$常量在 Y4/Z4/AA4/AB4/AC4/S5/T5）：
  Q  体积(cm³)      = N*O*P
  S  海运价格(元)   = Q/1000000*$S$5              $S$5=4500
  T  空运价格(元)   = R*$T$5                      $T$5=107
  X  不足299补35    = IF(V<299,35, 重量阶梯)
  Y  销售费(比索)   = (V*(W+9.06%)) + (X + (V-((V*(W+9.06%))+X))*$Y$4)   $Y$4=0.03
  Z  空运毛利(元)   = (V-Y)*$Z$4 - T - U - 5 - (U+2+2+T+R*1.5)*0.05 - R*1.5   $Z$4=0.34
  AA 空运毛利率     = Z/(V*$AA$4)                  $AA$4=0.34
  AB 海运毛利(元)   = (V-Y)*$AB$4 - S - U - 5 - (U+4+S+R*1.5)*0.05 - R*1.5   $AB$4=0.34
  AC 海运毛利率     = AB/(V*$AC$4)                 $AC$4=0.34
  AD 预估投产比     = AB/(U+S)
  AP 配重比         = R/(Q/1000000)
  AQ 是否算重货     = IF(AP>=300,"是","否")
"""
from __future__ import annotations

# ---- 表内常量（与 26.11.17 版 Y4/Z4/AA4/AB4/AC4/S5/T5 完全一致）----
RATE_EXTRA_TAX = 0.03    # Y4  销售费之外的附加税基
RATE_AIR = 0.34          # Z4  空运 比索->人民币
RATE_AIR_MARGIN = 0.34   # AA4 空运毛利率分母系数
RATE_SEA = 0.34          # AB4 海运 比索->人民币
RATE_SEA_MARGIN = 0.34   # AC4 海运毛利率分母系数
SEA_PRICE_PER_M3 = 4500  # S5  海运 元/m³
AIR_PRICE_PER_KG = 107   # T5  空运 元/kg
COMMISSION_TAX = 0.0906  # 佣金中的税金部分（表内硬编码 9.06%）
FIXED_FEE_LOW = 35       # V<299 固定补 35 比索
HANDLING = 5             # 每单固定操作费
PACK_FEE = 0.05          # 打包/贴标等杂费比例

# X 列重量阶梯（单位：比索），顺序不可乱
_WEIGHT_TIERS = [
    (68, None),          # "超重" -> 视为不可做
    (60, 578.0),
    (50, 473.0),
    (40, 384.5),
    (30, 277.5),
    (20, 261.0),
    (15, 206.5),
    (12, 181.0),
    (9, 160.5),
    (7, 146.5),
    (5, 132.5),
    (3, 114.0),
    (2, 108.0),
    (1, 97.5),
]
_WEIGHT_BASE = 85.0


def weight_fee(price, weight_kg):
    """X 列：不足 299 补 35 比索；否则按重量阶梯。返回 (值, 是否超重)。"""
    if price < 299:
        return FIXED_FEE_LOW, False
    for threshold, fee in _WEIGHT_TIERS:
        if weight_kg >= threshold:
            if fee is None:
                return None, True
            return fee, False
    return _WEIGHT_BASE, False


def sea_price(volume_cm3):
    """S 列"""
    return volume_cm3 / 1_000_000 * SEA_PRICE_PER_M3


def air_price(weight_kg):
    """T 列"""
    return weight_kg * AIR_PRICE_PER_KG


def sale_fee(price, commission, x_fee):
    """Y 列"""
    base = price * (commission + COMMISSION_TAX)
    return base + (x_fee + (price - (base + x_fee)) * RATE_EXTRA_TAX)


def compute(row):
    """
    row 需含: length, width, height (cm), weight (kg), purchase (U 元),
              price (V 比索), commission (W 小数)
    返回表内各列同名键 + 红线判定。
    """
    L = float(row["length"]); W = float(row["width"]); H = float(row["height"])
    R = float(row["weight"])
    U = float(row["purchase"])
    V = float(row["price"])
    Wc = float(row["commission"])

    # 已有实测体积时直接采用，避免长宽高反推误差
    Q = float(row["volume"]) if row.get("volume") else L * W * H
    S = sea_price(Q)
    T = air_price(R)
    X, overweight = weight_fee(V, R)

    out = {"Q_体积cm3": Q, "S_海运价": S, "T_空运价": T, "X_补费": X, "超重": overweight}
    if overweight:
        out.update({"可做": False, "原因": "重量>=68kg 超重，表内判定不可做"})
        return out

    Y = sale_fee(V, Wc, X)
    Z = (V - Y) * RATE_AIR - T - U - HANDLING - (U + 2 + 2 + T + R * 1.5) * PACK_FEE - R * 1.5
    AA = Z / (V * RATE_AIR_MARGIN) if V else None
    AB = (V - Y) * RATE_SEA - S - U - HANDLING - (U + 4 + S + R * 1.5) * PACK_FEE - R * 1.5
    AC = AB / (V * RATE_SEA_MARGIN) if V else None
    AD = AB / (U + S) if (U + S) else None
    AP = R / (Q / 1_000_000) if Q else None
    AQ = "是" if (AP is not None and AP >= 300) else "否"

    # ---- 选品红线（A1: 海运或空运毛利高于15%；A3: 投产比；配重比/体积：用户 2026-12-02 定死）----
    MAX_AO = 1000        # 配重比上限，无例外（覆盖旧"小件可超"口径）
    MAX_VOLUME = 2000    # 体积上限 cm³
    reasons = []
    if Q > MAX_VOLUME:
        reasons.append("体积%.0fcm³ 超 %d" % (Q, MAX_VOLUME))
    if AP is not None and AP > MAX_AO:
        reasons.append("配重比%.0f 超 %d" % (AP, MAX_AO))
    if not (AC is not None and AC > 0.15) and not (AA is not None and AA > 0.15):
        reasons.append("海运/空运毛利均未超15%%（海运%.1f%% 空运%.1f%%）" %
                       ((AC or 0) * 100, (AA or 0) * 100))
    thr = 0.8 if V < 400 else 0.6
    if AD is None or AD <= thr:
        reasons.append("投产比%.3f 未达%s" % (AD or 0, ">0.8(<400比索)" if V < 400 else ">0.6(>=400比索)"))

    out.update({
        "Y_销售费": Y, "Z_空运毛利": Z, "AA_空运毛利率": AA,
        "AB_海运毛利": AB, "AC_海运毛利率": AC, "AD_投产比": AD,
        "AP_配重比": AP, "AQ_重货": AQ,
        "可做": len(reasons) == 0,
        "原因": "；".join(reasons) if reasons else "",
    })
    return out


if __name__ == "__main__":
    demo = {"length": 14, "width": 10, "height": 3.3, "weight": 0.41,
            "purchase": 16.8, "price": 218, "commission": 0.16}
    for k, v in compute(demo).items():
        print("%-14s %s" % (k, round(v, 4) if isinstance(v, float) else v))
