#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
利润公式回归测试：用 墨西哥选品-26.11.17版.xlsx 里 WPS 已算好的缓存值做黄金基准。
跑法：python tests/test_profit.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "server"))
from profit_261117 import compute  # noqa: E402

# (行号, volume, weight, purchase U, price V, commission W,
#  期望 Y, Z, AA, AB, AC, AD, AP, AQ)
GOLD = [
    (7,  462.00, 0.410, 16.8, 218, 0.16,  93.4819, -27.2131, -0.3671, 16.6675, 0.2249, 0.8829,  887.4459, "是"),
    (8,  315.00, 0.105, 13.7, 183, 0.16,  83.9240,   2.1387,  0.0344, 12.4471, 0.2000, 0.8234,  333.3333, "是"),
    (9,  641.25, 0.500, 16.2, 204, 0.14,  85.7011, -38.9509, -0.5616, 14.1942, 0.2046, 0.7437,  779.7271, "是"),
    (10, 672.00, 0.770, 12.6, 186, 0.18,  88.3517, -72.9518, -1.1536, 10.3825, 0.1642, 0.6645, 1145.8333, "是"),
    (11, 780.00, 0.075,  7.3, 165, 0.18,  82.2095,   6.7394,  0.1201, 11.4801, 0.2046, 1.0620,   96.1538, "否"),
    (12, 312.00, 0.220, 14.0, 220, 0.18,  98.2960,  -3.5842, -0.0479, 19.6586, 0.2628, 1.2762,  705.1282, "是"),
    (13, 453.75, 0.340,  9.1, 188, 0.18,  88.9366, -19.8079, -0.3099, 16.2471, 0.2542, 1.4582,  749.3113, "是"),
]

KEYS = ["Y_销售费", "Z_空运毛利", "AA_空运毛利率", "AB_海运毛利",
        "AC_海运毛利率", "AD_投产比", "AP_配重比"]

fails = 0
for row in GOLD:
    n, vol, w, u, v, cm = row[:6]
    exp = row[6:14]
    got = compute({"volume": vol, "length": 1, "width": 1, "height": 1,
                   "weight": w, "purchase": u, "price": v, "commission": cm})
    for k, e in zip(KEYS, exp[:7]):
        g = got[k]
        if g is None or abs(g - e) > 5e-4:
            print("FAIL 行%d %-10s 期望 %.4f 实际 %s" % (n, k, e, g))
            fails += 1
    if got["AQ_重货"] != exp[7]:
        print("FAIL 行%d AQ 期望 %s 实际 %s" % (n, exp[7], got["AQ_重货"]))
        fails += 1

# ---- 边界用例 ----
# V=298 走固定 35；V=299 走重量阶梯
g298 = compute({"volume": 1000, "length": 1, "width": 1, "height": 1, "weight": 0.5,
                "purchase": 10, "price": 298, "commission": 0.16})
g299 = compute({"volume": 1000, "length": 1, "width": 1, "height": 1, "weight": 0.5,
                "purchase": 10, "price": 299, "commission": 0.16})
assert g298["X_补费"] == 35, g298["X_补费"]
assert g299["X_补费"] == 85, g299["X_补费"]   # 0.5kg < 1kg -> 85

# 68kg 以上判超重
over = compute({"volume": 100000, "length": 1, "width": 1, "height": 1, "weight": 70,
                "purchase": 10, "price": 500, "commission": 0.16})
assert over["超重"] is True and over["可做"] is False

# 投产比红线：<400 比索要 >0.8（此例 AD≈0.64）
weak = compute({"volume": 2000, "length": 1, "width": 1, "height": 1, "weight": 0.2,
                "purchase": 15, "price": 300, "commission": 0.16})
assert weak["AD_投产比"] < 0.8 and weak["可做"] is False, weak["AD_投产比"]

# >=400 比索放宽到 >0.6（此例 AD≈0.70，若仍按 0.8 会被误毙）
loose = compute({"volume": 2000, "length": 1, "width": 1, "height": 1, "weight": 0.2,
                 "purchase": 35.4, "price": 450, "commission": 0.16})
assert 0.6 < loose["AD_投产比"] < 0.8 and loose["可做"] is True, (loose["AD_投产比"], loose["可做"])

# 配重比硬上限 1000，无例外（用户 2026-12-02 定死）
heavy = compute({"volume": 1000, "length": 1, "width": 1, "height": 1, "weight": 1.2,
                 "purchase": 15, "price": 450, "commission": 0.16})
assert heavy["AP_配重比"] > 1000 and heavy["可做"] is False, heavy["AP_配重比"]
assert "配重比" in heavy["原因"], heavy["原因"]

# 体积硬上限 2000cm³
bulky = compute({"volume": 2400, "length": 1, "width": 1, "height": 1, "weight": 0.3,
                 "purchase": 15, "price": 450, "commission": 0.16})
assert bulky["可做"] is False and "体积" in bulky["原因"], bulky["原因"]

# 边界：恰好 1000 / 恰好 2000 应放行（不超）
edge = compute({"volume": 2000, "length": 1, "width": 1, "height": 1, "weight": 2.0,
                "purchase": 15, "price": 450, "commission": 0.16})
assert abs(edge["AP_配重比"] - 1000) < 1e-6 and edge["可做"] is True, (edge["AP_配重比"], edge["原因"])

print("利润公式测试：%s（7 行黄金值 + 7 组边界）" % ("全部通过" if fails == 0 else "%d 项失败" % fails))
sys.exit(1 if fails else 0)
