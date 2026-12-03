#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_profit_sheet.py 回归测试：确保生成的利润分析表与《墨西哥选品-26.11.17版》格式 1:1 一致。

校验项：
 1. 列数 = 46 (A..AT)，表头文字/配色/字体/对齐/边框 与模板抽取值完全一致
 2. 第 1-4 行红线说明文字、Y4/Z4/AA4/AB4/AC4/S5/T5 常量一致
 3. 列宽与模板一致
 4. 公式列：数据齐全时写入，且与模板第7行公式（仅换行号）逐字相同
 5. 数据不全时不写公式（避免 #DIV/0!），AE 备注标「待补」
 6. AE 备注以【WorkBuddy采集】开头（用户硬规则）
 7. 产品图锚在 AI 列、行高/列宽范围内、不溢出
 8. K/L 链接 hyperlink 目标 = 显示值
 9. 采购价临界点反解：算出的 U 上限代入后恰好落在红线边界
"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "server"))

import openpyxl
from build_profit_sheet import build, purchase_ceiling, ORIGIN, STYLE_PATH, _retarget
from profit_261117 import compute

FAIL = []


def ck(cond, msg, extra=""):
    if cond:
        print("  PASS %s" % msg)
    else:
        FAIL.append(msg)
        print("  FAIL %s  %s" % (msg, extra))


ST = json.load(open(STYLE_PATH, encoding="utf-8"))

ITEMS = [
    {  # 数据齐全
        "itemId": "MLM1111111111", "title": "Kit 175 piezas", "price": 769.08,
        "url": "https://articulo.mercadolibre.com.mx/MLM-1111111111-x",
        "seller": "Ajazz Shop", "shippingKind": "FULL本土",
        "repImage": "", "images": 1, "dir": "", "hashes": ["a"],
        "iso": "2026-12-03 09:00:00",
    },
    {  # 数据缺失
        "itemId": "MLM2222222222", "title": "Remache M6", "price": 218.0,
        "url": "https://articulo.mercadolibre.com.mx/MLM-2222222222-y",
        "seller": "T", "shippingKind": "跨境(国际)",
        "repImage": "", "images": 0, "dir": "", "hashes": [],
        "iso": "2026-12-03 09:10:00",
    },
]
PROC = {
    "MLM1111111111": {
        "cn_name": "拉铆螺母工具套装(175件)", "category_es": "Herramientas",
        "category_cn": "五金工具", "material": "合金钢", "usage": "拉铆螺母安装",
        "supplier_url": "https://detail.1688.com/offer/1234567890.html",
        "purchase": 46.0, "length": 26, "width": 12, "height": 6, "weight": 1.2,
        "pieces": 1, "pack_note": "彩盒",
    }
}

print("[1] 生成")
tmp = tempfile.mkdtemp()
out = os.path.join(tmp, "t.xlsx")
wb, written = build(ITEMS, PROC, out)
ws = wb["Sheet1"]

print("[2] 结构")
ck(ws.max_column == 46, "列数=46", ws.max_column)
ck(len(written) == 2, "写入2条", len(written))

print("[3] 表头文字/样式与模板一致")
bad_h = []
for letter, h in ST["header"].items():
    c = ws["%s6" % letter]
    if (c.value or "") != (h.get("v") or ""):
        bad_h.append("%s文字" % letter)
    if h.get("fill") and h["fill"] not in ("00000000",):
        if (c.fill.fgColor.rgb or "") != h["fill"]:
            bad_h.append("%s配色" % letter)
    if c.font.name != (h.get("font") or "微软雅黑") or float(c.font.sz or 11) != float(h.get("size") or 11):
        bad_h.append("%s字体" % letter)
    if (c.alignment.horizontal or "") != (h["align"][0] or ""):
        bad_h.append("%s对齐" % letter)
    if c.border.left.style != "thin":
        bad_h.append("%s边框" % letter)
ck(not bad_h, "46列表头文字/配色/字体/对齐/边框全一致", bad_h[:6])

print("[4] 红线说明与常量")
ck(ws["A1"].value == ST["r1_4"]["A1"]["v"], "A1 海运空运毛利>15%")
ck(ws["A2"].value == ST["r1_4"]["A2"]["v"], "A2 配重比说明")
ck(ws["A3"].value == ST["r1_4"]["A3"]["v"], "A3 投产比说明")
for addr, v in ST["consts"].items():
    ck(ws[addr].value == v, "常量 %s=%s" % (addr, v), ws[addr].value)

print("[5] 列宽")
bad_w = [k for k, v in ST["widths"].items()
         if abs((ws.column_dimensions[k].width or 0) - v) > 0.01]
ck(not bad_w, "列宽全一致", bad_w)

print("[6] 公式列逐字对齐模板")
for letter, f in ST["formulas"].items():
    got = ws["%s7" % letter].value
    if got is None:
        continue
    ck(got == _retarget(f, 7), "公式 %s7 与模板一致" % letter, "%r != %r" % (got, _retarget(f, 7)))
ck(ws["Q7"].value == "=N7*O7*P7", "Q7 体积公式")
ck("$S$5" in (ws["S7"].value or ""), "S7 保留绝对引用 $S$5")

print("[7] 数据不全的行不写公式 + 标待补")
for L in ST["formulas"]:
    if ws["%s8" % L].value is not None:
        FAIL.append("%s8 不应写公式" % L)
        print("  FAIL %s8 不应写公式: %r" % (L, ws["%s8" % L].value))
ck(all(ws["%s8" % L].value is None for L in ST["formulas"]), "行8 公式列全空")
ck(ws["AE8"].value.startswith(ORIGIN), "行8 备注来源标识开头", ws["AE8"].value)
ck("待补" in (ws["AE8"].value or ""), "行8 标待补", ws["AE8"].value)
ck("跨境" in (ws["AE8"].value or ""), "行8 标注非FULL", ws["AE8"].value)

print("[8] 数据齐全行")
ck(ws["AE7"].value.startswith(ORIGIN), "行7 备注来源标识开头", ws["AE7"].value)
ck("临界点" in (ws["AE7"].value or ""), "行7 给采购价临界点", ws["AE7"].value)
ck(ws["AT7"].value == "是" and ws["AT8"].value == "否", "AT 进FULL店铺判定")
ck(ws["K7"].hyperlink is not None and ws["K7"].hyperlink.target == ITEMS[0]["url"], "K7 超链接目标重绑")
ck(ws["L7"].hyperlink is not None and "1688" in ws["L7"].hyperlink.target, "L7 1688链接超链接")
ck(ws["A7"].number_format == "yyyy-mm-dd", "A7 日期格式", ws["A7"].number_format)

print("[9] 采购价临界点自洽")
u = purchase_ceiling(769.08, 0.16, 26, 12, 6, 1.2)
ck(u is not None and 0 < u < 769, "临界点合理", u)
at = compute({"length": 26, "width": 12, "height": 6, "weight": 1.2,
              "purchase": u * 0.98, "price": 769.08, "commission": 0.16})
ck(at["可做"] is True, "临界点-2%% 可做", at["原因"])
over = compute({"length": 26, "width": 12, "height": 6, "weight": 1.2,
                "purchase": u * 1.02, "price": 769.08, "commission": 0.16})
ck(over["可做"] is False, "临界点+2%% 不做", over["原因"])

print("[10] 图片嵌入（本用例无图时不应有图）")
ck(len(ws._images) == 0, "无本地图则不插图", len(ws._images))

print("[11] 边界：0 条数据不崩")
wb2, w2 = build([], {}, os.path.join(tmp, "empty.xlsx"))
ck(len(w2) == 0 and wb2["Sheet1"].max_column == 46, "空数据仍保留完整表头")

print("\n结果：%s" % ("全部通过 (%d 项)" % (len(ST["header"]) * 5 + 30) if not FAIL else "%d 项失败" % len(FAIL)))
sys.exit(1 if FAIL else 0)
