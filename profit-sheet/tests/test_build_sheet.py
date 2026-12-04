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
NPASS = 0


def ck(cond, msg, extra=""):
    global NPASS
    if cond:
        NPASS += 1
        print("  PASS %s" % msg)
    else:
        FAIL.append(msg)
        print("  FAIL %s  %s" % (msg, extra))


ST = json.load(open(STYLE_PATH, encoding="utf-8"))

ITEMS = [
    {  # 数据齐全（第7行）
        "itemId": "MLM1111111111", "title": "Kit 175 piezas", "price": 769.08,
        "url": "https://articulo.mercadolibre.com.mx/MLM-1111111111-x",
        "seller": "Ajazz Shop", "shippingKind": "FULL本土",
        "repImage": "", "images": 1, "dir": "", "hashes": ["a"],
        "iso": "2026-12-03 09:00:00",
    },
    {  # 数据齐全（第8行）：专门验证公式行号替换，7 不能误留、常量 7 不能误改
        "itemId": "MLM3333333333", "title": "Remache M6", "price": 218.0,
        "url": "https://articulo.mercadolibre.com.mx/MLM-3333333333-z",
        "seller": "T", "shippingKind": "FULL本土",
        "repImage": "", "images": 0, "dir": "", "hashes": [],
        "iso": "2026-12-03 09:05:00",
    },
    {  # 数据缺失（第9行）
        "itemId": "MLM2222222222", "title": "Remache M8", "price": 318.0,
        "url": "https://articulo.mercadolibre.com.mx/MLM-2222222222-y",
        "seller": "T2", "shippingKind": "跨境(国际)",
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
    },
    "MLM3333333333": {
        "cn_name": "拉铆螺母M6(100只)", "category_es": "Herramientas",
        "category_cn": "五金工具", "material": "碳钢", "usage": "拉铆螺母",
        "supplier_url": "https://detail.1688.com/offer/999.html",
        "purchase": 8.5, "length": 14, "width": 10, "height": 3.3, "weight": 0.41,
        "pieces": 1,
    },
}

print("[1] 生成")
tmp = tempfile.mkdtemp()
out = os.path.join(tmp, "t.xlsx")
wb, written = build(ITEMS, PROC, out)
ws = wb["Sheet1"]

print("[2] 结构")
ck(ws.max_column == 46, "列数=46", ws.max_column)
ck(len(written) == 3, "写入3条", len(written))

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

print("[6] 公式列逐字对齐模板（行7）")
for letter, f in ST["formulas"].items():
    got = ws["%s7" % letter].value
    if got is None:
        continue
    ck(got == _retarget(f, 7), "公式 %s7 与模板一致" % letter, "%r != %r" % (got, _retarget(f, 7)))
ck(ws["Q7"].value == "=N7*O7*P7", "Q7 体积公式")
ck("$S$5" in (ws["S7"].value or ""), "S7 保留绝对引用 $S$5")

print("[6b] 第8行：行号全部替换、常量一个都不能动")
bad8 = []
for letter, f in ST["formulas"].items():
    got = ws["%s8" % letter].value
    want = _retarget(f, 8)
    if got != want:
        bad8.append(letter)
ck(not bad8, "12 个公式行号全部正确替换", bad8)
ck("R8>=7,146.5" in (ws["X8"].value or ""), "X8 阶梯常量 >=7 未被误改", ws["X8"].value)
ck("R8>=68,\"超重\"" in (ws["X8"].value or ""), "X8 超重阈值 68 未被误改")
ck("V8<299,35" in (ws["X8"].value or ""), "X8 补费阈值 299/35 未被误改")
ck("$S$5" in (ws["S8"].value or "") and "$T$5" in (ws["T8"].value or ""), "S8/T8 绝对引用保留")

print("[7] 数据不全的行不写公式 + 标待补（第9行）")
ck(all(ws["%s9" % L].value is None for L in ST["formulas"]), "行9 公式列全空",
   [L for L in ST["formulas"] if ws["%s9" % L].value is not None])
ck(ws["AE9"].value.startswith(ORIGIN), "行9 备注来源标识开头", ws["AE9"].value)
ck("待补" in (ws["AE9"].value or ""), "行9 标待补", ws["AE9"].value)
ck("跨境" in (ws["AE9"].value or ""), "行9 标注非FULL", ws["AE9"].value)

print("[8] 数据齐全行")
ck(ws["AE7"].value.startswith(ORIGIN), "行7 备注来源标识开头", ws["AE7"].value)
ck("临界点" in (ws["AE7"].value or ""), "行7 给采购价临界点", ws["AE7"].value)
ck(ws["AT7"].value == "是" and ws["AT9"].value == "否", "AT 进FULL店铺判定")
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

print("[12] 浮动图严格嵌格（12-03 用户拍板：WPS/Excel/腾讯文档全显示；DISPIMG 在腾讯文档渲染 #NAME? 已废）")
import zipfile as _zf
from PIL import Image as _PILImage
_img = os.path.join(tmp, "prod.png")
_PILImage.new("RGB", (1200, 675), (200, 30, 30)).save(_img)
_items2 = [{
    "itemId": "MLM4444444444", "title": "Con imagen", "price": 200.0,
    "url": "https://articulo.mercadolibre.com.mx/MLM-4444444444-x",
    "shippingKind": "FULL本土", "dir": tmp, "images": 1,
    "iso": "2026-12-03 10:00:00",
}]
_proc2 = {"MLM4444444444": dict(PROC["MLM1111111111"],
                               price_shot=_img, supplier_shot=_img)}
_out2 = os.path.join(tmp, "t2.xlsx")
build(_items2, _proc2, _out2)
_wb3 = openpyxl.load_workbook(_out2)
_ws3 = _wb3["Sheet1"]
_imgs = _ws3._images
ck(len(_imgs) == 3, "3 张图全部嵌入（AH/AI/AJ）", len(_imgs))
ROW_H_PT, COLS = 90, {"AH": 9.0, "AI": 9.0, "AJ": 13.0}
from openpyxl.utils.units import EMU_to_pixels as _e2p
bad = []
for im in _imgs:
    frm = im.anchor._from
    letter = {33: "AH", 34: "AI", 35: "AJ"}.get(frm.col, "?")
    box_w = COLS.get(letter, 9) * 7 + 5
    box_h = int(ROW_H_PT * 4 / 3)
    w = _e2p(im.anchor.ext.cx)
    h = _e2p(im.anchor.ext.cy)
    ox = _e2p(im.anchor._from.colOff)
    oy = _e2p(im.anchor._from.rowOff)
    if w > box_w or h > box_h or ox + w > box_w + 2 or oy + h > box_h + 2:
        bad.append("%s w%d h%d off%d,%d box%dx%d" % (letter, w, h, ox, oy, box_w, box_h))
ck(not bad, "每张图等比缩放+居中+严格在本格内不溢出", bad)
ck(_ws3["AH7"].value is None and _ws3["AI7"].value is None,
   "单元格里不再写 DISPIMG 公式（腾讯文档 #NAME? 根源）",
   (_ws3["AI7"].value, _ws3["AH7"].value))
_z = _zf.ZipFile(_out2)
ck(not [n for n in _z.namelist() if "cellimage" in n], "无 cellimages 部件（DISPIMG 方案已废）")

print("[13] 缺截图时对应列无图 + AE 注明待补")
_proc3 = {"MLM4444444444": dict(PROC["MLM1111111111"])}
_out3 = os.path.join(tmp, "t3.xlsx")
build(_items2, _proc3, _out3)
_wb4 = openpyxl.load_workbook(_out3)
_ws4 = _wb4["Sheet1"]
ck(len(_ws4._images) == 1, "只有 AI 产品图 1 张", len(_ws4._images))
ck("待补" in (_ws4["AE7"].value or "") and "1688价格截图" in (_ws4["AE7"].value or ""),
   "AE 注明 AH/AJ 待补", _ws4["AE7"].value)

print("[14] C 列按主表用户填法 = 中文类目")
ck(ws["C7"].value == "五金工具", "C7=五金工具(用户填法)", ws["C7"].value)

print("[11] 边界：0 条数据不崩")
wb2, w2 = build([], {}, os.path.join(tmp, "empty.xlsx"))
ck(len(w2) == 0 and wb2["Sheet1"].max_column == 46, "空数据仍保留完整表头")

print("\n结果：%s" % ("全部通过 (%d 项)" % NPASS if not FAIL else "%d 项失败" % len(FAIL)))
sys.exit(1 if FAIL else 0)
