#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
按《墨西哥选品-26.11.17版》表格格式产出利润分析表（副本，不动主表）。

设计原则（用户硬规则）：
- 列、表头文字、表头配色、公式、红线说明 一律照抄模板，不新增列、不改列名、不改版式。
- 只写副本：墨西哥选品-插件落表-<MMDD>.xlsx，用户核完再合主表。
- 主表 27MB 且图片以 DISPIMG 存在单元格里，openpyxl 保存会丢图 —— 所以绝不打开主表保存，
  只读它一次抽取样式（server/template_style.json），在新工作簿里 1:1 复原结构。

数据来源：
- D:/ai-tools/ml-same-item/data/items.jsonl        插件采集的美客多侧数据（必填，脚本产出）
- D:/ai-tools/ml-same-item/data/procurement.json   采购侧数据（采购价/尺寸/重量/1688链接等，人工或 1688 采集）
缺关键数据一律标「待补」，绝不用估算冒充实测；公式列在数据不全时不写，避免 #DIV/0! 误导。

图片（2026-12-03 用户拍板，覆盖同日早先的 DISPIMG 方案）：
- AH 阿里商家价格截图 / AI 产品图 / AJ 采购详情图 —— 浮动图严格嵌格：
  等比缩放到「格宽×行高」内、居中锚定本格、绝不溢出到相邻格。
  原因：DISPIMG 是 WPS 专有函数，腾讯文档在线预览渲染 #NAME?（用户截图实锤）；
  浮动图(标准 OOXML drawing) WPS/Excel/腾讯文档预览全都显示。
- 拿不到的图（如 1688 被风控截不了价格图）留空并在 AE 注明待补，绝不伪造。
- webp 一律转 png/jpg 再嵌（openpyxl 不认 webp）。

用法：
    python server/build_profit_sheet.py                  # 生成到桌面
    python server/build_profit_sheet.py --out D:/x.xlsx  # 指定输出
    python server/build_profit_sheet.py --dry            # 只打印不写文件
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.drawing.spreadsheet_drawing import AnchorMarker, OneCellAnchor
from openpyxl.drawing.xdr import XDRPositiveSize2D
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.units import pixels_to_EMU

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "data")
STYLE_PATH = os.path.join(HERE, "template_style.json")

# 数据行从第 7 行开始（1-4 红线说明与常量，5 必填标记，6 表头）
FIRST_ROW = 7
DEFAULT_COMMISSION = 0.16      # W 平台佣金+税金，模板全表统一 0.16
DEFAULT_DEV = "宋宇烨"          # E 开发员
ORIGIN = "【WorkBuddy采集】"     # AE 备注列来源标识（用户硬规则：必须在开头）

# 缺哪些字段会导致利润算不出来
CRITICAL = ("purchase", "length", "width", "height", "weight")
CN_LABEL = {
    "purchase": "预计采购价U", "length": "长", "width": "宽", "height": "高",
    "weight": "重量", "supplier_url": "1688采购链接", "cn_name": "产品中文名称",
}

THIN = Side(style="thin")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def load_style():
    with open(STYLE_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_items():
    p = os.path.join(DATA, "items.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    # 同 itemId 只留最后一条
    seen, uniq = {}, []
    for it in out:
        seen[it.get("itemId")] = it
    for k, v in seen.items():
        uniq.append(v)
    return uniq


def load_procurement():
    p = os.path.join(DATA, "procurement.json")
    if not os.path.exists(p):
        return {}
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def col_px(width):
    """Excel 列宽 -> 像素（Calibri 11 基准）"""
    if not width:
        return 68
    return int(width * 7 + 5)


def row_px(height_pt):
    return int((height_pt or 15) * 4 / 3)


def to_viewable(path, tmpdir):
    """webp 等 openpyxl 不认的格式转成 png；其余原样返回。"""
    if path.lower().endswith(".webp"):
        from PIL import Image
        out = os.path.join(tmpdir, os.path.splitext(os.path.basename(path))[0] + ".png")
        if not os.path.exists(out):
            Image.open(path).convert("RGB").save(out, format="PNG")
        return out
    return path


def embed_image(ws, path, row, col_letter, row_h_pt):
    """浮动图严格嵌格：等比缩放到「格宽×行高」内、居中锚定本格，绝不溢出。

    返回 (成功, 实际宽px, 实际高px)。失败（文件损坏等）返回 (False,0,0)，不塞假图。
    """
    try:
        img = XLImage(path)
    except Exception:
        return False, 0, 0
    w_px = col_px(ws.column_dimensions[col_letter].width or 9.0)
    h_px = row_px(row_h_pt)
    box_w, box_h = max(10, w_px - 4), max(10, h_px - 4)
    scale = min(box_w / img.width, box_h / img.height)
    img.width = max(1, int(img.width * scale))
    img.height = max(1, int(img.height * scale))
    off_x = max(0, (w_px - img.width) // 2)
    off_y = max(0, (h_px - img.height) // 2)
    marker = AnchorMarker(
        col=openpyxl.utils.column_index_from_string(col_letter) - 1, colOff=pixels_to_EMU(off_x),
        row=row - 1, rowOff=pixels_to_EMU(off_y),
    )
    img.anchor = OneCellAnchor(
        _from=marker,
        ext=XDRPositiveSize2D(pixels_to_EMU(img.width), pixels_to_EMU(img.height)),
    )
    ws.add_image(img)
    return True, img.width, img.height


def fill_from_style(cell, src, fill_color=None):
    cell.font = Font(name=src.get("font") or "微软雅黑", size=src.get("size") or 11,
                     bold=bool(src.get("bold")))
    if fill_color and fill_color not in ("00000000",):
        cell.fill = PatternFill(fill_type="solid", fgColor=fill_color)
    al = src.get("align") or [None, "center", True]
    # 严格照抄模板：模板该格没设水平对齐就不设，不擅自改版式
    cell.alignment = Alignment(horizontal=al[0], vertical=al[1],
                               wrap_text=bool(al[2]))


def first_local_image(item):
    d = item.get("dir")
    if not d or not os.path.isdir(d):
        return None
    files = sorted(f for f in os.listdir(d)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")))
    for f in files:
        p = os.path.join(d, f)
        if os.path.getsize(p) > 2000:
            return p
    return files and os.path.join(d, files[0]) or None


def build(items, proc, out_path, dry=False):
    st = load_style()
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    # 行高照抄主表 sheetFormatPr defaultRowHeight=24
    ws.sheet_format.defaultRowHeight = 24

    # --- 1-4 行：红线说明 + 汇率/运费常量（公式强依赖这些 $ 引用，必须带上） ---
    for rf in range(1, 5):
        src = st["r1_4"].get("A%d" % rf)
        if src:
            c = ws["A%d" % rf]
            c.value = src["v"]
            fill_from_style(c, {"font": src.get("font"), "size": src.get("size"),
                                "bold": src.get("bold"), "align": ["left", "center", False]})
    for addr, v in (st.get("consts") or {}).items():
        ws[addr] = v

    # --- 5 行：必填 / 公式不动 标记 ---
    for letter, v in (st.get("row5") or {}).items():
        if v is not None:
            ws["%s5" % letter] = v

    # --- 6 行：表头（文字+配色 照抄） ---
    for letter, h in (st.get("header") or {}).items():
        c = ws["%s6" % letter]
        c.value = h.get("v")
        fill_from_style(c, h, h.get("fill"))
        c.border = BORDER
    ws.row_dimensions[6].height = 70

    # --- 列宽照抄 ---
    for letter, w in (st.get("widths") or {}).items():
        ws.column_dimensions[letter].width = w

    # --- 数据行 ---
    row = FIRST_ROW
    written = []
    img_cells = []
    import tempfile as _tempfile
    tmpdir = _tempfile.mkdtemp(prefix="mlsame_img_")
    for it in items:
        item_id = it.get("itemId") or ""
        ext = proc.get(item_id) or {}
        price = it.get("price")
        missing = [k for k in CRITICAL if ext.get(k) in (None, "") and k != "purchase"]
        if ext.get("purchase") in (None, ""):
            missing.insert(0, "purchase")

        row_h = 90   # 图片要看得清：90pt≈120px，图严格嵌格内（用户 12-03 拍板浮动图方案）
        ws.row_dimensions[row].height = row_h

        iso = it.get("iso") or ""
        try:
            dt = datetime.strptime(iso[:10], "%Y-%m-%d")
        except Exception:
            dt = datetime.now()

        vals = {
            "A": dt,
            "B": ext.get("category_es") or "Construcción",
            # C 列表头虽写「海运/空运」，但主表用户实际填法 = 中文类目（建设/工具/汽车配件…）
            "C": ext.get("category_cn") or "",
            "D": ext.get("group") or "",
            "E": ext.get("dev") or DEFAULT_DEV,
            "F": item_id,
            "G": ext.get("sku") or "",
            "H": ext.get("cn_name") or "",
            "I": ext.get("material") or "",
            "J": ext.get("usage") or "",
            "M": ext.get("pieces") or 1,
            "N": ext.get("length"),
            "O": ext.get("width"),
            "P": ext.get("height"),
            "R": ext.get("weight"),
            "U": ext.get("purchase"),
            "V": price,
            "W": ext.get("commission") or DEFAULT_COMMISSION,
            "AE": "",   # 下面统一拼
            "AG": ext.get("brand") or "属性改为通用",
            "AL": ext.get("pack_note") or "",
            "AR": ext.get("category_es") or "Construcción",
            "AS": ext.get("category_cn") or "",
            "AT": "是" if it.get("shippingKind") == "FULL本土" else "否",
        }
        for letter, v in vals.items():
            if v is None or v == "":
                continue
            ws["%s%d" % (letter, row)] = v

        # 链接列：值 + hyperlink 目标重绑（模板旧样例残留超链接会跳错）
        for letter, url in (("K", it.get("url")), ("L", ext.get("supplier_url"))):
            if url:
                c = ws["%s%d" % (letter, row)]
                c.value = url
                c.hyperlink = url
                c.style = "Hyperlink"
                c.alignment = Alignment(vertical="center", wrap_text=True)

        # 公式列：数据齐全才写（模板公式原样，仅换行号）
        can_calc = not missing
        if can_calc:
            for letter, f in (st.get("formulas") or {}).items():
                if isinstance(f, str) and f.startswith("="):
                    # 只换行号：绝对引用 $S$5/$Y$4 一律不动
                    ws["%s%d" % (letter, row)] = _retarget(f, row)

        # 数据行样式
        for letter in (st.get("data") or {}):
            c = ws["%s%d" % (letter, row)]
            src = st["data"][letter]
            fill_from_style(c, src)
            c.border = BORDER
        ws["A%d" % row].number_format = "yyyy-mm-dd"
        for letter in ("AA", "AC"):
            ws["%s%d" % (letter, row)].number_format = "0.00%"
        for letter in ("S", "T", "U", "V", "Z", "AB", "AD", "AP"):
            ws["%s%d" % (letter, row)].number_format = "0.00"

        # 备注：按主表用户填法 = 采购细节在前（运费/贴标/下单备注式信息），判定一句带过。
        # 来源标识开头是硬规则（【WorkBuddy采集】）。
        notes = [ORIGIN]
        if ext.get("purchase") is not None:
            notes.append("1688采购价%.2f元" % ext["purchase"])
        if missing:
            notes.append("待补：" + "、".join(CN_LABEL.get(k, k) for k in missing))
        if ext.get("note"):
            notes.append(ext["note"])
        if not missing:
            try:
                from profit_261117 import compute
                r = compute({"length": ext["length"], "width": ext["width"],
                             "height": ext["height"], "weight": ext["weight"],
                             "purchase": ext["purchase"], "price": price,
                             "commission": vals["W"]})
                if r.get("可做"):
                    notes.append("红线全过→可做")
                else:
                    notes.append("不做：" + (r.get("原因") or "红线未过"))
            except Exception as e:
                notes.append("利润判定失败:%s" % e)
            u_max = purchase_ceiling(price, vals["W"],
                                    ext["length"], ext["width"], ext["height"], ext["weight"])
            if u_max is not None:
                notes.append("采购价临界点≤%.2f元" % u_max)
        if it.get("shippingKind") and it["shippingKind"] != "FULL本土":
            notes.append("配送=%s(非FULL本土，不作为选品依据)" % it["shippingKind"])
        ws["AE%d" % row] = "；".join(notes)

        # --- 图片三列：AH 阿里商家价格截图 / AI 产品图 / AJ 采购详情图 ---
        # 浮动图严格嵌格（等比缩放+居中+不溢出），WPS/Excel/腾讯文档预览全显示。
        # 拿不到的列留空并在 AE 注明，绝不伪造。
        cell_img = {
            "row": row,
            "AH": ext.get("price_shot"),     # 1688 价格截图（本机蓝鲸抓，抓不到=待补）
            "AI": first_local_image(it),     # 美客多产品图（插件已下载）
            "AJ": ext.get("supplier_shot"),  # 1688 采购详情图
            "item": item_id, "missing": missing,
        }
        no_shot, embedded = [], {}
        for col in ("AH", "AI", "AJ"):
            p_img = cell_img[col]
            if p_img and os.path.isfile(p_img):
                p_img = to_viewable(p_img, tmpdir)
                ok, w_i, h_i = embed_image(ws, p_img, row, col, row_h)
                if ok:
                    embedded[col] = (w_i, h_i)
                    continue
            cell_img[col] = None
            if col in ("AH", "AJ"):
                no_shot.append({"AH": "1688价格截图", "AJ": "1688采购详情图"}[col])
            elif col == "AI":
                no_shot.append("产品图")
        if no_shot:
            ws["AE%d" % row] = (ws["AE%d" % row].value or "") + \
                "；%s待补" % "、".join(no_shot)
        img_cells.append({"row": row, "item": item_id, "embedded": embedded})

        written.append({"row": row, "itemId": item_id, "price": price,
                        "missing": missing,
                        "shipping": it.get("shippingKind")})
        row += 1

    # 冻结窗格照模板（G34 是模板位置，数据少时退到表头下方）
    ws.freeze_panes = "G%d" % FIRST_ROW

    if dry:
        return wb, written
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wb.save(out_path)
    return wb, written


def _retarget(formula, row):
    """把模板第 7 行的公式改成第 row 行：只动裸行号 7，不动 $S$5 这类绝对引用。"""
    import re
    def repl(m):
        letter, rownum = m.group(1), m.group(2)
        if m.group(0).startswith("$"):
            return m.group(0)
        return "%s%s" % (letter, row) if rownum == "7" else m.group(0)
    return re.sub(r"(\$?[A-Z]{1,2})(\$?\d+)", lambda m: (
        m.group(0) if m.group(2).startswith("$") else
        ("%s%d" % (m.group(1), row) if m.group(2) == "7" else m.group(0))
    ), formula)


def purchase_ceiling(price, commission, L, W, H, R):
    """反解 U（采购价）上限：同时满足 海运毛利率>15% 且 投产比>阈值。

    AB = C0 - 1.05U,  C0 = (V-Y)*0.34 - S - 5 - 0.05*(4+S+1.5R) - 1.5R
    AD = AB/(U+S) > thr   =>  U < (C0 - thr*S)/(1.05+thr)
    AC = AB/(V*0.34) > 0.15 => U < (C0 - 0.051V)/1.05
    """
    from profit_261117 import (sea_price, weight_fee, sale_fee, RATE_SEA,
                               RATE_SEA_MARGIN, HANDLING, PACK_FEE)
    try:
        V = float(price); L = float(L); W = float(W); H = float(H); Rw = float(R)
    except (TypeError, ValueError):
        return None
    Q = L * W * H
    S = sea_price(Q)
    X, overweight = weight_fee(V, Rw)
    if overweight or X is None:
        return None
    Y = sale_fee(V, float(commission), X)
    C0 = (V - Y) * RATE_SEA - S - HANDLING - PACK_FEE * (4 + S + 1.5 * Rw) - 1.5 * Rw
    thr = 0.8 if V < 400 else 0.6
    u_ad = (C0 - thr * S) / (1.05 + thr) if (1.05 + thr) else None
    u_ac = (C0 - 0.15 * V * RATE_SEA_MARGIN) / 1.05
    cands = [u for u in (u_ad, u_ac) if u is not None]
    return max(0.0, min(cands)) if cands else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args(argv)

    items = load_items()
    proc = load_procurement()
    if not items:
        print("没有采集数据：%s 为空" % os.path.join(DATA, "items.jsonl"))
        return 2

    out = args.out or os.path.join(
        os.path.expanduser("~"), "Desktop",
        "墨西哥选品-插件落表-%s.xlsx" % datetime.now().strftime("%m%d"))

    _, written = build(items, proc, out, dry=args.dry)
    print("商品 %d 条 -> %s" % (len(written), "(dry)" if args.dry else out))
    for w in written:
        print("  行%d %s 售价%s 待补=%s" % (
            w["row"], w["itemId"], w["price"],
            "/".join(w["missing"]) or "无"))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    sys.exit(main())
