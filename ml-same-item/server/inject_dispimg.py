#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""WPS DISPIMG 嵌入图注入器（照抄《墨西哥选品-26.11.17版》主表的真实存储结构）。

主表用户填法：AH/AI/AJ 图片 = 单元格里 =_xlfn.DISPIMG("ID_...",1)，图片存
xl/cellimages.xml（etc:cellImages）+ xl/media/*，靠 4 个部件工作：

1. xl/cellimages.xml          图片清单（name=DISPIMG ID，r:embed=rIdN）
2. xl/_rels/cellimages.xml.rels  rIdN -> media/imageN.png
3. [Content_Types].xml        Default png + Override /xl/cellimages.xml
   （ContentType=application/vnd.wps-officedocument.cellimage+xml）
4. xl/_rels/workbook.xml.rels Type="http://www.wps.cn/officeDocument/2020/cellImage"
   Target="cellimages.xml"（关键，缺了 WPS 不认）

用法（build_profit_sheet 先写 =_xlfn.DISPIMG 公式并保留 ID，保存后调用本函数注图）：
    inject_dispimg(path, [("AH7", img_a, "1688价格截图", pre_id_or_None), ...])
图片统一转 PNG；webp 也能进（PIL 解码）。
"""
from __future__ import annotations

import io
import os
import re
import uuid
import zipfile

CELLIMAGES_CT = "application/vnd.wps-officedocument.cellimage+xml"
CELLIMAGE_REL_TYPE = "http://www.wps.cn/officeDocument/2020/cellImage"

NS = ('xmlns:xdr="http://schemas.openxmlformats.org/drawingml/2006/spreadsheetDrawing" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
      'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:etc="http://www.wps.cn/officeDocument/2017/etCustomData"')


def _to_png(data: bytes):
    """任何 PIL 可读格式（jpg/webp/png）统一转 PNG，返回 (png_bytes, w, h)。

    w/h 是真实像素——必须写进 cellImage 的 <a:ext>（EMU=px*9525）。
    ⚠️ 教训（2026-12-03 用户截图打脸）：ext 写占位值 cx=1 cy=1 会渲染成 0 尺寸，
    表里显示"图片缺失"。主表每张图 ext 都是真实尺寸，必须照抄此填法。
    """
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    w, h = im.size
    if im.mode in ("RGBA", "RGB"):
        pass
    elif im.mode == "P":
        im = im.convert("RGBA")
    else:
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue(), w, h


def _load(path):
    with open(path, "rb") as f:
        return _to_png(f.read())


def inject_dispimg(xlsx_path, cell_imgs):
    """cell_imgs: [(cell_addr, image_path, descr, pre_id_or_None), ...]

    返回 {cell_addr: DISPIMG_ID}。pre_id 非空时沿用（公式已写进单元格的情形）。
    幂等：若文件里已有 cellimages.xml，则追加而不是重建。
    """
    # --- 1. 准备新图 ---
    new_imgs = []   # (id, descr, png_bytes, w_px, h_px)
    for cell, img_path, descr, *rest in cell_imgs:
        if not img_path or not os.path.isfile(img_path):
            continue
        disp_id = rest[0] if rest and rest[0] else "ID_" + uuid.uuid4().hex.upper()
        png, w_px, h_px = _load(img_path)
        new_imgs.append((disp_id, descr, png, w_px, h_px))

    with zipfile.ZipFile(xlsx_path) as z:
        names = z.namelist()
        contents = {n: z.read(n) for n in names}

    ct = contents["[Content_Types].xml"].decode("utf-8")
    wbrels = contents["xl/_rels/workbook.xml.rels"].decode("utf-8")
    has_cellimages = "xl/cellimages.xml" in contents

    if has_cellimages:
        ci_xml = contents["xl/cellimages.xml"].decode("utf-8")
        ci_rels = contents["xl/_rels/cellimages.xml.rels"].decode("utf-8")
        existing_media = [n for n in names if n.startswith("xl/media/")]
        # 已有 rId 清单
        used_rids = set(re.findall(r'Id="(rId\d+)"', ci_rels))
        rid_n = max(int(r[3:]) for r in used_rids) if used_rids else 0
        pic_id = 1
        for m in re.finditer(r'<xdr:cNvPr id="(\d+)"', ci_xml):
            pic_id = max(pic_id, int(m.group(1)) + 1)
        img_n = 0
        for n in existing_media:
            m = re.search(r"image(\d+)\.", n)
            if m:
                img_n = max(img_n, int(m.group(1)))
    else:
        ci_xml = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                  "<etc:cellImages %s>" % NS)
        ci_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
                   '<Relationships xmlns="http://schemas.openxmlformats.org/'
                   'package/2006/relationships">')
        rid_n, pic_id, img_n = 0, 1, 0
        # content-types / workbook rels 需要补声明
        if CELLIMAGES_CT not in ct:
            ct = ct.replace("</Types>",
                '<Override PartName="/xl/cellimages.xml" ContentType="%s"/></Types>'
                % CELLIMAGES_CT)
        if "image/png" not in ct:
            ct = ct.replace("</Types>",
                '<Default Extension="png" ContentType="image/png"/></Types>')
        if CELLIMAGE_REL_TYPE not in wbrels:
            used = set(re.findall(r'Id="(rId\d+)"', wbrels))
            n = 1
            while "rId%d" % n in used:
                n += 1
            wbrels = wbrels.replace("</Relationships>",
                '<Relationship Id="rId%d" Type="%s" Target="cellimages.xml"/>'
                "</Relationships>" % (n, CELLIMAGE_REL_TYPE))

    mapping = {}
    added_parts = {}
    for disp_id, descr, png, w_px, h_px in new_imgs:
        rid_n += 1
        img_n += 1
        rid = "rId%d" % rid_n
        part = "xl/media/image%d.png" % img_n
        added_parts[part] = png
        # ext 必须是真实图片尺寸（EMU = px * 9525），照主表填法；写 1 会渲染成 0 尺寸
        cx, cy = w_px * 9525, h_px * 9525
        ci_xml += ('<etc:cellImage><xdr:pic><xdr:nvPicPr>'
                   '<xdr:cNvPr id="%d" name="%s" descr="%s"/>'
                   '<xdr:cNvPicPr><a:picLocks noChangeAspect="1"/></xdr:cNvPicPr>'
                   "</xdr:nvPicPr><xdr:blipFill>"
                   '<a:blip r:embed="%s"/><a:stretch><a:fillRect/></a:stretch>'
                   "</xdr:blipFill><xdr:spPr>"
                   '<a:xfrm><a:off x="0" y="0"/><a:ext cx="%d" cy="%d"/></a:xfrm>'
                   '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/>'
                   "<a:ln><a:noFill/></a:ln></xdr:spPr></xdr:pic></etc:cellImage>"
                   % (pic_id, disp_id, descr, rid, cx, cy))
        ci_rels += ('<Relationship Id="%s" Type="http://schemas.openxmlformats.org/'
                    'officeDocument/2006/relationships/image" Target="media/image%d.png"/>'
                    % (rid, img_n))
        pic_id += 1
        mapping[cell] = disp_id

    if not mapping:
        return {}

    ci_xml += "</etc:cellImages>"
    ci_rels += "</Relationships>"

    # --- 3. 重写 zip ---
    contents["xl/cellimages.xml"] = ci_xml.encode("utf-8")
    contents["xl/_rels/cellimages.xml.rels"] = ci_rels.encode("utf-8")
    contents["[Content_Types].xml"] = ct.encode("utf-8")
    contents["xl/_rels/workbook.xml.rels"] = wbrels.encode("utf-8")
    for k, v in added_parts.items():
        contents[k] = v

    tmp = xlsx_path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for n, data in contents.items():
            z.writestr(n, data)
    os.replace(tmp, xlsx_path)
    return mapping


if __name__ == "__main__":
    import sys
    p = sys.argv[1]
    items = [(sys.argv[i], sys.argv[i + 1], sys.argv[i + 2], None)
             for i in range(2, len(sys.argv), 3)]
    print(inject_dispimg(p, items))
