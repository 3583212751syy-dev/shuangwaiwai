# -*- coding: utf-8 -*-
"""gen_freight_report.py — 产地→莆田运费估算总览 HTML。"""
import json, sys, io, math
sys.path.insert(0, r"D:\ai-tools")
import cost_model as cm

DETAIL = r"D:\ai-tools\ali_scrape_out\ali_detail_offers.json"
MAP = {
    "F7LZ-7F293-AB": ("Sheet2", 8), "1L3Z-18663-AB": ("Sheet2", 9),
    "F4DZ-3517-A": ("Sheet2", 10), "DG511": ("Sheet2", 11),
    "SP-546": ("Sheet2", 12), "BL3Z-2C204-B": ("Sheet2", 13),
    "DG508": ("Sheet2", 14), "SP-479": ("Sheet2", 15),
    "9L3Z-2C204-A": ("Sheet2", 16), "CV6Z-18472-AB": ("Sheet2", 17),
}
d = json.load(open(DETAIL, encoding="utf-8"))

def price_50(cands):
    buyable = []
    for c in cands:
        cover = [t for t in (c.get("tiers") or []) if (t.get("min") or 0) <= 50]
        if cover:
            t = max(cover, key=lambda x: (x.get("min") or 0))
            buyable.append((c, t["price"], t["min"]))
    if buyable:
        c, price, tmin = min(buyable, key=lambda x: x[1])
        return dict(price=price, seller=c.get("seller") or "(未署名)",
                    w=c.get("weight_g"), origin=c.get("deliver_from") or "未知",
                    basis=f"50件档(min{tmin})¥{price}")
    c = min(cands, key=lambda x: min((t.get("min") or 1e9) for t in (x.get("tiers") or [{"min":1e9}])))
    t = min(c.get("tiers") or [{"min":1e9,"price":c.get("p4p_price")}], key=lambda x: (x.get("min") or 1e9))
    return dict(price=t["price"], seller=c.get("seller") or "(未署名)", w=c.get("weight_g"),
                origin=c.get("deliver_from") or "未知", basis=f"起批{t['min']}件¥{t['price']}(待确认)")

rows = []
for oe, (sn, r) in MAP.items():
    cands = d.get(oe, {}).get("candidates", []) if isinstance(d.get(oe), dict) else []
    b = price_50(cands)
    w_use = b["w"] if (b["w"] or 0) >= 20 else 150
    box_kg, _ = cm.estimate_box(b["origin"], w_use)
    fr = cm.estimate_putian_freight(b["origin"], box_kg, "中通")
    # 申通/韵达交叉验证
    fr_s = cm.estimate_putian_freight(b["origin"], box_kg, "申通")
    fr_y = cm.estimate_putian_freight(b["origin"], box_kg, "韵达")
    Tnew = round(b["price"] + fr["per_unit_freight"], 2)
    rows.append(dict(oe=oe, origin=b["origin"], seller=b["seller"], price=b["price"],
                     w_use=w_use, box_kg=box_kg, fr=fr, fr_s=fr_s, fr_y=fr_y, Tnew=Tnew, basis=b["basis"]))
# 本田
box_kg, _ = cm.estimate_box("未知", 150)
fr = cm.estimate_putian_freight("未知", box_kg, "中通")
rows.append(dict(oe="本田28120-GFC-771", origin="未知(按标准估)", seller="曼陀罗舒(用户给定)",
                 price=25.0, w_use=150, box_kg=box_kg, fr=fr,
                 fr_s=cm.estimate_putian_freight("未知", box_kg, "申通"),
                 fr_y=cm.estimate_putian_freight("未知", box_kg, "韵达"),
                 Tnew=round(25.0+fr["per_unit_freight"], 2), basis="用户给定¥25(50件批发)"))

html = ["<html><head><meta charset='utf-8'><style>",
 "body{font-family:-apple-system,'Microsoft YaHei',sans-serif;margin:20px;color:#1a1a1a;}",
 "h2{color:#c0392b;} table{border-collapse:collapse;width:100%;font-size:13px;margin-top:10px;}",
 "th,td{border:1px solid #ccc;padding:6px 8px;text-align:center;} th{background:#2c3e50;color:#fff;}",
 "tr:nth-child(even){background:#f6f8fa;} .ok{color:#27ae60;font-weight:bold;} .note{color:#888;font-size:11px;}",
 ".est{color:#e67e22;font-weight:bold;}</style></head><body>"]
html.append("<h2>产地→莆田 运费估算总览（2026-10-19）</h2>")
html.append("<p class='note'>计价依据：物通网《2026快递收费标准》三通一达寄往福建(莆田)分区价。箱规按 50 件/箱 + 包装0.4kg；"
            "体积重(抛比6000)已比对，实重均≥体积重故按实重计费。运费为用户授权 AI 预估，实际以承运商协议价为准。"
            "AO 配重比按装箱密度 250kg/m³ 估算(待箱规实测)。</p>")
html.append("<table><tr><th>OE / 产品</th><th>产地</th><th>卖家</th><th>产品价<br>(50件档)</th>"
            "<th>单件重</th><th>箱重(50+包)</th><th>中通运费<br>元/箱</th><th>单件运费</th>"
            "<th>申通/韵达<br>单件</th><th>T 新采购价</th><th>AO估算</th></tr>")
for x in rows:
    html.append(f"<tr><td>{x['oe']}</td><td>{x['origin']}</td><td>{x['seller']}</td>"
                f"<td>¥{x['price']}</td><td>{x['w_use']}g</td><td>{x['box_kg']}kg</td>"
                f"<td>{x['fr']['box_freight']}</td><td class='est'>¥{x['fr']['per_unit_freight']}</td>"
                f"<td class='note'>¥{x['fr_s']['per_unit_freight']} / ¥{x['fr_y']['per_unit_freight']}</td>"
                f"<td class='ok'>¥{x['Tnew']}</td><td class='est'>250</td></tr>")
html.append("</table>")
html.append("<p class='note'>注：单件重为 1688 详情页标注值(待实测)；标记为150g者系原页≤20g占位，已按150g/件保守估算。"
            "DG508 单件重标1kg(箱重50kg)偏高，请实测确认。运费仅产地→莆田段；莆田→墨西哥国际段(R/S列)另计，本模型不碰。</p>")
html.append("</body></html>")
open(r"D:\ai-tools\ford_freight_report.html", "w", encoding="utf-8").write("\n".join(html))
print("written ford_freight_report.html with", len(rows), "rows")
