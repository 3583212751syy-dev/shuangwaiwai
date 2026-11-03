# -*- coding: utf-8 -*-
"""生成 成本模型-落地说明与核算明细.html（独立文件，不改用户表）"""
import sys, html
sys.path.insert(0, r"D:\ai-tools")
import cost_model as cm

def row(d):
    return "".join(f"<td>{html.escape(str(x))}</td>" for x in d)

ex1 = {"offer_price_each":25.0,"single_dims":None,"single_weight_kg":0.5,
       "manufacturer_boxspec":{"carton_l_cm":40,"carton_w_cm":30,"carton_h_cm":25,"pack_qty":50},
       "page_freight_to_putian":30.0,"manufacturer_rate_per_kg":None,"vol_divisor":6000}
ex2 = dict(ex1); ex2["page_freight_to_putian"]=None; ex2["manufacturer_rate_per_kg"]=2.0
ex3 = {"offer_price_each":25.0,"single_dims":None,"single_weight_kg":None,
       "manufacturer_boxspec":None,"page_freight_to_putian":None,"manufacturer_rate_per_kg":None}
r1,r2,r3 = cm.compute_cost(ex1),cm.compute_cost(ex2),cm.compute_cost(ex3)

rows = []
rows.append(("例1 页面有运费(理解A优先)", "1688¥25 + 运费¥30÷50箱",
             f"{r1['boxspec']['carton_l_cm']}×{r1['boxspec']['carton_w_cm']}×{r1['boxspec']['carton_h_cm']}cm / {r1['boxspec']['pack_qty']}箱",
             r1['vol_weight_kg'], r1['unit_freight'], r1['T_landed_procurement'], r1['AO'], "已算(优先)"))
rows.append(("例2 页面没运费(理解B兜底)", "体积重×厂家费率¥2/kg",
             f"{r2['boxspec']['carton_l_cm']}×{r2['boxspec']['carton_w_cm']}×{r2['boxspec']['carton_h_cm']}cm / {r2['boxspec']['pack_qty']}箱",
             r2['vol_weight_kg'], f"{r2['unit_freight']}(待确认)", r2['T_landed_procurement'], r2['AO'], "已算(兜底/待确认)"))
rows.append(("例3 无任何箱规/运费", "守不编造", "无箱规且无单件尺寸->待确认",
             "-", "待确认", r3['T_landed_procurement'], "-", "运费待确认"))

html_doc = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>成本模型-落地说明与核算明细</title>
<style>
*{{box-sizing:border-box}} body{{font-family:-apple-system,"Microsoft YaHei",sans-serif;margin:0;padding:24px;color:#222;background:#f7f8fa}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#666;font-size:13px;margin-bottom:18px}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:18px;margin-bottom:16px}}
h2{{font-size:15px;margin:0 0 10px;color:#1d4ed8}}
.steps{{font-size:13px;line-height:1.9}} .steps b{{color:#b91c1c}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:8px}}
th,td{{border:1px solid #e5e7eb;padding:7px 9px;text-align:center}}
th{{background:#eef2ff;font-weight:600}} td.l{{text-align:left}}
.note{{font-size:12px;color:#555;background:#fffbeb;border-left:3px solid #f59e0b;padding:8px 12px;margin-top:10px;border-radius:4px}}
.tag{{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;background:#dcfce7;color:#166534}}
.tag.w{{background:#fef3c7;color:#92400e}}
</style></head><body>
<h1>成本模型落地说明与核算明细</h1>
<div class="sub">产地→莆田运费计入采购价(T列) · 2026-10-16 用户确认方案 · 独立核对件（不改任何表格）</div>

<div class="card"><h2>一、算法链路（与你确认的6点一致）</h2>
<div class="steps">
1. <b>售卖/采购单位</b>：看美客多怎么卖(单卖/套装) + 1688 链接单选/多选 → 决定按"个"还是"套"计价。<br>
2. <b>箱规</b>：厂家/1688有箱规(外箱尺寸+装箱数)直接用，除数=实际装箱数；没有→按单件尺寸估 <b>50件/箱</b>(排布5×5×2，标"估算")。<br>
3. <b>单件体积/体积重</b>：单件体积=外箱体积÷实际装箱数；体积重=单件体积÷vol_divisor。<br>
4. <b>体积重除数</b>：按厂家实际运输方式(陆运/快递)，<b>不默认空运6000</b>；抓不到方式时默认6000并标"待确认/可改"。<br>
5. <b>产地→莆田每件运费(理解C)</b>：优先=1688页面发莆田运费÷实际箱数；没写→体积重×厂家费率 兜底(标待确认)。<br>
6. <b>落进采购价</b>：T = 1688单件价 + 产地→莆田单件运费（国际段 R/S 莆田→墨西哥 另列，不动）。<br>
7. <b>重算</b>：用新 T 重算投产比/毛利；用单件体积重算配重比 AO(≤1000红线)。
</div></div>

<div class="card"><h2>二、核算算例（cost_model.py 实跑）</h2>
<table><tr><th>场景</th><th>算法</th><th>箱规(外箱/装箱)</th><th>单件体积重kg</th>
<th>单件运费元</th><th>T采购价元</th><th>AO</th><th>状态</th></tr>
{''.join(f"<tr><td class='l'>{row[0]}</td><td class='l'>{row[1]}</td><td>{row[2]}</td><td>{row[3]}</td><td>{row[4]}</td><td>{row[5]}</td><td>{row[6]}</td><td>{row[7]}</td></tr>" for row in rows)}
</table>
<div class="note">例1正好吻合你给的验算：运费¥30÷50箱=¥0.6/件，T=25+0.6=25.6。例3在缺箱规缺运费时只保留单件价、运费标"待确认"，<b>不编造</b>。</div>
</div>

<div class="card"><h2>三、与 9.21 模板列映射（只填既有列，不加列不改样式）</h2>
<table><tr><th>模型输出</th><th>模板列</th><th>说明</th></tr>
<tr><td class="l">1688单件价 + 产地→莆田单件运费</td><td><b>T 预计采购价</b></td><td class="l">直接写入，含国内段落地成本</td></tr>
<tr><td class="l">单件尺寸 l/w/h</td><td>M/N/O 长/宽/高(CM)</td><td class="l">有实测才写，估算项标"估算"</td></tr>
<tr><td class="l">单件体积</td><td>P 出售产品体积</td><td class="l">外箱体积÷装箱数</td></tr>
<tr><td class="l">单件实重</td><td>Q 出售产品重量(kg)</td><td class="l">1688/厂家实测重</td></tr>
<tr><td class="l">配重比 AO</td><td>AO 配重比-超300算重货 / AP 是否算重货</td><td class="l">实重÷单件体积(m3)</td></tr>
<tr><td class="l">国际段莆田→墨西哥</td><td>R 海运价 / S 空运价</td><td class="l">另列，本模型不碰</td></tr>
</table>
<div class="note">利润/投产比(Y/Z/AA/AB/AC)由模板自带公式基于 T、R/S、U 自动重算——T 含国内运费后，毛利会自动变实，无需我另写利润列。</div>
</div>

<div class="card"><h2>四、边界与待你补的数</h2>
<div class="steps">
• <b>本沙箱出网被 MLM/1688 403 拦</b>，箱规与"发莆田运费"需你本机跑 mlmx_collector_v2.py 抓取（或你手动填）。<br>
• 厂家箱规/单件尺寸缺失时，体积与运费标"待确认"，绝不编。<br>
• 兜底费率(厂家运输方式单价)你给准数我再改默认值。<br>
• 体积重除数：抓到厂家运输方式就用对应值，否则默认6000并标可改。
</div></div>
</body></html>"""

with open(r"D:\ai-tools\成本模型-落地说明与核算明细.html", "w", encoding="utf-8") as f:
    f.write(html_doc)
print("已生成 D:/ai-tools/成本模型-落地说明与核算明细.html")
