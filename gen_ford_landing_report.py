# -*- coding: utf-8 -*-
"""生成福特/本田 1688 落表核验总览 HTML。"""
import json, io, sys, openpyxl
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

XLSX = r"C:/Users/Administrator/Desktop/福特配件-墨西哥选品落表(按9.21样式).xlsx"
JSON = r"D:\ai-tools\ali_scrape_out\ali_detail_offers.json"
OUT  = r"D:\ai-tools\ford_landing_report.html"

FORD_OES = ['F7LZ-7F293-AB','1L3Z-18663-AB','F4DZ-3517-A','DG511','SP-546',
            'BL3Z-2C204-B','DG508','SP-479','9L3Z-2C204-A','CV6Z-18472-AB']
HONDA_OE = '28120-GFC-771'
HONDA_T  = 25.0

# 读表内 T(20) 与 H(8)
wb = openpyxl.load_workbook(XLSX, data_only=False)
s2 = wb['Sheet2']; s1 = wb['Sheet1']
oe_T = {}
for r in range(8, s2.max_row+1):
    f = s2.cell(r,6).value
    if f in FORD_OES: oe_T[f] = (s2.cell(r,20).value, 'Sheet2', r)
for r in range(8, s1.max_row+1):
    f = s1.cell(r,6).value; h = s1.cell(r,8).value or ''
    if HONDA_OE in str(f)+str(h): oe_T[HONDA_OE] = (s1.cell(r,20).value,'Sheet1',r)

d = json.load(open(JSON, encoding='utf-8'))

def best_cand(oe):
    cands = d.get(oe,{}).get('candidates',[])
    if not cands: return None
    covered=[]
    for c in cands:
        tiers=c.get('tiers') or []
        cov=[t for t in tiers if (t.get('min') or 0)<=50]
        if cov:
            t=max(cov,key=lambda x:(x.get('min') or 0)); covered.append((t['price'],c,t))
    if covered:
        p,c,t=min(covered,key=lambda x:x[0])
        return (p,c.get('seller') or '(未署名)',c.get('offer_id'),c.get('title'),c.get('weight_g'),t['min'])
    return None

rows=[]
for oe in FORD_OES+[HONDA_OE]:
    bc=best_cand(oe)
    Tval,_,_ = oe_T.get(oe,(None,None,None))
    if oe==HONDA_OE: Tval=HONDA_T
    if bc:
        price,seller,oid,title,w,mn = bc
        link=f"https://detail.1688.com/offer/{oid}.html"
        wnote = f"1688页标注≈{w}g(供参考,非实测)" if (w and w!=1) else "1688重量占位/缺"
        rows.append((oe,title,price,seller,link,Tval,wnote))
    else:
        rows.append((oe,'(无抓取数据)','(待确认)','(待确认)','#',Tval,''))

html=f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<style>
body{{font-family:-apple-system,'Microsoft YaHei',sans-serif;background:#f5f6f8;margin:0;padding:24px;color:#222}}
h1{{font-size:20px;margin:0 0 4px}} .sub{{color:#666;font-size:13px;margin-bottom:16px}}
table{{border-collapse:collapse;width:100%;background:#fff;box-shadow:0 1px 3px rgba(0,0,0,.1)}}
th,td{{border:1px solid #e3e6ea;padding:9px 10px;font-size:13px;text-align:left;vertical-align:top}}
th{{background:#2c3e50;color:#fff;font-weight:600}}
tr:nth-child(even){{background:#fafbfc}}
.oe{{font-family:monospace;font-weight:700;color:#1a5276}}
.price{{font-weight:700;color:#c0392b}}
a.btn{{display:inline-block;padding:4px 10px;background:#1677ff;color:#fff;border-radius:4px;text-decoration:none;font-size:12px}}
.todo{{color:#b9770e;font-size:12px}}
.note{{background:#fff8e1;border:1px solid #ffe082;padding:12px 14px;border-radius:6px;font-size:12.5px;margin:14px 0;line-height:1.7}}
</style></head><body>
<h1>福特/本田 1688 核验落表总览</h1>
<div class="sub">生成 2026-10-19 · 数据源 ali_detail_offers.json（marvis 本机抓取）· 已落入《福特配件-墨西哥选品落表(按9.21样式).xlsx》既有列</div>
<div class="note">
<b>已落表：</b>T(采购价)=1688 真实 50 件阶梯单件价；K(采购链接)=1688 直链(已重绑)；AD=【WorkBuddy采集】1688核验来源。<br>
<b>待确认（本次未抓到，不编造）：</b><br>
① <b>运费(产地→莆田)</b>：1688 详情页本次未返回"发莆田运费"，T 暂=单件价，运费待补 → 需本机详情页或向厂家问；<br>
② <b>箱规(外箱尺寸+装箱数)</b>：未抓到 → 体积/体积重/AO 算不了，AO 维持空(标待确认)；<br>
③ <b>重量</b>：表内为旧估(供应商资料页)，1688 页标注仅供参考，均待实测；<br>
④ <b>售价</b>：可能已波动，上架前请复核。点开 K 链接核对"标题含 OE 号=一模一样"。
</div>
<table><thead><tr><th>OE号</th><th>1688标题(含OE核对)</th><th>50件阶梯单件价</th><th>卖家</th><th>1688直链</th><th>表内T已填</th><th>重量参考</th></tr></thead><tbody>
"""
for oe,title,price,seller,link,Tval,wnote in rows:
    html+=f"""<tr><td class="oe">{oe}</td><td>{title}</td><td class="price">¥{price}</td><td>{seller}</td>
    <td><a class="btn" href="{link}" target="_blank">打开1688</a></td><td class="price">{Tval}</td><td class="todo">{wnote}</td></tr>\n"""
html+="</tbody></table></body></html>"

open(OUT,'w',encoding='utf-8').write(html)
print("报告已生成:", OUT, "共", len(rows), "款")
