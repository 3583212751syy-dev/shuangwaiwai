# -*- coding: utf-8 -*-
"""
gen_vision_report.py — 1688 视觉精准抽取 · 可视化核验报告

读取 D:/ai-tools/ali_vision_out/<OE>/extract.json (+ full.png/spec.png 截图),
生成自包含 HTML: 每张商品卡 = 截图缩略 + 字段表(值/证据/置信度/来源) + 成本速算(T/AO)。
SpecForge 出处纪律: 每个字段带 confidence 徽章, 缺失项显式标红。

用法: python gen_vision_report.py [--out report.html] [--root D:/ai-tools/ali_vision_out]
"""
import os, json, base64, html, argparse

OUT_ROOT = 'D:/ai-tools/ali_vision_out'
CONF_COLOR = {'high': '#1a7f37', 'medium': '#9a6700', 'low': '#cf222e', None: '#6e7781'}

def b64(path):
    if path and os.path.exists(path):
        with open(path, 'rb') as f:
            return 'data:image/png;base64,' + base64.b64encode(f.read()).decode()
    return None

def compute_cost(fields):
    """T = 50件价 + 莆田运费; AO = 单件重 / 体积(m3) 若有尺寸"""
    p = fields.get('price_50', {}).get('value')
    fr = fields.get('freight_putian', {}).get('value')
    w = fields.get('unit_weight', {}).get('value')
    bl = fields.get('box_l', {}).get('value')
    bw = fields.get('box_w', {}).get('value')
    bh = fields.get('box_h', {}).get('value')
    rows = []
    if p is not None:
        freight = fr if fr is not None else 0
        T = round(p + freight, 2)
        rows.append(('T 采购价(50件价+莆田运费)', f'¥{T}', '#0969da'))
    if w is not None and bl and bw and bh:
        vol_m3 = (bl * bw * bh) / 1e6  # cm3 -> m3
        ao = round(w / vol_m3, 1) if vol_m3 else None
        if ao is not None:
            ao_color = '#1a7f37' if ao <= 1000 else '#cf222e'
            rows.append(('配重比 AO (=重/体积)', f'{ao}', ao_color))
    return rows

def field_row(name, fdata):
    if fdata is None:
        return f'<tr><td>{name}</td><td colspan="3" style="color:#cf222e">缺失</td></tr>'
    val = fdata.get('value')
    ev = html.escape(str(fdata.get('evidence', '')) or '')
    conf = fdata.get('confidence')
    src = html.escape(str(fdata.get('source', '')) or '')
    color = CONF_COLOR.get(conf, '#6e7781')
    v = '—' if val is None else html.escape(str(val))
    return (f'<tr><td><b>{name}</b></td>'
            f'<td>{v}</td>'
            f'<td><span class="badge" style="background:{color}">{conf or "缺失"}</span></td>'
            f'<td><span class="ev">{ev}</span><br><span class="src">{src}</span></td></tr>')

def render():
    oes = sorted([d for d in os.listdir(OUT_ROOT) if os.path.isdir(os.path.join(OUT_ROOT, d))])
    cards = []
    total = ok = 0
    for oe in oes:
        d = os.path.join(OUT_ROOT, oe)
        ej = os.path.join(d, 'extract.json')
        if not os.path.exists(ej):
            continue
        data = json.load(open(ej, encoding='utf-8'))
        fields = data.get('fields', {})
        total += 1
        # 截图
        full = b64(os.path.join(d, 'full.png'))
        spec = b64(os.path.join(d, 'spec.png'))
        img_html = ''
        if full or spec:
            imgs = [f'<img src="{u}" class="shot"/>' for u in (full, spec) if u]
            img_html = '<div class="shots">' + ''.join(imgs) + '</div>'
        # 字段表
        order = ['price_50', 'unit_weight', 'box_l', 'box_w', 'box_h', 'box_qty', 'freight_putian', 'origin']
        labels = {'price_50':'50件阶梯价(元)','unit_weight':'单件净重(kg)','box_l':'箱长(cm)',
                  'box_w':'箱宽(cm)','box_h':'箱高(cm)','box_qty':'装箱数(件/箱)',
                  'freight_putian':'莆田运费(元/件)','origin':'产地'}
        rows = ''.join(field_row(labels.get(k, k), fields.get(k)) for k in order if k in fields)
        # 成本速算
        cost = compute_cost(fields)
        cost_html = ''.join(f'<div class="cost"><span>{n}</span><b style="color:{c}">{v}</b></div>' for n, v, c in cost)
        cov = data.get('coverage', '?')
        cards.append(f'''
        <div class="card">
          <div class="head"><span class="oe">{oe}</span><span class="cov">覆盖 {cov}</span></div>
          {img_html}
          <table class="ftab">{rows}</table>
          {('<div class="costbox">'+cost_html+'</div>') if cost_html else ''}
        </div>''')
        if 'high' in str([v.get('confidence') for v in fields.values()]):
            ok += 1
    sum_html = f'<div class="summary">共 {total} 个商品 · 含高置信字段 {ok} 个 · 出处纪律: 每个字段 value+证据+置信度+来源</div>'
    doc = f'''<!doctype html><html lang="zh"><head><meta charset="utf-8">
<style>
body{{font-family:-apple-system,Segoe UI,Microsoft YaHei,sans-serif;background:#f6f8fa;margin:0;padding:20px;color:#1f2328}}
h1{{font-size:20px}} .summary{{background:#fff;border:1px solid #d0d7de;border-radius:8px;padding:12px 16px;margin-bottom:16px;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(360px,1fr));gap:16px}}
.card{{background:#fff;border:1px solid #d0d7de;border-radius:10px;overflow:hidden}}
.head{{display:flex;justify-content:space-between;padding:10px 14px;background:#f6f8fa;border-bottom:1px solid #eaecef}}
.oe{{font-weight:700;font-size:15px}} .cov{{font-size:12px;color:#57606a}}
.shots{{display:flex;gap:6px;padding:8px;background:#0d1117}} .shot{{max-height:160px;max-width:48%;border-radius:4px;object-fit:contain}}
.ftab{{width:100%;border-collapse:collapse;font-size:12px}}
.ftab td{{padding:6px 10px;border-bottom:1px solid #eaecef;vertical-align:top}}
.ftab td:first-child{{width:120px;color:#57606a}}
.badge{{color:#fff;padding:1px 7px;border-radius:10px;font-size:11px}}
.ev{{color:#24292f}} .src{{color:#8c959f;font-size:11px}}
.costbox{{padding:8px 14px;background:#f6f8fa;border-top:1px solid #eaecef}}
.cost{{display:flex;justify-content:space-between;font-size:13px;padding:2px 0}}
.cost b{{font-size:15px}}
</style></head><body>
<h1>1688 视觉精准抽取 · 核验报告</h1>
{sum_html}
<div class="grid">{''.join(cards)}</div>
</body></html>'''
    return doc

def main():
    global OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='D:/ai-tools/ali_vision_report.html')
    ap.add_argument('--root', default=OUT_ROOT)
    args = ap.parse_args()
    OUT_ROOT = args.root
    doc = render()
    open(args.out, 'w', encoding='utf-8').write(doc)
    print('written:', args.out, len(doc), 'bytes')

if __name__ == '__main__':
    main()
