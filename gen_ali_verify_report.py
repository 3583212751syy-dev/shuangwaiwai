# -*- coding: utf-8 -*-
# 生成 1688 候选数据核验报告(供用户点链接核对"一模一样"与真实阶梯价)
# 数据来源: D:/ai-tools/ali_scrape_out/ali_p4p_offers.json (本会话沙箱实抓)
# 本田280... 为用户口头给定(50件批发实价 ¥25/个), 非抓取。
import json, io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

J = r'D:/ai-tools/ali_scrape_out/ali_p4p_offers.json'
OUT = r'D:/ai-tools/ali_verify_report.html'

# 用户已给定的非抓取数据(口头确认)
USER_GIVEN = {
    '28120-GFC-771': {'t_single': 25.0, 'note': '用户给定: 1688 单件 ¥25 (50件批发实价, 无优惠)'}
}

PRODUCTS = [
    ('F7LZ-7F293-AB', '个', '变速箱档位开关 F150'),
    ('1L3Z-18663-AB', '个', '暖风供水铁水管 F150'),
    ('F4DZ-3517-A',   '套', '转向柱上轴承修理包'),
    ('DG511',          '个', '点火线圈 F150 林肯'),
    ('SP-546',         '支', '铱金火花塞 PZK14F 福特'),
    ('BL3Z-2C204-B',   '个', '前ABS轮速传感器 F150'),
    ('DG508',          '个', '点火线圈 福特'),
    ('SP-479',         '支', '火花塞 福特'),
    ('9L3Z-2C204-A',   '个', 'ABS轮速传感器 福特'),
    ('CV6Z-18472-AB',  '个', '暖风水管 福特'),
    ('28120-GFC-771',  '个', '本田100马达头 74mm'),
]

def strip_font(t):
    import re
    return re.sub(r'<font[^>]*>', '', t).replace('</font>', '')

def clean_teaser(offers):
    """剔除 ¥1.0 占位(1688 起批价 teaser), 返回 (可用最低, 是否全teaser)"""
    real = [o for o in offers if o['price_single'] and o['price_single'] > 1.5]
    if real:
        real.sort(key=lambda x: x['price_single'])
        return real[0], False
    return (offers[0] if offers else None), (len(offers) > 0)

with open(J, encoding='utf-8') as f:
    data = json.load(f)

rows = []
cards = []
blocked = []
for oe, unit, cn in PRODUCTS:
    d = data.get(oe, {})
    if oe in USER_GIVEN:
        ug = USER_GIVEN[oe]
        rows.append({'oe': oe, 'cn': cn, 'unit': unit, 'status': '用户给定',
                     'low': f"¥{ug['t_single']:.0f}/个", 'seller': '—', 'link': '',
                     'note': ug['note'] + '；莆田运费待确认'})
        continue
    stat = d.get('stat', '')
    if 'len2389' in stat or d.get('oe_match_count', 0) == 0:
        blocked.append((oe, cn, unit))
        rows.append({'oe': oe, 'cn': cn, 'unit': unit, 'status': '风控拦截',
                     'low': '—', 'seller': '—', 'link': '',
                     'note': '沙箱IP被1688风控(2389惩罚页), 需本机登录Edge跑 ali_scraper_full.js 补抓'})
        continue
    oe_match = d.get('oe_match', [])
    low, all_teaser = clean_teaser(oe_match)
    if all_teaser:
        rows.append({'oe': oe, 'cn': cn, 'unit': unit, 'status': '需核实',
                     'low': '全部¥1.0占位', 'seller': low['seller'] if low else '—',
                     'link': low['link'] if low else '',
                     'note': 'p4p仅显示¥1.0占位价(真实阶梯价在详情页), 需点链接核实50件批发价；莆田运费待确认'})
    else:
        rows.append({'oe': oe, 'cn': cn, 'unit': unit, 'status': '已抓取',
                     'low': f"¥{low['price_single']:.0f}/个(起批)", 'seller': low['seller'],
                     'link': low['link'],
                     'note': f"标题含OE(同款金标准); 起批价, 50件阶梯价/箱规/莆田运费需点链接详情页核实"})
    # 卡片: 展示 TOP5 候选
    real_sorted = sorted([o for o in oe_match if o['price_single'] and o['price_single'] > 1.5],
                         key=lambda x: x['price_single'])
    show = real_sorted[:5] if real_sorted else oe_match[:5]
    cards.append({'oe': oe, 'cn': cn, 'unit': unit, 'show': show, 'all_teaser': all_teaser})

def row_html(r):
    link = f'<a href="{r["link"]}" target="_blank">点开核实</a>' if r['link'] else '—'
    color = {'已抓取': '#1a7f37', '用户给定': '#0969da', '需核实': '#bf8700', '风控拦截': '#cf222e'}.get(r['status'], '#333')
    return (f"<tr><td><b>{r['oe']}</b><br><span class='cn'>{r['cn']}</span></td>"
            f"<td>{r['unit']}</td>"
            f"<td style='color:{color};font-weight:600'>{r['status']}</td>"
            f"<td>{r['low']}</td><td>{r['seller']}</td><td>{link}</td>"
            f"<td class='note'>{r['note']}</td></tr>")

def card_html(c):
    items = ''
    for o in c['show']:
        price = f"¥{o['price_single']:.0f}" + (' (占位)' if o['price_single'] <= 1.5 else '')
        items += (f"<li><span class='p'>{price}</span> <a href='{o['link']}' target='_blank'>{strip_font(o['title'])[:46]}</a>"
                  f"<br><span class='s'>{o['seller']}</span></li>")
    badge = '<span class="warn">⚠ 该OE全部为¥1.0占位价，p4p无可用价，需详情页核实</span>' if c['all_teaser'] else ''
    return (f"<div class='card'><h3>{c['oe']} <span class='cn'>{c['cn']}</span></h3>{badge}"
            f"<ul>{items}</ul></div>")

html = f"""<!DOCTYPE html><html lang='zh-CN'><head><meta charset='utf-8'>
<style>
 body{{font-family:-apple-system,'Microsoft YaHei',sans-serif;margin:24px;color:#222;line-height:1.5}}
 h1{{font-size:22px}} h2{{font-size:17px;border-left:4px solid #0969da;padding-left:8px;margin-top:28px}}
 .banner{{background:#fff8e1;border:1px solid #ffe082;padding:12px 16px;border-radius:8px;margin:12px 0;font-size:14px}}
 table{{border-collapse:collapse;width:100%;font-size:13px;margin-top:8px}}
 th,td{{border:1px solid #ddd;padding:7px 9px;text-align:left;vertical-align:top}}
 th{{background:#f6f8fa}} .cn{{color:#666;font-size:12px}} .note{{color:#555;font-size:12px;max-width:280px}}
 .cards{{display:flex;flex-wrap:wrap;gap:12px}} .card{{border:1px solid #e1e4e8;border-radius:8px;padding:12px;width:340px;background:#fafbfc}}
 .card h3{{margin:0 0 8px;font-size:14px}} .card ul{{margin:0;padding-left:16px;font-size:12px}} .card li{{margin:6px 0}}
 .p{{font-weight:700;color:#1a7f37}} .s{{color:#888;font-size:11px}} .warn{{color:#bf8700;font-size:12px}}
 .foot{{margin-top:30px;color:#999;font-size:12px;border-top:1px solid #eee;padding-top:10px}}
 a{{color:#0969da;text-decoration:none}} a:hover{{text-decoration:underline}}
</style></head><body>
<h1>1688 候选数据核验报告 · 福特/本田配件 11 款</h1>
<div class='banner'>【WorkBuddy采集】生成时间 2026-10-19 ｜ 沙箱实抓 p4psearch.1688.com<br>
• <b>已抓取 3 款</b>(F7LZ / 1L3Z / F4DZ，标题均含OE=同款金标准) ｜ <b>用户给定 1 款</b>(本田 T=25) ｜ <b>风控拦截 8 款</b>(沙箱IP被1688惩罚页封锁)<br>
• 重要: p4p 仅给<b>起批价</b>，<b>¥1.0 是占位价</b>(真实50件阶梯价/箱规/莆田运费在详情页)。以下价均待您点链接核实，<b>未编造</b>任何数据。</div>

<h2>汇总（点击链接逐条核对"一模一样"与真实价）</h2>
<table><tr><th>OE号 / 品名</th><th>单位</th><th>状态</th><th>1688最低同款</th><th>卖家</th><th>链接</th><th>备注</th></tr>
{''.join(row_html(r) for r in rows)}
</table>

<h2>已抓取 OE 的候选明细（TOP5，按价升序）</h2>
<div class='cards'>{''.join(card_html(c) for c in cards)}</div>

<h2>风控拦截的 8 款（需本机补抓）</h2>
<p style='font-size:13px'>沙箱出网IP已被1688风控(返回2389字节惩罚页)，实抓受阻。请在本机(已登录Edge)运行：</p>
<pre style='background:#f6f8fa;padding:12px;border-radius:6px;font-size:13px'>cd D:/ai-tools
node ali_scraper_full.js     # playwright channel:'msedge' 抓 11 款 OE 的阶梯价/箱规/发莆田运费 → ali_full.json</pre>
<p style='font-size:13px'>抓到 ali_full.json 后发回，我直接喂 cost_model.py 算 T(采购价含莆田运费)/AO，再按9.21模板既有列落表。</p>

<div class='foot'>本报告数据全部来自 1688 公开搜索页，仅作选品核对参考。采购价须以您点开详情页确认的<b>50件批发实价</b>+<b>产地→莆田运费</b>为准；图片/外观/材质须与您产品一模一样方可采用，否则标记待确认。生成：WorkBuddy · 模板列落地禁止另起炉灶。</div>
</body></html>"""

with open(OUT, 'w', encoding='utf-8') as f:
    f.write(html)
print('saved', OUT, 'rows', len(rows), 'cards', len(cards), 'blocked', len(blocked))
