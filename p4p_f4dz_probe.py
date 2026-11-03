# -*- coding: utf-8 -*-
import sys, io, re, time, random, urllib.parse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, r'D:\ai-tools')
import ali_p4p_scrape as p

KWS = ['F4DZ-3517-A', 'F4DZ-3517', 'F4DZ 轴承', 'F4DZ 转向柱', 'F4DZ-3517-A 套件', 'F4DZ 上轴承套件']
seen = {}
for kw in KWS:
    q = urllib.parse.quote(kw.encode('gbk'))
    url = f'https://p4psearch.1688.com/p4p114/p4psearch/offer2.htm?keywords={q}'
    sc, t = p.fetch(url)
    offers = p.parse_offers(t) if sc == 200 else []
    print(f'=== kw="{kw}" status={sc} offers={len(offers)}')
    for o in offers:
        if o['offer_id'] in seen:
            continue
        seen[o['offer_id']] = o
        print(f"   {o['offer_id']} ¥{o['price_single']} x{o['quantity_begin']} | {o['seller']} | {o['title'][:60]}")
    time.sleep(2 + random.random())
print(f'\n去重后共 {len(seen)} 个offer')
# 非占位候选（价格>=2）
good = sorted([o for o in seen.values() if o['price_single'] >= 2], key=lambda x: x['price_single'])
print(f'非占位 {len(good)} 个:')
for o in good[:15]:
    print(f"   {o['offer_id']} ¥{o['price_single']} x{o['quantity_begin']} | {o['seller']} | {o['title'][:60]}")
