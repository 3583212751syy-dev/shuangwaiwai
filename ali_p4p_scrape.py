# -*- coding: utf-8 -*-
# 1688 无登录抓取器(沙箱实测可用路径, 2026-10-19 重测可用)
# 端点: p4psearch.1688.com/p4p114/p4psearch/offer2.htm
# 关键发现: 关键词过长(如 "F150 林肯")会返回落地页壳(0 offer);
#           只用 OE 号作关键词能拿到真实 offer JSON(含 offerid/title/strPriceMoney/quantityBegin/loginId)。
# 该端点不返回阶梯价/箱规/发莆田运费(那些在 JS 详情页, 需本机登录Edge抓)。
# 本脚本只抓能拿到的: 标题/单价(起批价)/起批量/卖家/链接, 供用户核对"一模一样"与价格。
import json, re, time, random, urllib.parse, sys, io, os

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

OUT = r'D:/ai-tools/ali_scrape_out'
H = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36',
    'Accept-Language': 'zh-CN,zh;q=0.9',
    'Referer': 'https://www.1688.com/',
}

# 产品清单: (OE号, 售卖单位提示, 中文名)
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


def fetch(url, timeout=25):
    import httpx
    try:
        r = httpx.get(url, follow_redirects=True, timeout=timeout, verify=False, headers=H)
        return r.status_code, r.text
    except Exception as e:
        return 'ERR', str(e)


def norm(s):
    return re.sub(r'[^A-Za-z0-9]', '', (s or '').upper())


def parse_offers(t):
    """锚定 offerid, 向前/向后取同对象内的 title/price/qty/seller。"""
    offers = []
    seen = set()
    for m in re.finditer(r'"offerid":"(\d+)"', t):
        oid = m.group(1)
        if oid in seen:
            continue
        seen.add(oid)
        base = m.start()
        fwd = t[base: base + 3000]          # 同 offer 对象大致范围
        pm = re.search(r'"strPriceMoney":"([\d.]+)"', fwd)
        if not pm:
            continue
        tm = re.search(r'"title":"([^"]*)"', fwd)
        qm = re.search(r'"quantityBegin":(\d+)', fwd)
        sm = re.search(r'"loginId":"([^"]*)"', fwd)
        offers.append({
            'offer_id': oid,
            'price_single': float(pm.group(1)),
            'title': tm.group(1) if tm else '',
            'quantity_begin': int(qm.group(1)) if qm else None,
            'seller': sm.group(1) if sm else '',
            'link': f'https://detail.1688.com/offer/{oid}.html',
        })
    return offers


def search(oe, kw):
    # 主关键词: 只用 OE 号(最强唯一标识)
    for attempt_kw in [oe, oe + ' 福特', oe + ' 配件']:
        q = urllib.parse.quote(attempt_kw.encode('gbk'))
        url = f'https://p4psearch.1688.com/p4p114/p4psearch/offer2.htm?keywords={q}'
        sc, t = fetch(url)
        if sc != 200 or len(t) < 1000:
            continue
        offers = parse_offers(t)
        if offers:
            return offers, f'ok_offers{len(offers)}_kw={attempt_kw}'
        time.sleep(2 + random.random())
    return [], f'http_{sc}_len{len(t) if "t" in dir() else 0}'


def match_score(oe_norm, title):
    tn = norm(title)
    if oe_norm and oe_norm in tn:
        return 2  # 标题含OE号(强匹配=同OE零件, 汽配"一模一样"金标准)
    hit = sum(1 for k in ['福特', 'F150', 'F-150', '点火线圈', '火花塞', 'ABS', '传感器', '水管', '轴承', '变速箱', '本田', 'Honda', '马达'] if k.lower() in title.lower())
    return 1 if hit else 0


def main():
    os.makedirs(OUT, exist_ok=True)
    all_res = {}
    for oe, unit, cn in PRODUCTS:
        print(f'=== {oe} ({cn}) ===')
        offers, stat = search(oe, cn)
        oe_norm = norm(oe)
        for o in offers:
            o['match'] = match_score(oe_norm, o['title'])
            o['oe'] = oe
            o['unit'] = unit
            o['cn'] = cn
        matched = [o for o in offers if o['match'] >= 1]
        # 优先 OE 精确命中, 再按价格升序
        oe_hit = [o for o in matched if o['match'] == 2]
        oe_hit.sort(key=lambda x: x['price_single'])
        others = [o for o in matched if o['match'] == 1]
        others.sort(key=lambda x: x['price_single'])
        best = (oe_hit or others)[:8]
        all_res[oe] = {
            'kw': cn, 'unit': unit, 'stat': stat,
            'total_offers': len(offers), 'matched_total': len(matched),
            'oe_match_count': len(oe_hit),
            'oe_match': oe_hit[:8], 'others': others[:6],
            'best_lowest_oe': oe_hit[0] if oe_hit else (others[0] if others else None),
        }
        if oe_hit:
            lo = oe_hit[0]
            print(f"  最低OE同款 ¥{lo['price_single']} x{lo['quantity_begin']} | {lo['seller']} | {lo['title'][:40]}")
            print(f"  {lo['link']}")
        else:
            print(f"  无OE精确命中, 候选{len(others)}条, 状态:{stat}")
        time.sleep(2.5 + random.random())
    with open(f'{OUT}/ali_p4p_offers.json', 'w', encoding='utf-8') as f:
        json.dump(all_res, f, ensure_ascii=False, indent=2)
    print(f'\n保存 {OUT}/ali_p4p_offers.json')


if __name__ == '__main__':
    main()
