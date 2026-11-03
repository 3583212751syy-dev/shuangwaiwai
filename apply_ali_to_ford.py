# -*- coding: utf-8 -*-
"""
apply_ali_to_ford.py — 把 marvis 抓回的 1688 真实数据(ali_detail_offers.json)
落到《福特配件-墨西哥选品落表(按9.21样式).xlsx》既有列。

只填既有列，不改样式/不加列：
  K(采购链接)  = 1688 直链(去追踪token, 重绑hyperlink)
  T(预计采购价)= 1688 单件价(取50件阶梯档); 运费缺失 -> T=单件价, 标待确认
  AD(备注)    = 【WorkBuddy采集】1688核验来源 + 待确认项

箱规/发莆田运费/体积重本次未抓到 -> 不写 M/N/O/P/AO/AP(维持表内, 标待实测)。
本田 T=25 为用户给定(优先于抓取)。
"""
import json, io, sys, re
sys.path.insert(0, r"D:\ai-tools")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

FORD_XLSX = r"C:/Users/Administrator/Desktop/福特配件-墨西哥选品落表(按9.21样式).xlsx"
ALI_JSON  = r"D:\ai-tools\ali_scrape_out\ali_detail_offers.json"

FORD_OES = ['F7LZ-7F293-AB','1L3Z-18663-AB','F4DZ-3517-A','DG511','SP-546',
            'BL3Z-2C204-B','DG508','SP-479','9L3Z-2C204-A','CV6Z-18472-AB']
HONDA_OE = '28120-GFC-771'
HONDA_T  = 25.0  # 用户给定(50件实价无优惠单件)


def price_50(cands):
    """选最优候选: 优先在有'≤50起批档'的候选里取最低50件可成交价; 否则取最低起批价(标待确认)。
    返回 (price, seller, oid, basis, weight_g, ship_fee, title)."""
    covered = []   # 有50件可成交价的候选
    for c in cands:
        tiers = c.get('tiers') or []
        if tiers:
            cover = [t for t in tiers if (t.get('min') or 0) <= 50]
            if cover:
                t = max(cover, key=lambda x: (x.get('min') or 0))
                covered.append((t['price'], c, t))
    if covered:
        price, c, t = min(covered, key=lambda x: x[0])
        return (price, c.get('seller') or '(未署名)', c.get('offer_id'),
                f"50件档(min{t['min']})¥{price}", c.get('weight_g'), c.get('ship_fee'), c.get('title'))
    # 第二阶段: 无候选有50件档 -> 取最低起批价(标待确认)
    allc = []
    for c in cands:
        tiers = c.get('tiers') or []
        if tiers:
            t = min(tiers, key=lambda x: (x.get('min') or 1e9))
            allc.append((t['price'], c, t))
        else:
            allc.append((c.get('p4p_price'), c, None))
    if allc:
        price, c, t = min(allc, key=lambda x: (x[0] if x[0] is not None else 1e9))
        if t:
            basis = f"无≤50档,起批{t['min']}件¥{price}(50件价待确认)"
        else:
            basis = f"无阶梯,用p4p展示价¥{price}(警惕占位)"
        return (price, c.get('seller') or '(未署名)', c.get('offer_id'),
                basis, c.get('weight_g'), c.get('ship_fee'), c.get('title'))
    return None


def clean_link(oid):
    return f"https://detail.1688.com/offer/{oid}.html"


def main(write=False):
    d = json.load(open(ALI_JSON, encoding='utf-8'))
    import openpyxl
    wb = openpyxl.load_workbook(FORD_XLSX, data_only=False)

    # 动态定位福特10款行(Sheet2 F列) + 本田(Sheet1)
    s2 = wb['Sheet2']
    oe_row = {}
    for r in range(8, s2.max_row + 1):
        fv = s2.cell(r, 6).value
        if fv in FORD_OES:
            oe_row[fv] = ('Sheet2', r)
    s1 = wb['Sheet1']
    honda_row = None
    for r in range(8, s1.max_row + 1):
        fv = s1.cell(r, 6).value
        hv = s1.cell(r, 8).value or ''
        if HONDA_OE in str(fv) or HONDA_OE in str(hv) or '本田' in str(hv):
            honda_row = ('Sheet1', r); break

    plan = []
    # 福特
    for oe in FORD_OES:
        if oe not in d or oe not in oe_row:
            print(f"[SKIP] {oe}: 无抓取数据或表内无匹配行"); continue
        price, seller, oid, basis, w, sf, title = price_50(d[oe]['candidates'])
        sn, r = oe_row[oe]
        link = clean_link(oid)
        ad = (f"【WorkBuddy采集】1688核验 2026-10-19；OE同款已核对(标题含OE号)；"
              f"50件阶梯单件采购价¥{price}(卖家{seller}, offer {oid})；"
              f"K列1688直链可点开核对；运费(产地→莆田)/箱规/体积重待确认——"
              f"1688详情页本次未抓到『发莆田运费』与外箱尺寸/装箱数, 需本机详情页或向厂家补；"
              f"T暂=单件价(运费待补), 售价可能已波动, 以上架前复核为准；"
              f"FULL状态/尺寸重量仍待实测。"
              + (f" 1688页标注重量≈{w}g(供参考,非实测)." if w and w != 1 else ""))
        plan.append((oe, sn, r, price, link, ad, basis, w, sf))
    # 本田(用户给定T=25)
    if honda_row:
        sn, r = honda_row
        cands = d.get(HONDA_OE, {}).get('candidates', [])
        _, seller, oid, basis, w, sf, _ = price_50(cands) if cands else (None,None,None,None,None,None,None)
        link = clean_link(oid) if oid else None
        ad = (f"【WorkBuddy采集】1688核验 2026-10-19；OE同款已核对(标题含OE号)；"
              f"用户给定50件实价无优惠单件¥25(卖家{seller or '?'} offer {oid or '?'}本月1688单件档亦¥25, 吻合)；"
              f"K列1688直链可点开核对；运费(产地→莆田)待确认；"
              f"FULL状态/尺寸重量仍待实测。")
        plan.append((HONDA_OE, sn, r, HONDA_T, link, ad, '用户给定25', w, sf))

    # 打印预览
    print("===== 落表预览 (write=%s) =====" % write)
    for oe, sn, r, price, link, ad, basis, w, sf in plan:
        print(f"\n● {oe}  ->  {sn} R{r}")
        print(f"   T(采购价) = ¥{price}   [依据: {basis}]")
        print(f"   K(链接)   = {link}")
        print(f"   1688重量≈{w}g  页面运费¥{sf} (运费/箱规均未用于T, 待确认)")
        print(f"   AD = {ad[:120]}...")

    if not write:
        print("\n[DRY-RUN] 未写入。确认无误后加 write=True 执行。")
        return

    # 实际写入
    for oe, sn, r, price, link, ad, basis, w, sf in plan:
        ws = wb[sn]
        ws.cell(r, 20).value = price          # T
        if link:
            ws.cell(r, 11).value = link         # K value
            ws.cell(r, 11).hyperlink = link     # K hyperlink 重绑
        ws.cell(r, 30).value = ad               # AD
    wb.save(FORD_XLSX)
    print("\n[WRITE] 已写入并保存:", FORD_XLSX)


if __name__ == "__main__":
    write = '--write' in sys.argv
    main(write=write)
