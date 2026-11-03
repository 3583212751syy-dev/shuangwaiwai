# -*- coding: utf-8 -*-
"""
apply_freight_to_ford.py — 把「产地→莆田运费估算」并入福特表既有列 (T/AO/AD)。
只填既有列，不改样式/图片/公式。运费按 2026 三通一达分区价估算（用户授权 AI 预估）。
"""
import json, sys, io
sys.path.insert(0, r"D:\ai-tools")
import cost_model as cm
import openpyxl

DETAIL = r"D:\ai-tools\ali_scrape_out\ali_detail_offers.json"
FORD = r"C:\Users\Administrator\Desktop\福特配件-墨西哥选品落表(按9.21样式).xlsx"

# OE -> (sheet, row)
MAP = {
    "F7LZ-7F293-AB": ("Sheet2", 8),
    "1L3Z-18663-AB": ("Sheet2", 9),
    "F4DZ-3517-A":   ("Sheet2", 10),
    "DG511":         ("Sheet2", 11),
    "SP-546":        ("Sheet2", 12),
    "BL3Z-2C204-B":  ("Sheet2", 13),
    "DG508":         ("Sheet2", 14),
    "SP-479":        ("Sheet2", 15),
    "9L3Z-2C204-A":  ("Sheet2", 16),
    "CV6Z-18472-AB": ("Sheet2", 17),
}

def price_50(cands):
    """选最优候选：优先「有 ≤50 件可成交档」的最低价；无则退而取最低起批价并标待确认。"""
    buyable = []   # (c, price, min)
    for c in cands:
        tiers = c.get("tiers") or []
        cover = [t for t in tiers if (t.get("min") or 0) <= 50]
        if cover:
            t = max(cover, key=lambda x: (x.get("min") or 0))   # 取最接近50的档(通常就是50档)
            buyable.append((c, t["price"], t["min"]))
    if buyable:
        c, price, tmin = min(buyable, key=lambda x: x[1])
        basis = f"50件档(min{tmin})¥{price}"
        flag = ""
    else:
        # 无 ≤50 档：取最低起批量档（50件买不到该价，标待确认）
        c = min(cands, key=lambda x: min((t.get("min") or 1e9) for t in (x.get("tiers") or [{"min":1e9}])))
        tiers = c.get("tiers") or []
        t = min(tiers, key=lambda x: (x.get("min") or 1e9))
        price, basis, flag = t["price"], f"无≤50档,起批{t['min']}件¥{t['price']}(价待确认)", "价待确认"
    return dict(price=price, seller=c.get("seller") or "(未署名)", oid=c.get("offer_id"),
                basis=basis, w=c.get("weight_g"), origin=c.get("deliver_from") or "未知",
                title=c.get("title",""), flag=flag)

def main(write=False):
    d = json.load(open(DETAIL, encoding="utf-8"))
    wb = openpyxl.load_workbook(FORD, data_only=False)
    rows = []
    for oe, (sn, r) in MAP.items():
        cands = d.get(oe, {}).get("candidates", []) if isinstance(d.get(oe), dict) else []
        if not cands:
            rows.append((oe, sn, r, None, "无抓取候选"))
            continue
        b = price_50(cands)
        # 重量占位值保护：汽配单件 <20g 视为占位，运费/AO 按 150g/件估算
        w_use = b["w"]
        w_note = ""
        if (w_use or 0) < 20:
            w_use = 150
            w_note = f"重量{b['w']}g疑似占位→按150g/件估算"
        box_kg, box_note = cm.estimate_box(b["origin"], w_use)
        fr = cm.estimate_putian_freight(b["origin"], box_kg, carrier="中通")
        pu_fr = fr["per_unit_freight"]
        T_new = round(b["price"] + pu_fr, 2)
        unit_w_kg = (w_use or 0) / 1000.0
        ao_est = cm.estimate_ao_from_density(unit_w_kg)
        rows.append(dict(oe=oe, sn=sn, r=r, price=b["price"], seller=b["seller"], origin=b["origin"],
                         w=b["w"], w_use=w_use, box_kg=box_kg, freight=fr, T_new=T_new,
                         ao_est=ao_est, w_note=w_note, basis=b["basis"], flag=b.get("flag","")))
    # 本田（用户给定 25，产地未知）
    hond = dict(oe="本田28120-GFC-771", sn="Sheet1", r=8, price=25.0, seller="曼陀罗舒(用户给定)",
               origin="未知(按标准估)", w=None, w_use=150, box_kg=None, freight=None,
               T_new=25.0, ao_est=cm.EST_SHIP_DENSITY, w_note="产地/重量未采集→按150g/件估算",
               basis="用户给定¥25/件(50件批发)")
    box_kg, _ = cm.estimate_box("未知", 150)
    fr = cm.estimate_putian_freight("未知", box_kg, carrier="中通")
    hond["box_kg"] = box_kg; hond["freight"] = fr
    hond["T_new"] = round(25.0 + fr["per_unit_freight"], 2)
    rows.append(hond)

    # 预览
    print("="*100)
    for x in rows:
        if "freight" not in x or not x.get("freight"):
            print(f"● {x['oe']}: {x.get('__skip','')}{x.get('w_note','') or x.get(4,'')}")
            continue
        print(f"● {x['oe']} | 产地={x['origin']} | 卖={x['seller']}")
        print(f"   产品价(50件档)=¥{x['price']} | 箱重={x['box_kg']}kg | {x['freight']['note']}")
        print(f"   ⇒ T(新采购价)=¥{x['T_new']}  | AO估算={x['ao_est']} (按装箱密度) | {x['w_note']}")
        print(f"   依据={x['basis']}")
    if not write:
        print("\n[DRY-RUN] 未写入。加 --write 才落表。")
        return
    # 写入既有列 T(20)/AO(41)/AD(30)
    for x in rows:
        if "freight" not in x or not x.get("freight"):
            continue
        ws = wb[x["sn"]]
        ws.cell(x["r"], 20).value = x["T_new"]          # T 采购价(含运费估算)
        # AO 仅当当前为空才写估算，避免覆盖已有公式行
        cur_ao = ws.cell(x["r"], 41).value
        if cur_ao in (None, ""):
            ws.cell(x["r"], 41).value = x["ao_est"]
        old_ad = ws.cell(x["r"], 30).value or ""
        tag = "【WorkBuddy采集】"
        if tag not in str(old_ad):
            old_ad = tag + str(old_ad)
        fnote = (f" | 莆田运费估算(中通寄福建): 箱{x['box_kg']}kg(单件重{x['w_use']}g/1688页标注,待实测), "
                 f"{x['freight']['box_freight']}元/箱÷50={x['freight']['per_unit_freight']}元/件; "
                 f"T=产品{x['price']}+运费{x['freight']['per_unit_freight']}={x['T_new']}; "
                 f"AO估算{x['ao_est']}(装箱密度,待箱规实测)"
                 f"{('; '+x['flag']) if x.get('flag') else ''}"
                 f"{('; '+x['w_note']) if x['w_note'] else ''}")
        ws.cell(x["r"], 30).value = str(old_ad) + fnote
    wb.save(FORD)
    print("\n[WRITE] 已写入 T/AO/AD 既有列，未改动样式/图片/公式。")

if __name__ == "__main__":
    main(write=("--write" in sys.argv))
