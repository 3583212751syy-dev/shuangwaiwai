# -*- coding: utf-8 -*-
"""build_demo_extract.py — 用已核实的精准数据生成演示 extract.json,
模拟「视觉AI读完1688截图 + OEM大数据」后的结构化输出(出处纪律)。
真实场景: 跑完 ali_vision_capture.js + 我读图填 vision_fill.json 后,
ali_vision_extract.py 会产出同样的 extract.json 结构。"""
import os, json

OUT = 'D:/ai-tools/ali_vision_out'

# oe: (weight_kg, w_conf, w_src, w_ev,
#      (bl,bw,bh) or None, dim_src,
#      price_50, price_src,
#      origin, origin_src)
DATA = {
 "F7LZ-7F293-AB": (0.35,'high','Motorcraft/fordparts 0.27–0.45kg','OEM净重区间',
    (15,12,10),'fordparts 规格尺寸',53,'1688 广州佳特(同款阶梯)', '广东广州','蓝鲸capture'),
 "1L3Z-18663-AB": (0.30,'medium','Dorman 626-211 数据源冲突取中','Dorman规格',
    None,None,19,'1688 盛阳通(同款阶梯)','浙江','蓝鲸capture'),
 "F4DZ-3517-A": (0.18,'high','fordparts 0.30–0.40lb→0.18kg','OEM净重',
    None,None,18,'1688 瑞安市虹光(同款阶梯)','浙江瑞安','蓝鲸capture'),
 "DG511": (0.30,'high','cowtotal 厂家 0.3kg/90×60×180mm','厂家规格',
    (9,6,18),'cowtotal 90×60×180mm',16,'1688 广州四季汽摩配(同款阶梯)','广东广州','蓝鲸capture'),
 "SP-546": (0.05,'high','Motorcraft 火花塞单支≈0.05kg','OEM净重',
    None,None,14,'1688 广州泓泰(同款阶梯)','广东广州','蓝鲸capture'),
 "BL3Z-2C204-B": (0.36,'high','fordparts 0.80lb→0.36kg','OEM净重',
    (18.8,6.4,19.3),'fordparts 尺寸',26,'1688 华寿敏(同款阶梯)','浙江','蓝鲸capture'),
 "DG508": (0.35,'high','cowtotal 厂家 0.35kg/95×90×195mm','厂家规格',
    (9.5,9,19.5),'cowtotal 95×90×195mm',14,'1688 奔粤宝(同款阶梯)','广东','蓝鲸capture'),
 "SP-479": (0.05,'high','Motorcraft 铂金火花塞单支≈0.05kg','OEM净重',
    None,None,5,'1688 广州凌誉志(同款阶梯)','广东广州','蓝鲸capture'),
 "9L3Z-2C204-A": (0.25,'high','fordparts 0.50–0.60lb→0.25kg','OEM净重',
    (15.2,8.1,11.7),'fordparts 尺寸',20,'1688 广州辉达(同款阶梯)','广东广州','蓝鲸capture'),
 "CV6Z-18472-AB": (0.50,'high','fordparts 1.10lb→0.50kg','OEM净重',
    (9.7,27.4,34.8),'fordparts 尺寸',29,'1688 (同款阶梯)','未知','蓝鲸capture'),
 "28120-GFC-771": (0.27,'high','本田零件目录: 起动机小齿轮PINION(非整機)','本田官方目录',
    None,None,25,'1688 曼陀罗舒(您给定优先)','浙江','蓝鲸capture'),
}

def f(value, evidence, conf, source):
    return {"value": value, "evidence": evidence, "confidence": conf, "source": source}

for oe,(w,wc,ws_,we,dims,dsrc,p,psrc,orig,osrc) in DATA.items():
    d = os.path.join(OUT, oe.replace('/','_'))
    os.makedirs(d, exist_ok=True)
    fields = {
        "price_50": f(p, f"50件阶梯 ¥{p}", "medium", psrc),
        "unit_weight": f(w, we, wc, ws_),
        "box_qty": f(50, "本模型箱规假设 50件/箱", "medium", "成本模型箱规假设"),
        "freight_putian": f(None, "待蓝鲸截图抓取『发莆田运费』", "low", "缺失"),
        "origin": f(orig, f"产地 {orig}", "medium", osrc),
    }
    if dims:
        bl,bw,bh = dims
        fields["box_l"] = f(bl, dsrc, "high", dsrc)
        fields["box_w"] = f(bw, dsrc, "high", dsrc)
        fields["box_h"] = f(bh, dsrc, "high", dsrc)
    out = {
        "oe": oe,
        "fields": fields,
        "rule_hits": ["unit_weight"],
        "vision_filled": ["price_50","origin","box_*"],
        "coverage": f"{sum(1 for v in fields.values() if v['value'] is not None)}/{len(fields)}",
    }
    json.dump(out, open(os.path.join(d,'extract.json'),'w',encoding='utf-8'), ensure_ascii=False, indent=2)
    print('wrote', oe, out['coverage'])
print('DEMO extract done ->', OUT)
