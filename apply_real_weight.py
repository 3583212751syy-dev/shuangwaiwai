# -*- coding: utf-8 -*-
"""
apply_real_weight.py — 用上网查到的 OEM/厂家权威净重 + 尺寸，更新福特表 Q(重量)/M,N,O(尺寸)/P(体积)/AO(配重比)/T(含运费)。
只填既有列，不改样式/图片/链接。重量来源标注在 AD。
"""
import sys, io
sys.path.insert(0, r"D:\ai-tools")
import cost_model as cm
import openpyxl

FORD = r"C:\Users\Administrator\Desktop\福特配件-墨西哥选品落表(按9.21样式).xlsx"

# OE -> (sheet,row, 真实净重kg, (长,宽,高 cm)或None, 重量来源说明, 基础产品价50件档)
DATA = {
    "F7LZ-7F293-AB": ("Sheet2", 8, 0.35, (15,12,10), "Motorcraft/fordparts 0.27-0.45kg; rebornfj尺寸15×12×10cm", 53),
    "1L3Z-18663-AB": ("Sheet2", 9, 0.30, None, "Dorman626-211直接替代件标0.1kg, 换代件JL3Z标0.9kg→取中0.3kg(待实测)", 19),
    "F4DZ-3517-A":   ("Sheet2",10, 0.18, None, "fordparts 0.30-0.40lb(136-181g), 转向柱轴承", 18),
    "DG511":         ("Sheet2",11, 0.30, (9,6,18), "cowtotal厂家 0.3kg/90×60×180mm", 16),
    "SP-546":        ("Sheet2",12, 0.05, None, "Motorcraft SP546 单支0.023-0.05kg(火花塞)", 14),
    "BL3Z-2C204-B":  ("Sheet2",13, 0.36, (18.8,6.4,19.3), "fordparts 0.80lb(363g); 尺寸7.4×2.5×7.6in", 26),
    "DG508":         ("Sheet2",14, 0.35, (9.5,9,19.5), "cowtotal厂家 0.35kg/95×90×195mm", 14),
    "SP-479":        ("Sheet2",15, 0.05, None, "Motorcraft SP479 单支≈0.05kg(火花塞)", 5),
}
# 9L3Z / CV6Z / 本田 补录
DATA["9L3Z-2C204-A"] = ("Sheet2",16, 0.25, (15.2,8.1,11.7), "fordparts 0.50-0.60lb(227-272g); 尺寸6.0×3.2×4.6in", 20)
DATA["CV6Z-18472-AB"] = ("Sheet2",17, 0.50, (9.7,27.4,34.8), "fordparts 1.10lb(499g); 尺寸3.8×10.8×13.7in(暖风水管)", 29)
DATA["本田28120-GFC-771"] = ("Sheet1",8, 0.27, None, "本田零件目录 impex-jp: PINION ASSY STARTER(14T/40T) 净重0.266kg", 25)

def main(write=False):
    wb = openpyxl.load_workbook(FORD, data_only=False)
    print("="*90)
    for oe,(sn,r,w,dims,src,base) in DATA.items():
        # 运费按真实净重 + 50件/箱 + 包装0.4kg
        box_kg, _ = cm.estimate_box("福建", w*1000)  # 产地不影响福建到件价, 用标准估算
        fr = cm.estimate_putian_freight("福建", box_kg, "中通")
        pu = fr["per_unit_freight"]
        T_new = round(base + pu, 2)
        # AO: 有尺寸算真实, 无尺寸按装箱密度估
        if dims:
            vol_cm3 = round(dims[0]*dims[1]*dims[2],1)
            ao = round(w/(vol_cm3/1e6),1)
            ao_src = f"真实(尺寸{dims[0]}×{dims[1]}×{dims[2]}cm)"
        else:
            ao = round(cm.EST_SHIP_DENSITY,1)
            ao_src = f"估算(装箱密度{cm.EST_SHIP_DENSITY}kg/m³,待箱规实测)"
        # 输出
        print(f"● {oe} | 净重={w}kg | 箱重={box_kg}kg | {fr['note']}")
        print(f"   T(新)=¥{T_new} | AO={ao}({ao_src}) | {src}")
        if not write:
            continue
        ws = wb[sn]
        ws.cell(r,17).value = w                      # Q 净重(kg)
        if dims:
            ws.cell(r,13).value = dims[0]             # M
            ws.cell(r,14).value = dims[1]             # N
            ws.cell(r,15).value = dims[2]             # O
            ws.cell(r,16).value = vol_cm3             # P 体积 cm³
        ws.cell(r,41).value = ao                      # AO 配重比
        ws.cell(r,20).value = T_new                   # T 采购价(含运费)
        old = str(ws.cell(r,30).value or "")
        tag = "【WorkBuddy采集】"
        if tag not in old: old = tag+old
        fnote = (f" | 净重(上网查OEM/厂家,2026-10-19): {w}kg — {src}; "
                 f"莆田运费(中通寄福建,50件/箱+包0.4kg): 箱{box_kg}kg,{fr['box_freight']}元÷50={pu}元/件; "
                 f"T=产品{base}+运费{pu}={T_new}; AO={ao}({ao_src})")
        ws.cell(r,30).value = old + fnote
    if not write:
        print("\n[DRY-RUN] 未写入。加 --write 落表。")
        return
    wb.save(FORD)
    print("\n[WRITE] 已更新 Q/M,N,O,P/AO/T/AD 既有列，未动样式/图片/链接。")

if __name__ == "__main__":
    main(write=("--write" in sys.argv))
