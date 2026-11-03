# 把福特配件比价数据按《墨西哥选品.xlsx》9.21 模板格式落到 Sheet2(新品标签)。
# 规则：只填既有列、不新增列、不改样式、复制 R7 公式改行号、图片不碰。
import openpyxl, re, copy

SRC = r'C:\Users\Administrator\Desktop\墨西哥选品.xlsx'
OUT = r'C:\Users\Administrator\Desktop\福特配件-墨西哥选品落表(按9.21样式).xlsx'
PFX = 'https://articulo.mercadolibre.com.mx/'

# 列号: A1 B2 C3 D4 E5 F6 G7 H8 I9 J10 K11 L12 M13 N14 O15 P16 Q17 R18 S19 T20 U21 V22 W23 X24 Y25 Z26 AA27 AB28 AC29 AD30 AE31 AF32 AG33 AH34 AI35 AJ36 AK37 AL38 AM39 AN40 AO41 AP42 AQ43 AR44 AS45
FORMULA_COLS = [16, 18, 19, 23, 24, 25, 26, 27, 28, 29, 41, 42]  # P R S W X Y Z AA AB AC AO AP

data = [
    dict(oe='F7LZ-7F293-AB', h='变速箱空挡/档位开关 (F-150)', ml=802.95, t=65, i='',
         j=PFX+'MLM-3169033671-ford-sensor-transmision-f7lz-7f293-ab-para-f150-abs-metal-_JM',
         l='', m='', n='', o='', q='', note='尺寸重量待供应商实测'),
    dict(oe='1L3Z-18663-AB', h='暖风供水铁水管 (F-150 4.2L 97-07)', ml=326.94, t=18, i='铁',
         j=PFX+'MLM-3036052142-tubo-agua-calefaccion-para-ford-f150-42-1997-07-1l3z18663ab-_JM',
         l='', m='', n='', o='', q='', note='铁水管；尺寸重量待供应商实测'),
    dict(oe='F4DZ-3517-A', h='转向柱上轴承修理包 (F150/Mustang)', ml=152.67, t=18.88, i='',
         j=PFX+'MLM-2925811062-baleros-columna-direccion-para-f150-f250-f350-f4dz-3517-a-_JM',
         l='', m='', n='', o='', q='', note='轴承修理包；单套重量待供应商实测'),
    dict(oe='DG511', h='点火线圈 (F-150 5.4L/林肯)', ml=385.57, t=14.5, i='',
         j=PFX+'MLM-3535419615-bobina-encendido-dg511-para-ford-auto-nuevo-_JM',
         l='', m=15, n=10, o=10, q=1.0, note='约1.0kg/15×10×10cm(供应商资料页，待实测)'),
    dict(oe='SP-546', h='铱金火花塞 PZK14F (8支装)', ml=604.93, t=14, i='铱金',
         j=PFX+'MLM-5137370568-bujia-motorcraft-sp-546-ford-f-150-f-450-mustang-gt-8-uni-_JM',
         l='8支装', m='', n='', o='', q='', note='铱金火花塞8支装；单只重量待实测'),
    dict(oe='BL3Z-2C204-B', h='前ABS轮速传感器 (F-150/Expedition)', ml=330.76, t=30, i='',
         j=PFX+'MLM-5564538286-sensor-abs-delantero-izq-y-der-para-ford-f-150-expedition-v8-2011-2012-2014-54l-lincoln-navigator-alta-calidad-cl3z2c204b-bl3z2c204b-cl3z2c204a-bl3z2c204a-5s12926-als2250-_JM',
         l='', m='', n='', o='', q='', note='互换编号供货(CL3Z/ALS)，无BL3Z直连货源；尺寸重量待实测'),
    dict(oe='DG508', h='点火线圈 (F-150 5.4L)', ml=385.57, t=14.5, i='',
         j=PFX+'MLM-3535429299-bobina-encendido-dg508-para-ford-auto-nuevo-_JM',
         l='', m=95, n=90, o=195, q=0.35, note='0.35kg/95×90×195mm(供应商资料页)'),
    dict(oe='SP-479', h='铂金火花塞 AGSF22WM (4支装)', ml=458.01, t=4.7, i='铂金',
         j=PFX+'MLM-5441651480-bujia-de-platino-sp-479-agsf22wm-de-4-piezas-for-ford-for-gy-_JM',
         l='4支装', m='', n='', o='', q='', note='铂金火花塞4支装；单只重量待实测'),
    dict(oe='9L3Z-2C204-A', h='前ABS轮速传感器', ml=959.77, t=28, i='',
         j=PFX+'MLM-6226753052-sensor-de-velocidad-de-rueda-abs-delantero-9l3z-2c204-a-_JM',
         l='', m='', n='', o='', q=0.23, note='约0.23kg(第三方参数页autoelements，待供应商实测)'),
    dict(oe='CV6Z-18472-AB', h='暖风水管总成 (翼虎/Escape 1.6T)', ml=388.97, t=29, i='',
         j=PFX+'MLM-3523778318-manguera-calefaccion-para-ford-escape-13-16-cv6z-18472-ab-_JM',
         l='', m='', n='', o='', q='', note='暖风水管总成；尺寸重量待供应商实测'),
]

wb = openpyxl.load_workbook(SRC)
ws = wb['Sheet2']
START = 8

for idx, row in enumerate(data):
    tr = START + idx
    has_dims = (row['m'] != '' and row['n'] != '' and row['o'] != '')  # 长宽高齐全才算体积/配重比
    # 复制 R7 整行样式 + 公式(改行号) 到目标行；尺寸缺失的行不写 P/AO/AP 公式(留空待实测, 避免编造/报错)
    for c in range(1, 49):
        sc = ws.cell(7, c)
        tc = ws.cell(tr, c)
        tc.font = copy.copy(sc.font)
        tc.fill = copy.copy(sc.fill)
        tc.border = copy.copy(sc.border)
        tc.alignment = copy.copy(sc.alignment)
        tc.number_format = sc.number_format
        tc.protection = copy.copy(sc.protection)
        if c in FORMULA_COLS and isinstance(sc.value, str) and sc.value.startswith('='):
            if c in (16, 41, 42) and not has_dims:
                tc.value = None  # 尺寸缺失: 清空模板残留的P/AO/AP公式, 待实测(样式保留)
                continue
            f = re.sub(r'([A-Z]+\$?)7(?![0-9])', lambda m: m.group(1) + str(tr), sc.value)
            tc.value = f
    # 填数据列(既有列, 不新增)
    ws.cell(tr, 6).value = row['oe']      # F 同行SKU/OE
    ws.cell(tr, 8).value = row['h']       # H 产品中文名称
    if row['i']:
        ws.cell(tr, 9).value = row['i']   # I 材质
    jc = ws.cell(tr, 10)                  # J 同行链接(articulo直链, 重绑hyperlink)
    jc.value = row['j']
    jc.hyperlink = row['j']
    if row['l']:
        ws.cell(tr, 12).value = row['l']  # L 规格/件数
    for col, key in [(13, 'm'), (14, 'n'), (15, 'o')]:
        # 尺寸缺失显式清空模板残留默认值, 不编造
        ws.cell(tr, col).value = row[key] if row[key] != '' else None
    ws.cell(tr, 17).value = row['q'] if row['q'] != '' else None   # Q 重量kg (缺失清空)
    ws.cell(tr, 20).value = row['t']       # T 预计采购价(1688最低)
    ws.cell(tr, 21).value = row['ml']      # U 墨西哥售价比索
    ws.cell(tr, 22).value = 0.18           # V 佣金税金(模板参考值, 待确认)
    ws.cell(tr, 32).value = '福特'         # AF 品牌
    ws.cell(tr, 43).value = 'Autopartes'   # AQ 西语类目(通用词)
    ws.cell(tr, 44).value = '福特汽车配件' # AR 中文类目
    ad = ('【WorkBuddy采集】采集日期2026-09-23；FULL状态待确认；尺寸重量部分为供应商/'
          '第三方参数页，待实测；佣金税金取模板参考0.18，实际以平台为准。' + row['note'])
    ws.cell(tr, 30).value = ad             # AD 备注

wb.save(OUT)
print('SAVED', OUT, 'rows', START, '-', START+len(data)-1)
