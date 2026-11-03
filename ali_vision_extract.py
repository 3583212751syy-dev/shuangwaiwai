# -*- coding: utf-8 -*-
"""
ali_vision_extract.py — 1688 详情页「精准抽取」引擎 (SpecForge 纪律)

级联策略 (deterministic-first, 仿 SpecForge):
  L1 规则层: 对 raw_text.txt 跑正则直抽 (零成本, 瞬时)
  L2 视觉层: 未决字段 → 截图 → 视觉后端抽取 (必须引用证据原文)
  L3 归一化: 单位统一 (kg / cm / 元) + 置信度评分
  L4 出处:   每个字段带 value + evidence(原文) + confidence + source

视觉后端 (--backend):
  workbuddy : 默认。读取 ali_vision_out/<OE>/vision_fill.json
              (由本机多模态 Read 读图后填好的结构化结果)
  gpt       : 本机 GPT 后端 (gpt_backend.py) —— 自动读 OPENAI_API_KEY(sk-) 或
              .codex/auth.json 的 ChatGPT OAuth 令牌, 调 GPT-4o 视觉抽图
  doubao    : 火山方舟 vision API (需 DOUBAO_API_KEY, 待用户给 key)
  gemini    : Google Gemini (需 GEMINI_API_KEY)

输出: ali_vision_out/<OE>/extract.json
字段 schema:
  price_50      50件可成交阶梯价(元)
  unit_weight   单件净重(kg)
  box_l/box_w/box_h  外箱尺寸(cm)
  box_qty       装箱数(件/箱)
  freight_putian 产地→莆田运费(元/件, 待补)
  origin        产地省份
每个字段 = {value, evidence, confidence, source}
confidence: high(原文命中) / medium(推断) / low(待核实) / null(缺失)
"""
import os, re, json, sys, argparse

OUT_ROOT = 'D:/ai-tools/ali_vision_out'

# ---------- L1 规则层 ----------
WEIGHT_PAT = [
    (r'重量[：: ]*\s*([\d.]+)\s*(?:kg|千克|公斤|KG)', 'kg'),
    (r'净重[：: ]*\s*([\d.]+)\s*(?:kg|千克|公斤|KG)', 'kg'),
    (r'单[个件]?重量[：: ]*\s*([\d.]+)\s*(?:kg|千克|公斤|KG)', 'kg'),
    (r'毛重[：: ]*\s*([\d.]+)\s*(?:kg|千克|公斤|KG)', 'kg'),
    (r'重量[：: ]*\s*([\d.]+)\s*(?:g|克|G)', 'g'),
]
DIM_PAT = [
    (r'尺寸[：: ]*\s*([\d.]+)\s*[×xX*]\s*([\d.]+)\s*[×xX*]\s*([\d.]+)', 'cm'),
    (r'规格[：: ]*\s*([\d.]+)\s*[×xX*]\s*([\d.]+)\s*[×xX*]\s*([\d.]+)', 'cm'),
    (r'长宽高[：: ]*\s*([\d.]+)\s*[×xX*]\s*([\d.]+)\s*[×xX*]\s*([\d.]+)', 'cm'),
]
BOXQTY_PAT = [
    (r'(?:装箱|整箱|箱规)[^0-9]{0,8}(\d+)\s*(?:个|件|只|pcs|PCS|只/箱)', None),
    (r'(\d+)\s*(?:个|件|只)\s*/\s*箱', None),
]
FREIGHT_PAT = [
    (r'(?:运费|物流|快递)[^0-9]{0,6}?([\d.]+)\s*元', None),
    (r'发(?:货|莆田)[^0-9]{0,6}?([\d.]+)\s*元', None),
]
ORIGIN_PAT = [
    (r'(?:发货|产地|所在地)[：: ]*\s*([\u4e00-\u9fa5]{2,6}?(?:省|市|区)?)', None),
]

def _num(s):
    try: return float(s)
    except: return None

def to_kg(v, unit):
    if v is None: return None
    return v/1000.0 if unit == 'g' else v

def rule_layer(text):
    """返回 {field: (value, evidence_str)}"""
    out = {}
    if not text: return out
    for pat, unit in WEIGHT_PAT:
        m = re.search(pat, text)
        if m:
            out['unit_weight'] = (to_kg(_num(m.group(1)), unit),
                                  m.group(0).strip())
            break
    for pat, _ in DIM_PAT:
        m = re.search(pat, text)
        if m:
            out['box_lwh'] = ([_num(m.group(1)), _num(m.group(2)), _num(m.group(3))],
                              m.group(0).strip())
            break
    for pat, _ in BOXQTY_PAT:
        m = re.search(pat, text)
        if m:
            out['box_qty'] = (_num(m.group(1)), m.group(0).strip())
            break
    for pat, _ in FREIGHT_PAT:
        m = re.search(pat, text)
        if m:
            out['freight_putian'] = (_num(m.group(1)), m.group(0).strip())
            break
    for pat, _ in ORIGIN_PAT:
        m = re.search(pat, text)
        if m:
            out['origin'] = (m.group(1), m.group(0).strip())
            break
    # 50件阶梯价: 找 "50" 档附近的价格
    m = re.search(r'50\s*(?:件|个|只|PCS)?[^0-9]{0,4}?([\d.]+)\s*元', text)
    if m:
        out['price_50'] = (_num(m.group(1)), m.group(0).strip())
    return out

# ---------- L2 视觉层 ----------
VISION_PROMPT = """你是跨境电商选品的数据抽取器。给出一张 1688 商品详情页截图,
请抽取以下字段, 规则(SpecForge 纪律):
- 只输出 JSON, 每个字段格式 {"value": <数值或可空>, "evidence": "<图中原文/可见字样>", "confidence": "high|medium|low"}
- 没在图中看到的字段 value 填 null, 不得猜测
- 单位: 重量用 kg(克请换算), 尺寸用 cm(长×宽×高), 价格用 元
- 重点找: 50件可成交阶梯价、单件净重、外箱尺寸(长×宽×高)、装箱数、产地→莆田运费、产地省份
字段: price_50, unit_weight, box_l, box_w, box_h, box_qty, freight_putian, origin
"""

def vision_fill_path(oe_dir):
    return os.path.join(oe_dir, 'vision_fill.json')

def load_vision_fill(oe_dir):
    p = vision_fill_path(oe_dir)
    if os.path.exists(p):
        try: return json.load(open(p, encoding='utf-8'))
        except: return {}
    return {}

def gpt_vision_res(oe_dir):
    """用本机 GPT 后端(官方sk-或ChatGPT OAuth令牌)读截图抽规格, 返回 vision_res 形 dict。"""
    try:
        import gpt_backend
    except Exception as e:
        print('  [gpt] 导入失败:', e); return {}
    # 收集截图
    imgs = []
    for ext in ('png', 'jpg', 'jpeg', 'webp'):
        imgs += [os.path.join(oe_dir, f) for f in os.listdir(oe_dir)
                 if f.lower().endswith('.' + ext) and os.path.isfile(os.path.join(oe_dir, f))]
    if not imgs:
        print('  [gpt] 未找到截图, 跳过'); return {}
    try:
        raw = gpt_backend.gpt_vision(VISION_PROMPT, imgs)
    except Exception as e:
        print('  [gpt] 调用失败:', e); return {}
    # 抽取 JSON
    m = re.search(r'\{.*\}', raw, re.S)
    if not m:
        print('  [gpt] 返回非 JSON'); return {}
    try:
        data = json.loads(m.group(0))
    except Exception:
        print('  [gpt] JSON 解析失败'); return {}
    # 归一: 兼容两种结构 (直接字段 / {value,evidence,confidence})
    out = {}
    for k in ['price_50', 'unit_weight', 'box_l', 'box_w', 'box_h', 'box_qty', 'freight_putian', 'origin']:
        v = data.get(k)
        if isinstance(v, dict):
            if v.get('value') is not None:
                out[k] = {'value': v.get('value'), 'evidence': v.get('evidence', ''),
                          'confidence': v.get('confidence', 'medium')}
        elif v is not None:
            out[k] = {'value': v, 'evidence': 'GPT视觉抽取', 'confidence': 'medium'}
    return out

# ---------- L3/L4 归一化 + 出处 ----------
def build_field(value, evidence, confidence, source):
    return {"value": value, "evidence": evidence, "confidence": confidence, "source": source}

def merge(oe, rule_res, vision_res):
    f = {}
    src_rule = "1688 raw_text 正则"
    src_vis = "视觉AI抽取(截图)"
    # price_50
    if 'price_50' in vision_res and vision_res['price_50'].get('value') is not None:
        f['price_50'] = build_field(vision_res['price_50']['value'], vision_res['price_50'].get('evidence',''),
                                    vision_res['price_50'].get('confidence','medium'), src_vis)
    elif 'price_50' in rule_res:
        f['price_50'] = build_field(rule_res['price_50'][0], rule_res['price_50'][1], 'high', src_rule)
    # unit_weight
    if vision_res.get('unit_weight', {}).get('value') is not None:
        f['unit_weight'] = build_field(vision_res['unit_weight']['value'], vision_res['unit_weight'].get('evidence',''),
                                       vision_res['unit_weight'].get('confidence','medium'), src_vis)
    elif 'unit_weight' in rule_res:
        f['unit_weight'] = build_field(rule_res['unit_weight'][0], rule_res['unit_weight'][1], 'high', src_rule)
    # box dims
    if vision_res.get('box_l') is not None or 'box_lwh' in rule_res:
        pass
    if 'box_lwh' in rule_res:
        l,w,h = rule_res['box_lwh'][0]
        f['box_l'] = build_field(l, rule_res['box_lwh'][1], 'high', src_rule)
        f['box_w'] = build_field(w, rule_res['box_lwh'][1], 'high', src_rule)
        f['box_h'] = build_field(h, rule_res['box_lwh'][1], 'high', src_rule)
    else:
        for k in ['box_l','box_w','box_h']:
            if vision_res.get(k, {}).get('value') is not None:
                f[k] = build_field(vision_res[k]['value'], vision_res[k].get('evidence',''),
                                   vision_res[k].get('confidence','medium'), src_vis)
    # box_qty
    if vision_res.get('box_qty', {}).get('value') is not None:
        f['box_qty'] = build_field(vision_res['box_qty']['value'], vision_res['box_qty'].get('evidence',''),
                                   vision_res['box_qty'].get('confidence','medium'), src_vis)
    elif 'box_qty' in rule_res:
        f['box_qty'] = build_field(rule_res['box_qty'][0], rule_res['box_qty'][1], 'high', src_rule)
    # freight
    if vision_res.get('freight_putian', {}).get('value') is not None:
        f['freight_putian'] = build_field(vision_res['freight_putian']['value'], vision_res['freight_putian'].get('evidence',''),
                                          vision_res['freight_putian'].get('confidence','low'), src_vis)
    elif 'freight_putian' in rule_res:
        f['freight_putian'] = build_field(rule_res['freight_putian'][0], rule_res['freight_putian'][1], 'medium', src_rule)
    else:
        f['freight_putian'] = build_field(None, '未抓到发莆田运费', 'low', '缺失')
    # origin
    if vision_res.get('origin'):
        f['origin'] = build_field(vision_res['origin'].get('value'), vision_res['origin'].get('evidence',''),
                                  vision_res['origin'].get('confidence','medium'), src_vis)
    elif 'origin' in rule_res:
        f['origin'] = build_field(rule_res['origin'][0], rule_res['origin'][1], 'high', src_rule)
    return f

def process_oe(oe_dir, backend='workbuddy'):
    oe = os.path.basename(oe_dir)
    text = ''
    rt = os.path.join(oe_dir, 'raw_text.txt')
    if os.path.exists(rt):
        text = open(rt, encoding='utf-8', errors='ignore').read()
    rule_res = rule_layer(text)
    if backend == 'gpt':
        vision_res = gpt_vision_res(oe_dir)
    else:
        vision_res = load_vision_fill(oe_dir)
    fields = merge(oe, rule_res, vision_res)
    # 置信度总览
    confs = [v['confidence'] for v in fields.values() if v['confidence'] != 'low' or v['value'] is not None]
    out = {
        "oe": oe,
        "fields": fields,
        "rule_hits": list(rule_res.keys()),
        "vision_filled": list(vision_res.keys()),
        "coverage": f"{sum(1 for v in fields.values() if v['value'] is not None)}/{len(fields)}",
    }
    json.dump(out, open(os.path.join(oe_dir, 'extract.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--oe', help='只处理某个 OE 目录')
    ap.add_argument('--list', action='store_true', help='列出所有待处理 OE')
    ap.add_argument('--backend', default='workbuddy', choices=['workbuddy', 'gpt', 'doubao', 'gemini'],
                   help='视觉后端 (默认 workbuddy; gpt=本机GPT后端)')
    args = ap.parse_args()
    if not os.path.exists(OUT_ROOT):
        print('OUT_ROOT 不存在:', OUT_ROOT, '(先跑 ali_vision_capture.js)')
        return
    oes = [d for d in os.listdir(OUT_ROOT) if os.path.isdir(os.path.join(OUT_ROOT, d))]
    if args.oe:
        oes = [args.oe]
    if args.list:
        print('待处理 OE:', oes); return
    for oe in oes:
        r = process_oe(os.path.join(OUT_ROOT, oe), backend=args.backend)
        print(f"[{oe}] coverage={r['coverage']} rule={r['rule_hits']} vision={r['vision_filled']}")

if __name__ == '__main__':
    main()
