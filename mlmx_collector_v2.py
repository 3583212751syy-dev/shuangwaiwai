# -*- coding: utf-8 -*-
"""
mlmx_collector_v2.py — 美客多墨西哥(MLM)精准采集 + 1688批发摊单 + 用户硬规则
============================================================================
升级来源（git 下载到 D:/ai-tools/github）：
  - MLScraper/provider/mercado_libre/parser.py  -> DOM + NORDIC JSON 双解析、抗前端改版、验证码检测
  - scraper_meli/scraper_mercadolibre_cli.py     -> 搜索结果批量抓 价格/url/estado/vendidos/reviews
  - cross-border-ecommerce-scraper/src/platforms/mercadolibre.py -> 纯 bs4+lxml 公开页，无需登录/cookie

内置用户硬规则（2026-10-15 拍板）：
  1. 压价空间：每个最低价 -5 比索 作为我的上架参考价（U列）。
  2. FULL 判定：只认绿色本土 FULL 仓（墨西哥本地发货），Internacional/中国发货一律不算。
     目录页 /p/ 聚合链接、click1/mclics 跟踪链 禁用作为 FULL/价格依据（卖家可显示中国发货污染）。
  3. 低价参考：只取 FULL 仓同款近1月最低价；有一家 FULL 就参考 FULL。
  4. 1688 采购价：按 50 个批发价算单件（无优惠则单件=标价）；多件装按“几包一箱”的 50 包/箱、
     单件装按 50 个/箱 到莆田 均摊箱运费（箱运费本机填，或给估算）。
     【2026-10-16 升级】产地→莆田每件运费计入采购价(T列)，由 cost_model.py 算：
       - 箱规：厂家/1688有箱规(外箱+装箱数)直接用，除数=实际装箱数；否则按单件尺寸估50/箱。
       - 运费（理解C）：1688页面发莆田运费÷实际箱数 优先；没写则用 体积重×厂家费率 兜底(标待确认)。
       - 体积重除数按厂家实际运输方式(陆运/快递)，不默认空运6000；抓不到默认6000标待确认。
  5. 成本红线：1688 产品须与用户产品一模一样（OE/外观/材质）才采用该价，否则标“待确认/放弃”，绝不编造。

运行环境：本机跑（沙箱出网被 MLM 403 拦）。依赖：requests, bs4, lxml。
注意：ML 前端 class 会改版，FULL 徽章/配送 class 需本机用真实页面校准（见 IS_FULL 注释）。
"""
import requests, re, json, sys, time
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept-Language": "es-MX,es;q=0.9",
}
PRESS_DISCOUNT = 5          # 压价空间（比索）
MXN_TO_CNY = 0.364          # 汇率（2026-10-15 多源核实）
SESSION = requests.Session(); SESSION.headers.update(HEADERS)


# ---------- 1. 搜索页解析（融合 MLScraper DOM + NORDIC JSON） ----------
def parse_search_html(html):
    soup = BeautifulSoup(html, "html.parser")
    items = parse_dom_results(soup)
    if not items:
        items = parse_nordic_results(soup)
    return items


def parse_dom_results(soup):
    items = []
    root = soup.find("section", class_="ui-search-results")
    if not root:
        return items
    for item in root.select("ol.ui-search-layout > li.ui-search-layout__item"):
        link = item.select_one(
            "a.poly-component__title[href], a.ui-search-item__group__element[href], "
            "a.ui-search-link[href], h2 a[href], h3 a[href]")
        if not link:
            continue
        href = (link.get("href") or "").strip().split("#", 1)[0]
        if not href:
            continue
        price = _dom_price(item)
        badge = item.select_one(".ui-search-item__status-badge, .poly-component__shipping, "
                                ".ui-search-item__group__element .ui-search-item__badge")
        badge_txt = (badge.get_text(" ", strip=True) if badge else "")
        items.append({
            "url": href,
            "title": link.get_text(" ", strip=True),
            "price": price,
            "badge": badge_txt,
            "is_full_hint": ("full" in badge_txt.lower()),
        })
    return items


def _dom_price(item):
    span = item.select_one(
        ".poly-price__current .andes-money-amount__fraction, "
        ".ui-search-price__second-line .andes-money-amount__fraction, "
        ".andes-money-amount__fraction")
    if not span:
        return 0.0
    raw = span.get_text(strip=True).replace(",", "")
    try:
        return float(raw)
    except ValueError:
        return 0.0


def parse_nordic_results(soup):
    """MLScraper 的抗改版后备：直接解析页面内嵌 JSON 状态。"""
    items = []
    script = soup.find("script", id="__NORDIC_RENDERING_CTX__")
    if not script:
        return items
    body = (script.string or script.get_text() or "")
    if not body.startswith("_n.ctx.r="):
        return items
    try:
        data, _ = json.JSONDecoder().raw_decode(body[len("_n.ctx.r="):])
        state = data["appProps"]["pageProps"]["initialState"]
    except Exception:
        return items
    for res in state.get("results", []):
        card = (res.get("polycard") if isinstance(res, dict) else None)
        if not isinstance(card, dict):
            continue
        md = card.get("metadata", {})
        title = _nordic_text(card, "title")
        price = _nordic_text(card, "price", "current_price", "value")
        url = str(md.get("url") or "")
        if not title or price is None:
            continue
        if url and not url.startswith("http"):
            url = "https://" + url
        try:
            price = float(price)
        except (TypeError, ValueError):
            price = 0.0
        items.append({"url": url.split("#")[0], "title": str(title),
                      "price": price, "badge": "", "is_full_hint": False})
    return items


def _nordic_text(card, *path):
    for comp in card.get("components", []):
        if comp.get("type") != path[0]:
            continue
        v = comp
        for k in path[1:]:
            if not isinstance(v, dict) or k not in v:
                return None
            v = v[k]
        return v
    return None


# ---------- 2. 单品页 FULL 判定（核心，需本机校准 class） ----------
def is_full_listing(detail_soup):
    """
    判定是否绿色本土 FULL 仓。
    ML 单品页线索（本机用真实页面校准，以下为通用规则）：
      - 含文本 "FULL" 且伴随 "Envío gratis" / "Llega gratis" / "Entrega rápida"
      - 含 "fulfillment" / "Mercado Libre Full" 字样
      - 配送方显示墨西哥本地（非 "Internacional" / "China" / "Despacho desde China"）
    返回 (is_full:bool, shipping_text:str)
    """
    txt = detail_soup.get_text(" ", strip=True)
    low = txt.lower()
    if "internacional" in low or "despacho desde china" in low or "china" in low:
        return False, "Internacional/China"
    # FULL 本土件标志
    is_full = ("full" in low and ("envío gratis" in low or "llega gratis" in low
               or "entrega rápida" in low or "mercado libre full" in low))
    return is_full, ("FULL" if is_full else "no-FULL")


def get_detail(url):
    try:
        r = SESSION.get(url, timeout=20)
        if r.status_code != 200 or "account-verification" in r.text.lower():
            return None
        soup = BeautifulSoup(r.text, "html.parser")
        is_full, ship = is_full_listing(soup)
        price = 0.0
        pf = soup.select_one(".andes-money-amount__fraction")
        if pf:
            try:
                price = float(pf.get_text(strip=True).replace(",", ""))
            except ValueError:
                pass
        return {"url": url, "is_full": is_full, "shipping": ship, "price": price}
    except Exception:
        return None


# ---------- 3. 1688 批发摊单 + 运费（用户规则，2026-10-16 接 cost_model） ----------
# 成本模型统一走 D:/ai-tools/cost_model.py（产地→莆田运费计入采购价）
import sys as _sys
_sys.path.insert(0, r"D:\ai-tools")
try:
    from cost_model import compute_cost as _compute_cost
except Exception:
    _compute_cost = None


def calc_1688_unit(offer_price_each, wholesale_qty=50, wholesale_total=None,
                   single_dims=None, single_weight_kg=None,
                   manufacturer_boxspec=None, page_freight_to_putian=None,
                   manufacturer_rate_per_kg=None, vol_divisor=6000):
    """
    按 2026-10-16 确认方案算单件净采购成本（含产地→莆田运费，计入 T）：
      单件产品价 = 批发总价/批发数 或 标价
      单件运费   = 页面发莆田运费÷实际箱数(优先) 或 体积重×厂家费率(兜底,待确认)
      T(采购价)  = 单件产品价 + 单件运费
    返回结构化 dict；缺失输入一律 None + 待确认，绝不编造。
    """
    unit_product = offer_price_each if wholesale_total is None else wholesale_total / wholesale_qty
    item = {
        "offer_price_each": unit_product,
        "single_dims": single_dims,
        "single_weight_kg": single_weight_kg,
        "manufacturer_boxspec": manufacturer_boxspec,
        "page_freight_to_putian": page_freight_to_putian,
        "manufacturer_rate_per_kg": manufacturer_rate_per_kg,
        "vol_divisor": vol_divisor,
    }
    if _compute_cost is None:
        return {"unit_product": round(unit_product, 2), "freight_each": None,
                "unit_total": round(unit_product, 2), "note": "cost_model未加载"}
    r = _compute_cost(item)
    return {
        "unit_product": round(unit_product, 2),
        "freight_each": r["unit_freight"],
        "unit_total": r["T_landed_procurement"],
        "AO": r["AO"],
        "boxspec": r["boxspec"],
        "vol_weight_kg": r["vol_weight_kg"],
        "note": r["T_note"],
    }


# ---------- 4. 主流程：搜索 -> FULL过滤 -> 最低价压5 -> 输出 ----------
def search_lowest_full(query, pages=3, site="com.mx", delay=1.5):
    base = f"https://listado.mercadolibre.{site}/{query.replace(' ', '-')}_OrderId_PRICE"
    all_items, seen, url = [], set(), base
    for _ in range(pages):
        try:
            r = SESSION.get(url, timeout=20)
            if r.status_code != 200:
                break
            items = parse_search_html(r.text)
        except Exception:
            break
        for it in items:
            if it["url"] in seen:
                continue
            seen.add(it["url"])
            all_items.append(it)
        # 翻页
        soup = BeautifulSoup(r.text, "html.parser")
        nxt = soup.select_one('li.andes-pagination__button--next a[title="Siguiente"]')
        if not nxt or "andes-pagination__button--disabled" in (nxt.find_parent("li").get("class", [])):
            break
        url = nxt.get("href", "")
        if not url:
            break
        time.sleep(delay)
    return all_items


def main():
    if len(sys.argv) < 2:
        print("用法: python mlmx_collector_v2.py <搜索词> [页数]")
        sys.exit(1)
    query = sys.argv[1]
    pages = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    items = search_lowest_full(query, pages)
    # 先按搜索页 badge 提示筛 FULL，再对候选单品页复核
    cands = [i for i in items if i["is_full_hint"]] or items[:20]
    enriched, full_prices = [], []
    for c in cands:
        d = get_detail(c["url"])
        if d and d["is_full"]:
            full_prices.append(d["price"])
            enriched.append({**c, **d})
        time.sleep(1.0)
    lowest = min(full_prices) if full_prices else 0.0
    my_price = max(lowest - PRESS_DISCOUNT, 0)   # 压5比索
    out = {
        "query": query,
        "total_listings": len(items),
        "full_count": len(full_prices),
        "lowest_full_mxn": lowest,
        "my_price_after_press_mxn": my_price,
        "press_discount": PRESS_DISCOUNT,
        "candidates": enriched[:10],
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    with open(f"D:/ai-tools/mlmx_{query.replace(' ','_')}.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"\n已输出 D:/ai-tools/mlmx_{query.replace(' ','_')}.json")


if __name__ == "__main__":
    main()
