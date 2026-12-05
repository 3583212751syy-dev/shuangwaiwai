/* 选品排重助手 v2.2.0 总版本 · content 脚本
 * ① 自动识别：名称/价格(跳过划线价)/卖家/FULL本土/SKU/多角度图/买家评论图
 * ② 统一浮窗面板（Shadow DOM，可拖动/折叠，不污染页面样式）
 * ③ 后台使用本机底图库比对，结果渲染进同一面板
 * v2.2.0：PANEL_CSS 移入 IIFE（codex P1-2 重复注入幂等）；简易三色面板 + SPA 切换监听。 */
(function () {
  const KEY = '__wbScanListener';
  // v2.2.0：重复注入时若监听器仍在，直接复用（codex P1-2）。
  // 注意顺序：绝不能先 removeListener 再 return——那会把唯一监听器删掉导致后台消息无响应。
  if (window.__WB_CONTENT_READY__ === 4 && typeof window[KEY] === 'function') return;
  // 扩展更新后重复注入：移除旧版监听器，用当前版本重新注册。
  if (window[KEY]) {
    try { chrome.runtime.onMessage.removeListener(window[KEY]); } catch {}
  }
  window.__WB_CONTENT_READY__ = 4;
  document.getElementById('__wbGalleryFrame')?.remove?.();

  const PANEL_CSS = [
  ':host{all:initial}',
  '.wrap{position:fixed;top:90px;right:14px;width:360px;z-index:2147483000;',
  'font:13px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;color:#1b2330;',
  'background:#fff;border:1px solid #d8dee9;border-radius:12px;box-shadow:0 8px 28px rgba(15,23,42,.18);overflow:hidden}',
  '.hd{display:flex;align-items:center;gap:6px;padding:9px 10px;background:#f6f8fb;border-bottom:1px solid #e6ebf2;cursor:move;user-select:none}',
  '.hd b{font-size:13px}',
  '.grow{flex:1}',
  '.mini{font-size:11px;color:#6b7787}',
  '.ico{border:0;background:transparent;cursor:pointer;color:#6b7787;font-size:14px;padding:0 4px}',
  '.bd{padding:10px;max-height:74vh;overflow:auto}',
  '.row{display:flex;gap:8px;padding:3px 0;align-items:baseline}',
  '.k{color:#6b7787;font-size:11px;min-width:44px;flex:0 0 44px}',
  '.v{flex:1;word-break:break-all}',
  '.v.strong{font-weight:600;font-size:14px}',
  '.mono{font-family:ui-monospace,Consolas,monospace;font-size:11px}',
  '.tag{font-size:10px;padding:1px 6px;border-radius:8px}',
  '.tag.ok{background:#e7f8ef;color:#067647}.tag.warn{background:#fff4e5;color:#b54708}',
  '.badge{font-size:11px;padding:2px 7px;border-radius:8px;display:inline-block}',
  '.badge.green{background:#e7f8ef;color:#067647}',
  '.badge.red{background:#fee4e2;color:#b42318}',
  '.badge.amber{background:#fff4e5;color:#b54708}',
  '.badge.gray{background:#f2f4f7;color:#475467}',
  '.prog{display:flex;align-items:center;gap:6px;margin:5px 0;font-size:11px;color:#475467}',
  '.bar{flex:1;height:6px;border-radius:4px;background:#e9edf3;overflow:hidden}',
  '.bar>i{display:block;height:100%;background:#2e6bff;width:0;transition:width .3s}',
  '.sec{margin:9px 0 5px;border-top:1px dashed #e6ebf2;padding-top:8px}',
  '.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}',
  '.thumb{position:relative;border:2px solid transparent;border-radius:8px;overflow:hidden;cursor:pointer;background:#f2f4f7}',
  '.thumb.sel{border-color:#2e6bff}',
  '.thumb img{width:100%;height:72px;object-fit:contain;display:block}',
  '.thumb i{position:absolute;left:0;right:0;bottom:0;font-size:9px;font-style:normal;color:#fff;background:rgba(17,24,39,.55);text-align:center}',
  '.empty{grid-column:1/-1;color:#98a2b3;font-size:12px;text-align:center;padding:8px}',
  '.pair{display:flex;gap:8px;margin:8px 0;padding:8px;border:1px solid #e6ebf2;border-radius:10px}',
  '.pcell{flex:1;min-width:0}',
  '.pcell img{width:100%;height:110px;object-fit:contain;background:#fafbf9;border-radius:6px;display:block}',
  '.acts{display:flex;gap:6px;margin-top:10px}',
  '.btn{flex:1;border:1px solid #d0d7e2;background:#fff;color:#1b2330;border-radius:8px;padding:6px 8px;font-size:12px;cursor:pointer}',
  '.btn.primary{background:#2e6bff;border-color:#2e6bff;color:#fff}',
  '.btn[disabled]{opacity:.45;cursor:not-allowed}',
  '.msg{margin-top:8px;font-size:11px;color:#475467;background:#f6f8fb;border-radius:6px;padding:6px}',
  '.wrap.folded .bd{display:none}'
  ].join('');

  const MLX = window.MLX || {};   // lib-same.js：商品ID/页面类型/图片归一化/配送判定

  /* v2.1.1 页面门卫：只有商品详情页（URL 带商品ID）才建面板/参与比对。
   * 列表页、搜索页、首页一律静默退出——用户截图里"面板挂在列表页"就是缺这道门。 */
  const PAGE_ITEM = MLX.parseItemId ? MLX.parseItemId(location.href)
    : (() => { const m = location.href.match(/\/(ML[A-Z]{0,4})-?(\d{6,})/i); return m ? (m[1] + m[2]).toUpperCase() : null; })();
  if (!PAGE_ITEM) {
    // 非商品页：只保留消息回包能力（回 not-product-page），绝不渲染面板
    window.__wbScanListenerNonProduct = true;
  }

  /* ---------- 通用工具 ---------- */
  function clean(s) {
    if (s == null) return '';
    if (Array.isArray(s)) return s.map(clean).filter(Boolean).join(' ').replace(/\s+/g, ' ').trim();
    if (typeof s === 'object') {
      if ('value' in s) return clean(s.value);
      if ('name' in s) return clean(s.name);
      if ('url' in s) return clean(s.url);
      return '';
    }
    return String(s).replace(/\s+/g, ' ').trim();
  }
  function text(el) { return clean(el?.textContent); }

  // 同一张图的 D_NQ_NP_xxx / D_Q_NP_2X_xxx / -O/-F/-B 是同一批尺寸，按 mlstatic
  // 资产 ID（<数字>-MLx 那一段，如 832005-MLA118781753725）去重。完整取 6~14 位。
  function imageKey(u) {
    const m = String(u).match(/(\d{6,14})-ML[A-Z]/i);
    if (m) return 'ML_' + m[1];
    const n = String(u).match(/D_(?:NQ|Q_NP_2X|Q)_NP_(\d{6,14})/i);
    return n ? 'ID_' + n[1] : String(u).split(/[?#]/)[0];
  }
  function unescapeUrl(u) {
    return String(u).replace(/\\u002F/gi, '/').replace(/\\\//g, '/').replace(/\\"/g, '"');
  }
  function toAbs(u) {
    if (!u) return '';
    try {
      const a = new URL(unescapeUrl(u), location.href).href;
      return /^https?:$/.test(new URL(a).protocol) ? a : '';
    } catch { return ''; }
  }
  function isBadImage(u) {
    return /\.svg(\?|$)/i.test(u) || /(banner|advert|promo|topvie|logo|sprite|icon|1x1|placeholder)/i.test(u);
  }
  // 同一资产的多尺寸变体里挑最清晰的一张送检：优先 -O 原图 / D_NQ_NP_。
  function imageScore(u) {
    const s = String(u);
    let n = 0;
    if (/-O\.(?:webp|jpe?g|png)/i.test(s)) n += 100;
    else if (/-F\.(?:webp|jpe?g|png)/i.test(s)) n += 40;
    else if (/-B\.(?:webp|jpe?g|png)/i.test(s)) n += 5;
    if (/D_NQ_NP_/i.test(s)) n += 50;
    else if (/D_Q_NP_2X_/i.test(s)) n += 25;
    else if (/D_Q_NP_/i.test(s)) n += 2;
    return n;
  }
  function meta(name) {
    const q = s => document.querySelector(s);
    return q(`meta[property="${name}"]`)?.content || q(`meta[name="${name}"]`)?.content || '';
  }
  function jsonLD() {
    const out = [];
    for (const s of document.querySelectorAll('script[type="application/ld+json"]')) {
      try {
        const v = JSON.parse(s.textContent);
        for (const x of (Array.isArray(v) ? v : [v])) {
          if (!x) continue;
          if (x['@graph']) out.push(...x['@graph']);
          else out.push(x);
        }
      } catch { /* 忽略非法 JSON-LD */ }
    }
    return out;
  }
  function findProduct() {
    const graphs = jsonLD();
    return graphs.find(x => /product/i.test(x['@type'] || '')) || graphs[0] || {};
  }
  function getTitle() {
    const p = findProduct();
    return clean(p.name) || meta('og:title') || text(document.querySelector('h1')) || document.title || '';
  }

  /* ---------- 商品图库（多角度图） ---------- */
  function getImages() {
    const byKey = new Map();
    const add = u => {
      const abs = toAbs(u);
      if (!abs || isBadImage(abs)) return;
      const k = imageKey(abs), prev = byKey.get(k);
      if (!prev || imageScore(abs) > imageScore(prev)) byKey.set(k, abs);
    };
    const isVideo = el => {
      const chain = [el, el?.parentElement, el?.parentElement?.parentElement].filter(Boolean);
      return chain.some(x => {
        const s = ((x.className || '') + ' ' + (x.getAttribute?.('data-testid') || '') + ' ' + (x.tagName || '')).toLowerCase();
        // 只认真正的视频格。裸 clip 会误伤图库外层 plugin__clips（分享/书签插件容器），
        // 裸 play 会误伤 display 等样式词，二者曾导致主图原图被当成视频跳过。
        return /video|trailer|multimedia|youtube|\bshorts\b|clip-wrapper|gallery__clip|video-clip|\bplayer\b/.test(s) || x.tagName === 'VIDEO';
      });
    };
    const collect = list => {
      const picked = new Set();
      for (const el of list) {
        if (picked.has(el) || isVideo(el)) continue;
        picked.add(el);
        add(el.getAttribute?.('src') || el.src);
        add(el.currentSrc);
        add(el.dataset?.src || el.getAttribute?.('data-original'));
        add(el.getAttribute?.('data-zoom-image') || el.getAttribute?.('data-zoom'));  // 美客多大图常挂在 zoom 属性
        if (el.srcset) for (const part of el.srcset.split(',')) add(part.trim().split(/\s+/)[0]);
        // 美客多部分图库格的 <img> 是缩略图/占位，原图 -O 只挂在外层 <a href> 上；
        // 只取 <img> 会漏掉这些角度（实测漏 2 张）。把图库锚点的 href 一起收。
        const a = el.closest?.('a') || (el.parentElement?.closest?.('a'));
        if (a?.href && /mlstatic/.test(a.href)) add(a.href);
      }
    };
    const scoped = [...document.querySelectorAll(
      '#gallery img, .ui-pdp-gallery img, .ui-pdp-gallery-container img, [data-testid*="gallery"] img, [class*="pdp-gallery"] img, #gallery_dflt img'
    )];
    collect(scoped);
    if (!byKey.size) {
      collect(document.querySelectorAll(
        '[class*="gallery"] img, [class*="galeria"] img, [data-testid*="gallery"] img, ' +
        'img[itemprop="image"], img[class*="gallery"], img[class*="product-image"], figure img, picture img'
      ));
    }
    if (!byKey.size) {
      const p = findProduct();
      if (Array.isArray(p.image)) p.image.forEach(x => add(typeof x === 'string' ? x : x?.url));
      else if (p.image) add(typeof p.image === 'string' ? p.image : p.image.url);
      add(meta('og:image'));
      add(meta('twitter:image'));
    }
    return [...byKey.values()].slice(0, 12);
  }

  /* ---------- 买家评论实拍图 ---------- */
  function getReviewImages(exclude) {
    const byKey = new Map(), excluded = new Set(exclude || []);
    const add = u => {
      const abs = toAbs(u);
      if (!abs || isBadImage(abs)) return;
      const k = imageKey(abs);
      if (excluded.has(k)) return;
      const prev = byKey.get(k);
      if (!prev || imageScore(abs) > imageScore(prev)) byKey.set(k, abs);
    };
    const nodes = document.querySelectorAll(
      '[class*="ui-review-capability"] img, [class*="reviews-carousel"] img, ' +
      'img[data-testid^="img-carousel"], img[alt*="comprador"], ' +
      'img[alt*="Foto del producto"], img[alt*="Foto do produto"], ' +
      'img[alt*="product photo shared"], [aria-label*="Fotos del producto"] img'
    );
    for (const el of nodes) {
      const cls = ((el.className || '') + ' ' + (el.parentElement?.className || '')).toLowerCase();
      if (/\bvideo\b|\bplay\b|youtube/.test(cls)) continue;
      add(el.getAttribute?.('src') || el.src);
      add(el.currentSrc);
      add(el.dataset?.src || el.getAttribute?.('data-original'));
      if (el.srcset) for (const p of el.srcset.split(',')) add(p.trim().split(/\s+/)[0]);
    }
    for (const s of document.querySelectorAll('script')) {
      const raw = s.textContent || '';
      if (!/comprador|Opiniones con fotos|Foto del producto|Foto do produto/i.test(raw)) continue;
      const t = unescapeUrl(raw);
      for (const m of t.matchAll(/"alt"\s*:\s*"[^"]*(?:comprador|Foto del producto|Foto do produto|product photo shared)[^"]*"\s*,\s*"url"\s*:\s*"(https?:[^"]+)"/gi)) add(m[1]);
    }
    return [...byKey.values()].slice(0, 12);
  }

  /* ---------- 产品介绍/规格区配图（v2.1.1 并入集合）---------- */
  function getDescriptionImages(exclude) {
    const byKey = new Map(), excluded = new Set(exclude || []);
    const add = u => {
      const abs = toAbs(u);
      if (!abs || isBadImage(abs)) return;
      const k = imageKey(abs);
      if (excluded.has(k)) return;
      const prev = byKey.get(k);
      if (!prev || imageScore(abs) > imageScore(prev)) byKey.set(k, abs);
    };
    const nodes = document.querySelectorAll(
      '[itemprop="description"] img, [data-testid*="description"] img, ' +
      '[class*="item-description"] img, [class*="product-description"] img, ' +
      '[class*="ui-pdp-description"] img, [class*="specs-section"] img, ' +
      '[class*="technical-specs"] img, section[class*="description"] img'
    );
    for (const el of nodes) {
      add(el.getAttribute?.('src') || el.src);
      add(el.currentSrc);
      add(el.dataset?.src || el.getAttribute?.('data-original'));
      if (el.srcset) for (const p of el.srcset.split(',')) add(p.trim().split(/\s+/)[0]);
    }
    return [...byKey.values()].slice(0, 12);
  }

  /* ---------- 规格 / 价格 / SKU ---------- */
  function getSpecs() {
    const lines = [];
    const seen = new Set();
    const push = s => {
      const v = clean(s);
      if (v.length >= 4 && v.length <= 240 && !seen.has(v)) { seen.add(v); lines.push(v); }
    };
    const selectors = [
      '[data-testid="product-detail-specs"] li',
      '[class*="specification"] li', '[class*="specification"] tr',
      '[class*="product-info"] li', '[class*="item-prop"] li',
      '#productDetails li', '#productDetails tr', '#detail-bullets li',
      'ul.a-unordered-list li', '[class*="attribute"] li',
      '[itemprop="description"] li', '.ui-pdp-description__content li',
      '.ui-pdp-highlighted-specs__key-value', '#highlighted_specs_attrs tr',
      '.ui-pdp-container__row--highlights li'
    ];
    for (const sel of selectors) {
      for (const el of document.querySelectorAll(sel)) push(text(el));
      if (lines.length >= 40) break;
    }
    const p = findProduct();
    if (p.description) push(clean(p.description).replace(/<[^>]+>/g, ' '));
    return lines.slice(0, 40);
  }
  function getPrice() {
    const p = findProduct();
    const offers = Array.isArray(p.offers) ? p.offers[0] : p.offers;
    const jv = Number(offers?.price != null ? offers.price : offers?.lowPrice);
    if (jv > 0) return String(jv);   // JSON-LD 是"正在卖的价格"，划线原价不会进来
    // DOM 兜底：跳过划线原价（andes-money-amount--previous / s / del）
    for (const fe of document.querySelectorAll('.andes-money-amount__fraction')) {
      if (fe.closest('.andes-money-amount--previous, [class*="previous"], s, del')) continue;
      const v = clean(fe.textContent).replace(/[^\d.,]/g, '');
      if (v) return v;
    }
    return meta('og:price:amount') || meta('product:price:amount') || '';
  }
  function getSKUCandidates() {
    const out = new Map();
    const add = (s, where) => {
      const v = clean(s);
      if (!v) return;
      for (const m of v.matchAll(/\bMLM-?(\d{7,14})\b/gi)) {
        const id = 'MLM' + m[1];
        if (!out.has(id)) out.set(id, { sku: id, evidence: m[0], where });
      }
      for (const m of v.matchAll(/\b(?:SKU|C[oó]digo|S[Kk]U代码)[:：]?\s*([A-Z]{2,5}-[A-Z0-9-]{2,})/gi)) {
        const id = m[1].toUpperCase();
        if (!out.has(id)) out.set(id, { sku: id, evidence: m[0], where });
      }
    };
    const p = findProduct();
    add(p.sku, 'JSON-LD sku');
    add(p.mpn, 'JSON-LD mpn');
    add(p.productID, 'JSON-LD productID');
    for (const name of ['product:retailer_item_id', 'itemprop:sku', 'sku', 'product_id']) add(meta(name), 'meta ' + name);
    add(location.href, 'URL');
    const body = document.body?.innerText || '';
    const labeled = body.match(/(?:商品ID|商品编号|商品编码|SKU|C[oó]digo(?:\s+de\s+producto)?|Item\s*ID|Product\s*ID|ID)[\s:：]*\(?(MLM-?\d{7,14})\)?/gi) || [];
    for (const s of labeled) add(s, '页面标注 ID');
    return [...out.values()].slice(0, 30);
  }

  /* ---------- ML 同款识别字段：商品ID / 页面类型 / 卖家 / 配送 ---------- */
  function getItemId() {
    const direct = MLX.parseItemId ? MLX.parseItemId(location.href) : null;
    if (direct) return direct;
    const m = String(document.body?.innerText || '').match(/\b(ML[A-Z]{0,2}-?\d{6,14})\b/);
    return m ? m[1].replace(/-/g, '').toUpperCase() : null;
  }
  function getPageType() {
    return MLX.parsePageType ? MLX.parsePageType(location.href) : (/\/p\/ML/i.test(location.href) ? 'catalog' : 'other');
  }
  function getSeller() {
    const nodes = document.querySelectorAll('[class*="seller"]');
    for (const el of nodes) {
      const st = clean(el.innerText || el.textContent);
      const sm = st.match(/Vendido por\s*(.+?)\s*(?:MercadoL[ií]der|Seguir|\||\+?\d+\s*ventas|$)/i);
      if (sm && sm[1] && sm[1].length < 60) return sm[1].trim();
    }
    const q = s => clean(document.querySelector(s)?.textContent);
    return q('.ui-pdp-seller__link-trigger-button') || q('[data-testid="seller-name"]') || '';
  }
  // FULL 原话可能不在 shipping-section（新版挪进 Stock disponible 区），主容器 + 配送区两处都看
  function getShipping() {
    let best = '';
    for (const sel of ['.ui-pdp-container', '.xprod-lib-container', '[class*="pdp-main"]', 'main']) {
      for (const el of document.querySelectorAll(sel)) {
        const t = (el.innerText || '').replace(/\s+/g, ' ').trim();
        if (t.length > best.length) best = t;
      }
    }
    const zone = [];
    for (const sel of ['[class*="stock-and-full"]', '[class*="fulfillment-info"]',
      '.ui-pdp-container__row--shipping-section', '.xprod-lib-shipping-section',
      '[data-testid="shipping-summary"]', '.ui-pdp-buybox']) {
      for (const el of [...document.querySelectorAll(sel)].slice(0, 2)) {
        const t = clean(el.innerText || '');
        if (t && t.length < 400) zone.push(t);
      }
    }
    const scopeText = best.slice(0, 6000), zoneText = zone.join(' | ').slice(0, 900);
    if (MLX.shipJudge) {
      const v = MLX.shipJudge(scopeText, zoneText);
      return { text: zoneText, isFull: v.isFull, isCrossBorder: v.isCross, kind: v.kind };
    }
    const all = scopeText + ' ' + zoneText;
    const isFull = /almacenado y enviado por full|enviado por full/i.test(all);
    const isCross = /enviado desde el extranjero|origen internacional|importad[oa]s?\b|internacional/i.test(all);
    const kind = isCross ? '跨境(国际)' : isFull ? 'FULL本土' : (!best && !zoneText ? '未知(页面无购买区)' : '未知');
    return { text: zoneText, isFull: isFull && !isCross, isCrossBorder: isCross, kind };
  }

  function scan() {
    const images = getImages();
    const reviewImages = getReviewImages(images.map(imageKey));
    const descImages = getDescriptionImages(images.concat(reviewImages).map(imageKey));
    const ship = getShipping();
    return {
      url: location.href,
      title: document.title,
      name: getTitle(),
      itemId: PAGE_ITEM || getItemId(),
      pageType: getPageType(),
      price: getPrice(),
      seller: getSeller(),
      shippingKind: ship.kind,
      isFull: ship.isFull,
      isCrossBorder: ship.isCrossBorder,
      images,
      rep: images[0] || null,
      reviewImages,
      descImages,
      // 整合成一个唯一集合送底图库：角度图 + 介绍图 + 评论实拍，不是一张张零散比
      compareImages: [...images, ...descImages, ...reviewImages],
      imageCounts: { angles: images.length, descs: descImages.length, reviews: reviewImages.length },
      specs: getSpecs(),
      description: clean(text(document.querySelector('.ui-pdp-description__content')) ||
        String(findProduct().description || '').replace(/<[^>]+>/g, ' ')).slice(0, 1200),
      skuCandidates: getSKUCandidates(),
      scannedAt: new Date().toISOString()
    };
  }

  /* ---------- 统一浮窗面板（Shadow DOM，可拖动/折叠）---------- */
  // 合并「ML 同款识别」浮窗与「排重结果浮层」为一个面板：识别字段 + 集合级结论 +
  // 本机 dHash 明细 + 线上底图库命中配对 + 收录/重判/不是同一款。
  const HOST_ID = '__wb_host__';
  const state = { scan: null, verdict: null, saved: false, folded: false, rep: null, msg: '' };

  function panelHost() {
    let h = document.getElementById(HOST_ID);
    if (!h) {
      h = document.createElement('div');
      h.id = HOST_ID;
      (document.documentElement || document.body).appendChild(h);
      h.attachShadow({ mode: 'open' });
      h.shadowRoot.innerHTML = '<style>' + PANEL_CSS + '</style><div class="wrap"></div>';
      h.shadowRoot.addEventListener('click', onPanelClick);
      h.shadowRoot.addEventListener('mousedown', startDrag);
    }
    return h;
  }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  }
  function applyPos() {
    const h = document.getElementById(HOST_ID);
    if (!h?.shadowRoot) return;
    const w = h.shadowRoot.querySelector('.wrap');
    let pos = null;
    try { pos = JSON.parse(localStorage.getItem('wb_panel_pos') || 'null'); } catch {}
    if (w && pos?.left != null) {
      w.style.left = Math.max(0, Math.min(window.innerWidth - 120, pos.left)) + 'px';
      w.style.top = Math.max(0, Math.min(window.innerHeight - 60, pos.top)) + 'px';
      w.style.right = 'auto';
    }
  }
  function startDrag(ev) {
    const h = document.getElementById(HOST_ID);
    const w = h?.shadowRoot?.querySelector('.wrap');
    const t = ev.target;
    if (!w || !t?.closest || !t.closest('.hd') || t.closest('button')) return;
    const r = w.getBoundingClientRect();
    const ox = ev.clientX - r.left, oy = ev.clientY - r.top;
    const mv = e => {
      w.style.left = Math.max(0, Math.min(window.innerWidth - 120, e.clientX - ox)) + 'px';
      w.style.top = Math.max(0, Math.min(window.innerHeight - 60, e.clientY - oy)) + 'px';
      w.style.right = 'auto';
    };
    const up = () => {
      document.removeEventListener('mousemove', mv);
      document.removeEventListener('mouseup', up);
      const rr = w.getBoundingClientRect();
      try { localStorage.setItem('wb_panel_pos', JSON.stringify({ left: Math.round(rr.left), top: Math.round(rr.top) })); } catch {}
    };
    document.addEventListener('mousemove', mv);
    document.addEventListener('mouseup', up);
    ev.preventDefault();
  }

  function serviceDots(v) {
    const same = v?.sameVerdict;
    if (!same) return '<span class="mini">本机服务检测中…</span>';
    return same.available
      ? '<span class="mini">本机服务已连</span>'
      : '<span class="mini" title="' + esc(same.error || '') + '">本机服务未连（去重仅限内置库+线上底图库）</span>';
  }

  function renderPanel() {
    const h = panelHost();
    const root = h.shadowRoot.querySelector('.wrap');
    const s = state.scan;
    const v = state.verdict;
    const same2 = v?.sameVerdict?.stage2?.duplicate;
    const dup = v?.skuVerdict?.duplicate || v?.sameVerdict?.stage1?.duplicate;

    // 用户定的简易版三色：绿=无同款 / 红=确认同款 / 黄=疑似；灰=处理中
    const level = v?.setVerdict?.level || 'pending';
    const badgeCls = level === 'dup' ? 'badge red'
      : level === 'candidate' || level === 'warn' ? 'badge amber'
      : level === 'ok' ? 'badge green' : 'badge gray';
    const summary = v?.setVerdict?.summary || '识别比对中…';

    const finished = v?.state === 'done';
    const canSave = Boolean(s?.itemId && (s.rep || s.images?.length || s.reviewImages?.length));
    const progressLabel = finished ? (v.error ? '已结束' : '完成') : '识别中';
    const progress = '<div class="prog"><span>处理进程</span><span class="bar"><i style="width:' +
      (finished ? '100' : '30') + '%"></i></span><span>' + progressLabel + '</span></div>';

    // 详情（图片/配对/字段）默认折叠，需要时展开，不跟网页一样堆满
    const gridImgs = [...(s?.images || []), ...(s?.descImages || [])].slice(0, 9).map((u, i) =>
      `<div class="thumb${state.rep === u ? ' sel' : ''}" data-img="${esc(u)}">` +
      `<img src="${esc(u)}" loading="lazy" referrerpolicy="no-referrer">` +
      `<i>${i === 0 ? '代表' : (u === (s?.descImages || [])[0] ? '介绍' : '')}</i></div>`).join('');
    const pairRows = (v?.matches || []).map(x =>
      `<div class="pair">` +
      `<div class="pcell"><div class="mini">${esc(x.kind || '网页图')}${x.confirmed ? ' · 已确认' : ' · 候选'}</div>` +
      (x.query ? `<img src="${esc(x.query)}" referrerpolicy="no-referrer">` : '') + `</div>` +
      `<div class="pcell"><div class="mini">图库 · ${esc(x.title || '候选')}${x.visualScore != null ? ' · CLIP 相似度 ' + esc(x.visualScore.toFixed(3)) : x.distance != null ? ' · 指纹距离 ' + esc(String(x.distance)) + '/64' : ''}${x.contentEvidence ? ' · ' + esc(x.contentEvidence) : ''}</div>` +
      (x.src ? `<img src="${esc(x.src)}" referrerpolicy="no-referrer">` : '') + `</div>` +
      `</div>`).join('');

    root.innerHTML =
      '<div class="hd">' +
        '<b>选品排重 · 同款识别</b><span class="grow"></span>' +
        '<button class="ico" data-act="fold">' + (state.detail ? '收起' : '详情') + '</button>' +
        '<button class="ico" data-act="close" title="关闭（本页不再弹）">×</button>' +
      '</div>' +
      '<div class="bd">' +
        '<div class="row"><span class="k">商品ID</span><span class="v mono strong">' + esc(s?.itemId || '识别中…') + '</span></div>' +
        '<div class="row"><span class="k">判定</span><span class="v"><span class="' + badgeCls + '">' + esc(summary) + '</span></span></div>' +
        progress +
        (state.msg ? '<div class="msg">' + esc(state.msg) + '</div>' : '') +
        (state.detail ?
          '<div class="sec"><span class="k">分析图片（去重后 ' + ((s?.imageCounts?.angles || 0) + (s?.imageCounts?.descs || 0) + (s?.imageCounts?.reviews || 0)) + ' 张）</span></div>' +
          '<div class="thumbs">' + (gridImgs || '<div class="empty">未取到主图</div>') + '</div>' +
          '<div class="sec"><span class="k">本机去重</span>' + serviceDots(v) + '</div>' +
          '<div class="row"><span class="k">标题</span><span class="v">' + esc(s?.name || '未读取到') + '</span></div>' +
          '<div class="row"><span class="k">规格 / 用途</span><span class="v">' +
            esc((s?.specs || []).slice(0, 8).join(' · ') || (s?.description || '').slice(0, 260) || '网页未提供') +
            '</span></div>' +
          '<div class="row"><span class="k">价格</span><span class="v strong">' + (s?.price ? 'MX$' + esc(s.price) : '—') + '</span>' +
            '<span class="tag ' + (s?.isFull ? 'ok' : 'warn') + '">' + esc(s?.shippingKind || '未知') + '</span></div>' +
          '<div class="row"><span class="k">SKU</span><span class="v mono">' +
            (v?.skuVerdict?.duplicate
              ? '<span class="badge red">命中 ' + esc((v.skuVerdict.hits || []).map(x => x.sku).join('、')) + '</span>'
              : (v?.skuVerdict?.candidates || []).length
                ? esc(v.skuVerdict.candidates.map(c => c.sku).join('、')) + '（不在内置库）'
                : '未识别到') + '</span></div>' +
          (pairRows ? '<div class="sec"><span class="k">底图库候选（网页图 ↔ 图库图）</span></div>' + pairRows : '')
          : '') +
        '<div class="acts">' +
          '<button class="btn primary" data-act="save"' + (!canSave || state.saving || state.saved ? ' disabled' : '') + '>' +
            (state.saving ? '保存中…' : state.saved ? '已保存到底图库' : '一键保存底图库') + '</button>' +
          '<button class="btn" data-act="recheck">重判</button>' +
          '<button class="btn" data-act="diff"' + (same2 ? '' : ' disabled') + '>不是同一款</button>' +
        '</div>' +
      '</div>';
    root.classList.toggle('folded', state.folded);
    applyPos();
  }

  async function sameApi(type, payload) {
    return new Promise((resolve, reject) => {
      try {
        chrome.runtime.sendMessage({ type, payload }, r => {
          if (chrome.runtime.lastError) return reject(new Error(chrome.runtime.lastError.message));
          if (!r) return reject(new Error('后台无响应'));
          if (r.ok === false) return reject(new Error(r.error || '请求失败'));
          resolve(r.data);
        });
      } catch (e) { reject(e); }
    });
  }

  async function saveItem() {
    const s = state.scan;
    if (!s?.itemId || state.saved || state.saving) return;
    const photos = new Map();
    for (const [urls, kind] of [[[s.rep], 'main'], [s.images || [], 'angle'], [s.reviewImages || [], 'review']]) {
      for (const url of urls) {
        if (url && !photos.has(imageKey(url))) photos.set(imageKey(url), { url, kind });
      }
    }
    const images = [...photos.values()];
    if (!images.length) return;
    state.saving = true;
    let saved = 0, skipped = 0, failed = 0, packaging = 0;
    try {
      for (let i = 0; i < images.length; i += 6) {
        const batch = images.slice(i, i + 6);
        state.msg = '正在保存商品图 · ' + i + '/' + images.length;
        renderPanel();
        try {
          const result = await sameApi('WB_SAME_SAVE', {
            itemId: s.itemId, title: s.name, url: s.url, price: s.price,
            seller: s.seller, shippingKind: s.shippingKind, pageType: s.pageType,
            supplement: true, repImage: s.rep, images: batch, galleryBatch: true
          });
          saved += result.images || 0;
          skipped += result.skippedImages || 0;
          packaging += result.packagingImages || 0;
          failed += result.failedImages ?? batch.length;
        } catch {
          failed += batch.length;
        }
      }
      state.saved = failed === 0;
      state.msg = '新增 ' + saved + ' 张 · 已有 ' + skipped + ' 张' +
        (packaging ? ' · 已跳过 ' + packaging + ' 张纯包装图' : '') +
        (failed ? ' · ' + failed + ' 张保存失败，可再次点击重试' : ' · 已保存到底图库');
    } finally {
      state.saving = false;
      renderPanel();
    }
  }
  async function markDiff() {
    const s = state.scan;
    if (!s) return;
    // codex P1-6：统一人工否决契约——queryItemId/matchedItemId/matchedImageHash/decision/version
    const matched = state.verdict?.sameVerdict?.stage2?.matched || {};
    try {
      await sameApi('WB_SAME_DIFF', {
        queryItemId: s.itemId,
        matchedItemId: matched.itemId || null,
        matchedImageHash: matched.hash || matched.imageHash || null,
        decision: 'not_same',
        version: 1,
        itemId: s.itemId, matched: matched.itemId || null,   // 兼容旧服务
        image: state.rep || s.rep
      });
      if (state.verdict?.sameVerdict) state.verdict.sameVerdict.stage2 = { duplicate: false };
      state.msg = '已标记为不同产品（写入负样本，不再判同款）';
    } catch (e) {
      state.msg = '标记失败：' + (e?.message || '本机服务未连');
    }
    renderPanel();
  }
  async function recheck() {
    const s = state.scan;
    if (!s?.url) return;
    state.verdict = null;
    state.msg = '重新识别比对中…';
    renderPanel();
    try {
      const response = await chrome.runtime.sendMessage({ type: 'WB_REFRESH', productUrl: s.url });
      if (!response?.result) throw new Error(response?.error || '没有返回本页的比对结果');
      applyVerdict(response.result);
    } catch (e) {
      const error = '重判失败：' + (e?.message || e);
      applyVerdict({ state: 'done', error, setVerdict: { level: 'warn', summary: error } });
    }
  }

  function onPanelClick(ev) {
    const t = ev.target;
    const thumb = t.closest?.('.thumb');
    if (thumb?.getAttribute('data-img')) {
      state.rep = thumb.getAttribute('data-img');
      state.msg = '已选代表图';
      renderPanel();
      return;
    }
    const b = t.closest?.('[data-act]');
    if (!b) return;
    const act = b.getAttribute('data-act');
    if (act === 'fold') { state.detail = !state.detail; renderPanel(); }
    else if (act === 'close') {          // ×：本页关闭不再弹（新导航会重新识别）
      state.closed = true;
      const h = document.getElementById(HOST_ID);
      h?.remove();
    }
    else if (act === 'save') saveItem();
    else if (act === 'recheck') recheck();
    else if (act === 'diff') markDiff();
  }

  // WB_SHOW_VERDICT / WB_RESULT_UPDATED：把后台固定结果渲染进面板（用户点 × 关闭后不再打扰）
  function applyVerdict(msg) {
    if (state.closed) return;
    state.verdict = msg;
    if (msg?.state === 'done') state.msg = msg.error || msg.galleryStatus || '';
    state.folded = false;
    if (msg?.scan) state.scan = msg.scan;
    renderPanel();
  }

  window[KEY] = (msg, sender, reply) => {
    if (msg?.type === 'WB_SCAN_PAGE_V2') {
      if (!PAGE_ITEM) return reply({ ok: false, error: 'not-product-page' });   // 列表页门卫
      try {
        const data = scan();
        state.scan = data;
        state.verdict = null;
        state.rep = data.rep;
        state.msg = '识别比对中…（内置 SKU 库 + 本机底图库）';
        renderPanel();
        reply({ ok: true, data });
      } catch (e) { reply({ ok: false, error: String(e?.message || e) }); }
      return true;
    }
    if (!PAGE_ITEM) return reply({ ok: false, error: 'not-product-page' });     // 其余消息同理
    if (msg?.type === 'WB_SHOW_VERDICT') {
      try { applyVerdict(msg); reply({ ok: true }); }
      catch (e) { reply({ ok: false, error: String(e?.message || e) }); }
      return true;
    }
    if (msg?.type === 'WB_RESULT_UPDATED') {
      try {
        if (msg.result?.scan) {
          applyVerdict({
            scan: msg.result.scan,
            setVerdict: msg.result.setVerdict || null,
            skuVerdict: msg.result.skuVerdict || null,
            sameVerdict: msg.result.sameVerdict || null,
            matches: msg.result.matches || [],
            state: msg.result.state,
            galleryStatus: msg.result.galleryStatus,
            error: msg.result.error || ''
          });
        }
        reply({ ok: true });
      } catch (e) { reply({ ok: false, error: String(e?.message || e) }); }
      return true;
    }
  };
  chrome.runtime.onMessage.addListener(window[KEY]);

  // 先把面板建出来（「识别比对中…」占位），后台 complete 注入后马上可感知
  // v2.1.1：仅商品详情页；列表/搜索页静默，不再出现挂在页面上的空面板
  if (PAGE_ITEM) renderPanel();

  /* v2.2.0 SPA 商品切换（另一窗口合并核对指出的遗漏）：
   * 美客多/目录页在商品间切换用 pushState/replaceState/popstate，URL 变了但不触发 tabs.onUpdated。
   * 这里监测 URL 变化，换成另一个商品 ID 时通知后台重扫，并把本页面板状态复位。 */
  let lastHref = location.href;
  const onSpaChange = () => {
    if (location.href === lastHref) return;
    lastHref = location.href;
    const newItem = MLX.parseItemId ? MLX.parseItemId(location.href) : null;
    if (!newItem || newItem === PAGE_ITEM) return;
    try {
      state.closed = false; state.scan = null; state.verdict = null;
      state.rep = null; state.saved = false; state.msg = '页面已切换到新商品，重新识别…';
      renderPanel();
      chrome.runtime.sendMessage({ type: 'WB_SPA_PRODUCT_CHANGE', productUrl: location.href, itemId: newItem }, () => {});
    } catch { /* 后台未响应无妨 */ }
  };
  const origPush = history.pushState, origReplace = history.replaceState;
  history.pushState = function (...a) { const r = origPush.apply(this, a); setTimeout(onSpaChange, 0); return r; };
  history.replaceState = function (...a) { const r = origReplace.apply(this, a); setTimeout(onSpaChange, 0); return r; };
  window.addEventListener('popstate', () => setTimeout(onSpaChange, 0));
})();
