/* 网页一键扫描：提取商品主图、名称、规格描述、SKU */
(function () {
  // 扩展更新后可能重复注入：先移除上一版监听器，保证始终用已修复的代码。
  const KEY = '__wbScanListener';
  if (window[KEY]) {
    try { chrome.runtime.onMessage.removeListener(window[KEY]); } catch {}
  }

  // JSON-LD 字段可能是字符串/数字/数组/对象（Mercado Libre 的 description/price 常见），
  // 直接调用 .replace 会抛 "xxx.replace is not a function"，必须统一转成字符串。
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

  /* ---------- 图片工具：跨尺寸去重 / URL 还原 / 广告过滤 ---------- */
  // 同一张图的 D_NQ_NP_xxx / D_Q_NP_2X_xxx / -O/-F/-B 是同一批尺寸，按 mlstatic
  // 资产 ID（<数字>-MLx 那一段，如 832005-MLA118781753725）去重。旧正则
  // /D_(?:N?Q_)?NP_(\d+)/ 遇到 NP_2X_974063 会把 "2" 当 ID，既漏去重又误杀。
  function imageKey(u) {
    // 美客多资产 ID 位数跨版本：老站 6 位（832005-MLA…）、新站 10 位（6220607614-MLM…）。
    // 旧正则 \d{4,8} 会把 10 位 ID 截成末 8 位，导致多个不同角度共用同一个 key、
    // 或把同一图的尺寸变体误判成不同资产。这里完整取 6~14 位。
    const m = String(u).match(/(\d{6,14})-ML[A-Z]/i);
    if (m) return 'ML_' + m[1];
    // 无 -ML 后缀的兜底：取 D_NQ_NP_ / D_Q_NP_2X_ 后的数字串（同样完整取位）。
    const n = String(u).match(/D_(?:NQ|Q_NP_2X|Q)_NP_(\d{6,14})/i);
    return n ? 'ID_' + n[1] : String(u).split(/[?#]/)[0];
  }
  // 页面内嵌 hydration JSON 里 URL 常写成 https:\u002F\u002F... 或 \" 转义，统一还原。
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
  // 同一资产的多尺寸变体里挑最清晰的一张送检：优先 -O 原图 / D_NQ_NP_，
  // 其次 2X 与 -F，最后才是 -B 缩略图。浏览器 currentSrc 常按视口选中缩略图，
  // 直接拿它做图像比对会掉精度。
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

  // 美客多商品图库：各角度产品实拍图（gallery.pictures_count，通常 5~10 张）。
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
        // currentSrc 是浏览器按 srcset 选中的（常为 -F 缩略图），原始 src 属性才是 -O 原图；
        // 两者都收集，再由 imageScore 在同一资产里挑最清晰的一张。
        add(el.getAttribute?.('src') || el.src);
        add(el.currentSrc);
        add(el.dataset?.src || el.getAttribute?.('data-original'));
        if (el.srcset) for (const part of el.srcset.split(',')) add(part.trim().split(/\s+/)[0]);
      }
    };
    // 只在平台自己的商品图库容器里取。用户实测旧版把页面左侧第三方选品工具的图
    // 和相关推荐图也抓进来，导致阵列图重复、红框两张产品图漏掉。
    const scoped = [...document.querySelectorAll(
      '#gallery img, .ui-pdp-gallery-container img, [data-testid*="gallery"] img, [class*="pdp-gallery"] img'
    )];
    collect(scoped);
    // 其他平台没有 #gallery 时才用通用选择器兜底。
    if (!byKey.size) {
      collect(document.querySelectorAll(
        '[class*="gallery"] img, [class*="galeria"] img, [data-testid*="gallery"] img, ' +
        'img[itemprop="image"], img[class*="gallery"], img[class*="product-image"], figure img, picture img'
      ));
    }
    // 最后才用 JSON-LD / og:image，且只补一张，避免主图重复刷屏。
    if (!byKey.size) {
      const p = findProduct();
      if (Array.isArray(p.image)) p.image.forEach(x => add(typeof x === 'string' ? x : x?.url));
      else if (p.image) add(typeof p.image === 'string' ? p.image : p.image.url);
      add(meta('og:image'));
      add(meta('twitter:image'));
    }
    return [...byKey.values()].slice(0, 12);
  }

  /* 买家评论实拍图（Mercado Libre「Opiniones con fotos / Foto del producto
   * compartida por el comprador」）。两个来源：
   *  1) 评论区轮播 DOM 里明确带该 alt / class 的 img；
   *  2) 页面内嵌 hydration JSON 的 carousel.media[].url —— DOM 只渲染轮播首图，
   *     内嵌 JSON 才有全部买家照片清单（含 modal_photos 全量视图）。
   * 一律排除图库已出现过的资产 ID，避免同一张图重复送检。 */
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
    // 1) 评论区 DOM（西/葡/英三种文案都覆盖，防止站点语言变体漏抓）
    const nodes = document.querySelectorAll(
      '[class*="ui-review-capability"] img, [class*="reviews-carousel"] img, ' +
      'img[data-testid^="img-carousel"], img[alt*="comprador"], ' +
      'img[alt*="Foto del producto"], img[alt*="Foto do produto"], ' +
      'img[alt*="product photo shared"], [aria-label*="Fotos del producto"] img'
    );
    for (const el of nodes) {
      const cls = ((el.className || '') + ' ' + (el.parentElement?.className || '')).toLowerCase();
      if (/\bvideo\b|\bplay\b|youtube/.test(cls)) continue;   // 评论视频缩略图不算实拍
      add(el.getAttribute?.('src') || el.src);
      add(el.currentSrc);
      add(el.dataset?.src || el.getAttribute?.('data-original'));
      if (el.srcset) for (const p of el.srcset.split(',')) add(p.trim().split(/\s+/)[0]);
    }
    // 2) 内嵌 JSON：只认「买家分享照片」的 alt+url 配对，避免把推荐商品图混进来。
    for (const s of document.querySelectorAll('script')) {
      const raw = s.textContent || '';
      if (!/comprador|Opiniones con fotos|Foto del producto|Foto do produto/i.test(raw)) continue;
      const t = unescapeUrl(raw);
      for (const m of t.matchAll(/"alt"\s*:\s*"[^"]*(?:comprador|Foto del producto|Foto do produto|product photo shared)[^"]*"\s*,\s*"url"\s*:\s*"(https?:[^"]+)"/gi)) add(m[1]);
    }
    return [...byKey.values()].slice(0, 12);
  }

  function getSpecs() {
    const lines = [];
    const seen = new Set();
    const push = s => {
      const v = clean(s);
      if (v.length >= 4 && v.length <= 240 && !seen.has(v)) { seen.add(v); lines.push(v); }
    };
    // 常见规格区：Mercado Libre / Shopee / Amazon / 1688
    const selectors = [
      '[data-testid="product-detail-specs"] li',
      '[class*="specification"] li',
      '[class*="specification"] tr',
      '[class*="product-info"] li',
      '[class*="item-prop"] li',
      '#productDetails li',
      '#productDetails tr',
      '#detail-bullets li',
      'ul.a-unordered-list li',
      '[class*="attribute"] li',
      '[itemprop="description"] li',
      'section li', 'article li'
    ];
    for (const sel of selectors) {
      for (const el of document.querySelectorAll(sel)) push(text(el));
      if (lines.length >= 40) break;
    }
    const p = findProduct();
    if (p.description) push(clean(p.description).replace(/<[^>]+>/g, ' '));
    if (!lines.length) {
      for (const li of document.querySelectorAll('li')) push(text(li));
    }
    return lines.slice(0, 40);
  }

  function getPrice() {
    const p = findProduct();
    const offers = Array.isArray(p.offers) ? p.offers[0] : p.offers;
    return clean(offers?.price || offers?.lowPrice) || meta('og:price:amount') || meta('product:price:amount') || '';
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
    // 页面文本只取"明确标注"的编号，避免把相关推荐商品的 MLM ID 误当主商品 SKU。
    const body = document.body?.innerText || '';
    const labeled = body.match(/(?:商品ID|商品编号|商品编码|SKU|C[oó]digo(?:\s+de\s+producto)?|Item\s*ID|Product\s*ID|ID)[\s:：]*\(?(MLM-?\d{7,14})\)?/gi) || [];
    for (const s of labeled) add(s, '页面标注 ID');
    return [...out.values()].slice(0, 30);
  }

  function scan() {
    const images = getImages();                                  // 图库各种角度的产品实拍图
    const reviewImages = getReviewImages(images.map(imageKey)); // 买家评论分享的实拍图
    return {
      url: location.href,
      title: document.title,
      name: getTitle(),
      price: getPrice(),
      images,
      reviewImages,
      compareImages: [...images, ...reviewImages],              // 两类图一起送底图库比对
      imageCounts: { angles: images.length, reviews: reviewImages.length },
      specs: getSpecs(),
      skuCandidates: getSKUCandidates(),
      scannedAt: new Date().toISOString()
    };
  }

  window[KEY] = (msg, sender, reply) => {
    if (msg?.type === 'WB_SCAN_PAGE_V2') {
      try { reply({ ok: true, data: scan() }); }
      catch (e) { reply({ ok: false, error: String(e?.message || e) }); }
      return true;
    }
  };
  chrome.runtime.onMessage.addListener(window[KEY]);
})();
