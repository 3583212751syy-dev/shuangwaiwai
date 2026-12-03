/* ML 同款识别 - 内容脚本：识别当前页、同页操作、不开新标签 */
(function () {
  'use strict';
  if (window.__MLX_RUNNING__) return;
  window.__MLX_RUNNING__ = true;
  var L = window.MLX;
  var HOST_ID = '__mlx_host__';
  var lastKey = '';
  var state = { item: null, images: [], rep: null, verdict: null, saved: false, autoSave: true };
  var SERVICE = 'http://127.0.0.1:8799';

  /* ---------------- 工具 ---------------- */
  function txt(sel) {
    var e = document.querySelector(sel);
    return e ? (e.textContent || '').trim() : '';
  }
  function firstText(sels) {
    for (var i = 0; i < sels.length; i++) { var v = txt(sels[i]); if (v) return v; }
    return '';
  }
  function num(s) {
    if (!s) return null;
    var m = String(s).replace(/[^\d.,]/g, '').replace(/\./g, '').replace(',', '.');
    var v = parseFloat(m);
    return isNaN(v) ? null : v;
  }
  function jsonLdProduct() {
    var list = document.querySelectorAll('script[type="application/ld+json"]');
    for (var i = 0; i < list.length; i++) {
      try {
        var d = JSON.parse(list[i].textContent);
        var arr = Array.isArray(d) ? d : [d];
        for (var j = 0; j < arr.length; j++) {
          var x = arr[j];
          if (!x) continue;
          var t = x['@type'];
          if (t === 'Product' || (Array.isArray(t) && t.indexOf('Product') >= 0)) return x;
          if (x['@graph']) {
            for (var k = 0; k < x['@graph'].length; k++) {
              var g = x['@graph'][k];
              if (g && g['@type'] === 'Product') return g;
            }
          }
        }
      } catch (e) { }
    }
    return null;
  }

  /* ---------------- 抽取商品图片（只要产品清楚图，不重复） ---------------- */
  var GAL_SEL = '.ui-pdp-gallery, .ui-pdp-gallery__wrapper, #gallery_dflt, [data-testid="image-gallery"], .ui-pdp-image-gallery';
  var DESC_SEL = '.ui-pdp-description, .ui-pdp-description__content, #description';

  function inEl(el, sel) {
    if (!el || !sel) return false;
    var box = document.querySelector(sel);
    return !!(box && box.contains(el));
  }

  function collectImages() {
    var byKey = {}, order = [];

    // pri: 3=主图册元素(带真实尺寸) 2=JSON-LD 1=og:image
    // 同一资产出现多次时保留"尺寸更大/来源更可信"的那份，绝不让 70px 缩略图占位
    function add(rawUrl, el, fromJsonLd) {
      var url = L.bigImage(rawUrl);
      if (!url || !/^https?:/i.test(url)) return;
      if (/\.gif$|sprite|logo|icon|placeholder|data:image/i.test(url)) return;
      if (/video|\.mp4/i.test(url)) return;
      var key = L.assetKey(url);
      if (!key) return;
      var w = 0, h = 0;
      if (el && el.naturalWidth) { w = el.naturalWidth; h = el.naturalHeight; }
      if (!w || !h) { w = el ? (el.width || 0) : 0; h = el ? (el.height || 0) : 0; }
      if (!el && fromJsonLd) { w = 1000; h = 1000; }
      var pri = el ? 3 : (fromJsonLd ? 2 : 1);
      var rec = {
        url: url, assetKey: key, w: w, h: h,
        inGallery: !!fromJsonLd || inEl(el, GAL_SEL),
        inDescription: inEl(el, DESC_SEL),
        src: el ? (el.tagName || '').toLowerCase() : 'jsonld',
        pri: pri
      };
      var prev = byKey[key];
      if (!prev) { byKey[key] = rec; order.push(key); return; }
      var better = (pri > prev.pri) || (pri === prev.pri && (w || 0) > (prev.w || 0));
      if (better) byKey[key] = rec;
    }

    // 1) 主图册容器内的图（优先，取 data-zoom-image 大图）
    var galEls = document.querySelectorAll(
      '.ui-pdp-gallery img, #gallery_dflt img, [data-testid="image-gallery"] img, figure.ui-pdp-gallery__figure img'
    );
    for (var i = 0; i < galEls.length; i++) {
      var el = galEls[i];
      add(el.getAttribute('data-zoom-image') || el.getAttribute('data-zoom') ||
        el.getAttribute('data-src') || el.currentSrc || el.src, el, false);
    }

    // 2) JSON-LD 里的 image（补主图册没加载到的资产，不覆盖已有大图）
    var p = jsonLdProduct();
    if (p && p.image) {
      var imgs = Array.isArray(p.image) ? p.image : [p.image];
      for (var j = 0; j < imgs.length; j++) {
        var u = typeof imgs[j] === 'string' ? imgs[j] : (imgs[j] && imgs[j].url);
        add(u, null, true);
      }
    }

    // 3) og:image 兜底
    var og = document.querySelector('meta[property="og:image"]');
    if (og) add(og.getAttribute('content'), null, false);

    var out = order.map(function (k) { return byKey[k]; });
    // 打分排序 + 过滤缩略图（除非一张都没有）
    var scored = out.map(function (x) {
      x.score = L.imageScore(x);
      return x;
    });
    var good = scored.filter(function (x) { return x.score > 0; });
    if (!good.length) good = scored;
    good.sort(function (a, b) { return b.score - a.score; });
    return good.slice(0, 12);
  }

  /* ---------------- 配送方式（FULL 本土 / 跨境） ---------------- */
  // 实测两代页面：
  //   旧版：.ui-pdp-container__row--fulfillment-info 内写 "Almacenado y enviado por Full"
  //   新版（xprod-lib-*）：这句 FULL 原话挪到了「Stock disponible」那一块，不在 shipping-section 里，
  //                        只按 fulfillment-info 找会漏判成"非FULL"（2026-12-03 实际踩到）
  // 所以：先按类名取配送区文本，再在主商品容器里按原话短语判 FULL。
  function mainText() {
    // 同一选择器会命中多个节点（页头也常带同名 class），取文本最长的那个才是主容器
    var sels = ['.ui-pdp-container', '.xprod-lib-container', '[class*="pdp-main"]', 'main'];
    var best = '';
    for (var i = 0; i < sels.length; i++) {
      var nodes = document.querySelectorAll(sels[i]);
      for (var k = 0; k < nodes.length; k++) {
        var t = (nodes[k].innerText || '').replace(/\s+/g, ' ').trim();
        if (t.length > best.length) best = t;
      }
    }
    return best.slice(0, 6000);
  }

  function shippingInfo() {
    var zone = [];
    var sels = [
      '[class*="stock-and-full"]',   // 实测：FULL 原话在这里（.ui-pdp-stock-and-full）
      '[class*="fulfillment-info"]',
      '.ui-pdp-container__row--shipping-section',
      '.ui-pdp-container__row--shipping-chunk',
      '.xprod-lib-shipping-section',
      '[data-testid="shipping-summary"]',
      '.ui-pdp-buybox'
    ];
    for (var i = 0; i < sels.length; i++) {
      var nodes = document.querySelectorAll(sels[i]);
      for (var k = 0; k < nodes.length && k < 2; k++) {
        var t = (nodes[k].innerText || '').replace(/\s+/g, ' ').trim();
        if (t && t.length < 400) zone.push(t);
      }
    }
    var text = zone.join(' | ').slice(0, 900);
    var main = mainText();
    var v = L.shipJudge(main, text);
    return { text: text, isFull: v.isFull, isCross: v.isCross, kind: v.kind };
  }

  /* ---------------- 主抽取 ---------------- */
  function extract() {
    var url = location.href;
    var itemId = L.parseItemId(url);
    var pageType = L.parsePageType(url);
    var p = jsonLdProduct();

    var title = firstText(['h1.ui-pdp-title', '.ui-pdp-title', '[data-testid="product-title"]', 'h1']) ||
      (p && p.name) || document.title.replace(/\s*\|.*$/, '');

    // 价格：必须取"正在卖的价格"，不能取划线原价
    // 实测同款页：划线原价 306 / 实际售价 278.11，优先用 JSON-LD 的 offers.price
    var price = null, pOffer = p && p.offers ? (Array.isArray(p.offers) ? p.offers[0] : p.offers) : null;
    if (pOffer) {
      var pv = Number(pOffer.price != null ? pOffer.price : pOffer.lowPrice);
      if (pv > 0) price = pv;
    }
    if (price == null) {
      var fracs = document.querySelectorAll('.andes-money-amount__fraction');
      for (var fi = 0; fi < fracs.length; fi++) {
        var fe = fracs[fi];
        if (fe.closest('.andes-money-amount--previous, [class*="previous"], s, del')) continue;  // 划线原价跳过
        var fv = num(fe.textContent);
        if (fv) { price = fv; break; }
      }
    }

    // 卖家：新版 PDP 结构为 "Vendido por <名字> MercadoLíder | +N ventas"
    var seller = '';
    var sellerNodes = document.querySelectorAll('[class*="seller"]');
    for (var si = 0; si < sellerNodes.length; si++) {
      var st = (sellerNodes[si].innerText || '').replace(/\s+/g, ' ').trim();
      var sm = st.match(/Vendido por\s*(.+?)\s*(?:MercadoL[ií]der|Seguir|\||\+?\d+\s*ventas|$)/i);
      if (sm && sm[1] && sm[1].length < 60) { seller = sm[1].trim(); break; }
    }
    if (!seller) {
      seller = firstText([
        '.ui-pdp-seller__link-trigger-button', '.ui-pdp-seller__header__title',
        '[data-testid="seller-name"]'
      ]);
    }

    var ship = shippingInfo();

    var images = collectImages();
    return {
      itemId: itemId,
      pageType: pageType,
      url: url,
      title: title,
      price: price,
      seller: seller,
      shippingKind: ship.kind,
      shippingText: ship.text,
      isFull: ship.isFull,
      isCrossBorder: ship.isCross,
      images: images,
      rep: images.length ? images[0].url : null,
      ts: Date.now()
    };
  }

  /* ---------------- 面板 ---------------- */
  function host() {
    var h = document.getElementById(HOST_ID);
    if (!h) {
      h = document.createElement('div');
      h.id = HOST_ID;
      (document.documentElement || document.body).appendChild(h);
      h.attachShadow({ mode: 'open' });
      h.shadowRoot.innerHTML = '<style>' + CSS + '</style><div class="wrap"></div>';
      var head = h.shadowRoot.querySelector('.wrap');
      head.addEventListener('click', onClick);
      h.shadowRoot.addEventListener('mousedown', startDrag);
      applyPos();
    }
    return h;
  }

  /* 浮层可拖动，位置记在 localStorage —— 默认压住右侧购买区，用户拖走后下次保持 */
  var pos = null;
  try { pos = JSON.parse(localStorage.getItem('mlx_pos') || 'null'); } catch (e) { pos = null; }

  function applyPos() {
    var h = document.getElementById(HOST_ID);
    if (!h || !h.shadowRoot) return;
    var w = h.shadowRoot.querySelector('.wrap');
    if (!w || !pos || pos.left == null) return;
    w.style.left = Math.max(0, Math.min(window.innerWidth - 120, pos.left)) + 'px';
    w.style.top = Math.max(0, Math.min(window.innerHeight - 60, pos.top)) + 'px';
    w.style.right = 'auto';
  }

  function startDrag(ev) {
    var h = document.getElementById(HOST_ID);
    if (!h || !h.shadowRoot) return;
    var w = h.shadowRoot.querySelector('.wrap');
    var t = ev.target;
    if (!w || !t || !t.closest) return;
    if (!t.closest('.hd') || t.closest('button')) return;
    var r = w.getBoundingClientRect();
    var ox = ev.clientX - r.left, oy = ev.clientY - r.top;
    function mv(e) {
      w.style.left = Math.max(0, Math.min(window.innerWidth - 120, e.clientX - ox)) + 'px';
      w.style.top = Math.max(0, Math.min(window.innerHeight - 60, e.clientY - oy)) + 'px';
      w.style.right = 'auto';
    }
    function up() {
      document.removeEventListener('mousemove', mv);
      document.removeEventListener('mouseup', up);
      var rr = w.getBoundingClientRect();
      pos = { left: Math.round(rr.left), top: Math.round(rr.top) };
      try { localStorage.setItem('mlx_pos', JSON.stringify(pos)); } catch (e) { }
    }
    document.addEventListener('mousemove', mv);
    document.addEventListener('mouseup', up);
    ev.preventDefault();
  }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }

  function render(msg) {
    var h = host();
    var root = h.shadowRoot.querySelector('.wrap');
    var it = state.item;
    var v = state.verdict || {};
    var dupSku = v.stage1 && v.stage1.duplicate;
    var dupImg = v.stage2 && v.stage2.duplicate;

    var badge = dupSku ? '<span class="badge red">重复·已识别过</span>'
      : (dupImg ? '<span class="badge amber">疑似同一产品</span>'
        : '<span class="badge green">新品</span>');

    var imgs = (it.images || []).slice(0, 6).map(function (x, i) {
      var sel = state.rep === x.url ? ' sel' : '';
      return '<div class="thumb' + sel + '" data-img="' + esc(x.url) + '">' +
        '<img src="' + esc(x.url) + '" loading="lazy">' +
        '<i>' + (i === 0 ? '代表' : (x.w && x.h ? x.w + '×' + x.h : '')) + '</i></div>';
    }).join('');

    root.innerHTML =
      '<div class="hd">' +
        '<span class="dot ' + (state.service ? 'on' : 'off') + '"></span>' +
        '<b>ML 同款识别</b>' +
        '<span class="grow"></span>' +
        '<span class="mini">' + esc(it.pageType) + '</span>' +
        '<button class="ico" data-act="fold">—</button>' +
      '</div>' +
      '<div class="bd">' +
        '<div class="row"><span class="k">商品ID</span><span class="v mono">' + esc(it.itemId || '未取到') + '</span></div>' +
        '<div class="row"><span class="k">标题</span><span class="v">' + esc(it.title).slice(0, 120) + '</span></div>' +
        '<div class="row"><span class="k">价格</span><span class="v strong">' + (it.price != null ? 'MX$' + it.price : '—') + '</span>' +
          '<span class="tag ' + (it.isFull ? 'ok' : 'warn') + '">' + esc(it.shippingKind) + '</span></div>' +
        '<div class="row"><span class="k">卖家</span><span class="v">' + esc(it.seller || '—') + '</span></div>' +
        '<div class="row"><span class="k">判定</span><span class="v">' + badge +
          (v.stage2 && v.stage2.matched ? '<span class="mini"> 距 ' + v.stage2.matched.distance + '/64 · ' + esc(v.stage2.matched.itemId || '') + '</span>' : '') +
        '</span></div>' +
        '<div class="sec"><span class="k">产品图 ' + (it.images || []).length + ' 张去重后' +
          ((it.images || []).length > 6 ? '（显示前 6）' : '') + '</span></div>' +
        '<div class="thumbs">' + (imgs || '<div class="empty">未取到主图</div>') + '</div>' +
        '<div class="acts">' +
          '<button class="btn primary" data-act="save"' + (state.saved || dupSku ? ' disabled' : '') + '>' +
            (state.saved ? '已收录' : (dupSku ? '重复·不收录' : '确认收录')) + '</button>' +
          '<button class="btn" data-act="recheck">重判</button>' +
          '<button class="btn" data-act="diff"' + (dupImg ? '' : ' disabled') + '>不是同一款</button>' +
        '</div>' +
        (msg ? '<div class="msg">' + esc(msg) + '</div>' : '') +
      '</div>';

    if (state.folded) root.classList.add('folded');
  }

  var CSS = [
    ':host{all:initial}',
    '.wrap{position:fixed;top:90px;right:14px;width:352px;z-index:2147483000;',
    'font:13px/1.5 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;color:#1b2330;',
    'background:#fff;border:1px solid #d8dee9;border-radius:12px;box-shadow:0 8px 28px rgba(15,23,42,.18);overflow:hidden}',
    '.hd{display:flex;align-items:center;gap:6px;padding:9px 10px;background:#f6f8fb;border-bottom:1px solid #e6ebf2;cursor:move;user-select:none}',
    '.hd b{font-size:13px}',
    '.grow{flex:1}',
    '.dot{width:8px;height:8px;border-radius:50%;display:inline-block}',
    '.dot.on{background:#12b76a}.dot.off{background:#f04438}',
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
    '.badge{font-size:11px;padding:2px 7px;border-radius:8px}',
    '.badge.green{background:#e7f8ef;color:#067647}',
    '.badge.red{background:#fee4e2;color:#b42318}',
    '.badge.amber{background:#fff4e5;color:#b54708}',
    '.sec{margin:9px 0 5px;border-top:1px dashed #e6ebf2;padding-top:8px}',
    '.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:6px}',
    '.thumb{position:relative;border:2px solid transparent;border-radius:8px;overflow:hidden;cursor:pointer;background:#f2f4f7}',
    '.thumb.sel{border-color:#2e6bff}',
    '.thumb img{width:100%;height:72px;object-fit:contain;display:block}',
    '.thumb i{position:absolute;left:0;right:0;bottom:0;font-size:9px;font-style:normal;color:#fff;background:rgba(17,24,39,.55);text-align:center}',
    '.empty{grid-column:1/-1;color:#98a2b3;font-size:12px;text-align:center;padding:8px}',
    '.acts{display:flex;gap:6px;margin-top:10px}',
    '.btn{flex:1;border:1px solid #d0d7e2;background:#fff;color:#1b2330;border-radius:8px;padding:6px 8px;font-size:12px;cursor:pointer}',
    '.btn.primary{background:#2e6bff;border-color:#2e6bff;color:#fff}',
    '.btn[disabled]{opacity:.45;cursor:not-allowed}',
    '.msg{margin-top:8px;font-size:11px;color:#475467;background:#f6f8fb;border-radius:6px;padding:6px}',
    '.wrap.folded .bd{display:none}'
  ].join('');

  /* ---------------- 流程 ---------------- */
  // 走后台 service worker 转发，避免被页面 CSP 拦截
  function api(path, body) {
    return new Promise(function (resolve, reject) {
      try {
        chrome.runtime.sendMessage({ type: path, payload: body }, function (r) {
          if (chrome.runtime.lastError) return reject(new Error(chrome.runtime.lastError.message));
          if (!r) return reject(new Error('后台无响应'));
          if (r.ok === false) return reject(new Error(r.error || '请求失败'));
          resolve(r.data);
        });
      } catch (e) { reject(e); }
    });
  }

  function run() {
    var url = location.href;
    if (url === lastKey) return;
    var it;
    try { it = extract(); } catch (e) { return; }
    if (!it.itemId && it.pageType === 'other') return;
    lastKey = url;
    state.item = it;
    state.rep = it.rep;
    state.verdict = null;
    state.saved = false;
    render('识别中…');

    api('/api/check', {
      itemId: it.itemId, title: it.title, url: it.url,
      repImage: it.rep, pageType: it.pageType
    }).then(function (r) {
      state.service = true;
      state.verdict = r;
      // 底图命中但不是同一个 SKU -> 提示但不算重复收录
      render(r.stage1 && r.stage1.duplicate ? '该 SKU 已识别过，本次不重复收录' : '');
    }).catch(function () {
      state.service = false;
      state.verdict = { stage1: { duplicate: false }, stage2: { duplicate: false } };
      render('本机服务未启动，已只做本页识别（去重仅限当前会话）');
    });
  }

  // 主图懒加载：首帧没有图时，后续轮询只补图，不重跑整套判定
  function refreshImages() {
    try {
      var imgs = collectImages();
      if (!imgs.length) return;
      var cur = state.item.images || [];
      if (imgs.length <= cur.length) return;
      state.item.images = imgs;
      state.item.rep = imgs[0].url;
      if (!state.rep) state.rep = imgs[0].url;
      render('');
      var v = state.verdict || {};
      if (imgs[0].url && !(v.stage2 && v.stage2.hash)) {
        api('/api/check', {
          itemId: state.item.itemId, title: state.item.title, url: state.item.url,
          repImage: imgs[0].url, pageType: state.item.pageType
        }).then(function (r) { state.verdict = r; render(''); }).catch(function () { });
      }
    } catch (e) { }
  }

  function save() {
    var it = state.item;
    if (!it || state.saved) return;
    it.rep = state.rep;
    render('收录中…');
    api('/api/item', {
      itemId: it.itemId, title: it.title, url: it.url, price: it.price,
      seller: it.seller, shippingKind: it.shippingKind, pageType: it.pageType,
      repImage: state.rep,
      images: (it.images || []).slice(0, 5).map(function (x) {
        return { url: x.url, w: x.w, h: x.h, score: x.score };
      })
    }).then(function (r) {
      state.saved = true;
      state.service = true;
      render('已收录：' + (r.itemId || '') + (r.images ? ' · 存图 ' + r.images + ' 张' : ''));
    }).catch(function (e) {
      render('收录失败：' + (e && e.message ? e.message : '服务未连'));
    });
  }

  function onClick(ev) {
    var t = ev.target;
    var thumb = t.closest ? t.closest('.thumb') : null;
    if (thumb) {
      state.rep = thumb.getAttribute('data-img');
      render('已选代表图');
      return;
    }
    var b = t.closest ? t.closest('[data-act]') : null;
    if (!b) return;
    var act = b.getAttribute('data-act');
    if (act === 'fold') {
      state.folded = !state.folded;
      b.closest('.wrap').classList.toggle('folded', state.folded);
    } else if (act === 'save') { save(); }
    else if (act === 'recheck') { lastKey = ''; run(); }
    else if (act === 'diff') {
      api('/api/mark-diff', { itemId: state.item.itemId, image: state.rep }).then(function () {
        state.verdict.stage2 = { duplicate: false };
        render('已标记为不同产品');
      }).catch(function () { render('标记失败：服务未连'); });
    }
  }

  /* ---------------- SPA 路由监听 ---------------- */
  function hookHistory() {
    ['pushState', 'replaceState'].forEach(function (m) {
      var orig = history[m];
      history[m] = function () {
        var r = orig.apply(this, arguments);
        setTimeout(run, 350);
        return r;
      };
    });
    window.addEventListener('popstate', function () { setTimeout(run, 350); });
    var mo = new MutationObserver(function () {
      clearTimeout(hookHistory._t);
      hookHistory._t = setTimeout(run, 700);
    });
    mo.observe(document.documentElement, { childList: true, subtree: true });
    setInterval(function () {
      run();
      if (lastKey && state.item && (state.item.images || []).length < 2) refreshImages();
    }, 1500);
  }

  host();
  run();
  hookHistory();
})();
