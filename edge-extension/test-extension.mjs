import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import SKUMatch from './lib/sku.js';
const S = SKUMatch;
let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

// 加载 SKU 集合
const set = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'sku-set.json'), 'utf8'));
const idx = S.buildIndex(set);
ok('SKU 集合数量与来源', () => {
  // 2026-11-30 按金山文档最新真值重建：产品排重 A 列 1727(MLM)+6(ASIN) + 通用品 G 列新增
  // = 1762（表格清理过：旧集合中 96 条已从表中移除，故不再用旧阈值 1800）。
  assert.ok(set.count >= 1700, '自有 SKU 应覆盖产品排重 A 列 + 通用品 G 列');
  assert.ok(set.items.some(x => x.sku === 'MLM4405140516'));
  assert.ok(set.items.some(x => x.sku === 'MLM2011620355'));
});

ok('SKU 标准化', () => {
  assert.equal(S.normalizeSKU(' MLM-2850659521 '), 'MLM2850659521');
  assert.equal(S.normalizeSKU('zlp-a1836a'), 'ZLP-A1836A');
});

ok('文本提取 MLM 与内部 SKU', () => {
  const got = S.extractSKUs('商品ID:MLM2850659521(MLM66631409) 同款 ZLP-A1836A');
  const ids = got.map(x => x.sku);
  assert.ok(ids.includes('MLM2850659521'));
  assert.ok(ids.includes('MLM66631409'));
  assert.ok(ids.includes('ZLP-A1836A'));
});

ok('重复判定：命中平台 ID（通用品 G 列，13-14 位长 ID）', () => {
  // MLM3137701327 已随表格清理从集合移除（2026-11-30），改用现集合中仅通用品来源的长 ID。
  const r = S.verdict(['MLM208032364198'], idx);
  assert.equal(r.duplicate, true);
  assert.equal(r.hits[0].sku, 'MLM208032364198');
});

ok('重复判定：产品排重 A 列编号命中', () => {
  const r = S.verdict(['MLM-2011620355'], idx);
  assert.equal(r.duplicate, true);
  assert.equal(r.hits[0].sku, 'MLM2011620355');
});

ok('重复判定：未命中', () => {
  const r = S.verdict(['MLM9999999999'], idx);
  assert.equal(r.duplicate, false);
  assert.equal(r.verdict, 'SKU 未命中，不判为重复');
});

ok('重复判定：无 SKU', () => {
  const r = S.verdict([], idx);
  assert.equal(r.duplicate, false);
  assert.match(r.verdict, /未识别到 SKU/);
});

function runContent(context) {
  const panel = { classList: { toggle() {} } };
  context.document.getElementById = () => ({ shadowRoot: { querySelector: () => panel } });
  context.window.addEventListener = () => {};
  context.history = { pushState() {}, replaceState() {} };
  vm.runInNewContext(fs.readFileSync('content.js', 'utf8'), context);
  return panel;
}

// content.js 在模拟 DOM 下的扫描
ok('content.js 提取商品页字段', () => {
  const html = `<html><head>
    <meta property="og:title" content="Interruptor Inalámbrico 433mhz + Receptor Relé 1 Canal 12vcc Negro">
    <meta property="og:image" content="https://http2.mlstatic.com/D_NQ_NP_1.jpg">
    <script type="application/ld+json">{"@type":"Product","name":"Interruptor Inalámbrico 433mhz","sku":"MLM3137701327","image":["https://http2.mlstatic.com/D_NQ_NP_2.jpg"],"offers":{"price":"179.00"}}</script>
  </head><body><h1>Interruptor Inalámbrico</h1>
    <ul><li>Cantidad de controles remotos: 1</li><li>Potencia máxima de carga de 110W</li></ul>
  </body></html>`;
  const listeners = {};
  const document = {
    title: 'Producto | Mercado Libre',
    querySelector: sel => {
      if (sel.includes('og:title')) return { content: 'Interruptor Inalámbrico 433mhz + Receptor Relé 1 Canal 12vcc Negro' };
      if (sel.includes('og:image')) return { content: 'https://http2.mlstatic.com/D_NQ_NP_1.jpg' };
      if (sel === 'h1') return { textContent: 'Interruptor Inalámbrico' };
      return null;
    },
    querySelectorAll: sel => {
      if (sel.includes('ld+json')) return [{ textContent: '{"@type":"Product","name":"Interruptor Inalámbrico 433mhz","sku":"MLM3137701327","image":["https://http2.mlstatic.com/D_NQ_NP_2.jpg"],"offers":{"price":"179.00"}}' }];
      if (sel === '.ui-pdp-container__row--highlights li') return [{ textContent: 'Cantidad de controles remotos: 1' }, { textContent: 'Potencia máxima de carga de 110W' }];
      return [];
    },
    body: { innerText: '商品ID:MLM2850659521(MLM66631409)' }
  };
  const context = {
    window: { __wbScannerLoaded: false },
    document,
    location: { href: 'https://www.mercadolibre.com.mx/p/MLM2850659521' },
    URL: globalThis.URL,
    Date: globalThis.Date,
    chrome: { runtime: { onMessage: { addListener: fn => { listeners.scan = fn; } } } }
  };
  const panel = runContent(context);
  let out;
  listeners.scan({ type: 'WB_SCAN_PAGE_V2' }, {}, r => { out = r; });
  assert.match(panel.innerHTML, /识别比对中/);
  listeners.scan({ type: 'WB_SHOW_VERDICT', state: 'done', error: '已比对 16/18 张网页图，本轮已结束',
    setVerdict: { level: 'warn', summary: '比对未完成' } }, {}, () => {});
  assert.match(panel.innerHTML, /已结束/);
  assert.match(panel.innerHTML, /16\/18/);
  assert.doesNotMatch(panel.innerHTML, /识别比对中/);
  assert.equal(out.ok, true);
  assert.match(out.data.name, /Interruptor Inalámbrico/);
  assert.equal(Number(out.data.price), 179);
  assert.ok(out.data.images.includes('https://http2.mlstatic.com/D_NQ_NP_2.jpg'));
  assert.ok(out.data.specs.some(x => x.includes('110W')));
  assert.ok(out.data.skuCandidates.some(x => x.sku === 'MLM3137701327'));
  assert.ok(out.data.skuCandidates.some(x => x.sku === 'MLM2850659521'));
});

// 防误报：相关商品区的 MLM ID 不应被当成主商品 SKU
ok('页面文本只取标注 ID，忽略相关推荐', () => {
  const listeners = {};
  const document = {
    title: '商品页',
    querySelector: () => null,
    querySelectorAll: sel => sel.includes('ld+json') || sel === 'li' ? [] : [],
    body: { innerText: '商品ID:MLM3137701327(MLM66631409)\n相关推荐 MLM9999999999 MLM8888888888' }
  };
  const context = {
    window: { __wbScannerLoaded: false }, document,
    location: { href: 'https://www.mercadolibre.com.mx/p/MLM7777777777' },
    URL: globalThis.URL, Date: globalThis.Date,
    chrome: { runtime: { onMessage: { addListener: fn => { listeners.scan = fn; } } } }
  };
  runContent(context);
  let out;
  listeners.scan({ type: 'WB_SCAN_PAGE_V2' }, {}, r => { out = r; });
  const ids = out.data.skuCandidates.map(x => x.sku);
  assert.ok(ids.includes('MLM3137701327'));
  assert.ok(!ids.includes('MLM9999999999'), '相关推荐 ID 不应进入候选');
  assert.ok(!ids.includes('MLM8888888888'), '相关推荐 ID 不应进入候选');
  assert.ok(ids.includes('MLM7777777777'), 'URL 里的主商品 ID 应保留');
});

// 自有 SKU 集合：截图中的产品排重 A 列与通用品 G 列编号都在集合里
ok('自建 SKU 集合包含截图中的同行SKU', () => {
  const set = JSON.parse(fs.readFileSync(path.join(process.cwd(), 'sku-set.json'), 'utf8'));
  // 2026-11-30 表格真值刷新后为 1762（见文件顶部说明），旧阈值 1800 已过期。
  assert.ok(set.count >= 1700, 'SKU 数量应覆盖两张表，实际 ' + set.count);
  const ids = new Set(set.items.map(i => i.sku));
  for (const s of ['MLM4405140516', 'MLM2011620355', 'MLM2226332683', 'MLM1409046617']) {
    assert.ok(ids.has(s), '缺少截图中的 SKU ' + s);
  }
  const index = SKUMatch.buildIndex(set);
  const v = SKUMatch.verdict([{ sku: 'MLM-4405140516' }], index);
  assert.equal(v.duplicate, true);
  assert.equal(v.hits[0].sku, 'MLM4405140516');
  assert.equal(v.hits[0].item.sources[0].sheet, '产品排重');
});

// 新需求回归：图库各种角度取原图、买家评论图（DOM + 内嵌 JSON 两路）、合并送底图库
ok('多角度原图择优 + 买家评论图 + 合并送检清单', () => {
  const mk = (src, cur, cls, alt) => ({
    className: cls, alt: alt || '', src, currentSrc: cur, srcset: '', dataset: {},
    getAttribute: n => (n === 'src' ? src : null),
    parentElement: { className: 'figure' }, tagName: 'IMG'
  });
  const O = id => `https://http2.mlstatic.com/D_NQ_NP_${id}-MLM123456789_012026-O.webp`;
  const F = id => `https://http2.mlstatic.com/D_Q_NP_${id}-MLM123456789_012026-F.webp`;
  const a1 = mk(O('974063'), F('974063'), 'ui-pdp-image ui-pdp-gallery--horizontal');
  const a2 = mk(O('825457'), F('825457'), 'ui-pdp-image ui-pdp-gallery--vertical');
  const revUrl = 'https://http2.mlstatic.com/D_NQ_NP_2X_832005-MLA118781753725_102026-O.webp';
  const rev = mk(revUrl, revUrl, 'ui-review-capability-carousel-mobile__img', 'Foto del producto compartida por el comprador 1 de 1');
  // 内嵌 hydration JSON 里还有一张轮播没渲染出来的买家照片（转义 URL）
  const jsonScript = { textContent: '{"carousel":{"media":[{"alt":"Foto del producto compartida por el comprador 1 de 1","url":"https:\\u002F\\u002Fhttp2.mlstatic.com\\u002FD_NQ_NP_2X_999999-MLA1_102026-O.webp"}]}}' };
  const document = {
    title: 'p', querySelector: () => null,
    querySelectorAll: sel => {
      if (sel.includes('pdp-gallery') || sel.includes('#gallery')) return [a1, a2];
      if (/ui-review-capability|reviews-carousel|img-carousel|comprador|Foto del producto|aria-label/.test(sel)) return [rev];
      if (sel === 'script') return [jsonScript];
      return [];
    },
    body: { innerText: '' }
  };
  const listeners = {};
  const context = {
    window: {}, document,
    location: { href: 'https://www.mercadolibre.com.mx/p/MLM2850659521' },
    URL: globalThis.URL, Date: globalThis.Date,
    chrome: { runtime: { onMessage: { addListener: fn => { listeners.scan = fn; }, removeListener: () => {} } } }
  };
  runContent(context);
  let out;
  listeners.scan({ type: 'WB_SCAN_PAGE_V2' }, {}, r => { out = r; });
  assert.equal(out.ok, true);
  assert.equal(out.data.images.length, 2, '图库两张不同角度');
  assert.ok(out.data.images.every(u => /-O\.webp/.test(u)), '同一资产应择优取 -O 原图，不能拿 currentSrc 的 -F 缩略图');
  assert.equal(out.data.reviewImages.length, 2, 'DOM 评论图 + 内嵌 JSON 评论图都要抓到');
  assert.ok(out.data.reviewImages.some(u => u.includes('832005')));
  assert.ok(out.data.reviewImages.some(u => u.includes('999999')), '内嵌 JSON 的转义 URL 要能还原');
  assert.equal(out.data.compareImages.length, 4, '两类图合并送检');
  assert.equal(out.data.imageCounts.angles, 2);
  assert.equal(out.data.imageCounts.reviews, 2);
});


const runtimeEvent = { addListener() {} };
const scans = [];
const config = { autoSites: 'mercadolibre.com.mx' };
let onUpdated;
const context = vm.createContext({
  URL,
  importScripts() {},
  chrome: {
    runtime: { onMessage: runtimeEvent, onInstalled: runtimeEvent },
    tabs: { onUpdated: { addListener(listener) { onUpdated = listener; } } },
    storage: { local: { get: async () => config, set: async () => {} } }
  }
});
vm.runInContext(fs.readFileSync('background.js', 'utf8'), context);
context.recordScan = (url) => scans.push(url);
vm.runInContext('ensureResult = async (_, url) => recordScan(url)', context);
const productUrl = 'https://www.mercadolibre.com.mx/p/MLM2850659521';
for (const url of [
  'https://listado.mercadolibre.com.mx/MLM2850659521',
  'https://www.mercadolibre.com.mx/search/MLM2850659521',
  'https://www.mercadolibre.com.mx/?item_id=MLM2850659521',
  productUrl
]) {
  onUpdated(1, { status: 'complete' }, { url });
}
await new Promise(resolve => setImmediate(resolve));
ok('后台导航只触发商品详情页识别', () => assert.deepEqual(scans, [productUrl]));

context.AbortController = AbortController;
context.setTimeout = setTimeout;
context.clearTimeout = clearTimeout;
const image = 'https://http2.mlstatic.com/D_NQ_NP_123456-MLM987654321_012026-O.jpg';
const missing = image.replace('123456', '654321');
const requested = [];
context.recordPicture = url => {
  requested.push(url);
  if (url === image.replace('-O.', '-I.')) return 'fixture-sample';
  throw new Error('Image unavailable');
};
context.recordCompare = body => {
  assert.equal(body.samples[image], 'fixture-sample');
  return { checked: 1, librarySize: 2, matches: [] };
};
vm.runInContext(
  "pictureSample = async url => recordPicture(url); sameService = async (path, body) => " +
  "path === '/api/check' ? { stage1: { duplicate: false } } : recordCompare(body)", context);
context.inputImages = [image, missing];
const partial = await vm.runInContext('sameCheck({ images: inputImages })', context);
ok('只补读失败图片，保留已经完成的部分结果', () => {
  assert.deepEqual(requested, [image, missing, image.replace('-O.', '-I.'), missing.replace('-O.', '-I.')]);
  assert.equal(partial.checked, 1);
  assert.equal(partial.imageError, '已比对 1/2 张网页图，本轮已结束');
});

console.log('ALL PASS', pass);
