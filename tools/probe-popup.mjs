/* 加载真实 popup.js（vm 最小 DOM），验证「只读后台缓存 + 图片位置固定 + 显式刷新」。
 * 用法：node tools/probe-popup.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const P = path.join(ROOT, 'edge-extension', 'popup.js');
const HTML = fs.readFileSync(path.join(ROOT, 'edge-extension', 'popup.html'), 'utf8');
const els = new Map();
const el = id => {
  if (!els.has(id)) els.set(id, {
    id, innerHTML: '', textContent: '', disabled: false, style: {}, onclick: null,
    classList: { remove() {}, add() {} }
  });
  return els.get(id);
};
const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
const R = 'https://http2.mlstatic.com/D_NQ_NP_2X_832005-MLA1_102026-O.webp';
const PRODUCT = 'https://www.mercadolibre.com.mx/p/MLM10000001';
const scan = {
  images: [A('974063'), A('825457'), A('643576'), A('840083'), A('868518')],
  reviewImages: [R], name: '测试商品', url: PRODUCT,
  skuCandidates: [], specs: [], imageCounts: { angles: 5, reviews: 1 }
};
const fixedResult = {
  productUrl: PRODUCT, state: 'done', runCount: 1, updatedAt: Date.now() - 60000,
  sig: '123456', queryImages: [...scan.images, R], scan,
  matches: [
    { index: 0, query: A('974063'), kind: '商品多角度图', title: '图库候选A', src: 's0', sub: '组1' },
    { index: 5, query: R, kind: '买家评论实拍图', title: '图库候选B', src: 's5', sub: '组6' }
  ],
  galleryStatus: '查找完成', galleryDone: true, error: ''
};

const sent = [];
const created = [];
let messageHandler = null;
const ctx = {
  document: { getElementById: el },
  chrome: {
    runtime: {
      getURL: p => 'file:///' + p,
      onMessage: { addListener: fn => { messageHandler = fn; }, removeListener() {} },
      sendMessage: async msg => {
        sent.push(msg);
        if (msg.type === 'WB_STATUS') return { config: { autoProcess: true } };  // 引擎正常
        if (msg.type === 'WB_GET_RESULT') return { result: fixedResult };
        if (msg.type === 'WB_REFRESH') return { started: true, sig: 'new' };
        return {};
      }
    },
    storage: { local: { get: async d => ({ ...d, customSKUs: [], siteUrl: '' }), set: async () => {}, remove: async () => {} } },
    tabs: {
      query: async () => [{ id: 1, url: PRODUCT }],
      sendMessage: async () => ({}),
      get: async () => null,
      create: async o => { created.push(o); return { id: 9 }; },
      update: async () => {}
    },
    scripting: { executeScript: async () => [] }
  },
  fetch: async () => ({ json: async () => ({ items: [], count: 0, source: 'test' }) }),
  URL, Date, console, setTimeout, clearTimeout, setInterval, clearInterval, Promise,
  encodeURIComponent, String, Number, Object, Array, Set, Map, JSON, Math, RegExp, Error,
  SKUMatch: require(path.join(ROOT, 'edge-extension', 'lib', 'sku.js')),
  navigator: { clipboard: { writeText: async () => {} } },
  location: { href: 'chrome-extension://test/popup.html' }
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(P, 'utf8'), ctx, { filename: 'popup.js' });
await new Promise(r => setTimeout(r, 40));   // 等顶层 loadSet()+init() 的异步流程落地

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

ok('打开面板只读后台缓存，不触发任何重新扫描/比对', () => {
  assert.ok(sent.some(m => m.type === 'WB_GET_RESULT'), '未读取缓存');
  assert.equal(sent.filter(m => m.type === 'WB_REFRESH').length, 0, '打开面板就重跑了');
  assert.equal(created.length, 0, '打开面板就开了图库标签');
});
ok('状态栏如实显示「结果已固定 · 关闭重开不会重做」', () => {
  assert.match(el('status').textContent, /结果已固定/);
  assert.match(el('status').textContent, /关闭重开不会重做/);
});
ok('商品信息与两类图片分区渲染', () => {
  const html = el('product').innerHTML;
  assert.match(html, /商品多角度图（5 张）/);
  assert.match(html, /买家评论实拍图（1 张）/);
  assert.match(html, new RegExp(R.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
});
ok('图库匹配图成组固定：每组一行，左网页图右图库图一一对应', () => {
  const html = el('match-grid').innerHTML;
  const rows = html.split('<div class="match-row">').slice(1);
  assert.equal(rows.length, 2, '组数不对');
  assert.match(rows[0], /商品多角度图/);
  assert.match(rows[0], new RegExp(A('974063').replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
  assert.match(rows[0], /src="s0"/);
  assert.match(rows[1], /买家评论实拍图/);
  assert.match(rows[1], new RegExp(R.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
  assert.match(rows[1], /src="s5"/);
});
ok('乱序输入仍按 index 固定位置，图片不会张冠李戴', () => {
  vm.runInContext(`renderMatches([
    {index:5, query:'${R}', kind:'买家评论实拍图', title:'后组', src:'s5'},
    {index:0, query:'${A('974063')}', kind:'商品多角度图', title:'前组', src:'s0'}
  ])`, ctx);
  const rows = el('match-grid').innerHTML.split('<div class="match-row">').slice(1);
  assert.match(rows[0], /前组/, 'index 小的应在第一行');
  assert.match(rows[1], /后组/);
});

await vm.runInContext('refresh()', ctx);
ok('显式刷新请求已发出，且仅刷新时发出', () => {
  assert.equal(sent.filter(m => m.type === 'WB_REFRESH').length, 1);
  assert.match(el('status').textContent, /后台处理中/);
});
ok('多角度图 + 买家评论图一起送检（6 张，顺序固定）', () => {
  const url = vm.runInContext(`current = ${JSON.stringify(scan)}; galleryUrl()`, ctx);
  const imgs = new URL(url).searchParams.getAll('img');
  assert.equal(imgs.length, 6);
  assert.equal(imgs[0], A('974063'));
  assert.equal(imgs[5], R, '买家评论图排在最后');
  assert.equal(new URL(url).searchParams.get('autorun'), '1');
});
ok('重复 URL 去重 + 12 张上限', () => {
  const many = {
    images: Array.from({ length: 10 }, (_, i) => A(String(100000 + i))),
    reviewImages: [A('100000'), R, ...Array.from({ length: 8 }, (_, i) => A(String(200000 + i)))]
  };
  const url = vm.runInContext(`current = ${JSON.stringify(many)}; galleryUrl()`, ctx);
  const imgs = new URL(url).searchParams.getAll('img');
  assert.equal(imgs.length, 12);
  assert.equal(new Set(imgs).size, 12, '不能把重复 URL 送两次');
  assert.ok(imgs.includes(R));
});

await vm.runInContext(`current = ${JSON.stringify(scan)}; openOnlineTool()`, ctx);
ok('线上工具标签由用户点击才创建', () => {
  assert.equal(created.length, 1);
  assert.equal(created[0].active, true, '人工复核才切前台');
  assert.match(created[0].url, /autorun=1/);
  assert.doesNotMatch(created[0].url, /wbAuto/, '人工复核标签不应被后台观察器接管');
});
ok('UI 如实区分 SKU 判定与视觉疑似同款', () => {
  assert.match(HTML, /疑似同款.*仅供参考/);
  assert.match(HTML, /重复判定以上方 SKU 命中为准/);
  assert.match(HTML, /由后台自动扫描并固定结果/);
});
ok('后台广播 WB_RESULT_UPDATED 会更新本面板，无需用户再点', () => {
  assert.ok(messageHandler, '未注册广播监听');
  const updated = { ...fixedResult, state: 'done', matches: fixedResult.matches, runCount: 2 };
  messageHandler({ type: 'WB_RESULT_UPDATED', productUrl: PRODUCT, result: updated });
  assert.match(el('status').textContent, /第 2 次处理/);
});

console.log('ALL PASS', pass);
