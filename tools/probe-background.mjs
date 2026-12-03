/* 后台引擎逻辑复测（vm 模拟 chrome API，不依赖浏览器）
 * 验证：自动触发、幂等不重跑、图片变化/过期才重跑、图库 URL 参数、
 *       查询图↔候选图显式配对与后台筛选、结果固定落盘、完成后关闭图库标签。
 * 用法：node tools/probe-background.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

const PRODUCT = 'https://www.mercadolibre.com.mx/p/MLM4405140516';
const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
const R = 'https://http2.mlstatic.com/D_NQ_NP_2X_832005-MLA1_102026-O.webp';
const scanData = {
  url: PRODUCT, name: '测试商品', price: '199',
  images: [A('974063'), A('825457'), A('643576'), A('840083'), A('868518')],
  reviewImages: [R],
  compareImages: [A('974063'), A('825457'), A('643576'), A('840083'), A('868518'), R],
  imageCounts: { angles: 5, reviews: 1 }, specs: [], skuCandidates: [],
  scannedAt: new Date().toISOString()
};

// 本探针专门测「后台标签分支」：显式声明 background + 迁移已完成，避免启动迁移覆盖为 iframe
const store = { galleryMode: 'background', wbIframeDefaultMigrated: true };        // chrome.storage.local
const session = {};      // chrome.storage.session
const created = [];      // 创建的标签
const removed = [];      // 关闭的标签
const injected = [];     // 注入的脚本
let scanCalls = 0;
let messageHandler = null, tabUpdatedHandler = null;
let nextTabId = 100;
const tabs = new Map();

const getLocal = keys => {
  if (typeof keys === 'string') return { [keys]: store[keys] };
  if (Array.isArray(keys)) { const o = {}; for (const k of keys) o[k] = store[k]; return o; }
  if (keys && typeof keys === 'object') { const o = { ...keys }; for (const k of Object.keys(keys)) if (k in store) o[k] = store[k]; return o; }
  return { ...store };
};
const chromeMock = {
  storage: {
    local: { get: async k => getLocal(k), set: async o => Object.assign(store, o), remove: async k => { delete store[k]; } },
    session: { get: async () => ({ galleryTabId: session.galleryTabId }), set: async o => Object.assign(session, o) }
  },
  runtime: {
    onMessage: { addListener: fn => { messageHandler = fn; } },
    onInstalled: { addListener: () => {} },
    sendMessage: () => undefined
  },
  tabs: {
    onUpdated: { addListener: fn => { tabUpdatedHandler = fn; } },
    query: async () => [{ id: 1, url: PRODUCT }],
    get: async id => tabs.get(id) || Promise.reject(new Error('no tab')),
    create: async o => { const t = { id: ++nextTabId, url: o.url, active: o.active }; tabs.set(t.id, t); created.push(t); return t; },
    update: async (id, o) => { const t = tabs.get(id); if (t) Object.assign(t, o); return t; },
    remove: async id => { removed.push(id); tabs.delete(id); },
    sendMessage: async () => ({ ok: true, data: { ...scanData, images: [...scanData.images], reviewImages: [...scanData.reviewImages] } })
  },
  scripting: { executeScript: async o => { injected.push(...(o.files || [o.files?.[0] || 'func'])); scanCalls++; return [{ result: {} }]; } }
};
const ctx = { chrome: chromeMock, URL, Date, console, setTimeout, clearTimeout, setInterval, clearInterval, Promise, JSON, Math, String, Number, Object, Array, Set, Map, Error, RegExp };
// v2.0.0：background.js 顶部 importScripts('lib/sku.js') —— 沙盒按真实 SW 语义实现：
// 在同一上下文里执行被导入脚本，UMD 会把 SKUMatch 挂到沙盒全局。
ctx.importScripts = (...files) => {
  for (const f of files) {
    const src = fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8');
    vm.runInContext(src, ctx, { filename: f });
  }
};
// skuIndex() 通过 fetch+getURL 读内置 sku-set.json；沙盒直接读本地真实文件
chromeMock.runtime.getURL = p => 'chrome-extension://mock/' + p;
ctx.fetch = async u => ({
  ok: true,
  json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'edge-extension', String(u).split('/').pop()), 'utf8'))
});
vm.createContext(ctx);
vm.runInContext(SRC, ctx, { filename: 'background.js' });

const call = (msg, sender = {}) => new Promise((resolve, reject) => {
  try {
    const r = messageHandler(msg, sender, v => (v?.error ? reject(new Error(v.error)) : resolve(v)));
    if (r !== true) reject(new Error('handler 未保持异步通道'));
  } catch (e) { reject(e); }
});
const onComplete = (url = PRODUCT) => tabUpdatedHandler(1, { status: 'complete' }, { id: 1, url });
const cache = () => store.wbResults || {};
const settle = () => new Promise(r => setTimeout(r, 50));

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

ok('后台监听已注册，商品页加载完成事件被接管', () => {
  assert.ok(tabUpdatedHandler, 'tabs.onUpdated 未注册');
  onComplete();
});
await settle();
ok('自动注入 content.js 扫描，结果落盘且状态为 matching', () => {
  assert.ok(injected.includes('content.js'), '未注入 content.js');
  const r = cache()[PRODUCT];
  assert.ok(r, '缓存为空');
  assert.equal(r.state, 'matching');
  assert.equal(r.runCount, 1);
  assert.equal(r.queryImages.length, 6);
  assert.deepEqual([...r.scan.images], [...scanData.images]);   // 展开成宿主数组，避免跨 realm 原型误判
});
ok('图库标签 URL 参数正确：6 张图 + autorun + wbAuto + wbFor + wbSig', () => {
  const t = created[0];
  assert.ok(t, '未创建图库标签');
  assert.equal(t.active, false, '后台标签不得抢前台焦点');
  const u = new URL(t.url);
  assert.equal(u.searchParams.getAll('img').length, 6);
  assert.equal(u.searchParams.get('img'), A('974063'));
  assert.equal(u.searchParams.getAll('img').at(-1), R, '评论图排最后');
  assert.equal(u.searchParams.get('autorun'), '1');
  assert.equal(u.searchParams.get('wbAuto'), '1');
  assert.equal(u.searchParams.get('wbFor'), PRODUCT);
  assert.match(u.searchParams.get('wbSig'), /^\d+$/);
  assert.equal(u.searchParams.get('wbSig'), cache()[PRODUCT].sig);
});

const beforeIdem = { scans: scanCalls, tabs: created.length, runs: cache()[PRODUCT].runCount };
onComplete();   // 同页同图再次加载
await settle();
ok('幂等：同页同图不重新扫描、不重新开标签、runCount 不变', () => {
  assert.equal(cache()[PRODUCT].runCount, beforeIdem.runs);
  assert.equal(scanCalls, beforeIdem.scans, '重复执行了扫描');
  assert.equal(created.length, beforeIdem.tabs, '重复打开了图库标签');
});

tabUpdatedHandler(created[0].id, { status: 'complete' }, { id: created[0].id, url: created[0].url });
await settle();
ok('图库标签就绪 → 注入观察器（标签内常驻，不受 SW 30s 回收影响）', () => {
  assert.ok(injected.includes('gallery-observer.js'));
});

const paired = await call({
  type: 'WB_GALLERY_RESULT', wbFor: PRODUCT, imgs: cache()[PRODUCT].queryImages,
  items: [
    { index: 0, title: '候选A', sub: '组1', src: 's0' },
    { index: 5, title: '候选B', sub: '组6', src: 's5' },
    { index: 3, title: '候选C', sub: '', src: '' },     // 空候选 → 后台筛掉
    { index: 9, title: '越界', sub: '', src: 's9' }      // 无对应查询图 → 筛掉
  ],
  status: '查找完成，共处理 6 张图片。', done: true, error: ''
}, { tab: { id: created[0].id } });
ok('配对结果：只保留有效组，查询图与候选图一一对应', () => {
  assert.equal(paired.matches, 2);
  const m = cache()[PRODUCT].matches;
  assert.equal(m.length, 2);
  assert.equal(m[0].index, 0);
  assert.equal(m[0].query, A('974063'));
  assert.equal(m[0].kind, '商品多角度图');
  assert.equal(m[0].src, 's0');
  assert.equal(m[1].index, 5);
  assert.equal(m[1].query, R);
  assert.equal(m[1].kind, '买家评论实拍图');
  assert.equal(m[1].src, 's5');
});
ok('完成后状态固定为 done，且默认关闭图库标签不打扰', () => {
  assert.equal(cache()[PRODUCT].state, 'done');
  assert.equal(cache()[PRODUCT].galleryDone, true);
  assert.ok(removed.includes(created[0].id));
});

const got = await call({ type: 'WB_GET_RESULT', productUrl: PRODUCT });
ok('WB_GET_RESULT 直接返回固定结果（popup 打开即渲染）', () => {
  assert.equal(got.result.state, 'done');
  assert.equal(got.result.matches.length, 2);
  assert.equal(got.result.runCount, 1);
});

const sigBefore = cache()[PRODUCT].sig;
const changed = { ...scanData, images: [...scanData.images, A('999999')] };
chromeMock.tabs.sendMessage = async () => ({ ok: true, data: changed });
await call({ type: 'WB_REFRESH', productUrl: PRODUCT });
ok('图片集合变化 → 显式刷新触发新一次处理，签名随之改变', () => {
  assert.equal(cache()[PRODUCT].runCount, 2);
  assert.notEqual(cache()[PRODUCT].sig, sigBefore, '签名未随图集更新');
  assert.equal(cache()[PRODUCT].state, 'matching');
});

chromeMock.tabs.sendMessage = async () => ({ ok: true, data: scanData });
await call({ type: 'WB_REFRESH', productUrl: PRODUCT });
await call({ type: 'WB_GALLERY_RESULT', wbFor: PRODUCT, imgs: [], items: [], status: '查找完成', done: true, error: '' }, { tab: { id: 999 } });
const beforeStale = cache()[PRODUCT].runCount;
store.wbResults[PRODUCT] = { ...cache()[PRODUCT], updatedAt: Date.now() - 30 * 24 * 3600e3 };
onComplete();
await settle();
ok('结果过期 → 自动重新处理（幂等只在有效期内成立）', () => {
  assert.ok(cache()[PRODUCT].runCount > beforeStale, '过期未触发重跑');
});

store.autoProcess = false;
const beforeOff = cache()[PRODUCT].runCount;
onComplete();
await settle();
ok('关闭自动处理后，页面加载不再自动处理', () => {
  assert.equal(cache()[PRODUCT].runCount, beforeOff);
});

console.log('ALL PASS', pass);
