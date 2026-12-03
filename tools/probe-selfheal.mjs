/* 后台引擎自愈复测：验证「旧 SW → popup 探测失败 → 标记升级 + reload」与
 * 「新 SW 启动读到标记 → 补注入观察器 / 补扫商品页 / 删除标记不循环」。
 * 用法：node tools/probe-selfheal.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createRequire } from 'node:module';
const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const POPUP = fs.readFileSync(path.join(ROOT, 'edge-extension', 'popup.js'), 'utf8');
const BG = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

const PRODUCT = 'https://www.mercadolibre.com.mx/p/MLM4405140516';
const GALLERY = 'https://product-image-match.app.workbuddy.host/?sharecode=x&img=a&wbAuto=1';
const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
const scanData = {
  url: PRODUCT, name: '测试商品', price: '199',
  images: [A('974063'), A('825457')], reviewImages: [], compareImages: [A('974063'), A('825457')],
  imageCounts: { angles: 2, reviews: 0 }, specs: [], skuCandidates: [], scannedAt: new Date().toISOString()
};

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };
const settle = () => new Promise(r => setTimeout(r, 40));

/* ---------- 场景 1：旧 SW —— popup 探测失败，自动标记并 reload ---------- */
{
  const store = { customSKUs: [], siteUrl: '' };
  let reloaded = 0;
  const els = new Map();
  const el = id => {
    if (!els.has(id)) els.set(id, { id, innerHTML: '', textContent: '', disabled: false, style: {}, className: '', classList: { remove() {}, add() {} } });
    return els.get(id);
  };
  const sent = [];
  const ctx = {
    document: { getElementById: el },
    chrome: {
      runtime: {
        getURL: p => 'file:///' + p,
        onMessage: { addListener() {}, removeListener() {} },
        // 旧 SW：没有 WB_STATUS handler，发什么都是 "Receiving end does not exist."
        sendMessage: async msg => { sent.push(msg); throw new Error('Could not establish connection. Receiving end does not exist.'); },
        reload: () => { reloaded++; }
      },
      storage: { local: { get: async d => ({ ...d, ...store }), set: async o => Object.assign(store, o), remove: async k => { delete store[k]; } } },
      tabs: { query: async () => [{ id: 1, url: PRODUCT }], sendMessage: async () => ({}), get: async () => null, create: async () => ({ id: 9 }), update: async () => {} },
      scripting: { executeScript: async () => [] }
    },
    fetch: async () => ({ json: async () => ({ items: [], count: 0, source: 'test' }) }),
    URL, Date, console, setTimeout, clearTimeout, Promise, encodeURIComponent,
    String, Number, Object, Array, Set, Map, JSON, Math, RegExp, Error,
    SKUMatch: require(path.join(ROOT, 'edge-extension', 'lib', 'sku.js')),
    navigator: { clipboard: { writeText: async () => {} } },
    location: { href: 'chrome-extension://test/popup.html' }
  };
  vm.createContext(ctx);
  vm.runInContext(POPUP, ctx, { filename: 'popup.js' });
  await settle();
  ok('旧 SW：popup 发出 WB_STATUS 探测（2 次重试）', () => {
    assert.equal(sent.filter(m => m.type === 'WB_STATUS').length, 2);
  });
  ok('旧 SW：不再抛英文报错，改显示中文「后台引擎版本过旧，正在自动升级」', () => {
    assert.match(el('status').textContent, /后台引擎版本过旧/);
    assert.match(el('status').textContent, /自动升级/);
    assert.doesNotMatch(el('status').textContent, /Receiving end does not exist/);
  });
  ok('旧 SW：写入升级标记，供新 SW 启动后补扫', () => {
    assert.ok(store.wbPendingUpgrade, '未写升级标记');
    assert.ok(store.wbPendingUpgrade.at > 0);
    assert.equal(store.wbPendingUpgrade.url, PRODUCT);
  });
  await new Promise(r => setTimeout(r, 1100));   // 等 selfHeal 的 1s 后 reload
  ok('旧 SW：自动调用 chrome.runtime.reload()，无需用户去 edge://extensions 手点', () => {
    assert.equal(reloaded, 1);
  });
  ok('旧 SW：不把旧 SW 的失败误报成「处理失败/尚未扫描」', () => {
    assert.doesNotMatch(el('status').textContent, /处理失败/);
  });
}

/* ---------- 场景 2：新 SW 启动，读到升级标记 → 补扫 ---------- */
{
  const store = { wbPendingUpgrade: { at: Date.now(), url: PRODUCT } };
  const session = {};
  const created = [], removed = [], injected = [];
  let messageHandler = null, tabUpdatedHandler = null, nextTabId = 100;
  const tabs = new Map([[1, { id: 1, url: PRODUCT }], [2, { id: 2, url: GALLERY }]]);
  const getLocal = k => {
    if (typeof k === 'string') return { [k]: store[k] };
    if (k && typeof k === 'object' && !Array.isArray(k)) { const o = { ...k }; for (const key of Object.keys(k)) if (key in store) o[key] = store[key]; return o; }
    return { ...store };
  };
  const chromeMock = {
    storage: {
      local: { get: async k => getLocal(k), set: async o => Object.assign(store, o), remove: async k => { delete store[k]; } },
      session: { get: async () => ({ galleryTabId: session.galleryTabId }), set: async o => Object.assign(session, o) }
    },
    runtime: {
      onMessage: { addListener: fn => { messageHandler = fn; } },
      onInstalled: { addListener() {} },
      sendMessage: () => undefined
    },
    tabs: {
      onUpdated: { addListener: fn => { tabUpdatedHandler = fn; } },
      query: async () => [...tabs.values()],
      get: async id => tabs.get(id) || Promise.reject(new Error('no tab')),
      create: async o => { const t = { id: ++nextTabId, url: o.url, active: o.active }; tabs.set(t.id, t); created.push(t); return t; },
      update: async (id, o) => { const t = tabs.get(id); if (t) Object.assign(t, o); return t; },
      remove: async id => { removed.push(id); tabs.delete(id); },
      sendMessage: async () => ({ ok: true, data: { ...scanData, images: [...scanData.images], reviewImages: [...scanData.reviewImages] } })
    },
    scripting: { executeScript: async o => { injected.push(o.files?.[0] || 'func'); return [{ result: {} }]; } }
  };
  const ctx = { chrome: chromeMock, URL, Date, console, setTimeout, clearTimeout, setInterval, clearInterval, Promise, JSON, Math, String, Number, Object, Array, Set, Map, Error, RegExp };
  // v2.0.0：真实 SW 有 importScripts；沙盒在同一上下文执行被导入脚本（UMD 挂全局）
  ctx.importScripts = (...files) => {
    for (const f of files) vm.runInContext(fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8'), ctx, { filename: f });
  };
  chromeMock.runtime.getURL = p => 'file:///' + p;
  ctx.fetch = async u => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'edge-extension', String(u).split('/').pop()), 'utf8')) });
  vm.createContext(ctx);
  vm.runInContext(BG, ctx, { filename: 'background.js' });   // 启动即执行 finishPendingUpgrade()
  await settle();
  ok('新 SW：给已打开的图库标签补注入观察器（防止升级期间漏掉配对回传）', () => {
    assert.ok(injected.includes('gallery-observer.js'), '未补注入观察器');
  });
  ok('新 SW：把已打开的商品页补扫并固定结果', () => {
    const r = (store.wbResults || {})[PRODUCT];
    assert.ok(r, '补扫结果未落盘');
    assert.equal(r.state, 'matching');
    assert.equal(r.runCount, 1);
    assert.equal(r.queryImages.length, 2);
  });
  ok('新 SW：升级标记处理后删除，不会无限循环补扫', () => {
    assert.equal(store.wbPendingUpgrade, undefined, '标记未删除');
  });
  const before = (store.wbResults || {})[PRODUCT].runCount;
  vm.runInContext('finishPendingUpgrade()', ctx);   // 再跑一次
  await settle();
  ok('新 SW：重复调用 finishPendingUpgrade 不再补扫（幂等）', () => {
    assert.equal((store.wbResults || {})[PRODUCT].runCount, before);
  });
}

console.log('ALL PASS', pass);
