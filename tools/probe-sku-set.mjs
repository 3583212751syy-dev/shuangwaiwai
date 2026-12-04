/* v2.0.0 总版本核心探针：SKU 判重并入后台自动流程 + 集合级判定
 * 验证：
 *  ① 扫描完成即算 skuVerdict 并落盘（命中内置 MLM 条目）→ v2.1.1 命中即终局：state done、跳过线上比对
 *  ② SKU 命中 → 不等模型加载（约 45 秒）立即先通知一次，结论为「重复商品 · SKU 命中自有库」
 *  ③ 未命中 → skuVerdict.duplicate=false，识别到的候选保留在结论里
 *  ④ 图片比对完成（finishGallery）→ 最终通知为集合级总结论（SKU 命中覆盖图片命中）
 * 用法：node tools/probe-sku-set.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

const PRODUCT = 'https://www.mercadolibre.com.mx/p/MLM1300484132';   // 内置库第 1577 行的真实条目
const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };
const settle = () => new Promise(r => setTimeout(r, 60));

function makeEnv({ scanSKUs = [], storage = {}, galleryMode = 'background' } = {}) {
  const store = { galleryMode, wbIframeDefaultMigrated: true, ...storage };
  const session = {};
  const created = [], removed = [], injected = [], tabMsgs = [];
  let messageHandler = null, tabUpdatedHandler = null, nextTabId = 100;
  const tabs = new Map();
  const scanData = {
    url: PRODUCT, name: '内置库真实条目商品', price: '199',
    images: [A('974063'), A('825457'), A('643576')],
    reviewImages: [], compareImages: [A('974063'), A('825457'), A('643576')],
    imageCounts: { angles: 3, reviews: 0 }, specs: [],
    skuCandidates: scanSKUs.map(s => ({ sku: s, evidence: s, where: 'URL' })),
    scannedAt: new Date().toISOString()
  };
  const chromeMock = {
    storage: {
      local: {
        get: async k => (typeof k === 'string' ? { [k]: store[k] } : Array.isArray(k) ? Object.fromEntries(k.map(x => [x, store[x]])) : (typeof k === 'object' ? { ...k, ...Object.fromEntries(Object.keys(k).filter(x => x in store).map(x => [x, store[x]])) } : { ...store })),
        set: async o => Object.assign(store, o), remove: async k => { delete store[k]; }
      },
      session: { get: async () => ({ galleryTabId: session.galleryTabId }), set: async o => Object.assign(session, o) }
    },
    runtime: {
      onMessage: { addListener: fn => { messageHandler = fn; } },
      onInstalled: { addListener: () => {} },
      sendMessage: () => undefined,
      getURL: p => 'chrome-extension://mock/' + p
    },
    notifications: { create: (id, opt) => { tabMsgs.push({ type: 'DESKTOP', title: opt.title, message: opt.message }); } },
    tabs: {
      onUpdated: { addListener: fn => { tabUpdatedHandler = fn; } },
      query: async () => [...tabs.values()],
      get: async id => tabs.get(id) || Promise.reject(new Error('no tab')),
      create: async o => { const t = { id: ++nextTabId, url: o.url, active: o.active }; tabs.set(t.id, t); created.push(t); return t; },
      update: async (id, o) => { const t = tabs.get(id); if (t) Object.assign(t, o); return t; },
      remove: async id => { removed.push(id); tabs.delete(id); },
      sendMessage: async (id, msg) => {
        if (msg?.type === 'WB_SHOW_VERDICT') tabMsgs.push(msg);
        if (msg?.type === 'WB_SCAN_PAGE_V2') return { ok: true, data: { ...scanData, images: [...scanData.images], reviewImages: [...scanData.reviewImages], skuCandidates: scanData.skuCandidates.map(c => ({ ...c })) } };
        return { ok: true };
      }
    },
    scripting: { executeScript: async o => { injected.push(o.files?.[0] || 'func'); return [{ result: {} }]; } }
  };
  const ctx = { chrome: chromeMock, URL, Date, console, setTimeout, clearTimeout, setInterval, clearInterval, Promise, JSON, Math, String, Number, Object, Array, Set, Map, Error, RegExp };
  ctx.importScripts = (...files) => {
    for (const f of files) vm.runInContext(fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8'), ctx, { filename: f });
  };
  ctx.fetch = async u => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'edge-extension', String(u).split('/').pop()), 'utf8')) });
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx, { filename: 'background.js' });
  return {
    ctx, store, created, removed, injected, tabMsgs, scanData,
    onComplete: (url = PRODUCT) => tabUpdatedHandler(1, { status: 'complete' }, { id: 1, url }),
    addProductTab: (url = PRODUCT) => tabs.set(1, { id: 1, url }),
    handleMessage: (msg, sender) => new Promise((resolve, reject) => {
      try {
        const r = messageHandler(msg, sender, v => (v?.error ? reject(new Error(v.error)) : resolve(v)));
        if (r !== true) reject(new Error('handler 未保持异步通道'));
      } catch (e) { reject(e); }
    })
  };
}

// ---- ① SKU 命中内置库：扫描完成即落盘 skuVerdict，且立即先通知 ----
{
  const env = makeEnv({ scanSKUs: ['MLM1300484132'] });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  ok('① 扫描完成即算 SKU 判重并落盘（命中内置 MLM1300484132）', () => {
    const r = env.store.wbResults?.[PRODUCT];
    assert.ok(r, '结果未落盘');
    assert.equal(r.skuVerdict?.duplicate, true, '内置库真实条目未命中');
    assert.match(r.skuVerdict?.hits?.[0]?.item?.sources?.[0]?.sheet || '', /产品排重/, '命中依据应可追溯到源表');
    // v2.1.1：命中即终局，直接 done 并跳过线上比对（不再有第二次通知）
    assert.equal(r.state, 'done', 'SKU 命中应直接出结论，不再 matching');
    assert.match(r.galleryStatus || '', /跳过(线上|图片)比对/);
  });
  ok('② SKU 命中 → 不等图片比对立即先通知，结论为重复商品', () => {
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.ok(n.length >= 1, '未立即通知');
    assert.match(n[0].title, /重复商品 · SKU 命中自有库（MLM1300484132）/);
    const v = env.tabMsgs.filter(m => m.type === 'WB_SHOW_VERDICT');
    assert.ok(v.length >= 1 && v[0].setVerdict?.level === 'dup', '浮层消息应带集合级 dup 结论');
  });
}

// ---- ③ SKU 未命中：duplicate=false，候选保留 ----
{
  const env = makeEnv({ scanSKUs: ['MLM9999999999', 'ZLP-A1836A'] });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  ok('③ SKU 未命中 → duplicate=false，识别到的候选完整保留', () => {
    const r = env.store.wbResults?.[PRODUCT];
    assert.equal(r.skuVerdict?.duplicate, false);
    assert.equal(r.skuVerdict?.candidates?.length, 2, '候选应保留供浮层展示');
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.equal(n.length, 0, '未命中时不应提前通知（等图片比对完成后给集合级结论）');
  });
}

// ---- ④ v2.1.1：SKU 命中即终局——不开图库，迟到的图库回包也不能改写结论 ----
{
  const env = makeEnv({ scanSKUs: ['MLM1300484132'] });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  const desktopBefore = env.tabMsgs.filter(m => m.type === 'DESKTOP').length;
  // 模拟迟到的图库回包（正常流程此时根本不会有图库）
  await env.handleMessage(
    { type: 'WB_GALLERY_RESULT', wbFor: PRODUCT, imgs: env.scanData.images, items: [{ index: 0, title: '图库候选', src: 'https://x/y.webp' }], status: '查找完成', done: true },
    { tab: { id: 999 } }
  );
  await settle();
  ok('④ SKU 命中终局：不开图库，迟到回包不改写集合级结论（排重以本插件为准）', () => {
    const r = env.store.wbResults?.[PRODUCT];
    assert.equal(r.state, 'done');
    assert.equal((r.matches || []).length, 0, '迟到回包不得写入 matches');
    assert.match(r.galleryStatus || '', /跳过(线上|图片)比对/);
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.equal(n.length, desktopBefore, '终局后不得再有第二条通知');
    const v = env.tabMsgs.filter(m => m.type === 'WB_SHOW_VERDICT').at(-1);
    assert.ok(v.setVerdict?.level === 'dup' && v.skuVerdict?.duplicate, '最终浮层消息带 skuVerdict + dup 结论');
  });
}

// ---- ⑤ 只有图片命中（SKU 未识别）→ 集合级结论为疑似同款 ----
{
  const env = makeEnv({ scanSKUs: [] });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  const tab = env.created[0];
  await env.handleMessage(
    { type: 'WB_GALLERY_RESULT', wbFor: PRODUCT, imgs: env.scanData.images, items: [{ index: 1, title: '图库候选', src: 'https://x/y.webp' }], status: '查找完成', done: true },
    { tab: { id: tab.id } }
  );
  await settle();
  ok('⑤ 仅图片命中（页面没识别到 SKU）→ 结论不硬说"SKU 未命中"', () => {
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.match(n.at(-1).title, /疑似同款 · 底图库(相似候选|命中) 1 组/);
    assert.doesNotMatch(n.at(-1).title, /SKU 未命中/, '页面没识别到 SKU 时不应声称 SKU 未命中');
  });
}

console.log('RESULT ALL PASS', pass);
