/* v2.1.0 探针：本机 ML 同款识别服务（127.0.0.1:8799）两级去重并入后台引擎
 * 验证：
 *  ① /api/check 请求 payload 正确（itemId/title/repImage/pageType），sameVerdict 落盘
 *  ② stage1.duplicate=true（SKU 已收录）→ 不等图片比对立即通知「重复商品 · 本机库已收录」
 *  ③ 服务未连 → 降级可用（available=false），不阻塞内置库/线上底图库，结论注明未连
 *  ④ stage2.duplicate=true（dHash 命中、线上 0 组）→ 集合级结论「疑似同一产品 · 本机底图命中」
 *  ⑤ WB_SAME_SAVE / WB_SAME_DIFF 消息代理转发本机服务（浮窗收录/否决按钮的通路）
 * 用法：node tools/probe-same-merge.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

const PRODUCT = 'https://www.mercadolibre.com.mx/p/MLM0000000001';
const REP = 'https://http2.mlstatic.com/D_NQ_NP_974063-MLM1_012026-O.webp';
const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };
const settle = () => new Promise(r => setTimeout(r, 60));

/* sameServerMock: { stage1, stage2, down } 控制 /api/check 返回；sameCalls 记录请求 */
function makeEnv({ scanSKUs = [], sameServerMock = null } = {}) {
  const store = { galleryMode: 'background', wbIframeDefaultMigrated: true };
  const session = {};
  const created = [], removed = [], injected = [], tabMsgs = [], sameCalls = [];
  let messageHandler = null, tabUpdatedHandler = null, nextTabId = 100;
  const tabs = new Map();
  const scanData = {
    url: PRODUCT, name: '本机服务探针商品', price: '199',
    itemId: 'MLM0000000001', pageType: 'catalog',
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
        if (msg?.type === 'WB_SCAN_PAGE_V2') return { ok: true, data: { ...scanData, images: [...scanData.images], skuCandidates: scanData.skuCandidates.map(c => ({ ...c })) } };
        return { ok: true };
      }
    },
    scripting: { executeScript: async o => { injected.push(o.files?.[0] || 'func'); return [{ result: {} }]; } }
  };
  const ctx = { chrome: chromeMock, URL, Date, console, setTimeout, clearTimeout, setInterval, clearInterval, Promise, JSON, Math, String, Number, Object, Array, Set, Map, Error, RegExp };
  ctx.importScripts = (...files) => {
    for (const f of files) vm.runInContext(fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8'), ctx, { filename: f });
  };
  ctx.fetch = async (u, opt) => {
    const url = String(u);
    if (url.startsWith('http://127.0.0.1:8799')) {
      sameCalls.push({ url, body: opt?.body ? JSON.parse(opt.body) : null });
      if (!sameServerMock || sameServerMock.down) throw new Error('fetch failed');
      return { ok: true, json: async () => sameServerMock };
    }
    return { ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'edge-extension', url.split('/').pop()), 'utf8')) };
  };
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx, { filename: 'background.js' });
  return {
    ctx, store, created, removed, injected, tabMsgs, sameCalls, scanData,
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

// ---- ① /api/check payload 正确 + sameVerdict 落盘 ----
{
  const env = makeEnv({ sameServerMock: { stage1: { duplicate: false }, stage2: { duplicate: false } } });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  ok('① /api/check 请求 payload 正确，sameVerdict 落盘 available=true', () => {
    const call = env.sameCalls.find(c => c.url.endsWith('/api/check') && c.body);
    assert.ok(call, '未调用本机服务 /api/check');
    assert.equal(call.body.itemId, 'MLM0000000001');
    assert.equal(call.body.title, '本机服务探针商品');
    assert.equal(call.body.repImage, REP);
    assert.equal(call.body.pageType, 'catalog');
    const r = env.store.wbResults?.[PRODUCT];
    assert.equal(r.sameVerdict?.available, true, 'sameVerdict 未落盘');
    assert.equal(r.sameVerdict?.stage1?.duplicate, false);
  });
}

// ---- ② 本机已收录（stage1.duplicate=true）→ 立即通知 ----
{
  const env = makeEnv({ sameServerMock: { stage1: { duplicate: true, itemId: 'MLM0000000001' }, stage2: { duplicate: false } } });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  ok('② 本机已收录 → 不等图片比对立即通知「重复商品 · 本机库已收录」，且跳过线上模型比对', () => {
    const r = env.store.wbResults?.[PRODUCT];
    // v2.1.1：命中即终局——不再等 45 秒线上模型，state 直接 done、不建图库标签
    assert.equal(r.state, 'done', 'SKU/本机库命中应直接出结论，不再 matching');
    assert.match(r.galleryStatus || '', /跳过线上比对/);
    assert.equal(env.created.length, 0, '命中时不得开图库标签/iframe');
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.ok(n.length >= 1, '未立即通知');
    assert.match(n[0].title, /重复商品 · 本机库已收录（MLM0000000001）/);
    assert.equal(n[0].title.includes('疑似同款'), false, '本机 SKU 命中不得降级成疑似');
  });
}

// ---- ③ 服务未连 → 降级可用，不阻塞 ----
{
  const env = makeEnv({ sameServerMock: { down: true } });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  const tab = env.created[0];
  await env.handleMessage(
    { type: 'WB_GALLERY_RESULT', wbFor: PRODUCT, imgs: env.scanData.images, items: [], status: '查找完成', done: true },
    { tab: { id: tab.id } }
  );
  await settle();
  ok('③ 本机服务未连 → sameVerdict.available=false，流程照常给集合级结论并注明未连', () => {
    const r = env.store.wbResults?.[PRODUCT];
    assert.equal(r.sameVerdict?.available, false);
    assert.equal(r.state, 'done');
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.match(n.at(-1).title, /未发现重复/);
    assert.match(n.at(-1).title, /本机服务未连/);
  });
}

// ---- ④ dHash 命中（stage2.duplicate=true）→ 疑似同一产品，命中即终局不再开图库 ----
{
  const env = makeEnv({ sameServerMock: { stage1: { duplicate: false }, stage2: { duplicate: true, matched: { itemId: 'MLM1300484132', distance: 6 } } } });
  env.addProductTab();
  await env.onComplete();
  await settle(); await settle();
  ok('④ 编号不同但主图 dHash 命中 → 集合级结论「疑似同一产品 · 本机底图命中」含距离，且不再等线上模型', () => {
    const r = env.store.wbResults?.[PRODUCT];
    assert.equal(r.state, 'done', 'dHash 命中即终局，不再 matching');
    assert.match(r.galleryStatus || '', /跳过线上比对/);
    assert.equal(env.created.length, 0, '命中时不得开图库标签/iframe');
    const n = env.tabMsgs.filter(m => m.type === 'DESKTOP');
    assert.ok(n.length >= 1, '最终通知缺失');
    assert.match(n.at(-1).title, /疑似同一产品 · 本机底图命中（MLM1300484132） 距离 6\/64/);
  });
}

// ---- ⑤ 浮窗按钮通路：WB_SAME_SAVE / WB_SAME_DIFF 代理转发 ----
{
  const env = makeEnv({ sameServerMock: { ok: true, itemId: 'MLM0000000001' } });
  const saved = await env.handleMessage({ type: 'WB_SAME_SAVE', payload: { itemId: 'MLM0000000001', title: 'x' } }, {});
  ok('⑤a WB_SAME_SAVE 经后台代理转发本机服务并回传结果', () => {
    assert.equal(saved.ok, true);
    assert.equal(saved.data.itemId, 'MLM0000000001');
    assert.ok(env.sameCalls.some(c => c.url.endsWith('/api/item')), '未转发到 /api/item');
  });
  const diffed = await env.handleMessage({ type: 'WB_SAME_DIFF', payload: { itemId: 'MLM0000000001', image: REP } }, {});
  ok('⑤b WB_SAME_DIFF（不是同一款负样本）经后台代理转发', () => {
    assert.equal(diffed.ok, true);
    assert.ok(env.sameCalls.some(c => c.url.endsWith('/api/mark-diff')), '未转发到 /api/mark-diff');
  });
  let down;
  try { down = await makeEnv({ sameServerMock: { down: true } }).handleMessage({ type: 'WB_SAME_SAVE', payload: {} }, {}); }
  catch (e) { down = { ok: false, error: e.message }; }
  ok('⑤c 服务未连时代理如实报错（不假报收录成功）', () => {
    assert.equal(down.ok, false);
    assert.match(down.error, /fetch failed|HTTP/);
  });
}

console.log('RESULT ALL PASS', pass);
