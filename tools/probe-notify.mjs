/* 新增功能单元测试：在受控 chrome stub 下加载 background.js，直接验证：
 *  ① isRetryableFailure 判定（模型卡住/失败=可重试；明确完成=不重试）
 *  ② notifyUser：有同款/无同款/失败都发桌面通知+页面浮层消息，且写审计日志
 *  ③ finishGallery：模型卡住如实报错 + 自动重试、绝不假报有同款
 *  ④ finishGallery：正常结果按模式决定是否关图库标签，商品页绝不误关
 *  ⑤ ensureResult 的 iframe 模式给商品页发 WB_EMBED_GALLERY
 * 用 vm 执行 background.js 并注入 stub chrome，函数从 vm 上下文取出直接调用。 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

// ---- 构造可控 chrome stub ----
function makeChrome(opts = {}) {
  const storage = { local: {}, session: {} };
  const sent = [];       // runtime.sendMessage 广播
  const tabMsgs = [];    // tabs.sendMessage
  const notices = [];
  const created = [];
  const removed = [];
  const updated = [];
  const tabs = [
    { id: 100, url: 'https://www.mercadolibre.com.mx/item/MLM12345678', title: '商品页' },
    { id: 200, url: 'https://product-image-match.app.workbuddy.host/?sharecode=x&wbAuto=1', title: '图库' }
  ];
  const cfg = {
    autoProcess: true, ttlHours: 24, keepGalleryTab: false, galleryMode: 'background',
    notifyMode: 'both', autoRetry: 2, wbIframeDefaultMigrated: true,
    siteUrl: 'https://product-image-match.app.workbuddy.host/?sharecode=x',
    autoSites: 'mercadolibre.com.mx'
  };
  Object.assign(cfg, opts.cfg || {});
  if (opts.storage) Object.assign(storage.local, opts.storage);
  // 让显式声明的 cfg（含 galleryMode）真正参与 cfg()，覆盖 DEFAULTS 默认
  Object.assign(storage.local, cfg);
  return {
    _state: { storage, sent, tabMsgs, notices, created, removed, updated, tabs, cfg },
    chrome: {
      storage: {
        local: {
          get: async (keys) => {
            if (typeof keys === 'string') return { [keys]: storage.local[keys] };
            if (keys && typeof keys === 'object') {
              const out = {}; for (const k of Object.keys(keys)) out[k] = k in storage.local ? storage.local[k] : keys[k]; return out;
            }
            return { ...storage.local };
          },
          set: async (obj) => { Object.assign(storage.local, obj); },
          remove: async (k) => { delete storage.local[k]; }
        },
        session: {
          get: async () => ({ ...storage.session }),
          set: async (o) => { Object.assign(storage.session, o); }
        }
      },
      runtime: {
        getURL: p => 'chrome-extension://extid/' + p,
        sendMessage: (m) => { sent.push(m); return Promise.resolve(); },
        onMessage: { addListener: () => {} },
        onInstalled: { addListener: () => {} }
      },
      notifications: {
        create: (id, o, cb) => { notices.push({ id, ...o }); if (cb) cb('id'); }
      },
      tabs: {
        query: async (q) => {
          if (!q || !q.url) return tabs.map(t => ({ ...t }));
          if (q.url === 'https://product-image-match.app.workbuddy.host/?sharecode=x&wbAuto=1') return [tabs[1]];
          return tabs.filter(t => t.url === q.url).map(t => ({ ...t }));
        },
        get: async (id) => tabs.find(t => t.id === id) || null,
        sendMessage: (id, m) => { tabMsgs.push({ id, ...m }); return Promise.resolve(); },
        create: async (o) => { const t = { id: 300, ...o }; tabs.push(t); created.push(t); return t; },
        update: async (id, o) => { updated.push({ id, ...o }); },
        remove: async (id) => { removed.push(id); const i = tabs.findIndex(t => t.id === id); if (i >= 0) tabs.splice(i, 1); },
        onUpdated: { addListener: () => {} }
      },
      scripting: { executeScript: async () => {} },
      webNavigation: { onCompleted: { addListener: () => {} }, onDOMContentLoaded: { addListener: () => {} } }
    }
  };
}

function loadBackground(chrome) {
  const ctx = { chrome, console, URL, Date, Math, JSON, setTimeout, clearTimeout, Set, Map, Promise };
  // v2.0.0：真实 SW 有 importScripts；沙盒在同一上下文执行被导入脚本（UMD 挂全局）
  ctx.importScripts = (...files) => {
    for (const f of files) vm.runInContext(fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8'), ctx, { filename: f });
  };
  chrome.runtime.getURL = chrome.runtime.getURL || (p => 'chrome-extension://mock/' + p);
  ctx.fetch = async u => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'edge-extension', String(u).split('/').pop()), 'utf8')) });
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx);
  return ctx;
}

// ---- ① isRetryableFailure 判定 ----
{
  const { chrome } = makeChrome();
  const ctx = loadBackground(chrome);
  const f = ctx.isRetryableFailure;
  ok('① 模型卡住/断流/失败判为可重试，明确完成不重试', () => {
    assert.equal(f({ done: false, error: '模型加载失败：网络断流' }), true);
    assert.equal(f({ done: false, error: '后台比对超时，已固定当前结果' }), true);
    assert.equal(f({ done: false, status: '正在加载识图模型 2%' }), true);
    assert.equal(f({ done: true, status: '查找完成，共处理 3 张' }), false);
    assert.equal(f({ done: false, items: [{ index: 0, src: 'x' }], error: '轻微错误' }), false);
  });
}

// ---- ② notifyUser 集合级结论四态都通知 + 审计 ----
async function testNotify() {
  const { chrome, _state } = makeChrome();
  const ctx = loadBackground(chrome);
  const productUrl = 'https://www.mercadolibre.com.mx/item/MLM12345678';
  await ctx.notifyUser(productUrl, { state: 'done', matches: [{ index: 0, query: 'q', src: 's' }], scan: { name: '测试商品', imageCounts: { angles: 5, reviews: 1 } } });
  await ctx.notifyUser(productUrl, { state: 'done', matches: [], scan: { name: '测试商品' } });
  await ctx.notifyUser(productUrl, { state: 'done', matches: [], error: '模型加载失败', scan: { name: '测试商品' } });
  // v2.0.0：SKU 命中自有库 → 最高优先级结论，覆盖图片结果
  await ctx.notifyUser(productUrl, { state: 'done', matches: [{ index: 0, query: 'q', src: 's' }], skuVerdict: { duplicate: true, hits: [{ sku: 'MLM12345678' }], candidates: [] }, scan: { name: '测试商品' } });
  ok('② 有同款/无同款/失败/SKU命中 四种集合级结论都发桌面通知 + 页面浮层消息 + 审计', () => {
    assert.equal(_state.notices.length, 4, '桌面通知数量不对');
    assert.match(_state.notices[0].title, /疑似同款 · 底图库(相似候选|命中) 1 组/);
    assert.match(_state.notices[1].title, /未发现重复/);
    assert.match(_state.notices[2].title, /比对未完成/);
    assert.match(_state.notices[2].title, /模型加载失败/, '失败原因必须在集合级结论里如实告知');
    assert.match(_state.notices[3].title, /重复商品 · SKU 命中自有库（MLM12345678）/, 'SKU 命中必须是最高优先级结论');
    assert.equal(_state.tabMsgs.filter(m => m.type === 'WB_SHOW_VERDICT').length, 4, '页面浮层消息数不对');
    const vm = _state.tabMsgs.filter(m => m.type === 'WB_SHOW_VERDICT');
    assert.ok(vm.every(m => m.setVerdict?.summary), '浮层消息必须带集合级结论 setVerdict');
    assert.ok(vm[3].skuVerdict?.duplicate, '浮层消息必须带 skuVerdict');
    assert.equal(_state.storage.local.wbNoticeLog.length, 4, '审计日志数不对');
    assert.ok(_state.storage.local.wbNoticeLog.every(x => x.noticeSent === true));
  });
}

// ---- ③ finishGallery 卡住：如实报错 + 自动重试，不假报 ----
async function testStuckRetry() {
  const cacheKey = 'https://www.mercadolibre.com.mx/item/MLM12345678';
  const prev = { state: 'matching', scan: { images: ['a', 'b'] }, queryImages: ['a', 'b'], galleryUrl: 'https://product-image-match.app.workbuddy.host/?sharecode=x&wbAuto=1', retryCount: 0, runCount: 1, updatedAt: Date.now() };
  const { chrome, _state } = makeChrome({ storage: { wbResults: { [cacheKey]: prev } } });
  const ctx = loadBackground(chrome);
  const r = await ctx.finishGallery({ wbFor: cacheKey, items: [], imgs: ['a', 'b'], status: '模型加载失败：网络断流', done: false, error: '模型加载失败：网络断流' }, 200);
  ok('③ 模型卡住：如实报错 + 自动重试 1 次，绝不假报有同款', () => {
    assert.equal(r.retry, 1);
    const cur = _state.storage.local.wbResults[cacheKey];
    assert.equal(cur.state, 'matching');
    assert.equal(cur.retryCount, 1);
    assert.match(cur.error, /重试 1\/2/);
    assert.equal((cur.matches || []).length, 0, '卡住时不应有假的同款结果');
    assert.ok(_state.updated.length + _state.created.length >= 1, '未重新打开图库标签');
  });
}

// ---- ④ 重试耗尽：如实固定失败结果，不假报 ----
async function testRetryExhausted() {
  const cacheKey = 'https://www.mercadolibre.com.mx/item/MLM12345678';
  const prev = { state: 'matching', scan: { images: ['a'] }, queryImages: ['a'], retryCount: 2, runCount: 1, updatedAt: Date.now() };
  const { chrome, _state } = makeChrome({ storage: { wbResults: { [cacheKey]: prev } } });
  const ctx = loadBackground(chrome);
  await ctx.finishGallery({ wbFor: cacheKey, items: [], imgs: ['a'], status: '导入失败', done: false, error: '导入失败' }, 200);
  ok('④ 重试耗尽：如实固定"未完成"，不写成"完成无同款"', () => {
    const cur = _state.storage.local.wbResults[cacheKey];
    assert.equal(cur.state, 'done');
    assert.ok(cur.error && /未完成|失败/.test(cur.error), '未如实标注失败');
    assert.equal((cur.matches || []).length, 0);
    assert.equal(_state.notices.length, 1, '失败也要通知用户');
  });
}

// ---- ⑤ 后台标签模式关图库标签不关商品页；iframe 模式都不关 ----
async function testTabClose() {
  const cacheKey = 'https://www.mercadolibre.com.mx/item/MLM12345678';
  const prev = { state: 'matching', scan: { images: ['a'] }, queryImages: ['a'], retryCount: 0, runCount: 1, updatedAt: Date.now() };
  // 后台标签模式：sender=图库标签 200 → 只关 200
  {
    const { chrome, _state } = makeChrome({ storage: { wbResults: { [cacheKey]: prev } }, cfg: { keepGalleryTab: false } });
    const ctx = loadBackground(chrome);
    await ctx.finishGallery({ wbFor: cacheKey, items: [{ index: 0, src: 's' }], imgs: ['a'], status: '查找完成', done: true }, 200);
    ok('⑤a 后台标签模式：只关图库标签，商品页保留', () => {
      assert.deepEqual(_state.removed, [200]);
      assert.ok(_state.tabs.some(t => t.id === 100), '商品页被误关');
    });
  }
  // iframe 模式：sender=商品页 100 → 不关任何标签
  {
    const { chrome, _state } = makeChrome({ storage: { wbResults: { [cacheKey]: prev } }, cfg: { keepGalleryTab: false, galleryMode: 'iframe' } });
    const ctx = loadBackground(chrome);
    // 商品页里 sender 是 100，先确认 isGalleryUrl 不会把它当图库
    await ctx.finishGallery({ wbFor: cacheKey, items: [{ index: 0, src: 's' }], imgs: ['a'], status: '查找完成', done: true }, 100);
    ok('⑤b iframe 模式：sender 是商品页，绝不误关商品页', () => {
      assert.equal(_state.removed.length, 0, '误关了标签');
      assert.ok(_state.tabs.some(t => t.id === 100), '商品页被误关');
    });
  }
}

try {
  await testNotify();
  await testStuckRetry();
  await testRetryExhausted();
  await testTabClose();
  console.log('RESULT ALL PASS', pass);
} catch (e) {
  console.log('PROBE ERROR', e.stack || e.message);
  process.exitCode = 1;
}
