/* v2.2.0 回归：codex 2026-12-04 审查 9 项问题修复验收
 * 用法：node tools/probe-v220-codex.mjs
 * 覆盖：介绍图送检 / 四态判定 / 候选不伪装同款 / dHash 不终局 / runId 回包校验 /
 *       SKU 不等待本机服务 / 列表页门卫 / 完整字节 SHA / content 重复注入幂等 /
 *       人工否决契约 / SPA 切换监听 / 分批守恒。 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { webcrypto } from 'node:crypto';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const BG = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');
const CT = fs.readFileSync(path.join(ROOT, 'edge-extension', 'content.js'), 'utf8');
const OB = fs.readFileSync(path.join(ROOT, 'edge-extension', 'gallery-observer.js'), 'utf8');
const PREFIX = BG.slice(0, BG.indexOf('chrome.runtime.onMessage.addListener'));
let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

function env() {
  const store = {}, notices = [];
  const ctx = {
    URL, Date, console, setTimeout, clearTimeout, Promise, JSON, Math, String, Number, Object, Array, Set, Map, Error, RegExp,
    crypto: webcrypto, AbortController,
    importScripts() {},
    fetch: async () => ({ ok: true, arrayBuffer: async () => new ArrayBuffer(0) }),
    chrome: {
      storage: {
        local: {
          get: async k => typeof k === 'string' ? { [k]: structuredClone(store[k]) } : { ...k, ...structuredClone(store) },
          set: async x => Object.assign(store, structuredClone(x))
        }
      },
      runtime: { sendMessage() {} }
    }
  };
  ctx.notices = notices;
  vm.createContext(ctx);
  vm.runInContext(PREFIX, ctx);
  vm.runInContext('scanTab=async()=>data;dedupeByContent=async(i,r)=>({imgs:i,reviews:r});dedupePerceptual=async x=>x;skuVerdictFor=async()=>({duplicate:false,candidates:[],hits:[]});sameCheck=async()=>({available:false});notifyUser=async(u,r)=>notices.push(r);openGalleryTab=async()=>1;', ctx);
  ctx.data = {
    url: 'https://www.mercadolibre.com.mx/p/MLM0000000001',
    images: ['https://example.test/a.jpg'],
    descImages: ['https://example.test/detail.jpg'],
    reviewImages: ['https://example.test/review.jpg'],
    skuCandidates: [], scannedAt: new Date().toISOString()
  };
  return { ctx, store, notices, run: s => vm.runInContext(s, ctx) };
}

// P1-3 介绍图 + 评论图全部进入实际送检清单（过去只送 images+reviews）
ok('① 介绍图/评论图并入 queryImages，唯一清单无重复', () => {
  const e = env();
  const r = e.run('queryImages(data)');
  assert.deepEqual([...r], ['https://example.test/a.jpg', 'https://example.test/detail.jpg', 'https://example.test/review.jpg']);
});

// P1-1 四态：第一张候选卡片（无 confirmed）只能是 candidate，不是 dup
ok('② 未确认候选 → candidate 疑似，绝不 confirmed_same', () => {
  const e = env();
  const v = e.run('buildSetVerdict({matches:[{src:"x",confirmed:false}],galleryDone:true})');
  assert.equal(v.level, 'candidate');
  assert.equal(v.state, 'candidate');
});
ok('③ 明确确认的同款才 confirmed_same', () => {
  const e = env();
  const v = e.run('buildSetVerdict({matches:[{src:"x",confirmed:true}],galleryDone:true})');
  assert.equal(v.level, 'dup');
  assert.equal(v.state, 'confirmed_same');
});
ok('④ 失败/未完成优先于候选（部分结果不汇总成重复）', () => {
  const e = env();
  const v = e.run('buildSetVerdict({matches:[{src:"x",confirmed:true}],error:"timeout",galleryDone:false})');
  assert.equal(v.state, 'incomplete');
  assert.equal(v.level, 'warn');
});

// P1-4 dHash 只作候选：stage2 命中不跳过图库
ok('⑤ dHash 命中只作候选，不跳过线上图库', async () => {
  const e = env();
  const data = { ...e.ctx.data, skuCandidates: [] };
  e.ctx.data = data;
  e.run('sameCheck=async()=>({available:true,stage1:{duplicate:false},stage2:{duplicate:true,matched:{itemId:"MLM1",distance:4}}})');
  const out = await e.run('ensureResult(1,data.url,true)');
  assert.ok(out.started, '仍应启动图库比对');
  const r = e.store.wbResults[data.url];
  assert.doesNotMatch(r.galleryStatus || '', /跳过图片比对/);
});

// P2-1 SKU 精确命中秒回，不等本机服务
ok('⑥ SKU 命中立即 done，本机服务永不返回也不卡住', async () => {
  const e = env();
  e.run('skuVerdictFor=async()=>({duplicate:true,hits:[{sku:"MLM0000000001"}],candidates:[],hits:[]})');
  e.run('sameCheck=()=>new Promise(()=>{})');
  const out = await Promise.race([
    e.run('ensureResult(1,data.url,true)'),
    new Promise((_, rej) => setTimeout(() => rej(new Error('SKU 命中仍在等待本机服务')), 400))
  ]);
  assert.equal(out.exactSku, true);
  assert.equal(e.store.wbResults[e.ctx.data.url].state, 'done');
});

// P1-5 旧回包不能覆盖新重判
ok('⑦ 旧 runId 回包被拒绝', async () => {
  const e = env();
  e.store.wbResults = {
    [e.ctx.data.url]: {
      state: 'matching', runId: 'NEW', sig: 'S', queryImages: ['a'],
      scan: { images: ['a'] }, batchTotal: 1, galleryStatus: '比对中'
    }
  };
  const r = await e.run('finishGallery({wbFor:data.url,wbRun:"OLD",wbSig:"S",items:[{index:0,src:"old"}],done:true},null)');
  assert.equal(r.ignored, 'stale-run');
  assert.equal(e.store.wbResults[e.ctx.data.url].matches, undefined);
});

// P2-2 带 item_id 的列表 URL 被拦截
ok('⑧ 列表页即使带 item_id 也不扫描', () => {
  const e = env();
  const c = '(()=>{const c={autoSites:"mercadolibre.com.mx"};return ';
  assert.equal(e.run(c + 'isProductUrl("https://listado.mercadolibre.com.mx/x?item_id=MLM1234567",c)})()'), false);
  assert.equal(e.run(c + 'isProductUrl("https://www.mercadolibre.com.mx/busqueda?q=x&item_id=MLM1234567",c)})()'), false);
  assert.equal(e.run(c + 'isProductUrl("https://www.mercadolibre.com.mx/p/MLM1234567",c)})()'), true);
});

// P2-3 完整字节 SHA（尾部不同不再碰撞）
ok('⑨ SHA-256 覆盖完整字节（尾部差异能区分）', async () => {
  const e = env();
  e.ctx.fetch = async u => ({
    ok: true,
    arrayBuffer: async () => { const b = new Uint8Array(262150).fill(5); b[262149] = u === 'a' ? 1 : 2; return b.buffer; }
  });
  assert.notEqual(await e.run('hashUrlBytes("a")'), await e.run('hashUrlBytes("b")'));
});

// P1-2 content.js 重复注入：顶层无 const 声明，且有幂等守卫
ok('⑩ content.js 顶层无 const，重复注入安全', () => {
  const top = CT.slice(0, CT.indexOf('(function ()'));
  assert.doesNotMatch(top, /^const\s/m, '顶层不得有 const（重复注入会 ReferenceError）');
  assert.match(CT, /__WB_CONTENT_READY__/);
  // 幂等守卫必须先判断再 removeListener（防止删了监听器却 return）
  assert.ok(CT.indexOf('__WB_CONTENT_READY__ && typeof window[KEY]') < CT.indexOf('removeListener(window[KEY])'),
    '幂等守卫必须在 removeListener 之前');
});

// 人工否决契约 + SPA 监听 + 分批
ok('⑪ 人工否决传完整契约字段', () => {
  assert.match(CT, /queryItemId/);
  assert.match(CT, /matchedItemId/);
  assert.match(CT, /matchedImageHash/);
  assert.match(CT, /version:\s*1/);
});
ok('⑫ SPA pushState/replaceState/popstate 切换监听', () => {
  assert.match(CT, /history\.pushState/);
  assert.match(CT, /history\.replaceState/);
  assert.match(CT, /popstate/);
  assert.match(BG, /WB_SPA_PRODUCT_CHANGE/);
});
ok('⑬ 超过 12 张分批，总数守恒', () => {
  const e = env();
  e.ctx.data.images = Array.from({ length: 20 }, (_, i) => `https://example.test/${i}.jpg`);
  e.ctx.data.descImages = []; e.ctx.data.reviewImages = [];
  const batches = e.run('imageBatches(data)');
  assert.equal(batches.length, 2);
  assert.equal(batches[0].imgs.length, 12);
  assert.equal(batches[1].imgs.length, 8);
  assert.equal(batches.reduce((s, b) => s + b.imgs.length, 0), 20);
});

// 观察器回传 runId/sig/batch + confirmed 字段
ok('⑭ 观察器回传 runId/sig/batch 与候选确认态', () => {
  assert.match(OB, /wbRun/);
  assert.match(OB, /wbSig/);
  assert.match(OB, /wbBatch/);
  assert.match(OB, /confirmed/);
});

console.log(`RESULT ALL PASS (${pass})`);
