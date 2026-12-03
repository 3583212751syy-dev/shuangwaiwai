/* 内容级去重单元测试：在受控 chrome stub 下加载 background.js，验证：
 *  ① 多角度图里同内容不同资产 URL → 只保留第一张
 *  ② 评论图与图库图同内容 → 评论图去重
 *  ③ 单张取不到字节（404/网络失败）→ 按原样保留（fail-open，不误删）
 *  ④ 全部取不到字节 → 全部保留
 * 用本地 http 服务器提供真实字节，fetch/crypto 用 Node 原生能力。 */
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import http from 'node:http';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const SRC = fs.readFileSync(path.join(ROOT, 'edge-extension', 'background.js'), 'utf8');

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

function makeChrome() {
  const storage = { local: { wbIframeDefaultMigrated: true }, session: {} };
  return {
    _state: { storage },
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
        sendMessage: () => Promise.resolve(),
        onMessage: { addListener: () => {} },
        onInstalled: { addListener: () => {} }
      },
      notifications: { create: (id, o, cb) => { if (cb) cb('id'); } },
      tabs: {
        query: async () => [],
        get: async () => null,
        sendMessage: () => Promise.resolve(),
        create: async (o) => ({ id: 300, ...o }),
        update: async () => ({}),
        remove: async () => {},
        onUpdated: { addListener: () => {} }
      },
      scripting: { executeScript: async () => {} },
      webNavigation: { onCompleted: { addListener: () => {} }, onDOMContentLoaded: { addListener: () => {} } }
    }
  };
}

function loadBackground(chrome) {
  const ctx = { chrome, console, URL, Date, Math, JSON, setTimeout, clearTimeout, Set, Map, Promise, fetch, crypto, Uint8Array };
  // v2.0.0：真实 SW 有 importScripts；沙盒在同一上下文执行被导入脚本（UMD 挂全局）
  ctx.importScripts = (...files) => {
    for (const f of files) vm.runInContext(fs.readFileSync(path.join(ROOT, 'edge-extension', f), 'utf8'), ctx, { filename: f });
  };
  chrome.runtime.getURL = chrome.runtime.getURL || (p => 'chrome-extension://mock/' + p);
  vm.createContext(ctx);
  vm.runInContext(SRC, ctx);
  return ctx;
}

// 本地服务器：/x1 与 /x2 返回相同字节，/y 返回不同字节，/404 永远 404
const X = Buffer.from('same-image-bytes-0123456789abcdef'.repeat(64));
const Y = Buffer.from('different-image-bytes-fedcba9876543210'.repeat(64));
const server = http.createServer((req, res) => {
  if (req.url.startsWith('/x1') || req.url.startsWith('/x2')) { res.writeHead(200, { 'Content-Type': 'image/webp' }); res.end(X); }
  else if (req.url.startsWith('/y')) { res.writeHead(200, { 'Content-Type': 'image/webp' }); res.end(Y); }
  else { res.writeHead(404); res.end('nope'); }
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const base = `http://127.0.0.1:${server.address().port}`;

try {
  const { chrome } = makeChrome();
  const ctx = loadBackground(chrome);

  // ① 同内容不同 URL 只留第一张
  {
    const r = await ctx.dedupeByContent([`${base}/x1.webp`, `${base}/x2.webp`, `${base}/y.webp`], []);
    ok('① 多角度图同内容不同资产 URL → 只保留第一张', () => {
      assert.equal(r.imgs.length, 2, '应为 2 张：x1 + y');
      assert.equal(r.imgs[0], `${base}/x1.webp`, '应保留第一张 x1');
      assert.equal(r.imgs[1], `${base}/y.webp`, '不同内容 y 应保留');
      assert.equal(r.reviews.length, 0);
    });
  }

  // ② 评论图与图库图同内容 → 评论图去重
  {
    const r = await ctx.dedupeByContent([`${base}/x1.webp`, `${base}/y.webp`], [`${base}/x2.webp`, `${base}/y.webp`]);
    ok('② 评论图与图库图同内容 → 评论图去重不重复送检', () => {
      assert.equal(r.imgs.length, 2, '图库两张内容不同应全保留');
      assert.equal(r.imgs[0], `${base}/x1.webp`);
      assert.equal(r.imgs[1], `${base}/y.webp`);
      assert.equal(r.reviews.length, 0, '评论图两张内容都重复，应为空');
    });
  }

  // ③ 单张取不到字节 → 保留（fail-open）
  {
    const r = await ctx.dedupeByContent([`${base}/x1.webp`, `${base}/404.webp`, `${base}/y.webp`], []);
    ok('③ 取不到字节（404）的图按原样保留，不误删', () => {
      assert.equal(r.imgs.length, 3, '404 那张应保留');
      assert.equal(r.imgs[1], `${base}/404.webp`);
    });
  }

  // ④ 全部取不到字节 → 全部保留
  {
    const r = await ctx.dedupeByContent([`${base}/404a.webp`, `${base}/404b.webp`], []);
    ok('④ 全部取不到字节 → 全部保留，绝不清空图片', () => {
      assert.equal(r.imgs.length, 2);
    });
  }

  // ---- v2.1.1：商品页门卫 + dHash 感知去重 ----
  {
    ok('⑤ 商品页门卫：列表/搜索/首页一律拒绝，带商品ID的详情页放行', () => {
      const c = { autoSites: 'mercadolibre.com.mx' };
      assert.equal(ctx.isProductUrl('https://listado.mercadolibre.com.mx/herramientas/herramientas-manuales/nuevo.juego-4-barras-palancas-golpe', c), false, '列表页不应放行');
      assert.equal(ctx.isProductUrl('https://listado.mercadolibre.com.mx/juego-4-barras', c), false, '搜索页不应放行');
      assert.equal(ctx.isProductUrl('https://www.mercadolibre.com.mx/', c), false, '首页不应放行');
      assert.equal(ctx.isProductUrl('https://articulo.mercadolibre.com.mx/MLM-3158045152-juego-barras-_JM', c), true, '详情页应放行');
      assert.equal(ctx.isProductUrl('https://www.mercadolibre.com.mx/p/MLM3158045152', c), true, '目录商品页应放行');
      assert.equal(ctx.isProductUrl('https://www.mercadolibre.com.mx/item/MLM12345678', c), true, 'item 详情页应放行');
    });
    const imgs = ['https://x/a.webp', 'https://x/b.webp'];
    const out = await ctx.dedupePerceptual(imgs);
    ok('⑥ dHash 感知去重：沙盒取不到哈希 → fail-open 全保留；hamming64 数值正确', () => {
      assert.equal(ctx.hamming64('0000000000000000', 'ffffffffffffffff'), 64, '全反位汉明距应为 64');
      assert.equal(ctx.hamming64('ffffffffffffffff', 'ffffffffffffffff'), 0, '相同哈希汉明距应为 0');
      assert.deepEqual([...out], [...imgs], '沙盒无 createImageBitmap 时应原样保留');
    });
  }

  console.log('RESULT ALL PASS', pass);
} catch (e) {
  console.log('PROBE ERROR', e.stack || e.message);
  process.exitCode = 1;
} finally {
  server.close();
}
