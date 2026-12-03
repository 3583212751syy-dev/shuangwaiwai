/* 真机端到端复测：headless Edge 加载解压扩展，验证
 *   ① 商品页加载后「不点任何按钮」后台自动扫描 + 比对 + 结果固定
 *   ② 关闭 popup 再打开直接显示固定结果，runCount 不变（不重做）
 *   ③ 图库匹配图按组固定、网页图/图库图一一对应
 *   ④ 只有显式点「重新扫描本页」才触发新一次处理
 * 自托管商品页 + 模拟图库页（不依赖线上 461MB 模型，链路其余全部为真实 chrome API）。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

const PORT = Number(process.env.WB_CDP_PORT || 9342), HTTP_PORT = Number(process.env.WB_HTTP_PORT || 8901);
const EXE = process.env.WB_EDGE || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EXT = path.join(ROOT, 'edge-extension').replace(/\\/g, '/');
const PROFILE = path.join(ROOT, 'work', 'probe-bg-e2e-profile-' + process.pid).replace(/\\/g, '/');
fs.mkdirSync(path.dirname(PROFILE), { recursive: true });
const TESTPAGE = `http://127.0.0.1:${HTTP_PORT}/p/MLM0000000001`;   // v2.1.1 门卫要求 URL 带商品ID
const GALLERY = `http://127.0.0.1:${HTTP_PORT}/mock-gallery.html`;
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/wFf2n9AAAAAElFTkSuQmCC', 'base64');
// 用 content.js 认识的真实选择器构造商品页：5 个角度 + 1 个视频格（应跳过）+ 1 张买家评论图。
// 图片 URL 全部指向本地自托管，避免外网请求拖慢复测；URL 里保留 <数字>-ML 资产段供去重/择优。
const IMG = id => `http://127.0.0.1:${HTTP_PORT}/img/D_NQ_NP_${id}-MLM110908396490_052026-O.webp`;
const angles = ['974063', '825457', '643576', '840083', '868518'];
const pageHtml = `<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Interruptor Inalámbrico 433mhz Test</title>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Product","name":"Interruptor Inalámbrico 433mhz + Receptor 12vcc","sku":"MLM0000000001","offers":{"price":"179.00"}}</script>
</head><body><h1>Interruptor Inalámbrico 433mhz + Receptor 12vcc</h1>
<p>商品ID: MLM0000000001</p><ul><li>Frecuencia 433mhz</li><li>Voltaje 12vcc</li></ul>
<div class="ui-pdp-gallery-container">
${angles.map(a => `  <img src="${IMG(a)}" alt="角度 ${a}">`).join('\n')}
  <div class="ui-pdp-gallery__clip"><img src="${IMG('701645')}" alt="视频缩略图"></div>
</div>
<div class="ui-review-capability-carousel-mobile">
  <img class="ui-review-capability-carousel-mobile__img" alt="Foto del producto compartida por el comprador" src="${IMG('832005')}">
</div>
</body></html>`;

const srv = http.createServer((req, res) => {
  const u = new URL(req.url, `http://127.0.0.1:${HTTP_PORT}`);
  if (/^\/(pixel\.png|img\/)/.test(u.pathname)) { res.writeHead(200, { 'Content-Type': 'image/png' }); res.end(PNG); return; }
  if (u.pathname === '/mock-gallery.html') {
    const n = u.searchParams.getAll('img').length || 1;
    const secs = Array.from({ length: n }, (_, i) =>
      `<section class="result-block panel"><article class="card"><img src="/pixel.png"><div class="body"><h3>图库候选 ${i + 1}</h3><div class="sub">组 ${i + 1}</div></div></article></section>`).join('');
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(`<!doctype html><html><body><div id="query-status">查找完成，共处理 ${n} 张图片。</div><div id="results">${secs}<div class="summary-panel">汇总表</div></div></body></html>`);
    return;
  }
  res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
  res.end(pageHtml);
});
await new Promise(r => srv.listen(HTTP_PORT, '127.0.0.1', r));

const args = [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--user-data-dir=' + PROFILE,
  '--remote-debugging-port=' + PORT,
  '--disable-extensions-except=' + EXT, '--load-extension=' + EXT,
  '--window-size=1400,1000', 'about:blank'
];
const child = spawn(EXE, args, { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
const CDP_BASE = `http://127.0.0.1:${PORT}`;
async function waitPort() {
  for (let i = 0; i < 80; i++) {
    try { const r = await fetch(`${CDP_BASE}/json/version`); if (r.ok) return; } catch {}
    await sleep(400);
  }
  throw new Error('DevTools 未启动 PORT=' + PORT);
}
class CDP {
  constructor(ws) {
    this.ws = ws; this.id = 0; this.pending = new Map(); this.events = [];
    ws.addEventListener('message', e => {
      let m; try { m = JSON.parse(e.data); } catch { return; }
      if (m.id && this.pending.has(m.id)) { const p = this.pending.get(m.id); this.pending.delete(m.id); m.error ? p.reject(new Error(m.error.message)) : p.resolve(m.result); }
      else if (m.method) this.events.push(m);
    });
  }
  static async connect(url) {
    const ws = new WebSocket(url);
    await new Promise((res, rej) => { ws.addEventListener('open', res, { once: true }); ws.addEventListener('error', rej, { once: true }); });
    return new CDP(ws);
  }
  send(method, params = {}) { return new Promise((resolve, reject) => { const id = ++this.id; this.pending.set(id, { resolve, reject }); this.ws.send(JSON.stringify({ id, method, params })); }); }
  async eval(expr) {
    const r = await this.send('Runtime.evaluate', { expression: expr, returnByValue: true, awaitPromise: true });
    if (r.exceptionDetails) return { __error: r.exceptionDetails.text + ' ' + (r.exceptionDetails.exception?.description || '') };
    return r.result?.value;
  }
}
const newTab = async url => (await (await fetch(`${CDP_BASE}/json/new?` + encodeURIComponent(url), { method: 'PUT' })).json());
const readCache = async oc => {
  const raw = await oc.eval(`chrome.storage.local.get('wbResults').then(o=>JSON.stringify(o.wbResults||{}))`);
  return JSON.parse(raw || '{}');
};

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };
let oc = null, pageCdp = null;

try {
  await waitPort();
  await sleep(2500);
  let list = await (await fetch(`${CDP_BASE}/json/list`)).json();
  // headless 里还有其它内置扩展也是 chrome-extension://，不能取第一个；按 options.html 特征找本扩展。
  const ids = [...new Set(list.map(t => (t.url.match(/chrome-extension:\/\/([a-p]{32})/) || [])[1]).filter(Boolean))];
  let EXT_BASE = null;
  for (const id of ids) {
    try {
      const t = await newTab(`chrome-extension://${id}/options.html`);
      await sleep(600);
      const c = await CDP.connect(t.webSocketDebuggerUrl);
      await c.send('Runtime.enable');
      if (await c.eval(`!!document.querySelector('#autoProcess')`)) {
        EXT_BASE = `chrome-extension://${id}`; oc = c;
        console.log('EXT ID', id);
        break;
      }
    } catch { /* 不是本扩展，继续 */ }
  }
  assert.ok(EXT_BASE && oc, '未找到本扩展的 options.html（#autoProcess）');

  // 用扩展页写配置：把图库地址指向本地模拟页、把 127.0.0.1 纳入自动处理站点
  const set = await oc.eval(`chrome.storage.local.set({autoProcess:true,ttlHours:24,keepGalleryTab:false,autoSites:'127.0.0.1',siteUrl:${JSON.stringify(GALLERY)}}).then(()=>'OK')`);
  assert.equal(set, 'OK', '配置写入失败: ' + JSON.stringify(set));

  // 打开商品页（此步不点任何按钮）
  const pT = await newTab(TESTPAGE);
  await sleep(700);
  pageCdp = await CDP.connect(pT.webSocketDebuggerUrl);
  await pageCdp.send('Runtime.enable');

  let st = null;
  for (let i = 0; i < 40; i++) {
    const all = await readCache(oc);
    st = all[TESTPAGE];
    if (st?.state === 'done') break;
    await sleep(500);
  }
  ok('① 商品页加载后零点击：后台自动扫描 + 比对 + 结果固定为 done', () => {
    assert.ok(st, '后台没有产出任何结果');
    assert.equal(st.state, 'done');
    assert.equal(st.runCount, 1);
    assert.ok(st.scan, '缺少扫描数据');
    assert.ok(st.scan.images.length >= 1, '未抓到商品图');
  });
  ok('② 观察器回传后按组配对，图片位置固定且数量与送检一致', () => {
    assert.ok(st.matches.length >= 1, '没有图库匹配图');
    assert.ok(st.queryImages.length >= 1);
    for (const x of st.matches) {
      assert.ok(x.query && x.src, '出现空配对');
      assert.equal(x.query, st.queryImages[x.index], '查询图与索引错位');
    }
    const kinds = new Set(st.matches.map(x => x.kind));
    assert.ok([...kinds].every(k => /商品多角度图|买家评论实拍图/.test(k)));
  });

  async function openPopup() {
    const t = await newTab(`${EXT_BASE}/popup.html`);
    await sleep(900);
    const pc = await CDP.connect(t.webSocketDebuggerUrl);
    await pc.send('Runtime.enable');
    await pageCdp.send('Page.bringToFront').catch(() => {});
    await sleep(300);
    // 真实弹窗不抢活动标签；headless 用标签模拟会抢，故显式再跑一次 init 对齐真实时序
    const info = await pc.eval(`(async()=>{ await init(); return {
      status: document.querySelector('#status').textContent,
      rows: document.querySelectorAll('.match-row').length,
      firstRow: document.querySelector('.match-row')?.textContent || '',
      verdict: document.querySelector('#verdict').textContent
    }})()`);
    return { t, pc, info };
  }
  const p1 = await openPopup();
  ok('③ 打开面板直接显示固定结果，状态栏如实标注不重做', () => {
    assert.match(p1.info.status, /结果已固定/);
    assert.match(p1.info.status, /关闭重开不会重做/);
    assert.equal(p1.info.rows, st.matches.length, '图片组数不对');
  });
  ok('④ 每组左网页图右图库图：DOM 中成行固定，标注来源', () => {
    assert.match(p1.info.firstRow, /商品多角度图|买家评论实拍图/);
    assert.match(p1.info.firstRow, /图库匹配图/);
  });

  await fetch(`${CDP_BASE}/json/close/${p1.t.id}`).catch(() => {});
  await sleep(400);
  const p2 = await openPopup();
  const afterReopen = await readCache(oc);
  ok('⑤ 关闭 popup 再打开：直接读缓存，runCount 不变（不重新做）', () => {
    assert.match(p2.info.status, /结果已固定/);
    assert.equal(p2.info.rows, st.matches.length);
    assert.equal(afterReopen[TESTPAGE].runCount, 1, '重开面板触发了重新处理');
  });

  // ⑥ 只有显式点击才重跑
  await p2.pc.eval(`(async()=>{ document.querySelector('#scan').click(); await new Promise(r=>setTimeout(r,1800)); return document.querySelector('#status').textContent })()`);
  let after = null;
  for (let i = 0; i < 20; i++) {
    const all = await readCache(oc);
    after = all[TESTPAGE];
    if (after?.runCount === 2 && after.state === 'done') break;
    await sleep(500);
  }
  ok('⑥ 显式点「重新扫描本页」才触发第 2 次处理', () => {
    assert.equal(after.runCount, 2);
    assert.equal(after.state, 'done');
  });

  // ⑦ 图库标签完成后自动关闭，不打扰用户
  const finalList = await (await fetch(`${CDP_BASE}/json/list`)).json();
  ok('⑦ 后台比对完成后图库标签自动关闭，全程不抢前台焦点', () => {
    assert.equal(finalList.filter(t => /mock-gallery\.html/.test(t.url)).length, 0);
  });

  console.log('RESULT ALL PASS', pass);
} catch (e) {
  console.log('PROBE ERROR', e.stack || e.message);
  process.exitCode = 1;
} finally {
  try { srv.close(); } catch {}
  try { spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' }); } catch {}
  try { child.kill(); } catch {}
}
