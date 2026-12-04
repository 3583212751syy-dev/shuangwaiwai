/* 真机端到端复测（iframe 默认承载模式）：
 *  ① 新装默认 galleryMode=iframe（不显式配置也走当前页，不开新标签）
 *  ② 老用户本地存 galleryMode=background，SW 启动一次性迁移到 iframe
 *  ③ 商品页零点击：当前页扫描 + 在当前页嵌 iframe 送检（不新开标签页）
 *  ④ 商品页 DOM 里真的出现 #__wbGalleryFrame，且顶层标签列表没有图库标签
 *  ⑤ 有同款：观察器回传 → 结果固定 + 页面浮层 WB_SHOW_VERDICT + 桌面通知 + 审计
 *  ⑥ 无同款（0 候选）也发通知（未找到同款），不静默
 *  ⑦ iframe 模式 sender 是商品页，绝不误关商品页
 * 本地自托管商品页 + 模拟图库页（不依赖线上 461MB 模型，其余均为真实 chrome API）。
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import http from 'node:http';
import assert from 'node:assert/strict';
import { fileURLToPath } from 'node:url';

const PORT = Number(process.env.WB_CDP_PORT || 9346), HTTP_PORT = Number(process.env.WB_HTTP_PORT || 8905);
const EXE = process.env.WB_EDGE || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EXT = path.join(ROOT, 'edge-extension').replace(/\\/g, '/');
const PROFILE = path.join(ROOT, 'work', 'probe-iframe-e2e-profile-' + process.pid).replace(/\\/g, '/');
fs.mkdirSync(path.dirname(PROFILE), { recursive: true });
const TESTPAGE = `http://127.0.0.1:${HTTP_PORT}/p/MLM0000000001`;   // v2.1.1 门卫要求 URL 带商品ID
const GALLERY = `http://127.0.0.1:${HTTP_PORT}/mock-gallery.html`;
const PNG = Buffer.from('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/wFf2n9AAAAAElFTkSuQmCC', 'base64');
const IMG = id => `http://127.0.0.1:${HTTP_PORT}/img/D_NQ_NP_${id}-MLM110908396490_052026-O.webp`;
const angles = ['974063', '825457', '643576'];
const pageHtml = `<!doctype html><html lang="zh"><head><meta charset="utf-8">
<title>Interruptor Test</title>
<script type="application/ld+json">{"@context":"https://schema.org","@type":"Product","name":"Interruptor 433mhz","sku":"MLM0000000001","offers":{"price":"179.00"}}</script>
</head><body><h1>Interruptor 433mhz</h1><p>MLM0000000001</p>
<div class="ui-pdp-gallery-container">${angles.map(a => `<img src="${IMG(a)}" alt="${a}">`).join('\n')}</div>
</body></html>`;

let galleryMode = 'iframe'; // 'iframe' = 有候选；'empty' = 0 候选（无同款）
const srv = http.createServer((req, res) => {
  const u = new URL(req.url, `http://127.0.0.1:${HTTP_PORT}`);
  if (/^\/(pixel\.png|img\/)/.test(u.pathname)) { res.writeHead(200, { 'Content-Type': 'image/png' }); res.end(PNG); return; }
  if (u.pathname === '/mock-gallery.html') {
    const n = u.searchParams.getAll('img').length || 1;
    const secs = galleryMode === 'iframe'
      ? Array.from({ length: n }, (_, i) => `<section class="result-block panel"><article class="card"><img src="/pixel.png"><div class="body"><h3>图库候选 ${i + 1}</h3><div class="sub">组 ${i + 1}</div></div></article></section>`).join('')
      : '';
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(`<!doctype html><html><body><div id="query-status">查找完成，共处理 ${n} 张图片。</div><div id="results">${secs}</div></body></html>`);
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
const readCache = async oc => JSON.parse((await oc.eval(`chrome.storage.local.get('wbResults').then(o=>JSON.stringify(o.wbResults||{}))`)) || '{}');
const readNotices = async oc => JSON.parse((await oc.eval(`chrome.storage.local.get('wbNoticeLog').then(o=>JSON.stringify(o.wbNoticeLog||[]))`)) || '[]');

let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };
let oc = null, pageCdp = null, pageTab = null;

async function findExtension() {
  let list = await (await fetch(`${CDP_BASE}/json/list`)).json();
  const ids = [...new Set(list.map(t => (t.url.match(/chrome-extension:\/\/([a-p]{32})/) || [])[1]).filter(Boolean))];
  for (const id of ids) {
    try {
      const t = await newTab(`chrome-extension://${id}/options.html`);
      await sleep(600);
      const c = await CDP.connect(t.webSocketDebuggerUrl);
      await c.send('Runtime.enable');
      if (await c.eval(`!!document.querySelector('#autoProcess')`)) return { id, c };
    } catch {}
  }
  return null;
}

try {
  await waitPort();
  await sleep(2500);
  const ext = await findExtension();
  assert.ok(ext, '未找到本扩展 options.html');
  oc = ext.c;
  const EXT_BASE = `chrome-extension://${ext.id}`;
  console.log('EXT ID', ext.id);

  // 验证 ①：新装默认 galleryMode=iframe。options 页读 DEFAULTS 后按钮应选中 iframe
  const defaults = await oc.eval(`chrome.storage.local.get({galleryMode:'__none__'}).then(o=>o.galleryMode)`);
  const radioChecked = await oc.eval(`(()=>{const r=document.querySelector('input[name=galleryMode]:checked');return r?r.value:''})()`);
  ok('① 新装默认 galleryMode=iframe，设置页默认选中当前页', () => {
    assert.equal(defaults, 'iframe', '默认存储不是 iframe，实际=' + defaults);
    assert.equal(radioChecked, 'iframe', '设置页默认未选中 iframe，实际=' + radioChecked);
  });

  // 验证 ②：模拟老用户存 background + 无迁移标记，手动触发 SW 迁移逻辑（通过 reload 触发启动）
  await oc.eval(`chrome.storage.local.set({galleryMode:'background',wbIframeDefaultMigrated:false}).then(()=>'OK')`);
  await oc.eval(`chrome.runtime.reload()`);
  await sleep(1800);
  // reload 后 options 页 context 失效，重新找扩展
  const ext2 = await findExtension();
  assert.ok(ext2, 'reload 后未找到扩展');
  oc = ext2.c;
  const migrated = await oc.eval(`chrome.storage.local.get({galleryMode:'__none__',wbIframeDefaultMigrated:false}).then(o=>o)`);
  ok('② 老用户本地 background 启动后一次性迁移到 iframe', () => {
    assert.equal(migrated.galleryMode, 'iframe', '未迁移到 iframe，实际=' + migrated.galleryMode);
    assert.equal(migrated.wbIframeDefaultMigrated, true, '迁移标记未写入');
  });

  // 配置成本地图库 + 站点，重置缓存与通知审计
  const set = await oc.eval(`chrome.storage.local.set({autoProcess:true,ttlHours:24,keepGalleryTab:false,autoSites:'127.0.0.1',siteUrl:${JSON.stringify(GALLERY)},notifyMode:'both',galleryMode:'iframe',autoRetry:0,wbResults:{},wbNoticeLog:[]}).then(()=>'OK')`);
  assert.equal(set, 'OK', '配置写入失败');

  // 验证 ③④⑤：有同款
  pageTab = await newTab(TESTPAGE);
  await sleep(700);
  pageCdp = await CDP.connect(pageTab.webSocketDebuggerUrl);
  await pageCdp.send('Runtime.enable');
  let st = null;
  for (let i = 0; i < 50; i++) {
    const all = await readCache(oc);
    st = all[TESTPAGE];
    if (st?.state === 'done') break;
    await sleep(400);
  }
  const frameInfo = await pageCdp.eval(`(()=>{const f=document.getElementById('__wbGalleryFrame');return f?{id:f.id,src:f.src}:null})()`);
  const topTabs = await (await fetch(`${CDP_BASE}/json/list`)).json();
  const galleryTabs = topTabs.filter(t => /mock-gallery\.html/.test(t.url || ''));
  const verdictShown = await pageCdp.eval(`(()=>{ const h=document.getElementById('__wb_host__'); if(!h||!h.shadowRoot) return false; const w=h.shadowRoot.querySelector('.wrap'); return !!(w && w.innerText); })()`);
  const notices = await readNotices(oc);
  ok('③ 商品页零点击：当前页扫描 + 结果固定为 done', () => {
    assert.ok(st, '后台没有产出结果');
    assert.equal(st.state, 'done');
    assert.ok(st.scan?.images?.length >= 1, '未抓到商品图');
  });
  ok('④ 当前页嵌 iframe 送检，顶层不新开图库标签', () => {
    assert.ok(frameInfo && /mock-gallery\.html/.test(frameInfo.src), '当前页未嵌入图库 iframe，实际=' + JSON.stringify(frameInfo));
    assert.equal(galleryTabs.length, 0, '新开了图库标签页（顶层标签数=' + galleryTabs.length + '）');
  });
  ok('⑤ 有同款：结果配对 + 页面浮层 + 桌面通知 + 审计', () => {
    assert.ok(st.matches.length >= 1, '没有图库匹配图');
    assert.equal(verdictShown, true, '页面对比浮层未渲染');
    assert.ok(notices.length >= 1, '未发通知');
    // v2.0.0 集合级结论：SKU 命中内置库（模拟页 URL 的 MLM 编号恰为真实条目）→
    // 结论为「重复商品 · SKU 命中自有库」；未命中场景才是「疑似同款 · 底图库命中 N 组」
    const t = notices[notices.length - 1].title;
    assert.match(t, /(发现.*同款|重复商品 · SKU 命中自有库|疑似同款 · 底图库(相似候选|命中))/, '通知标题不是集合级结论：' + t);
    assert.ok(st.skuVerdict, 'v2.0.0 结果必须带 skuVerdict（SKU 判重并入后台）');
    assert.equal(notices[notices.length - 1].noticeSent, true);
  });
  const stillThere = topTabs.some(t => t.id === pageTab.id);
  ok('⑤c 商品页仍在，未被当图库标签关闭', () => assert.equal(stillThere, true));

  // 验证 ⑥：无同款（0 候选）也通知
  await fetch(`${CDP_BASE}/json/close/${pageTab.id}`).catch(() => {});
  galleryMode = 'empty';
  await oc.eval(`chrome.storage.local.set({wbResults:{},wbNoticeLog:[]}).then(()=>'OK')`);
  const pT2 = await newTab(TESTPAGE);
  await sleep(700);
  const pc2 = await CDP.connect(pT2.webSocketDebuggerUrl);
  await pc2.send('Runtime.enable');
  let st2 = null;
  for (let i = 0; i < 50; i++) {
    const all = await readCache(oc);
    st2 = all[TESTPAGE];
    if (st2?.state === 'done') break;
    await sleep(400);
  }
  const notices2 = await readNotices(oc);
  ok('⑥ 无同款（0 候选）也明确通知"未发现重复"，不静默', () => {
    assert.ok(st2, '无同款场景没有产出结果');
    assert.equal(st2.state, 'done');
    assert.equal(st2.matches.length, 0);
    assert.ok(notices2.length >= 1, '无同款未发通知');
    const t = notices2[notices2.length - 1].title;
    assert.match(t, /(未发现重复|未找到同款|比对未完成)/, '无同款场景通知标题：' + t);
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
