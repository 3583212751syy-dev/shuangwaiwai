/* 真实页复测：无头 Edge 加载 Mercado Libre 商品页真实 DOM 快照，注入 content.js，
 * 校验「图库各种角度图」+「买家评论实拍图」抓取结果，并验证合并送检清单。
 * 用法：node work/probe-ml-images.mjs [html文件]
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const EXT = path.join(ROOT, 'edge-extension');
const PORT = 9341;   // 已验证可用；随机端口曾撞上本机 9480 上的其他服务
const EXE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const PROFILE = path.join(ROOT, 'work', 'probe-ml-profile');
// 真实页 DOM 快照属于本机抓取数据（work/ 不入库），可用 argv[2] 指定任意商品页 HTML。
const HTML = process.argv[2] || path.join(ROOT, 'work', 'real-product-dom2.html');
if (!fs.existsSync(HTML)) {
  console.error('缺少真实页 DOM 快照：' + HTML + '\n用法：node tools/probe-ml-images.mjs <商品页.html>');
  process.exit(2);
}
// v2.1.1 门卫：mock 页 URL 必须带商品ID（/MLM12345678）才允许扫描
const mlmFile = path.join(ROOT, 'work', 'MLM12345678-dom.html');
fs.copyFileSync(HTML, mlmFile);
const TESTPAGE = 'file:///' + mlmFile.replace(/\\/g, '/');

const args = [
  '--headless=new', '--disable-gpu', '--no-first-run', '--no-default-browser-check',
  '--disable-background-networking', '--disable-extensions',
  '--user-data-dir=' + PROFILE, '--remote-debugging-port=' + PORT,
  '--window-size=1400,1000', TESTPAGE
];
const child = spawn(EXE, args, { stdio: 'ignore' });
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function waitPort() {
  for (let i = 0; i < 80; i++) {
    try { const r = await fetch(`http://127.0.0.1:${PORT}/json/version`); if (r.ok) return; } catch {}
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

const keyOf = u => (String(u).match(/(\d{4,8})-ML[A-Z]/i) || [])[1] || String(u).split(/[?#]/)[0];
let result = null;
try {
  await waitPort();
  await sleep(2500);
  const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
  const page = list.find(t => t.type === 'page' && t.url.startsWith('file:'));
  if (!page) throw new Error('未找到真实页标签');
  const c = await CDP.connect(page.webSocketDebuggerUrl);
  await c.send('Runtime.enable');
  // 快照里的同步外部脚本在 file:// 下会挂起解析，直接阻断所有外部请求让 DOM 尽快构建完。
  await c.send('Network.enable').catch(() => {});
  await c.send('Network.setBlockedURLs', { urls: ['http://*', 'https://*'] }).catch(() => {});
  for (let i = 0; i < 40; i++) {
    const st = await c.eval(`document.readyState + '|' + (document.querySelectorAll('img').length)`);
    if (typeof st === 'string' && /^(complete|interactive)\|/.test(st) && Number(st.split('|')[1]) > 0) break;
    await sleep(500);
  }
  const diag = await c.eval(`(() => ({
    title: document.title,
    imgs: document.querySelectorAll('img').length,
    galleryScoped: document.querySelectorAll('#gallery img, .ui-pdp-gallery-container img, [data-testid*="gallery"] img, [class*="pdp-gallery"] img').length,
    reviewScoped: document.querySelectorAll('[class*="ui-review-capability"] img, [class*="reviews-carousel"] img, img[data-testid^="img-carousel"], img[alt*="comprador"]').length,
    scripts: document.scripts.length,
    lis: document.querySelectorAll('li').length,
    bodyLen: document.body?.innerHTML.length,
    bodyText: (document.body?.innerText || '').slice(0, 160),
    readyState: document.readyState
  }))()`);
  console.log('DIAG', JSON.stringify(diag));
  const src = fs.readFileSync(path.join(EXT, 'content.js'), 'utf8');
  const boot = `
    (() => {
      window.chrome = { runtime: { onMessage: {
        addListener: fn => { window.__fn = fn; }, removeListener: () => {}
      } } };
      ${src}
      let out = null;
      window.__fn({type:'WB_SCAN_PAGE_V2'}, {}, r => { out = r; });
      return out;
    })()
  `;
  const scan = await c.eval(boot);
  if (scan?.__error) throw new Error('注入失败: ' + scan.__error);
  const d = scan?.data || {};
  const angles = d.images || [], reviews = d.reviewImages || [], compare = d.compareImages || [];
  const angleKeys = angles.map(keyOf), reviewKeys = reviews.map(keyOf);
  const dup = compare.length - new Set(compare.map(keyOf)).size;
  result = {
    html: path.basename(HTML),
    ok: scan?.ok === true,
    name: (d.name || '').slice(0, 90),
    counts: d.imageCounts,
    angleKeys, reviewKeys,
    angleUrls: angles, reviewUrls: reviews,
    compareCount: compare.length,
    duplicateKeys: dup,
    specsCount: (d.specs || []).length,
    skuCount: (d.skuCandidates || []).length,
    // 只关心 content.js 自身的异常；阻断外网必然会让页面第三方脚本（qualtrics 等）
    // 抛 ChunkLoadError / net::ERR，那是测试环境噪声，不算插件故障。
    errors: c.events.filter(e => e.method === 'Runtime.exceptionThrown')
      .map(e => ({ s: JSON.stringify(e.params).slice(0, 200), url: e.params?.exceptionDetails?.url || '' }))
      // 页面自身的第三方脚本（gtm / qualtrics 等）因阻断外网必然报错，与 content.js 无关；
      // 注入的 content.js 走 Runtime.evaluate，其异常不带外部脚本 URL，会被保留下来。
      .filter(x => !/^https?:\/\//.test(x.url) && !/ChunkLoadError|Loading chunk|net::ERR|ERR_BLOCKED|Failed to load resource/i.test(x.s))
      .map(x => x.s)
  };
  console.log(JSON.stringify(result, null, 2));

  // ---- 断言：按 11-27 真实页快照核对 ----
  const expectedAngles = ['974063', '825457', '643576', '840083', '868518'];
  const checks = [];
  const ck = (name, cond, detail) => { checks.push({ name, pass: !!cond, detail }); };
  ck('扫描成功', result.ok);
  ck('图库多角度图 = 5 张', angles.length === 5, '实际 ' + angles.length);
  ck('5 个角度资产 ID 齐全', expectedAngles.every(k => angleKeys.includes(k)), angleKeys.join(','));
  ck('未混入视频缩略图 701645', !angleKeys.includes('701645'));
  ck('多角度图优先取 -O 原图（非 -F 缩略图）', angles.every(u => /-O\.(?:webp|jpe?g|png)/i.test(u)), angles.map(u => u.split('/').pop()?.slice(0, 24)).join(','));
  ck('抓到买家评论实拍图', reviews.length >= 1, '实际 ' + reviews.length);
  ck('评论图含 832005 资产', reviewKeys.includes('832005'), reviewKeys.join(','));
  ck('评论图不与图库图重复', reviewKeys.every(k => !angleKeys.includes(k)));
  ck('合并送检清单 = 角度 + 评论', compare.length === angles.length + reviews.length, 'compare=' + compare.length);
  ck('送检清单无重复资产', dup === 0, 'dup=' + dup);
  ck('无运行时异常', result.errors.length === 0, result.errors.join('|'));
  console.log('=== CHECKS ===');
  for (const x of checks) console.log((x.pass ? 'PASS ' : 'FAIL ') + x.name + (x.detail ? ' :: ' + x.detail : ''));
  const failed = checks.filter(x => !x.pass).length;
  console.log(failed ? `RESULT FAIL (${failed})` : `RESULT ALL PASS (${checks.length})`);
  fs.writeFileSync(path.join(ROOT, 'work', 'probe-ml-images-result.json'), JSON.stringify({ ...result, checks }, null, 2));
  process.exitCode = failed ? 1 : 0;
} catch (e) {
  console.log('PROBE ERROR', e.message);
  process.exitCode = 1;
} finally {
  // Windows 上 Edge 会 fork 多个子进程，只 kill 主进程会残留，按进程树清理。
  try { spawn('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore' }); } catch {}
  try { child.kill(); } catch {}
}
