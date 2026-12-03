// 真实页面端到端自测（带断言）：识别 -> 字段核对 -> 图片去重 -> 收录 -> 重开判重复
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const EXT = 'D:/ai-tools/ml-same-item/ext';
const OUT = 'D:/ai-tools/ml-same-item/test-artifacts';
fs.mkdirSync(OUT, { recursive: true });
const URL_ = process.argv[2] || 'https://articulo.mercadolibre.com.mx/MLM-5566404698-kit-de-herramientas-para-tuercas-de-remache-175-piezas-com-_JM';

let pass = 0, fail = 0;
function check(name, cond, detail) {
  if (cond) { pass++; console.log('  PASS ' + name + (detail ? '  [' + detail + ']' : '')); }
  else { fail++; console.log('  FAIL ' + name + '  -> ' + JSON.stringify(detail)); }
}

const ctx = await chromium.launchPersistentContext(path.join(os.tmpdir(), 'mlx-live-profile'), {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
  args: ['--load-extension=' + EXT, '--disable-extensions-except=' + EXT,
    '--no-first-run', '--no-default-browser-check']
});

let sw = ctx.serviceWorkers()[0];
if (!sw) { try { sw = await ctx.waitForEvent('serviceworker', { timeout: 12000 }); } catch (e) { } }
console.log('\n[1] 扩展加载');
check('MV3 后台已注册', !!sw, sw && sw.url());

const page = await ctx.newPage();
const errs = [];
page.on('pageerror', e => errs.push(e.message));

console.log('\n[2] 真实商品页识别  ' + URL_);
await page.goto(URL_, { waitUntil: 'domcontentloaded', timeout: 45000 });
await page.waitForTimeout(6000);

const probe = await page.evaluate(() => {
  const h = document.getElementById('__mlx_host__');
  if (!h || !h.shadowRoot) return { panel: false };
  const root = h.shadowRoot;
  const rows = {};
  root.querySelectorAll('.row').forEach(r => {
    const k = r.querySelector('.k')?.textContent?.trim();
    const v = r.querySelector('.v')?.textContent?.trim();
    if (k) rows[k] = v;
  });
  const srcs = [...root.querySelectorAll('.thumb img')].map(i => i.getAttribute('src'));
  const ld = [...document.querySelectorAll('script[type="application/ld+json"]')]
    .map(s => { try { return JSON.parse(s.textContent); } catch (e) { return null; } }).filter(Boolean)
    .flatMap(x => Array.isArray(x) ? x : [x]).find(x => x && x['@type'] === 'Product');
  const ldPrice = ld ? (ld.offers?.price ?? ld.offers?.[0]?.price ?? null) : null;
  const pageText = document.body.innerText;
  return {
    panel: true,
    serviceDot: root.querySelector('.dot')?.className.includes('on') ? 'green' : 'red',
    statusLine: root.querySelector('.msg')?.textContent?.trim() || '',
    rows, srcs,
    assetKeys: srcs.map(s => {
      const m = String(s).match(/(\d{3,}-[A-Z]{2,6}\d{5,}_\d{4,6})/i) || String(s).match(/(\d{3,}-ML[A-Z]{0,2}\d+)/i);
      return m ? m[1].toUpperCase() : String(s).split('/').pop();
    }),
    thumbLabel: root.querySelector('.sec .k')?.textContent?.trim() || '',
    shipTag: root.querySelector('.tag')?.textContent?.trim() || '',
    ldPrice,
    ldName: ld ? ld.name : null,
    h1: document.querySelector('h1')?.textContent?.trim() || '',
    urlItemId: (location.pathname.match(/ML[A-Z]{0,2}-?(\d{6,})/) || [])[0] || '',
    pageHasFull: /enviado por full|almacenado y enviado por full/i.test(pageText)
  };
});

check('浮层已注入', probe.panel === true);
check('本机服务连通（绿点）', probe.serviceDot === 'green', probe.serviceDot);
check('商品ID = URL 里的编号', (probe.rows['商品ID'] || '').replace(/\D/g, '') === (probe.urlItemId || '').replace(/\D/g, ''),
  probe.rows['商品ID'] + ' vs ' + probe.urlItemId);
check('标题与页面 h1 一致', (probe.rows['标题'] || '') === (probe.h1 || '').slice(0, 60) || (probe.h1 || '').toLowerCase().includes((probe.rows['标题'] || '').toLowerCase().slice(0, 20)),
  (probe.rows['标题'] || '').slice(0, 40));

const shownPrice = Number((probe.rows['价格'] || '').replace(/[^\d.]/g, ''));
check('价格取的是实际售价（=JSON-LD offers.price）', probe.ldPrice != null && Math.abs(shownPrice - probe.ldPrice) < 1,
  'panel=' + shownPrice + ' ld=' + probe.ldPrice);

check('卖家已取到', !!probe.rows['卖家'] && probe.rows['卖家'] !== '—', probe.rows['卖家']);
check('识别到产品图', probe.srcs.length >= 1, probe.srcs.length + ' 张');
const uniq = new Set(probe.assetKeys.filter(Boolean));
check('图片无重复资产', uniq.size === probe.assetKeys.filter(Boolean).length,
  '唯一 ' + uniq.size + ' / 共 ' + probe.assetKeys.length);
check('图片都是大图（非 70px 缩略图）', probe.srcs.every(s => /-F[-.]|_3X_|-O[-.]/.test(s)), probe.srcs[0]?.slice(-50));
check('标签与实际张数一致', probe.thumbLabel.includes(String(probe.srcs.length)) || probe.thumbLabel.includes('显示前'),
  probe.thumbLabel);

check('配送判定=FULL本土', /FULL/.test(probe.shipTag), probe.shipTag);
await page.screenshot({ path: path.join(OUT, 'live2-identify.png') });

// 收录
console.log('\n[3] 点击「确认收录」');
await page.evaluate(() => {
  const root = document.getElementById('__mlx_host__').shadowRoot;
  const btn = [...root.querySelectorAll('[data-act="save"]')][0];
  btn && btn.click();
});
// 图片要走网络下载，实测单图 ~3.6s，不能固定等 4s —— 轮询到面板状态离开"收录中"
try {
  await page.waitForFunction(() => {
    const m = document.getElementById('__mlx_host__')?.shadowRoot?.querySelector('.msg');
    return !!m && !/收录中/.test(m.textContent);
  }, { timeout: 45000, polling: 500 });
} catch (e) { console.log('  (等待收录完成超时)'); }
const afterSave = await page.evaluate(() => {
  const root = document.getElementById('__mlx_host__').shadowRoot;
  return { msg: root.querySelector('.msg')?.textContent?.trim() || '', btnText: root.querySelector('[data-act="save"]')?.textContent?.trim() };
});
check('收录成功（服务端返回）', /已收录/.test(afterSave.msg), afterSave.msg);
await page.screenshot({ path: path.join(OUT, 'live2-saved.png') });

const list = await (await fetch('http://127.0.0.1:8799/api/list')).json();
const saved = list.items[list.items.length - 1];
check('服务端已落库', !!saved, saved && saved.itemId);
check('落库图片数 >0', saved && saved.images > 0, saved && saved.images);
check('落库有底图指纹', saved && saved.hashes && saved.hashes.length > 0, saved && saved.hashes);
check('落库价格与页面一致', saved && Math.abs(saved.price - probe.ldPrice) < 1, saved && saved.price);
check('落库配送类型非空', saved && !!saved.shippingKind, saved && saved.shippingKind);

// 重开同页，应判重复
console.log('\n[4] 重开同一商品页，应判「重复」');
await page.reload({ waitUntil: 'domcontentloaded' });
await page.waitForTimeout(6000);
const second = await page.evaluate(() => {
  const root = document.getElementById('__mlx_host__').shadowRoot;
  return {
    badge: root.querySelector('.badge')?.textContent?.trim() || '',
    msg: root.querySelector('.msg')?.textContent?.trim() || '',
    saveDisabled: !!root.querySelector('[data-act="save"]')?.hasAttribute('disabled')
  };
});
check('重开判为重复', /重复/.test(second.badge), second.badge);
check('重复时禁用收录按钮', second.saveDisabled === true, second.saveDisabled);
await page.screenshot({ path: path.join(OUT, 'live2-duplicate.png') });

// 第二级：换一个不同 SKU 但同一张主图的页（用不同 URL 造），验证底图比对
console.log('\n[5] 二级去重：异 SKU 同图 应命中底图');
const svc = await (await fetch('http://127.0.0.1:8799/api/check', {
  method: 'POST', headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ itemId: 'MLM999999999', title: 'x', repImage: probe.srcs[0] })
})).json();
check('异 SKU 同图被底图识别', svc.stage2 && svc.stage2.duplicate === true, svc.stage2 && svc.stage2.matched);

check('页面无 JS 报错', errs.length === 0, errs.slice(0, 3));


// 拖动浮层
console.log('\n[6] 浮层可拖动并记忆位置');
const box = async () => page.evaluate(() => {
  const w = document.getElementById('__mlx_host__').shadowRoot.querySelector('.wrap');
  const r = w.getBoundingClientRect();
  const h = w.querySelector('.hd').getBoundingClientRect();
  return { x: Math.round(r.left), y: Math.round(r.top), hx: Math.round(h.left + 60), hy: Math.round(h.top + 12), saved: !!localStorage.getItem('mlx_pos') };
});
const b0 = await box();
await page.mouse.move(b0.hx, b0.hy);
await page.mouse.down();
await page.mouse.move(b0.hx - 320, b0.hy + 90, { steps: 10 });
await page.mouse.up();
await page.waitForTimeout(500);
const b1 = await box();
check('拖动后位置改变', Math.abs(b1.x - b0.x) > 100, b0.x + ' -> ' + b1.x);
check('位置已持久化到 localStorage', b1.saved === true);
await page.screenshot({ path: path.join(OUT, 'live2-dragged.png') });

console.log('\n结果：' + pass + ' 通过 / ' + fail + ' 失败');
fs.writeFileSync(path.join(OUT, 'live2.json'), JSON.stringify({ probe, afterSave, saved, second, svc, errs }, null, 2));
await ctx.close();
process.exit(fail ? 1 : 0);
