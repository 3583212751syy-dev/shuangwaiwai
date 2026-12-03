// 在列表页找候选，再逐个打开真实商品页核对 price/FULL/卖家/规格
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const QUERIES = (process.argv[2] || 'brocas diamante seco 7 piezas').split('|');
const OUT = 'D:/ai-tools/ml-same-item/test-artifacts';
fs.mkdirSync(OUT, { recursive: true });

const ctx = await chromium.launchPersistentContext(path.join(os.tmpdir(), 'mlx-probe-profile'), {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();

const cands = new Map();
for (const q of QUERIES) {
  const url = 'https://listado.mercadolibre.com.mx/' + encodeURIComponent(q).replace(/%20/g, '-');
  try { await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 }); } catch (e) {}
  await page.waitForTimeout(4000);
  const rows = await page.evaluate(() => {
    const clean = s => (s || '').replace(/\s+/g, ' ').trim();
    const out = [];
    document.querySelectorAll('li.ui-search-layout__item').forEach(li => {
      const a = li.querySelector('a.poly-component__title, h2 a, a.ui-search-link');
      if (!a) return;
      const href = a.getAttribute('href') || '';
      const wid = (href.match(/wid=(MLM\d+)/) || [])[1] || (href.match(/\/(MLM-?\d+)/) || [])[1];
      const t = clean(a.innerText);
      const txt = clean(li.innerText);
      if (!t || !wid) return;
      out.push({ title: t, wid, txt: txt.slice(0, 180) });
    });
    return out;
  });
  for (const r of rows) {
    if (!cands.has(r.wid)) cands.set(r.wid, { ...r, query: q });
  }
  console.log(`[搜索] ${q} -> 本轮 ${rows.length} 张卡片，累计 ${cands.size}`);
  await page.waitForTimeout(6000);
}

// 只保留 7 件套类
const short = [...cands.values()].filter(c => /7\s*(piezas|pzas|pcs|brocas)/i.test(c.title));
console.log(`\n候选(7件套类) ${short.length} 个，逐个核对商品页：\n`);

const detail = [];
for (const c of short.slice(0, 8)) {
  const u = 'https://articulo.mercadolibre.com.mx/MLM-' + c.wid.replace(/^MLM-?/, '');
  let d = null;
  try {
    await page.goto(u, { waitUntil: 'domcontentloaded', timeout: 60000 });
    await page.waitForTimeout(4500);
    d = await page.evaluate(() => {
      const clean = s => (s || '').replace(/\s+/g, ' ').trim();
      const pick = sel => { const e = document.querySelector(sel); return e ? clean(e.innerText) : null; };
      let prod = null;
      document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
        try {
          const j = JSON.parse(s.textContent);
          const arr = Array.isArray(j) ? j : (j['@graph'] || [j]);
          arr.forEach(o => { if (!prod && o && o['@type'] === 'Product') prod = o; });
        } catch (e) {}
      });
      const off = prod && prod.offers ? (Array.isArray(prod.offers) ? prod.offers[0] : prod.offers) : null;
      const ful = document.querySelector('[class*="fulfillment-info"]');
      const specs = [];
      document.querySelectorAll('table tr').forEach(tr => {
        const th = tr.querySelector('th, td:first-child'), td = tr.querySelector('td:last-child');
        if (th && td) { const t = clean(th.innerText), v = clean(td.innerText); if (t && v && t !== v && t.length < 50) specs.push(t + '=' + v); }
      });
      return {
        title: pick('h1') || (prod && prod.name),
        price: off ? off.price : null,
        avail: off ? off.availability : null,
        seller: pick('[class*="seller"]'),
        full: ful ? clean(ful.innerText) : null,
        buybox: (() => { const b = document.querySelector('.ui-pdp-buybox, [class*="buybox"]'); return b ? clean(b.innerText).slice(0, 160) : null; })(),
        specs: specs.slice(0, 14),
      };
    });
  } catch (e) { d = { error: e.message.split('\n')[0] }; }
  detail.push({ wid: c.wid, url: u, ...d });
  const ok = d.price && !/OutOfStock/i.test(d.avail || '') ? '在售' : '无货/下架';
  console.log(`${ok} | $${d.price} | FULL=${d.full ? 'Y' : 'N'} | ${(d.title || c.title).slice(0, 52)} | ${c.wid}`);
  if (d.seller) console.log(`     卖家: ${d.seller}  | ${d.specs.join(' ; ').slice(0, 150)}`);
  await page.waitForTimeout(3000);
}

fs.writeFileSync(path.join(OUT, 'candidates.json'), JSON.stringify(detail, null, 1), 'utf8');
console.log('\n已写 test-artifacts/candidates.json');
await ctx.close();
