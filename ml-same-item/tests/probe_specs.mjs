import { createRequire } from 'node:module';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');
const os = require('node:os');
const fs = require('node:fs');

const url = process.argv[2];
const prof = process.argv[3] || (os.tmpdir() + '/mlx-spec-profile');
const ctx = await chromium.launchPersistentContext(prof, {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
  args: ['--disable-blink-features=AutomationControlled'],
});
const page = await ctx.newPage();
let navErr = null;
try {
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
} catch (e) {
  navErr = e.message.split('\n')[0];
}
await page.waitForTimeout(5000);
const d = await page.evaluate(() => {
  const txt = s => { const e = document.querySelector(s); return e ? (e.innerText || '').replace(/\s+/g, ' ').trim() : null; };
  const rows = [];
  document.querySelectorAll('tr, li').forEach(tr => {
    const t = (tr.innerText || '').replace(/\s+/g, ' ').trim();
    if (t && t.length < 90 && /peso|dimens|altura|ancho|largo|medida|cm|kg|gr/i.test(t)) rows.push(t);
  });
  let p = null;
  document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
    try {
      const j = JSON.parse(s.textContent);
      const arr = Array.isArray(j) ? j : [j];
      arr.forEach(o => { if (o && (o['@type'] === 'Product' || o.offers)) p = p || o; });
    } catch (e) {}
  });
  const uniq = [...new Set(rows)];
  return {
    title: document.title,
    h1: txt('h1'),
    specRows: uniq.slice(0, 30),
    ldWeight: p && p.weight ? p.weight : null,
    ldSize: p && p.size ? p.size : null,
    ldProps: p && p.additionalProperty ? p.additionalProperty : null,
    price: p && p.offers ? (Array.isArray(p.offers) ? p.offers[0].price : p.offers.price) : null,
    fullText: txt('[class*="fulfillment-info"]'),
    hasBuybox: !!document.querySelector('[class*="buybox"], .ui-pdp-actions'),
    bodyHead: (document.body.innerText || '').replace(/\s+/g, ' ').slice(0, 300),
  };
});
d.navErr = navErr;
console.log(JSON.stringify(d, null, 1));
await ctx.close();
