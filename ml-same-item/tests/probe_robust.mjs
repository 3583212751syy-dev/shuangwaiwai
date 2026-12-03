// 稳健采集：按原文短语判 FULL / 跨境，价取 JSON-LD，卖家取「Vendido por」
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const WIDS = (process.argv[2] || '').split(',').filter(Boolean);
const OUT = 'D:/ai-tools/ml-same-item/test-artifacts';
fs.mkdirSync(OUT, { recursive: true });

const ctx = await chromium.launchPersistentContext(path.join(os.tmpdir(), 'mlx-probe-profile'), {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();
const results = [];

for (const wid of WIDS) {
  const id = wid.replace(/^MLM-?/, '');
  await page.goto('https://articulo.mercadolibre.com.mx/MLM-' + id, { waitUntil: 'domcontentloaded', timeout: 60000 }).catch(() => {});
  await page.waitForTimeout(4500);
  const d = await page.evaluate(() => {
    const clean = s => (s || '').replace(/\s+/g, ' ').trim();
    const body = clean(document.body.innerText);
    let prod = null;
    document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
      try {
        const j = JSON.parse(s.textContent);
        (Array.isArray(j) ? j : (j['@graph'] || [j])).forEach(o => { if (!prod && o && o['@type'] === 'Product') prod = o; });
      } catch (e) {}
    });
    const off = prod && prod.offers ? (Array.isArray(prod.offers) ? prod.offers[0] : prod.offers) : null;

    const specTable = [];
    document.querySelectorAll('table tr').forEach(tr => {
      const th = tr.querySelector('th, td:first-child'), td = tr.querySelector('td:last-child');
      if (th && td) { const t = clean(th.innerText), v = clean(td.innerText); if (t && v && t !== v && t.length < 45) specTable.push(t + '=' + v); }
    });

    const imgs = [];
    document.querySelectorAll('.ui-pdp-gallery img, .xprod-lib-gallery img, figure img, img[data-zoom-image]').forEach(el => {
      const u = el.getAttribute('data-zoom-image') || el.getAttribute('data-src') || el.currentSrc || el.src;
      if (u && /^https?:/.test(u)) imgs.push(u);
    });

    return {
      url: location.href,
      h1: clean((document.querySelector('h1') || {}).innerText),
      ldTitle: prod ? prod.name : null,
      price: off ? off.price : null,
      avail: off ? off.availability : null,
      brand: prod && prod.brand ? (prod.brand.name || prod.brand) : null,
      isFull: /Almacenado y enviado por Full|Enviado por Full/i.test(body),
      isIntl: /Enviado desde el extranjero|Origen internacional/i.test(body),
      shipText: (body.match(/Stock disponible[^|]{0,60}|Llega[^|]{0,40}|Envío gratis[^|]{0,30}/) || [])[0] || null,
      seller: (body.match(/Vendido por\s+([A-Za-z0-9ÁÉÍÓÚÑáéíóúñ&.\-' ]{2,40}?)(?=\s{2}|\s*Mercado|Vend|$)/) || [])[1] || null,
      sellerRaw: (body.match(/Vendido por[^|]{0,60}/) || [])[0] || null,
      sold: (body.match(/([\d.]+)\s*\+?\s*vendidos/i) || [])[0] || null,
      specs: specTable.slice(0, 18),
      imgCount: new Set(imgs).size,
      imgs: [...new Set(imgs)].slice(0, 4),
    };
  });
  results.push({ wid: id, ...d });
  console.log(`\n${wid} | $${d.price} | FULL=${d.isFull} 跨境=${d.isIntl} | ${d.sellerRaw || '-'} | ${d.sold || ''}`);
  console.log(`  ${d.h1.slice(0, 60)}`);
  console.log(`  规格: ${d.specs.join(' ; ').slice(0, 190)}`);
}

fs.writeFileSync(path.join(OUT, 'robust.json'), JSON.stringify(results, null, 1), 'utf8');
await ctx.close();
