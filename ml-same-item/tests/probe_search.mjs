// 搜索列表页：抓同款在售商品（标题/价格/FULL/链接/卖家）
import { createRequire } from 'node:module';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const KW = process.argv[2] || 'brocas diamante seco 7 piezas';
const OUT = 'D:/ai-tools/ml-same-item/test-artifacts';
fs.mkdirSync(OUT, { recursive: true });

const ctx = await chromium.launchPersistentContext(path.join(os.tmpdir(), 'mlx-probe-profile'), {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();
const url = 'https://listado.mercadolibre.com.mx/' + encodeURIComponent(KW).replace(/%20/g, '-');
try { await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 }); }
catch (e) { console.log('goto warn: ' + e.message.split('\n')[0]); }
await page.waitForTimeout(5000);

const rows = await page.evaluate(() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const out = [];
  document.querySelectorAll('li.ui-search-layout__item, div.poly-card').forEach(li => {
    const a = li.querySelector('a.poly-component__title, h2 a, a.ui-search-link');
    const t = a ? clean(a.innerText) : clean((li.querySelector('h2') || {}).innerText);
    const href = a ? a.href : null;
    const frac = li.querySelector('.andes-money-amount__fraction');
    const price = frac ? Number(clean(frac.innerText).replace(/\./g, '')) : null;
    const txt = clean(li.innerText);
    out.push({
      title: t,
      price,
      href: href ? href.split('?')[0] : null,
      full: /FULL/.test(txt),
      intl: /Internacional/.test(txt),
      sold: (txt.match(/\+?\s*([\d.]+)\s*vendidos/i) || [])[1] || null,
      seller: (clean((li.querySelector('.poly-component__seller') || {}).innerText) || null),
      raw: txt.slice(0, 200),
    });
  });
  return out;
});

fs.writeFileSync(path.join(OUT, 'search-probe.json'), JSON.stringify(rows, null, 1), 'utf8');
rows.forEach((r, i) => {
  console.log(`${i + 1}. ${r.price} | FULL=${r.full} 跨境=${r.intl} | 售${r.sold} | ${r.title.slice(0, 70)}`);
  console.log(`   ${r.href}`);
});
await page.screenshot({ path: path.join(OUT, 'search-probe.png') });
await ctx.close();
