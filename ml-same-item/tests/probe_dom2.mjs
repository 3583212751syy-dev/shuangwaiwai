// 诊断2：从列表页取真实商品，探测价格/FULL/卖家的可靠选择器
import { createRequire } from 'node:module';
import fs from 'node:fs';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');
const os = require('node:os');

const ctx = await chromium.launchPersistentContext(os.tmpdir() + '/mlx-probe-profile', {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
  args: ['--no-first-run', '--no-default-browser-check']
});
const page = await ctx.newPage();
await page.goto('https://listado.mercadolibre.com.mx/remache-tuerca', { waitUntil: 'domcontentloaded', timeout: 45000 });
await page.waitForTimeout(4000);

const links = await page.evaluate(() => {
  const out = [];
  for (const a of document.querySelectorAll('a.ui-search-link, a.poly-component__title, li.ui-search-layout__item a')) {
    const h = a.getAttribute('href') || '';
    if (/\/MLM-?\d{6,}/.test(h) && !/\/p\//.test(h)) out.push(h);
    if (out.length >= 5) break;
  }
  return [...new Set(out)];
});
console.log('ITEM_LINKS=' + JSON.stringify(links));

const results = [];
for (const url of links.slice(0, 3)) {
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
  await page.waitForTimeout(4500);
  const d = await page.evaluate(() => {
    const t = s => { const e = document.querySelector(s); return e ? e.textContent.trim().replace(/\s+/g, ' ') : null; };
    const all = s => [...document.querySelectorAll(s)].slice(0, 5).map(e => e.textContent.trim().replace(/\s+/g, ' ').slice(0, 90));
    const ld = [...document.querySelectorAll('script[type="application/ld+json"]')]
      .map(s => { try { return JSON.parse(s.textContent); } catch (e) { return null; } }).filter(Boolean);
    const prod = ld.flatMap(x => Array.isArray(x) ? x : [x]).find(x => x && x['@type'] === 'Product');
    // 找“含 FULL 或 Enviado por”的元素
    const fullNodes = [];
    for (const el of document.querySelectorAll('div,span,p,li,a')) {
      const tx = (el.innerText || '').trim();
      if (!tx || tx.length > 160) continue;
      if (/\bFULL\b|Enviado por Mercado Libre|Llega gratis|Env[ií]o gratis/.test(tx)) {
        fullNodes.push({ cls: (el.className || '').toString().slice(0, 90), tag: el.tagName, tx: tx.replace(/\s+/g, ' ').slice(0, 110) });
        if (fullNodes.length >= 6) break;
      }
    }
    return {
      url: location.href,
      h1: t('h1'),
      ldPrice: prod ? (prod.offers?.price ?? prod.offers?.[0]?.price) : null,
      ldSeller: prod ? (prod.offers?.seller?.name ?? prod.offers?.[0]?.seller?.name ?? null) : null,
      priceSecond: t('.ui-pdp-price__second-line'),
      pricePrev: all('.andes-money-amount--previous'),
      sellerCls: all('[class*="seller"]').slice(0, 3),
      perfilLinks: all('a[href*="/perfil"]').slice(0, 3),
      fullNodes,
      hasBuybox: !!document.querySelector('.ui-pdp-buybox, .ui-pdp-actions, [data-testid="buybox"]'),
      bodyHasFull: /\bFULL\b/.test(document.body.innerText.slice(0, 20000))
    };
  });
  results.push(d);
  console.log('--- ' + url.slice(-40) + ' price=' + d.ldPrice + ' seller=' + d.ldSeller + ' full=' + d.bodyHasFull);
  console.log(JSON.stringify(d.fullNodes.slice(0, 4), null, 1));
  console.log('sellerCls=' + JSON.stringify(d.sellerCls) + ' perfil=' + JSON.stringify(d.perfilLinks));
}
fs.writeFileSync('D:/ai-tools/ml-same-item/test-artifacts/probe2.json', JSON.stringify(results, null, 2));
await ctx.close();
