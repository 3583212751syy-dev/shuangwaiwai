// 诊断4：热销品页面上找 FULL / 跨境 的确定标记
import { createRequire } from 'node:module';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');
const os = require('node:os');
const fs = require('node:fs');

const ctx = await chromium.launchPersistentContext(os.tmpdir() + '/mlx-probe-profile', {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
  args: ['--no-first-run', '--no-default-browser-check']
});
const page = await ctx.newPage();
const out = [];
for (const kw of ['audifonos-bluetooth', 'foco-led']) {
  await page.goto('https://listado.mercadolibre.com.mx/' + kw, { waitUntil: 'domcontentloaded', timeout: 45000 });
  await page.waitForTimeout(3500);
  const link = await page.evaluate(() => {
    for (const a of document.querySelectorAll('a.poly-component__title, a.ui-search-link')) {
      const h = (a.getAttribute('href') || '').split('#')[0];
      if (/\/MLM-?\d{6,}/.test(h) && !/\/p\//.test(h)) return h;
    }
    return null;
  });
  if (!link) continue;
  await page.goto(link, { waitUntil: 'domcontentloaded', timeout: 45000 });
  await page.waitForTimeout(4500);
  const d = await page.evaluate(() => {
    const shipEl = document.querySelector('.xprod-lib-shipping-section, .ui-pdp-container__row--shipping-section, [class*="shipping-section"]');
    const ful = [...document.querySelectorAll('[class*="fulfillment"], img[src*="full"], img[alt*="ull" i]')]
      .slice(0, 6).map(e => ({ tag: e.tagName, cls: (e.className || '').toString().slice(0, 60), src: (e.src || '').slice(-70), alt: e.getAttribute('alt') }));
    const txt = document.body.innerText.replace(/\s+/g, ' ');
    return {
      url: location.href,
      shipText: shipEl ? shipEl.innerText.replace(/\s+/g, ' ').slice(0, 220) : null,
      shipImgs: shipEl ? [...shipEl.querySelectorAll('img')].map(i => ({ alt: i.getAttribute('alt'), src: (i.src || '').slice(-60) })).slice(0, 4) : [],
      ful,
      hitsFull: (txt.match(/.{0,45}(?:FULL|Full|Enviado por Mercado Libre).{0,45}/g) || []).slice(0, 4),
      hitsIntl: (txt.match(/.{0,40}(?:Internacional|extranjero).{0,40}/g) || []).slice(0, 3)
    };
  });
  out.push(d);
  console.log('=== ' + d.url.slice(28, 66));
  console.log('SHIP: ' + d.shipText);
  console.log('SHIP_IMGS: ' + JSON.stringify(d.shipImgs));
  console.log('FUL_NODES: ' + JSON.stringify(d.ful));
  console.log('HITS_FULL: ' + JSON.stringify(d.hitsFull));
  console.log('HITS_INTL: ' + JSON.stringify(d.hitsIntl));
}
fs.writeFileSync('D:/ai-tools/ml-same-item/test-artifacts/probe4.json', JSON.stringify(out, null, 2));
await ctx.close();
