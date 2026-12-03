// 诊断3：只搜 FULL 商品，找 FULL 标记的可靠位置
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
for (const s of [
  'https://listado.mercadolibre.com.mx/remache-tuerca_Envio_Full',
  'https://listado.mercadolibre.com.mx/tuerca-remachable_Envio_Full'
]) {
  try {
    await page.goto(s, { waitUntil: 'domcontentloaded', timeout: 45000 });
  } catch (e) {
    console.log('GOTO_RETRY ' + s + ' -> ' + e.message.split('\n')[0]);
    await page.waitForTimeout(1500);
    try { await page.goto(s, { waitUntil: 'load', timeout: 45000 }); } catch (e2) { console.log('GIVE_UP ' + e2.message.split('\n')[0]); continue; }
  }
  await page.waitForTimeout(3500);
  const cards = await page.evaluate(() => {
    return [...document.querySelectorAll('li.ui-search-layout__item')].slice(0, 4).map(li => {
      const a = li.querySelector('a.ui-search-link, a.poly-component__title');
      return {
        href: (a?.getAttribute('href') || '').split('#')[0],
        txt: (li.innerText || '').replace(/\s+/g, ' ').slice(0, 90),
        hasFullWord: /\bFULL\b|Full/.test(li.innerText || '')
      };
    });
  });
  console.log('SEARCH ' + s.split('/').pop());
  console.log(JSON.stringify(cards, null, 1));
  const target = cards.find(c => /MLM-?\d{6,}/.test(c.href) && !/\/p\//.test(c.href));
  if (!target) continue;
  await page.goto(target.href, { waitUntil: 'domcontentloaded', timeout: 45000 });
  await page.waitForTimeout(4500);
  const d = await page.evaluate(() => {
    const out = { url: location.href, fullNodes: [], imgs: [] };
    for (const el of document.querySelectorAll('div,span,p,li,img,a')) {
      const tx = (el.tagName === 'IMG' ? (el.alt || '') : (el.innerText || '')).trim();
      if (!tx || tx.length > 200) continue;
      if (/\bFULL\b|Full\b|Enviado por Mercado Libre|desde el extranjero|Internacional/i.test(tx)) {
        out.fullNodes.push({
          tag: el.tagName,
          cls: (el.className || '').toString().slice(0, 80),
          alt: el.getAttribute && el.getAttribute('alt'),
          src: el.tagName === 'IMG' ? (el.src || '').slice(-60) : null,
          tx: tx.replace(/\s+/g, ' ').slice(0, 120)
        });
        if (out.fullNodes.length >= 8) break;
      }
    }
    out.bodySnippet = document.body.innerText.replace(/\s+/g, ' ').match(/.{0,60}(?:FULL|Full).{0,60}/g)?.slice(0, 5) || [];
    return out;
  });
  console.log('--- ITEM ' + d.url.slice(30, 70));
  console.log(JSON.stringify(d.fullNodes.slice(0, 6), null, 1));
  console.log('SNIPPET ' + JSON.stringify(d.bodySnippet));
  fs.writeFileSync('D:/ai-tools/ml-same-item/test-artifacts/probe3.json', JSON.stringify(d, null, 2));
  break;
}
await ctx.close();
