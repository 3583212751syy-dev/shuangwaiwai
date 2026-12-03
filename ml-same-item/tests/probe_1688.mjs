import { createRequire } from 'node:module';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const kws = (process.argv[2] || '铆螺母枪').split(',');
const prof = process.argv[3] || 'D:/ai-tools/edge-profile-1688';
const ctx = await chromium.launchPersistentContext(prof, {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();
const out = [];
for (const kw of kws) {
  const url = 'https://s.1688.com/selloffer/offer_search.htm?keywords=' + encodeURIComponent(kw);
  let err = null;
  try { await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 }); }
  catch (e) { err = e.message.split('\n')[0]; }
  await page.waitForTimeout(5500);
  const info = await page.evaluate(() => {
    const body = (document.body.innerText || '').replace(/\s+/g, ' ');
    const cards = [];
    document.querySelectorAll('[class*="offer"], [class*="card"], .sm-offer-item, .space-offer-card-box').forEach(el => {
      const t = (el.innerText || '').replace(/\s+/g, ' ').trim();
      if (t && t.length > 20 && t.length < 220 && /¥|￥/.test(t)) cards.push(t);
    });
    return {
      empty: /空空如也/.test(body),
      punish: /验证|滑块|captcha|x5sec/i.test(body),
      cards: [...new Set(cards)].slice(0, 10),
    };
  });
  out.push({ kw, ...info, err });
}
console.log(JSON.stringify(out, null, 1));
await ctx.close();
