import { createRequire } from 'node:module';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const img = process.argv[2];
const prof = process.argv[3] || 'D:/ai-tools/edge-profile-1688';
const url = 'https://s.1688.com/youyuan/index.htm?tab=imageSearch&imageType=oss&imageAddress=' + encodeURIComponent(img);

const ctx = await chromium.launchPersistentContext(prof, {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();
let err = null;
try { await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 }); }
catch (e) { err = e.message.split('\n')[0]; }
await page.waitForTimeout(7000);

const info = await page.evaluate(() => {
  const body = (document.body.innerText || '').replace(/\s+/g, ' ');
  const cards = [];
  document.querySelectorAll('[class*="offer"], [class*="card"], .sm-offer-item, [data-h5-type="offerCard"]').forEach(el => {
    const t = (el.innerText || '').replace(/\s+/g, ' ').trim();
    if (t && t.length > 15 && t.length < 260 && /¥|￥/.test(t)) {
      const a = el.querySelector('a[href*="offer"]') || el.closest('a[href*="offer"]');
      cards.push({ t, href: a ? a.href : null });
    }
  });
  const seen = new Set(), uniq = [];
  for (const c of cards) {
    const k = c.t.slice(0, 40);
    if (!seen.has(k)) { seen.add(k); uniq.push(c); }
  }
  return {
    title: document.title,
    punish: /验证|滑块|captcha|x5sec|punish/i.test(body),
    empty: /空空如也|没有找到/.test(body),
    login: /请登录|立即登录/.test(body),
    bodyHead: body.slice(0, 260),
    cards: uniq.slice(0, 12),
  };
});
info.err = err;
info.url = url.slice(0, 160);
console.log(JSON.stringify(info, null, 1));
await ctx.close();
