// 采集单个美客多商品页的真实字段（真实 Edge + 真实页面，不用模拟数据）
import { createRequire } from 'node:module';
import fs from 'node:fs';
import path from 'node:path';
import os from 'node:os';

const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const URL_ = process.argv[2];
const OUT = 'D:/ai-tools/ml-same-item/test-artifacts';
fs.mkdirSync(OUT, { recursive: true });

const prof = path.join(os.tmpdir(), 'mlx-probe-profile');
const ctx = await chromium.launchPersistentContext(prof, {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
});
const page = await ctx.newPage();

try { await page.goto(URL_, { waitUntil: 'domcontentloaded', timeout: 60000 }); }
catch (e) { console.log('goto warn: ' + e.message.split('\n')[0]); }
await page.waitForTimeout(5500);

const d = await page.evaluate(() => {
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const pick = sel => { const e = document.querySelector(sel); return e ? clean(e.innerText) : null; };

  // JSON-LD Product
  let prod = null;
  document.querySelectorAll('script[type="application/ld+json"]').forEach(s => {
    try {
      const j = JSON.parse(s.textContent);
      const arr = Array.isArray(j) ? j : (j['@graph'] || [j]);
      arr.forEach(o => { if (!prod && o && o['@type'] === 'Product') prod = o; });
    } catch (e) {}
  });
  const off = prod && prod.offers ? (Array.isArray(prod.offers) ? prod.offers[0] : prod.offers) : null;

  // 规格表：逐行 kv
  const specs = [];
  document.querySelectorAll('table tr').forEach(tr => {
    const th = tr.querySelector('th, td:first-child');
    const td = tr.querySelector('td:last-child');
    const t = th ? clean(th.innerText) : '';
    const v = td ? clean(td.innerText) : '';
    if (t && v && t !== v && t.length < 60 && v.length < 120) specs.push([t, v]);
  });
  document.querySelectorAll('.ui-pdp-specs__table, [class*="specs"] li, [class*="specification"] li').forEach(el => {
    const t = clean(el.innerText);
    if (t && t.length < 120) specs.push(['row', t]);
  });

  // 购买区文本（FULL / 跨境 / 分期）
  const buy = document.querySelector('.ui-pdp-buybox, [class*="buybox"], .ui-pdp-actions, [class*="shipping"]');
  const ful = document.querySelector('[class*="fulfillment-info"]');

  // 描述
  const descEl = document.querySelector('.ui-pdp-description__content, [class*="description__content"]');

  // 主图
  const imgs = [];
  document.querySelectorAll('.ui-pdp-gallery img, figure img, img[data-zoom-image]').forEach(el => {
    const u = el.getAttribute('data-zoom-image') || el.getAttribute('data-src') || el.currentSrc || el.src;
    if (u) imgs.push(u);
  });

  return {
    finalUrl: location.href,
    h1: pick('h1'),
    ldTitle: prod ? prod.name : null,
    ldPrice: off ? off.price : null,
    ldCurrency: off ? off.priceCurrency : null,
    ldBrand: prod && prod.brand ? (prod.brand.name || prod.brand) : null,
    ldWeight: prod && prod.weight ? prod.weight : null,
    ldSize: prod && prod.size ? prod.size : null,
    ldImageCount: prod ? (Array.isArray(prod.image) ? prod.image.length : (prod.image ? 1 : 0)) : 0,
    domPrice: pick('.ui-pdp-price__second-line .andes-money-amount__fraction') ||
              pick('.ui-pdp-price .andes-money-amount__fraction'),
    origPrice: pick('.ui-pdp-price__original-value .andes-money-amount__fraction'),
    seller: pick('[class*="seller"]'),
    sellerOld: pick('.ui-pdp-seller__link-trigger-button'),
    fulfillText: ful ? clean(ful.innerText) : null,
    buyText: buy ? clean(buy.innerText).slice(0, 300) : null,
    specs: specs.slice(0, 40),
    desc: descEl ? clean(descEl.innerText).slice(0, 1200) : null,
    imgs: [...new Set(imgs)].slice(0, 12),
    hasBuybox: !!document.querySelector('.ui-pdp-buybox, [class*="buybox"], .ui-pdp-actions'),
    bodyHasLoginWall: /Para continuar, ingresa/.test(document.body.innerText || ''),
  };
});

fs.writeFileSync(path.join(OUT, 'item-probe.json'), JSON.stringify(d, null, 1), 'utf8');
await page.screenshot({ path: path.join(OUT, 'item-probe.png'), fullPage: false });
console.log(JSON.stringify(d, null, 1));
await ctx.close();
