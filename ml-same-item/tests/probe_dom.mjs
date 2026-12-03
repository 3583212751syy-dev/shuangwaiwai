// 诊断：在真实商品页上抓取各字段的候选值，用于校准选择器
import { createRequire } from 'node:module';
import fs from 'node:fs';
const require = createRequire('D:/ai-tools/');
const { chromium } = require('playwright-core');

const URL_ = process.argv[2] || 'https://articulo.mercadolibre.com.mx/MLM-3266931853';
const ctx = await chromium.launchPersistentContext(require('node:os').tmpdir() + '/mlx-probe-profile', {
  channel: 'msedge', headless: false, viewport: { width: 1500, height: 950 },
  args: ['--no-first-run', '--no-default-browser-check']
});
const page = await ctx.newPage();
await page.goto(URL_, { waitUntil: 'domcontentloaded', timeout: 45000 });
await page.waitForTimeout(5000);

const d = await page.evaluate(() => {
  const t = s => { const e = document.querySelector(s); return e ? e.textContent.trim().replace(/\s+/g, ' ').slice(0, 120) : null; };
  const all = s => [...document.querySelectorAll(s)].slice(0, 6).map(e => e.textContent.trim().replace(/\s+/g, ' ').slice(0, 80));
  const ld = (() => {
    const list = [...document.querySelectorAll('script[type="application/ld+json"]')];
    const out = [];
    for (const s of list) { try { const j = JSON.parse(s.textContent); out.push(j); } catch (e) { } }
    return out;
  })();
  // 主图册所有 img
  const gal = [...document.querySelectorAll('.ui-pdp-gallery img, figure.ui-pdp-gallery__figure img')].map(i => ({
    src: (i.getAttribute('data-zoom-image') || i.currentSrc || i.src || '').slice(0, 140),
    nw: i.naturalWidth, nh: i.naturalHeight
  }));
  return {
    h1: t('h1.ui-pdp-title'),
    priceLine: t('.ui-pdp-price__second-line'),
    priceFraction: t('.ui-pdp-price .andes-money-amount__fraction'),
    priceMain: all('.ui-pdp-price .andes-money-amount__fraction').slice(0, 3),
    sellerCand: {
      a: t('.ui-pdp-seller__link-trigger-button'),
      b: t('.ui-pdp-seller__header__title'),
      c: all('a[href*="/perfil/"]'),
      d: all('[class*="seller"]')
    },
    shipCand: {
      box: t('.ui-pdp-shipping'),
      testid: t('[data-testid="shipping-summary"]'),
      media: all('.ui-pdp-media__body').slice(0, 4),
      highlights: all('.ui-pdp-highlighted-shipping'),
      buybox: (t('.ui-pdp-buybox') || '').slice(0, 400)
    },
    buyboxFull: (document.querySelector('.ui-pdp-buybox')?.innerText || '').replace(/\s+/g, ' ').slice(0, 700),
    ldType: ld.map(x => x['@type']),
    ldPrice: ld.filter(x => x['@type'] === 'Product').map(x => ({ name: x.name, price: x.offers?.price || x.offers?.[0]?.price, imgN: (Array.isArray(x.image) ? x.image.length : 1) })),
    galImgCount: gal.length,
    gal: gal.slice(0, 12),
    ogImage: document.querySelector('meta[property="og:image"]')?.content || null
  };
});
console.log(JSON.stringify(d, null, 2));
fs.writeFileSync('D:/ai-tools/ml-same-item/test-artifacts/probe.json', JSON.stringify(d, null, 2));
await ctx.close();
