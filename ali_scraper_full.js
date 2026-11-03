// 1688 完整抓取器 (需在本机运行: 你的 Edge/蓝鲸 已登录1688)
// 用 channel:'msedge' 复用你已登录的浏览器会话, 抓全成本模型字段:
//   搜索 -> offer卡片(标题/单价/MOQ/链接/卖家) -> 详情页抓 阶梯价 / 规格参数(重量·尺寸·外箱·装箱数) / 运费(发货地·发莆田)
// 输出 JSON 供 cost_model.py 直接消费。
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');

const OUT = 'D:/ai-tools/ali_scrape_out';
// 产品清单: [OE号, 关键词, 售卖单位]
const PRODUCTS = [
  ['F7LZ-7F293-AB', '变速箱档位开关 F150', '个'],
  ['1L3Z-18663-AB', '暖风供水铁水管 F150', '个'],
  ['F4DZ-3517-A', '转向柱上轴承修理包', '套'],
  ['DG511', '点火线圈 F150 林肯', '个'],
  ['SP-546', '铱金火花塞 PZK14F 福特', '支'],
  ['BL3Z-2C204-B', '前ABS轮速传感器 F150', '个'],
  ['DG508', '点火线圈 福特', '个'],
  ['SP-479', '火花塞 福特', '支'],
  ['9L3Z-2C204-A', 'ABS轮速传感器 福特', '个'],
  ['CV6Z-18472-AB', '暖风水管 福特', '个'],
  ['28120-GFC-771', '本田100马达头 74mm', '个'],
];

const UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36';

function norm(s) { return (s || '').toUpperCase().replace(/[^A-Z0-9]/g, ''); }

async function searchOffers(page, kw) {
  const url = 'https://s.1688.com/selloffer/offer_search.htm?keywords=' + encodeURIComponent(kw);
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(5000);
  // 滑块验证码处理：检测到 punish/验证码 时暂停，等用户在窗口中手动通过后继续
  for (let i = 0; i < 180; i++) {
    const u = page.url();
    const bodyHasCaptcha = await page.evaluate(() => /验证码|滑块|安全验证|访问验证|拖动/.test(document.body.innerText)).catch(() => false);
    if (!/punish|x5secdata/.test(u) && !bodyHasCaptcha) break;
    if (i % 4 === 0) console.log('>> 1688 要求滑块验证，请在弹出的 Edge 窗口中拖动滑块完成验证，脚本会自动继续…');
    await page.waitForTimeout(5000);
  }
  // 等待商品卡片出现
  const cards = await page.evaluate(() => {
    const out = [];
    document.querySelectorAll('a[href*="offer.1688.com/offer/"], a[href*="detail.1688.com/offer/"]').forEach(a => {
      const href = a.href || '';
      const m = href.match(/offer[/](\d{9,16})/);
      if (!m) return;
      const box = a.closest('div[class*="offer"], li[class*="offer"], div[class*="item"], div[class*="card"]') || a;
      const txt = (box.innerText || a.innerText || '').replace(/\s+/g, ' ');
      const priceM = txt.match(/[¥￥]\s*([\d]+(?:\.\d+)?)/);
      out.push({ offerId: m[1], href, title: (a.getAttribute('title') || txt).slice(0, 120), priceTxt: priceM ? priceM[1] : '', txt: txt.slice(0, 200) });
    });
    return out.slice(0, 30);
  });
  return cards;
}

async function scrapeDetail(page, offerId) {
  const url = 'https://detail.1688.com/offer/' + offerId + '.html';
  await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 60000 });
  await page.waitForTimeout(4000);
  const d = await page.evaluate(() => {
    const r = { offerId: window.location.pathname.match(/(\d{9,16})/)?.[1] || '', title: '', priceTiers: [], specs: {}, shipping: '', weight: '', size: '', boxSpec: '', packQty: '', seller: '', blocked: false };
    // 标题
    const t = document.querySelector('h1, .title, [class*="title"]');
    r.title = (t && t.innerText || document.title || '').replace(/\s+/g, ' ').trim().slice(0, 150);
    // 阶梯价: 找含 "件" 的数量-价格行
    document.querySelectorAll('*').forEach(el => {
      const s = (el.innerText || '').replace(/\s+/g, ' ').trim();
      const m = s.match(/(\d+)\s*件[^\d¥￥]*[¥￥]\s*([\d.]+)/) || s.match(/[¥￥]\s*([\d.]+)\s*\/\s*(?:件|个|套)\s*(?:\(?≥?\s*(\d+))/);
      if (m && el.children.length === 0 && s.length < 60) {
        const q = s.match(/(\d+)\s*件/); const p = s.match(/[¥￥]\s*([\d.]+)/);
        if (q && p) r.priceTiers.push({ qty: q[1], price: p[1] });
      }
    });
    // 去重阶梯价
    r.priceTiers = r.priceTiers.filter((v, i, a) => a.findIndex(x => x.qty === v.qty && x.price === v.price) === i).slice(0, 8);
    // 规格参数表
    document.querySelectorAll('table, [class*="attribute"], [class*="spec"], [class*="params"]').forEach(tb => {
      tb.querySelectorAll('tr, li, div[class*="row"], dd, dt').forEach(row => {
        const s = (row.innerText || '').replace(/\s+/g, ' ').trim();
        for (const [k, pat] of [['weight', /重量[^:：]*[：:]\s*([\d.]+)\s*(kg|克|g|千克)/i], ['size', /尺寸[^:：]*[：:]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)/], ['boxSpec', /外箱[^:：]*[：:]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)/], ['packQty', /装箱[^:：]*[：:]\s*(\d+)/], ['boxSpec', /包装尺寸[^:：]*[：:]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)\s*[xX×*]\s*([\d.]+)/]]) {
          const m = s.match(pat);
          if (m) r.specs[k] = m.slice(1).join('x');
        }
      });
    });
    // 运费 / 发货地
    const allTxt = document.body.innerText.replace(/\s+/g, ' ');
    const shipM = allTxt.match(/运费[：: ]*([\d.]+)\s*元/) || allTxt.match(/发货地[：: ]*([\u4e00-\u9fa5]+)/) || allTxt.match(/发往[：: ]*([\u4e00-\u9fa5]+)/);
    r.shipping = shipM ? shipM[0].slice(0, 40) : '';
    if (/验证码|滑块|安全验证|访问验证/.test(allTxt)) r.blocked = true;
    // 卖家
    const sell = document.querySelector('[class*="company"], [class*="shop-name"], a[class*="member"]');
    r.seller = sell ? sell.innerText.replace(/\s+/g, ' ').slice(0, 40) : '';
    return r;
  });
  return d;
}

(async () => {
  fs.mkdirSync(OUT, { recursive: true });
  const ctx = await chromium.launchPersistentContext('D:/ai-tools/edge-profile-1688', { channel: 'msedge', headless: false, userAgent: UA, viewport: { width: 1440, height: 900 }, locale: 'zh-CN' });
  await ctx.addInitScript(() => { try { Object.defineProperty(navigator, 'webdriver', { get: () => undefined }); } catch (e) {} });
  const page = ctx.pages()[0] || await ctx.newPage();
  // 登录预热：若搜索页跳转登录，等待用户在弹出窗口中登录 1688，登录后自动继续
  const warmUrl = 'https://s.1688.com/selloffer/offer_search.htm?keywords=' + encodeURIComponent(PRODUCTS[0][0] + ' ' + PRODUCTS[0][1]);
  await page.goto(warmUrl, { waitUntil: 'domcontentloaded', timeout: 60000 }).catch(e => console.log('warm goto fail:', e.message.slice(0, 80)));
  await page.waitForTimeout(4000);
  for (let i = 0; i < 180; i++) {
    const u = page.url();
    const hasOffer = await page.evaluate(() => document.querySelectorAll('a[href*="offer.1688.com/offer/"], a[href*="detail.1688.com/offer/"]').length).catch(() => 0);
    const blocked = await page.evaluate(() => /验证码|滑块|安全验证|访问验证/.test(document.body.innerText)).catch(() => false);
    if (!/login\.(taobao|1688)\.com/.test(u) && !blocked && hasOffer > 0) { console.log('>> 登录态已就绪，开始抓取'); break; }
    if (i % 4 === 0) console.log('>> 请在弹出的 Edge 窗口中登录 1688（扫码或账号密码），登录后脚本自动继续…');
    await page.waitForTimeout(5000);
  }
  const result = {};
  for (const [oe, kw, unit] of PRODUCTS) {
    console.log('=== ' + oe + ' (' + kw + ') ===');
    const cards = await searchOffers(page, oe + ' ' + kw);
    const oeN = norm(oe);
    const matched = cards.filter(c => norm(c.title).includes(oeN) || /福特|F150|本田|Honda|点火线圈|火花塞|ABS|传感器|水管|轴承|变速箱/.test(c.title));
    matched.sort((a, b) => (norm(a.title).includes(oeN) ? 0 : 1) - (norm(b.title).includes(oeN) ? 0 : 1) || (parseFloat(a.priceTxt) || 9) - (parseFloat(b.priceTxt) || 9));
    const top = matched.slice(0, 3);
    const details = [];
    for (const c of top) {
      try { details.push(await scrapeDetail(page, c.offerId)); } catch (e) { console.log('  detail FAIL', c.offerId, e.message.slice(0, 50)); }
      await page.waitForTimeout(1500);
    }
    result[oe] = { kw, unit, offers: matched.slice(0, 12), detail_top: details };
    for (const d of details) console.log('   ', d.title.slice(0, 40), '| 阶梯:', JSON.stringify(d.priceTiers.slice(0,3)), '| 规格:', JSON.stringify(d.specs));
    // 放慢节奏，降低 1688 风控触发概率
    const pause = 8000 + Math.floor(Math.random() * 5000);
    console.log('   wait ' + (pause / 1000).toFixed(0) + 's…');
    await page.waitForTimeout(pause);
  }
  fs.writeFileSync(path.join(OUT, 'ali_full.json'), JSON.stringify(result, null, 2));
  console.log('\n保存 ' + path.join(OUT, 'ali_full.json'));
  await ctx.close();
})();
