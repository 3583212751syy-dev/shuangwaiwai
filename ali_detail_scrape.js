const { chromium } = require('playwright-core');
const fs = require('fs');

const P4P = JSON.parse(fs.readFileSync('D:/ai-tools/ali_scrape_out/ali_p4p_offers.json', 'utf8'));
const OUT = 'D:/ai-tools/ali_scrape_out/ali_detail_offers.json';
// 增量模式：只抓尚未完成的产品
const existing = fs.existsSync(OUT) ? JSON.parse(fs.readFileSync(OUT, 'utf8')) : {};
const OE_ORDER = Object.keys(P4P).filter(oe => !existing[oe] || !existing[oe].candidates || existing[oe].candidates.length === 0);
if (OE_ORDER.length === 0) { console.log('所有产品已抓取完成'); process.exit(0); }
console.log('本次续抓产品:', OE_ORDER.join(', '));

function pickCandidates(oe) {
  const list = (P4P[oe].oe_match || []).filter(o => o.price_single >= 2 && o.price_single <= 999);
  if (list.length >= 2) return list.slice(0, 5);
  return (P4P[oe].oe_match || []).slice(0, 3);
}

function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function parseDetail(body) {
  const out = { blocked: false };
  const norm = body.replace(/\s+/g, ' ');
  if (/验证码|滑块|安全验证|访问验证|拖动滑块/.test(norm)) {
    out.blocked = true;
    return out;
  }
  // 阶梯价: 三模式 —— N起批 | N-N单位 | ≥N单位，单位兼容 台/个/只/件
  const tiers = [];
  const re = /¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*(\d+)\s*[台个只件套]?\s*起批|¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*(\d+)\s*-\s*(\d+)\s*[台个只件套]|¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*≥\s*(\d+)\s*[台个只件套]/g;
  let m;
  while ((m = re.exec(norm)) !== null) {
    if (m[1] !== undefined) tiers.push({ price: parseFloat(m[1]), min: parseInt(m[2]), max: null });
    else if (m[3] !== undefined) tiers.push({ price: parseFloat(m[3]), min: parseInt(m[4]), max: parseInt(m[5]) });
    else tiers.push({ price: parseFloat(m[6]), min: parseInt(m[7]), max: null });
    if (tiers.length >= 6) break;
  }
  // 去重（避免同一档被多模式重复捕获）并排序
  const seen = new Set();
  const uniq = tiers.filter(t => {
    const k = `${t.price}_${t.min}_${t.max}`;
    if (seen.has(k)) return false;
    seen.add(k);
    return true;
  });
  if (uniq.length) out.tiers = uniq;
  const inv = norm.match(/库存\s*(\d+)\s*[台个只件套]/); if (inv) out.stock = parseInt(inv[1]);
  const ship = norm.match(/运费\s*[¥￥]\s*([\d.]+)\s*起/); if (ship) out.ship_fee = parseFloat(ship[1]);
  const loc = norm.match(/([\u4e00-\u9fa5A-Za-z0-9]{2,12})\s*送至\s*[\u4e00-\u9fa5A-Za-z0-9]{2,12}/); if (loc) out.deliver_from = loc[1];
  const w = norm.match(/重量\(g\)\s*(\d+)/); if (w) out.weight_g = parseInt(w[1]);
  const rel = norm.match(/承诺\s*(\d+)\s*天发货/); if (rel) out.ship_days = parseInt(rel[1]);
  // 商品属性区间
  const attrSec = norm.split('商品属性')[1] || '';
  const attrTxt = attrSec.split('包装信息')[0] || '';
  const brand = attrTxt.match(/品牌\s*([\u4e00-\u9fa5A-Za-z0-9]{1,20})/); if (brand) out.brand = brand[1];
  const model = attrTxt.match(/型号\s*([\u4e00-\u9fa5A-Za-z0-9-]{1,30})/); if (model) out.model = model[1];
  const fit = attrTxt.match(/适配车型\s*([\u4e00-\u9fa5A-Za-z0-9]{1,30})/); if (fit) out.fit_car = fit[1];
  return out;
}

(async () => {
  const ctx = await chromium.launchPersistentContext('D:/ai-tools/edge-profile-1688', { channel: 'msedge', headless: true, viewport: { width: 1440, height: 900 }, locale: 'zh-CN' });
  const page = ctx.pages()[0] || await ctx.newPage();
  const results = existing;
  for (const oe of OE_ORDER) {
    const cands = pickCandidates(oe);
    results[oe] = { oe, kw: P4P[oe].kw, candidates: [] };
    for (const c of cands) {
      const url = c.link || `https://detail.1688.com/offer/${c.offer_id}.html`;
      console.log(`[${oe}] 抓详情 ${c.offer_id} (p4p价${c.price_single}) ...`);
      try {
        await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
        await page.waitForTimeout(4500);
        // 滚动触发懒加载
        for (let i = 0; i < 5; i++) { await page.evaluate(() => window.scrollBy(0, 1000)); await page.waitForTimeout(500); }
        await page.waitForTimeout(1500);
        let body = await page.evaluate(() => (document.body.innerText || ''));
        let parsed = parseDetail(body);
        // 滑块等待：循环检测，最多 180s，提示用户手动拖
        let waited = 0;
        while (parsed.blocked && waited < 180) {
          console.log(`  被滑块拦截，请在浏览器窗口手动拖动滑块通过（已等待${waited}s）...`);
          await page.waitForTimeout(5000);
          waited += 5;
          body = await page.evaluate(() => (document.body.innerText || ''));
          parsed = parseDetail(body);
        }
        const item = {
          offer_id: c.offer_id,
          title: (await page.title()).slice(0, 120),
          p4p_price: c.price_single,
          seller: c.seller,
          ...parsed,
        };
        results[oe].candidates.push(item);
        console.log(`  → ${item.blocked ? '仍被拦截' : 'OK'} 阶梯${item.tiers ? item.tiers.map(t => `${t.price}元/${t.min}${t.max ? '-' + t.max : '+'}台`).join(', ') : '无'} 库存${item.stock ?? '-'} 运费${item.ship_fee ?? '-'}`);
      } catch (e) {
        console.log(`  → 访问失败: ${e.message.slice(0, 80)}`);
        results[oe].candidates.push({ offer_id: c.offer_id, error: e.message.slice(0, 120) });
      }
      await sleep(3000 + Math.random() * 2500);
    }
    fs.writeFileSync(OUT, JSON.stringify(results, null, 2));
  }
  await ctx.close();
  console.log('保存 ' + OUT);
})();
