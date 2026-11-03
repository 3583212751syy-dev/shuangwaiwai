const { chromium } = require('playwright-core');
const fs = require('fs');

const OUT = 'D:/ai-tools/ali_scrape_out/ali_detail_offers.json';
// F4DZ 真实价候选（来自扩展关键词搜索）
const CAND = [
  { offer_id: '1029894685962', price: 18.0, seller: '瑞安市虹光' },
  { offer_id: '998193441789', price: 18.88, seller: '宏逸汽配实力工厂' },
  { offer_id: '742414704042', price: 20.0, seller: '广州汇顺汽车用品商行' },
  { offer_id: '741001699712', price: 20.0, seller: '广州德扬汽车配件商行' },
  { offer_id: '1056278124531', price: 22.0, seller: '广州百速配' },
  { offer_id: '1066273798982', price: 31.0, seller: '裕鹏threethings' },
];
function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

function parseDetail(body) {
  const out = { blocked: false };
  const norm = body.replace(/\s+/g, ' ');
  if (/验证码|滑块|安全验证|访问验证|拖动滑块/.test(norm)) { out.blocked = true; return out; }
  const tiers = [];
  const re = /¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*(\d+)\s*[台个只件套]?\s*起批|¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*(\d+)\s*-\s*(\d+)\s*[台个只件套]|¥\s*(\d+(?:\.\d+)?)\s*\.\d+\s*≥\s*(\d+)\s*[台个只件套]/g;
  let m;
  while ((m = re.exec(norm)) !== null) {
    if (m[1] !== undefined) tiers.push({ price: parseFloat(m[1]), min: parseInt(m[2]), max: null });
    else if (m[3] !== undefined) tiers.push({ price: parseFloat(m[3]), min: parseInt(m[4]), max: parseInt(m[5]) });
    else tiers.push({ price: parseFloat(m[6]), min: parseInt(m[7]), max: null });
    if (tiers.length >= 6) break;
  }
  const seen = new Set();
  const uniq = tiers.filter(t => { const k = `${t.price}_${t.min}_${t.max}`; if (seen.has(k)) return false; seen.add(k); return true; });
  if (uniq.length) out.tiers = uniq;
  const inv = norm.match(/库存\s*(\d+)\s*[台个只件套]/); if (inv) out.stock = parseInt(inv[1]);
  const ship = norm.match(/运费\s*[¥￥]\s*([\d.]+)\s*起/); if (ship) out.ship_fee = parseFloat(ship[1]);
  const loc = norm.match(/([\u4e00-\u9fa5A-Za-z0-9]{2,12})\s*送至\s*[\u4e00-\u9fa5A-Za-z0-9]{2,12}/); if (loc) out.deliver_from = loc[1];
  const w = norm.match(/重量\(g\)\s*(\d+)/); if (w) out.weight_g = parseInt(w[1]);
  const rel = norm.match(/承诺\s*(\d+)\s*天发货/); if (rel) out.ship_days = parseInt(rel[1]);
  return out;
}

(async () => {
  const ctx = await chromium.launchPersistentContext('D:/ai-tools/edge-profile-1688', { channel: 'msedge', headless: true, viewport: { width: 1440, height: 900 }, locale: 'zh-CN' });
  const page = ctx.pages()[0] || await ctx.newPage();
  const data = JSON.parse(fs.readFileSync(OUT, 'utf8'));
  data['F4DZ-3517-A'].candidates = [];
  for (const c of CAND) {
    const url = `https://detail.1688.com/offer/${c.offer_id}.html`;
    console.log(`[F4DZ] 抓详情 ${c.offer_id} (p4p价${c.price}) ...`);
    try {
      await page.goto(url, { waitUntil: 'domcontentloaded', timeout: 45000 });
      await page.waitForTimeout(4500);
      for (let i = 0; i < 5; i++) { await page.evaluate(() => window.scrollBy(0, 1000)); await page.waitForTimeout(500); }
      await page.waitForTimeout(1500);
      let body = await page.evaluate(() => (document.body.innerText || ''));
      let parsed = parseDetail(body);
      let waited = 0;
      while (parsed.blocked && waited < 180) {
        console.log(`  被滑块拦截，请在浏览器窗口手动拖动滑块通过（已等待${waited}s）...`);
        await page.waitForTimeout(5000);
        waited += 5;
        body = await page.evaluate(() => (document.body.innerText || ''));
        parsed = parseDetail(body);
      }
      const item = { offer_id: c.offer_id, title: (await page.title()).slice(0, 120), p4p_price: c.price, seller: c.seller, ...parsed };
      data['F4DZ-3517-A'].candidates.push(item);
      console.log(`  → ${item.blocked ? '仍被拦截' : 'OK'} 阶梯${item.tiers ? item.tiers.map(t => `${t.price}元/${t.min}${t.max ? '-' + t.max : '+'}台`).join(', ') : '无'} 库存${item.stock ?? '-'} 运费${item.ship_fee ?? '-'} 发货${item.deliver_from ?? '-'}`);
    } catch (e) {
      console.log(`  → 访问失败: ${e.message.slice(0, 80)}`);
      data['F4DZ-3517-A'].candidates.push({ offer_id: c.offer_id, error: e.message.slice(0, 120) });
    }
    fs.writeFileSync(OUT, JSON.stringify(data, null, 2));
    await sleep(3000 + Math.random() * 2500);
  }
  await ctx.close();
  console.log('F4DZ 更新保存完成');
})();
