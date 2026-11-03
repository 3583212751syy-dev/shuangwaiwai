/**
 * ali_vision_capture.js — 蓝鲸(已登录)1688 视觉采集器
 * 复用 edge_profile_lanjing 已登录会话，逐条打开 1688 详情页，
 * 截全页图 + 规格参数/价格区截图 + 抽取可见文本，落盘 ali_vision_out/<OE>/
 * 产出：full.png / spec.png / raw_text.txt / meta.json  → 供 AI 视觉抽取
 *
 * 用法：node ali_vision_capture.js [items.json]
 *   items.json: [{ "oe": "DG511", "url": "https://detail.1688.com/xxx.html" }, ...]
 *   不传参则读同目录 items_sample.json
 */
const { chromium } = require('playwright-core');
const fs = require('fs');
const path = require('path');

const PROFILE = 'C:/Users/Administrator/WorkBuddy/接口/edge_profile_lanjing';
const OUT_ROOT = 'D:/ai-tools/ali_vision_out';
const sleep = ms => new Promise(r => setTimeout(r, ms));

(async () => {
  const argPath = process.argv[2] || path.join(__dirname, 'items.json');
  if (!fs.existsSync(argPath)) {
    console.error('缺少 items 文件: ' + argPath);
    process.exit(1);
  }
  const items = JSON.parse(fs.readFileSync(argPath, 'utf-8'));
  fs.mkdirSync(OUT_ROOT, { recursive: true });

  const browser = await chromium.launchPersistentContext(PROFILE, {
    channel: 'msedge',
    headless: false,
    args: ['--no-sandbox', '--window-position=3000,3000'],
    locale: 'zh-CN',
    viewport: { width: 1440, height: 900 }
  });
  const page = await browser.newPage();

  for (const it of items) {
    const oe = (it.oe || 'item').replace(/[\\/:*?"<>|]/g, '_');
    const dir = path.join(OUT_ROOT, oe);
    fs.mkdirSync(dir, { recursive: true });
    console.log('>> ' + oe + ' ' + (it.url || ''));
    try {
      await page.goto(it.url, { waitUntil: 'domcontentloaded', timeout: 60000 });
      await sleep(8000); // 等 JS 渲染阶梯价/规格

      // 全页截图
      await page.screenshot({ path: path.join(dir, 'full.png'), fullPage: false });

      // 规格参数区截图（优先找含"规格/参数/重量/装箱/运费"的区块容器）
      await page.evaluate(() => window.scrollTo(0, 800)).catch(() => {});
      await sleep(1500);
      const specEl = await page.$('[class*="spec"], [class*="param"], [class*="attr"], [data-spm-anchor-id*="spec"], .obj-content, .content-wrapper');
      if (specEl) {
        try { await specEl.screenshot({ path: path.join(dir, 'spec.png') }); } catch (e) {}
      }
      // 价格/阶梯区截图（顶部区块）
      const priceEl = await page.$('[class*="price"], [class*="sku"], .price-sku-container');
      if (priceEl) {
        try { await priceEl.screenshot({ path: path.join(dir, 'price.png') }); } catch (e) {}
      }

      // 可见文本（供规则层 regex 直抽，零成本）
      const text = await page.evaluate(() => (document.body.innerText || ''));
      fs.writeFileSync(path.join(dir, 'raw_text.txt'), text, 'utf-8');

      fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify({
        oe, url: it.url, captured_at: new Date().toISOString(),
        title: await page.title()
      }, null, 2), 'utf-8');
      console.log('   saved -> ' + dir);
    } catch (e) {
      console.log('   ERR ' + e.message);
      fs.writeFileSync(path.join(dir, 'meta.json'), JSON.stringify({ oe, url: it.url, error: e.message }, null, 2), 'utf-8');
    }
    await sleep(3000 + Math.random() * 2000); // 防风控间隔
  }

  await browser.close();
  console.log('DONE. 输出目录: ' + OUT_ROOT);
})().catch(e => { console.error('FATAL', e.message); process.exit(1); });
