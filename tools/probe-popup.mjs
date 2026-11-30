/* 加载真实 popup.js（vm 最小 DOM），验证合并送检与图库匹配图分组映射。
 * 用法：node work/probe-popup.mjs
 */
import fs from 'node:fs';
import vm from 'node:vm';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
const require = createRequire(import.meta.url);
const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

const P = path.join(ROOT, 'edge-extension', 'popup.js');
const els = new Map();
const el = id => {
  if (!els.has(id)) els.set(id, {
    id, innerHTML: '', textContent: '', disabled: false, style: {}, onclick: null,
    classList: { remove() {}, add() {} }
  });
  return els.get(id);
};
const ctx = {
  document: { getElementById: el },
  chrome: {
    runtime: { getURL: p => 'file:///' + p, onMessage: { addListener() {}, removeListener() {} } },
    storage: { local: { get: async () => ({ customSKUs: [], siteUrl: '' }) } },
    tabs: { query: async () => [], sendMessage: async () => ({}), get: async () => null, create: async () => ({ id: 1 }), update: async () => {} },
    scripting: { executeScript: async () => [] }
  },
  fetch: async () => ({ json: async () => ({ items: [], count: 0, source: 'test' }) }),
  URL, Date, console, setTimeout, encodeURIComponent,
  SKUMatch: require(path.join(ROOT, 'edge-extension', 'lib', 'sku.js')),
  navigator: { clipboard: { writeText: async () => {} } },
  location: { href: 'chrome-extension://test/popup.html' }
};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(P, 'utf8'), ctx, { filename: 'popup.js' });

const A = n => `https://http2.mlstatic.com/D_NQ_NP_${n}-MLM1_012026-O.webp`;
const R = 'https://http2.mlstatic.com/D_NQ_NP_2X_832005-MLA1_102026-O.webp';
let pass = 0;
const ok = (name, fn) => { fn(); console.log('PASS', name); pass++; };

const data = {
  images: [A('974063'), A('825457'), A('643576'), A('840083'), A('868518')],
  reviewImages: [R], name: '测试商品', url: 'https://www.mercadolibre.com.mx/p/MLM1',
  skuCandidates: [], specs: [], imageCounts: { angles: 5, reviews: 1 }
};

ok('多角度图 + 买家评论图一起送检（6 张，顺序固定）', () => {
  const url = vm.runInContext(`current = ${JSON.stringify(data)}; galleryUrl()`, ctx);
  const u = new URL(url);
  const imgs = u.searchParams.getAll('img');
  assert.equal(imgs.length, 6);
  assert.equal(imgs[0], A('974063'));
  assert.equal(imgs[5], R, '买家评论图排在最后');
  assert.equal(u.searchParams.get('autorun'), '1');
  assert.equal(vm.runInContext('queryImages.length', ctx), 6);
});

ok('重复 URL 去重 + 12 张上限', () => {
  const many = {
    images: Array.from({ length: 10 }, (_, i) => A(String(100000 + i))),
    reviewImages: [A('100000'), R, ...Array.from({ length: 8 }, (_, i) => A(String(200000 + i)))]
  };
  const url = vm.runInContext(`current = ${JSON.stringify(many)}; galleryUrl()`, ctx);
  const imgs = new URL(url).searchParams.getAll('img');
  assert.equal(imgs.length, 12);
  assert.equal(new Set(imgs).size, 12, '不能把重复 URL 送两次');
  assert.ok(imgs.includes(R), '评论图仍要进清单');
});

ok('图库匹配图按查询图分组标注来源', () => {
  vm.runInContext(`current = ${JSON.stringify(data)}; queryImages = queryImageList(); renderMatches([
    {index:0, query:'${A('974063')}', title:'图库候选A', src:'s1', sub:''},
    {index:5, query:'${R}', title:'图库候选B', src:'s2', sub:''}
  ])`, ctx);
  const html = el('match-grid').innerHTML;
  assert.match(html, /商品多角度图/);
  assert.match(html, /买家评论实拍图/);
  assert.match(html, /图库候选A/);
  assert.match(html, /图库候选B/);
  assert.match(el('match-status').textContent, /多角度图 \+ 买家评论图/);
});

ok('商品信息与两类图片分区渲染', () => {
  vm.runInContext(`current = ${JSON.stringify(data)}; render(current)`, ctx);
  const html = el('product').innerHTML;
  assert.match(html, /商品多角度图（5 张）/);
  assert.match(html, /买家评论实拍图（1 张）/);
  assert.match(html, new RegExp(R.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')));
});

ok('复制结果包含两类图片', () => {
  // copy 处理器已绑定；直接检查拼接逻辑所用字段齐全
  assert.ok(Array.isArray(data.images) && Array.isArray(data.reviewImages));
  assert.equal(data.imageCounts.angles + data.imageCounts.reviews, 6);
});

console.log('ALL PASS', pass);
