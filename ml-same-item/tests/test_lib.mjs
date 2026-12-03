#!/usr/bin/env node
/* 前端纯函数测试：node tests/test_lib.mjs */
import { createRequire } from 'module';
const require = createRequire(import.meta.url);
const L = require('../ext/lib.js');

let ok = 0, bad = 0;
function eq(a, b, msg) {
  const same = JSON.stringify(a) === JSON.stringify(b);
  if (same) ok++; else { bad++; console.log('FAIL:', msg, '=> 期望', JSON.stringify(b), '实际', JSON.stringify(a)); }
}

// --- 商品ID ---
eq(L.parseItemId('https://articulo.mercadolibre.com.mx/MLM-3266931853-50pzs-remaches'), 'MLM3266931853', 'articulo 链接');
eq(L.parseItemId('https://www.mercadolibre.com.mx/cargador-usb/p/MLM22745123'), 'MLM22745123', '/p/ 目录页');
eq(L.parseItemId('https://articulo.mercadolibre.com.mx/MLM-1234567890'), 'MLM1234567890', '无后缀');
eq(L.parseItemId('https://www.mercadolibre.com.mx/up/MLMU3210987654'), 'MLMU3210987654', 'up 国际商品');
eq(L.parseItemId('https://www.mercadolibre.com.mx/ofertas'), null, '非商品页返回 null');

// --- 页面类型 ---
eq(L.parsePageType('https://www.mercadolibre.com.mx/x/p/MLM22745123'), 'catalog', 'catalog');
eq(L.parsePageType('https://articulo.mercadolibre.com.mx/MLM-1234567890-a'), 'item', 'item');
eq(L.parsePageType('https://www.mercadolibre.com.mx/up/MLMU1234'), 'up', 'up');

// --- 大图归一化（-F 才是最大尺寸；实测 -R=1.2KB/-O=20KB/-F=61KB）---
eq(L.bigImage('https://http2.mlstatic.com/D_Q_NP_669439-CBT115748582559_082026-R-50pzs-remaches.webp'),
   'https://http2.mlstatic.com/D_NQ_NP_669439-CBT115748582559_082026-F-50pzs-remaches.webp',
   '缩略图 -R 升为 -F 且去掉 D_Q 前缀');
eq(L.bigImage('https://http2.mlstatic.com/D_NQ_NP_2X_620101-CBT120698361735_112026-F-50pzs.webp'),
   'https://http2.mlstatic.com/D_NQ_NP_620101-CBT120698361735_112026-F-50pzs.webp',
   '去掉 2X 前缀、保留 -F 与 slug');
eq(L.bigImage('https://http2.mlstatic.com/D_NQ_NP_620101-CBT120698361735_112026-O-50pzs.webp?x=1'),
   'https://http2.mlstatic.com/D_NQ_NP_620101-CBT120698361735_112026-F-50pzs.webp',
   '-O 升 -F 且去查询串');

// --- 资产ID去重（"不要重复提取图片"的核心）---
const r = 'https://http2.mlstatic.com/D_Q_NP_669439-CBT115748582559_082026-R-x.webp';
const f = 'https://http2.mlstatic.com/D_NQ_NP_2X_669439-CBT115748582559_082026-F-x.webp';
const o = 'https://http2.mlstatic.com/D_NQ_NP_669439-CBT115748582559_082026-O-x.webp';
eq(L.assetKey(r), L.assetKey(f), '同一张图的 -R/-F/-O 变体应同 key');
eq(L.assetKey(r), L.assetKey(o), '同一张图的 -O 变体应同 key');
eq(L.assetKey(r), '669439-CBT115748582559_082026', '资产 key 取值');
const other = L.assetKey('https://http2.mlstatic.com/D_NQ_NP_2X_620101-CBT120698361735_112026-F-x.webp');
if (other === '620101-CBT120698361735_112026' && other !== L.assetKey(r)) ok++;
else { bad++; console.log('FAIL: 不同图不应同 key', other); }
const oldFmt = L.assetKey('https://x/D_NQ_NP_3X_974063-MLM3266931853_092024-O.jpg');
eq(oldFmt, '974063-MLM3266931853_092024', '旧格式 -ML 前缀也能取到');

// --- 质量分：缩略图/描述图应被淘汰 ---
const score = L.imageScore;
const big = score({ w: 1200, h: 1200, url: 'https://x/a.jpg' });
const thumb = score({ w: 120, h: 120, url: 'https://x/a.jpg' });
const desc = score({ w: 1200, h: 1200, url: 'https://x/a.jpg', inDescription: true });
const video = score({ w: 1200, h: 1200, url: 'https://x/video.mp4' });
if (big > 0 && thumb === 0) ok++; else { bad++; console.log('FAIL: 缩略图应 0 分', big, thumb); }
if (desc < big) ok++; else { bad++; console.log('FAIL: 描述区图应扣分'); }
if (video < 0) ok++; else { bad++; console.log('FAIL: 视频应负分'); }

// --- 型号 token ---
const t1 = L.modelTokens('Faro Delantero Ford F150 2009-2014 BL3Z-13008-A');
if (t1.includes('BL3Z13008A') || t1.includes('F150')) ok++;
else { bad++; console.log('FAIL: 型号抽取', t1); }
eq(L.sameModel('Bomba Ford DG511', 'DG-511 bomba combustible').same, true, 'DG511 应判同型号');
eq(L.sameModel('Tornillo M6 x 20', 'Tuerca M8 x 20').same, false, 'M6/M8 不应判同型号');

// --- 去重键 ---
eq(L.dedupeKey('MLM123', 'whatever'), 'sku:MLM123', 'ID 优先');
if (L.dedupeKey(null, 'Bomba DG511').startsWith('ttl:')) ok++;
else { bad++; console.log('FAIL: 无 ID 退标题键'); }

// --- 配送判定（新版页面 FULL 原话在 Stock 区，不在 shipping-section）---
const s1 = L.shipJudge('Stock disponible Almacenado y enviado por Full Cantidad: 1 unidad', 'Llega mañana Más detalles');
eq(s1.kind, 'FULL本土', 'FULL 原话在 Stock 区也要判 FULL');
eq(s1.isFull, true, 'isFull=true');

const s2 = L.shipJudge('Envío gratis por ser tu primera compra', 'Envío gratis por ser tu primera compra');
eq(s2.kind, '未知', '只有 Envío gratis 不能判 FULL');

const s3 = L.shipJudge('Stock disponible', 'Envío internacional Internacional Llega en 15 días');
eq(s3.kind, '跨境(国际)', '配送区 Internacional 判跨境');

const s4 = L.shipJudge('Almacenado y enviado por Full', 'Internacional');
eq(s4.kind, '跨境(国际)', '跨境优先于 FULL（同时出现时不算本土）');

const s5 = L.shipJudge('', '');
eq(s5.kind, '未知(页面无购买区)', '无购买区不能瞎猜成本土');

const s6 = L.shipJudge('Almacenado y enviado por Full', '');
eq(s6.isFull, true, '无 shipping 区但主区有 FULL 原话');

console.log(`前端函数测试：${ok} 通过 / ${bad} 失败`);
process.exit(bad ? 1 : 0);
