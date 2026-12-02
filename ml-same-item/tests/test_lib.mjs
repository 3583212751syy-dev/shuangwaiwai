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

// --- 大图归一化 ---
eq(L.bigImage('https://http2.mlstatic.com/D_NQ_NP_2X_974063-MLM3266931853_0-I.jpg'),
   'https://http2.mlstatic.com/D_NQ_NP_3X_974063-MLM3266931853_0-O.jpg', '2X/-I 升到 3X/-O');
eq(L.bigImage('https://http2.mlstatic.com/D_NQ_NP_1X_111-222-0-V.webp?x=1'),
   'https://http2.mlstatic.com/D_NQ_NP_3X_111-222-0-O.webp', '去查询串 + 1X 升级');

// --- 资产ID去重（这是"不要重复提取图片"的核心） ---
const a1 = L.assetKey('https://x/D_NQ_NP_3X_974063-MLM3266931853_092024-O.jpg');
const a2 = L.assetKey('https://x/D_NQ_NP_1X_974063-MLM3266931853_092024-I.jpg');
eq(a1, a2, '同资产不同尺寸应同 key');
eq(a1, '974063-MLM3266931853', '资产 key 取值');
const b1 = L.assetKey('https://x/D_NQ_NP_3X_801870-MLM3266931853_092024-O.jpg');
if (a1 !== b1) ok++; else { bad++; console.log('FAIL: 不同角度不应同 key'); }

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

console.log(`前端函数测试：${ok} 通过 / ${bad} 失败`);
process.exit(bad ? 1 : 0);
