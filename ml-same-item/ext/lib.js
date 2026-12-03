/* ML 同款识别 - 纯函数库（可在浏览器与 node 下测试） */
(function (root, factory) {
  var api = factory();
  root.MLX = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  /* ---------- 页面/ID 解析 ---------- */
  function parseItemId(url) {
    if (!url) return null;
    var u = String(url).split('#')[0];
    var m = u.match(/\/(ML[A-Z]{0,2})-?(\d{6,})/i);          // /MLM-3266931853-xxx
    if (m) return (m[1] + m[2]).toUpperCase();
    m = u.match(/[?&](?:item_id|itemId)=([A-Z]{2,4}\d{6,})/i); // 查询串
    if (m) return m[1].toUpperCase();
    m = u.match(/\/(ML[A-Z]{1,2}\d{6,})/i);                    // /up/MLMU123...
    if (m) return m[1].toUpperCase();
    return null;
  }

  // item=具体商品页 / catalog=目录聚合页 / up=国际商品页
  function parsePageType(url) {
    var u = String(url || '');
    if (/\/p\/ML[A-Z]{0,2}\d{6,}/i.test(u)) return 'catalog';
    if (/\/up\/ML/i.test(u)) return 'up';
    if (/\/ML[A-Z]{0,2}-?\d{6,}/i.test(u)) return 'item';
    return 'other';
  }

  /* ---------- 图片归一化 / 去重 ---------- */
  // 统一取最大尺寸：前缀 D_Q_NP_/_1X_/_2X_ -> D_NQ_NP_，尺寸尾缀 -R/-I/-V/-S/-W/-Q -> -F
  // 实测：同一图的 -R 仅 1.2KB(70px)、-O 20KB、-F 61KB，故 -F 才是最清晰版本
  function bigImage(u) {
    if (!u) return u;
    var s = String(u).trim().split('?')[0];
    s = s.replace(/\/(D_[A-Z][A-Z]?_NP)_(?:[0-9]X_)?/i, '/D_NQ_NP_');
    s = s.replace(/-[RIVSWQTO](-[^/]*)?\.(jpg|jpeg|png|webp)$/i, '-F$1.$2');
    return s;
  }

  // 图片资产 ID：620101-CBT120698361735_112026（前导哈希+商品号+上传批次=唯一图）
  // -R/-F/-O/-I 只是同一张图的尺寸变体，必须合并成一个 key，否则会重复提取同一张图
  function assetKey(u) {
    if (!u) return null;
    var s = String(u);
    var m = s.match(/(\d{3,}-[A-Z]{2,6}\d{5,}_\d{4,6})/i);
    if (m) return m[1].toUpperCase();
    m = s.match(/(\d{3,}-ML[A-Z]{0,2}\d+)/i);
    if (m) return m[1].toUpperCase();
    m = s.match(/D_N[QO]_NP_[0-9A-Z]+_([\w-]+)\.(?:jpg|jpeg|png|webp)/i);
    if (m) return m[1].toUpperCase();
    return s.split('/').pop().toLowerCase();
  }

  // 图片质量分：越大越可能是"产品清楚的图"
  function imageScore(info) {
    info = info || {};
    var url = info.url || '';
    if (/video|\.mp4|\.gif|sprite|logo|icon|placeholder/i.test(url)) return -1;  // 直接出局
    var w = Number(info.w) || 0, h = Number(info.h) || 0;
    if (!w || !h) return 0;
    if (w < 250 || h < 250) return 0;                    // 缩略图丢弃
    var area = w * h;
    var ratio = w / h;
    var score = Math.log10(area) * 10;
    if (ratio < 0.45 || ratio > 2.6) score -= 8;         // 竖长条/横幅多半是 Banner
    if (info.inDescription) score -= 25;                 // 描述区长图噪声大
    if (info.overlay) score -= 10;                       // 带角标/水印层
    return score;
  }

  /* ---------- 标题 / 型号 ---------- */
  function normalizeTitle(t) {
    return String(t || '')
      .toLowerCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '')
      .replace(/[^a-z0-9]+/g, ' ')
      .trim()
      .replace(/\s+/g, ' ');
  }

  var STOP = ('para con sin the and for with de la el los las del y of new nuevo original ' +
    'envio gratis full mlm pzs pieza piezas set kit').split(' ');

  // 型号 / OE 号 token：字母+数字组合，或 4 位以上纯数字
  // 注意：不能先走 normalizeTitle，否则 DG-511 会被空格切断认不出来
  function modelTokens(title) {
    var s = String(title || '')
      .toUpperCase()
      .normalize('NFD').replace(/[\u0300-\u036f]/g, '')
      .replace(/[^A-Z0-9-]+/g, ' ');
    var out = {};
    var re = /[A-Z]{1,6}-?\d{2,7}[A-Z]{0,3}|[A-Z]{2,6}-\d{2,7}|\d{4,7}/g;
    var m;
    while ((m = re.exec(s)) !== null) {
      var tok = m[0].replace(/-/g, '');
      if (tok.length < 3) continue;
      if (STOP.indexOf(tok.toLowerCase()) >= 0) continue;
      out[tok] = 1;
    }
    return Object.keys(out);
  }

  function sameModel(a, b) {
    var ta = modelTokens(a), tb = modelTokens(b);
    if (!ta.length || !tb.length) return { same: false, shared: [] };
    var shared = ta.filter(function (x) { return tb.indexOf(x) >= 0; });
    return { same: shared.length > 0, shared: shared };
  }

  /* ---------- 配送方式判定（可单测，不依赖 DOM） ---------- */
  // scopeText = 主商品容器文本（用来找 FULL 原话）；zoneText = 配送区文本（用来找 Internacional）
  // 2026-12-03 实测：新版 PDP 把 "Almacenado y enviado por Full" 挪出了 shipping-section，
  // 只按 fulfillment-info 找会漏判成非FULL，所以两处都要看。
  function shipJudge(scopeText, zoneText) {
    var main = String(scopeText || '');
    var zone = String(zoneText || '');
    var scope = main || zone;
    var isFull = /almacenado y enviado por full|enviado por full/i.test(scope);
    var isCross = /enviado desde el extranjero|origen internacional|importad[oa]s?\b/i.test(scope) ||
      /internacional/i.test(zone);
    var kind;
    if (isCross) kind = '跨境(国际)';
    else if (isFull) kind = 'FULL本土';
    else if (!main && !zone) kind = '未知(页面无购买区)';
    else kind = '未知';
    return { isFull: isFull && !isCross, isCross: isCross, kind: kind };
  }

  /* ---------- 去重键 ---------- */
  // 同款判定键：SKU（商品ID）优先，无 ID 时退到标题型号
  function dedupeKey(itemId, title) {
    if (itemId) return 'sku:' + itemId;
    var toks = modelTokens(title);
    return 'ttl:' + (toks.length ? toks.sort().slice(0, 3).join('|') : normalizeTitle(title).slice(0, 40));
  }

  return {
    parseItemId: parseItemId,
    parsePageType: parsePageType,
    bigImage: bigImage,
    assetKey: assetKey,
    imageScore: imageScore,
    normalizeTitle: normalizeTitle,
    modelTokens: modelTokens,
    sameModel: sameModel,
    shipJudge: shipJudge,
    dedupeKey: dedupeKey
  };
});
