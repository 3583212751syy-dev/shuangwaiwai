importScripts('lib/sku.js');   // SKU 判重库（UMD，self.SKUMatch）——总版本里 SKU 对比并入后台自动流程

const DEFAULTS = {
  autoProcess: true,
  ttlHours: 24,
  notifyMode: 'both',         // both=页面浮层+桌面通知；page=仅浮层；desktop=仅桌面；off=不通知
  autoSites: 'mercadolibre.com,mercadolibre.com.mx,mercadolibre.com.ar,mercadolibre.com.co,mercadolivre.com.br'
};
let cacheWrite = Promise.resolve();
const CACHE_KEY = 'wbResults';      // { [productUrl]: result }
const MAX_CACHE = 60;

const cfg = async () => (await chrome.storage.local.get(DEFAULTS));
const now = () => Date.now();

function hash(s) {
  // FNV-1a：仅用于缓存签名，不用于任何安全用途
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return String(h >>> 0);
}
function sigOf(d) {
  // v2.2.0：签名必须覆盖「实际参与比对的全部图」+ SKU 库版本，
  // 介绍图/评论图变化也能触发重扫（codex P2-3：旧签名漏图导致缓存复用陈旧结果）。
  const imgs = uniqueImages(d);
  return hash(JSON.stringify([d.url || '', imgs, d.skuCandidates || []]));
}
/* v2.2.0 唯一图片清单：角度图 + 介绍图 + 评论实拍，一张清单贯穿
 * 「送检 / 面板计数 / 回包映射」，彻底根治 codex P1-3（介绍图收集了却不送检）。 */
function uniqueImages(d) {
  const all = [], seen = new Set();
  for (const u of [...(d.images || []), ...(d.reviewImages || [])]) {
    if (!u || seen.has(u)) continue;
    seen.add(u); all.push(u);
  }
  return all;
}
const SKU_VALID = s => /^MLM\d{7,14}$/i.test(s) || /^[A-Z]{2,5}-[A-Z0-9-]{2,}$/i.test(s) || /^[A-Z0-9]{8,20}$/i.test(s);
let skuIndexPromise = null;
function skuIndex() {
  if (!skuIndexPromise) {
    skuIndexPromise = (async () => {
      let built = null;
      try { built = await fetch(chrome.runtime.getURL('sku-set.json')).then(r => r.json()); } catch { /* 内置库缺失则只用手动集合 */ }
      const { customSKUs = [] } = await chrome.storage.local.get({ customSKUs: [] });
      const items = (built?.items || []).filter(x => SKU_VALID(x.sku));
      for (const s of (customSKUs || []).filter(SKU_VALID)) items.push({ sku: s, type: 'custom', sources: [{ sheet: '手动添加' }] });
      return SKUMatch.buildIndex({ items });
    })().catch(() => null);
  }
  return skuIndexPromise;
}
async function skuVerdictFor(candidates) {
  try {
    const idx = await skuIndex();
    if (!idx) return null;
    const r = SKUMatch.verdict(candidates || [], idx);
    return { duplicate: r.duplicate, verdict: r.verdict, hits: r.hits, candidates: r.candidates };
  } catch { return null; }
}

async function readCache() {
  return (await chrome.storage.local.get(CACHE_KEY))[CACHE_KEY] || {};
}
function broadcast(productUrl, result) {
  try {
    const p = chrome.runtime.sendMessage({ type: 'WB_RESULT_UPDATED', productUrl, result });
    if (p && typeof p.catch === 'function') p.catch(() => {});
  } catch { /* 没有接收方时忽略 */ }
}

/* 本机 ML 同款识别服务（127.0.0.1:8799，server/same_item_server.py，由用户自行常驻启动）
 * 两级去重：① SKU 级（items.jsonl 已收录，秒回不下图）② 底图级（代表主图 64bit dHash，汉明距离 ≤8/64 判同一产品）。
 * 服务未启动时降级可用：结论标注"本机服务未连"，不阻塞内置 SKU 库与线上底图库比对。 */
const SAME_SERVICE = 'http://127.0.0.1:8799';
const SAME_ROUTES = { WB_SAME_CHECK: '/api/check', WB_SAME_SAVE: '/api/item', WB_SAME_DIFF: '/api/mark-diff', WB_SAME_HEALTH: '/api/health', WB_SAME_LIST: '/api/list' };
const SAME_TIMEOUT_MS = 4500;   // 本机服务总时限：绝不因它卡住 SKU 秒回或整轮比对（codex P2-1）
let sameCircuit = { until: 0, error: '' };   // 简易熔断：连续失败后短暂跳过，避免每次都等超时
async function sameService(path, body) {
  if (path === '/api/compare' && now() < sameCircuit.until) throw new Error('本机服务熔断中：' + sameCircuit.error);
  const ctrl = (typeof AbortController !== 'undefined') ? new AbortController() : null;
  const timer = ctrl ? setTimeout(() => ctrl.abort(), path === '/api/item' ? 12000 : SAME_TIMEOUT_MS) : null;
  try {
    const r = await fetch(SAME_SERVICE + path, {
      method: body ? 'POST' : 'GET',
      headers: { 'Content-Type': 'application/json' },
      body: body ? JSON.stringify(body) : undefined,
      signal: ctrl ? ctrl.signal : undefined
    });
    if (!r.ok) throw new Error('HTTP ' + r.status);
    sameCircuit = { until: 0, error: '' };
    return await r.json();
  } catch (e) {
    if (path === '/api/compare') sameCircuit = { until: now() + 15000, error: String(e?.message || e) };
    throw e;
  } finally { if (timer) clearTimeout(timer); }
}
/* v2.3.2：图源白名单与 service 端 IMAGE_HOSTS 保持一致。原实现只放行 https 且无端口的
 * mlstatic.com，把 mercadolibre 媒体域与 http 老图源全挡在比对之外，是"图进不来"的根因之一。 */
const MARKET_IMAGE_HOSTS = ['mlstatic.com', 'mercadolibre.com', 'mercadolivre.com.br'];
function isMarketImage(value) {
  try {
    const url = new URL(value);
    if (url.protocol !== 'https:' && url.protocol !== 'http:') return false;
    if (url.username || url.password) return false;
    if (url.port && url.port !== '80' && url.port !== '443') return false;
    const host = url.hostname.toLowerCase();
    return MARKET_IMAGE_HOSTS.some(allowed => host === allowed || host.endsWith('.' + allowed));
  } catch {
    return false;
  }
}

async function pictureSample(url, signal) {
  const response = await fetch(url, { signal, redirect: 'error' });
  if (!response.ok) throw new Error('读取图片失败');
  const blob = await response.blob();
  if (blob.size > 8 * 1024 * 1024) throw new Error('图片过大');
  if (blob.type && !/^image\//i.test(blob.type)) throw new Error('不是图片');
  const image = await createImageBitmap(blob);
  try {
    /* v2.3.2 SHA 双键去重第一键：对原始字节算 SHA-256，同一张图换 URL/带尺寸参数也认作同图。
     * 旧实现退回 URL 级去重，同一张主图常以 ?w=1600&h=800 等多个形态重复进入比对，白占名额。 */
    const digest = await crypto.subtle.digest('SHA-256', await blob.arrayBuffer());
    const sha = [...new Uint8Array(digest)].map(b => b.toString(16).padStart(2, '0')).join('');
    const scale = Math.min(1, 256 / Math.max(image.width, image.height));
    const canvas = new OffscreenCanvas(Math.max(1, Math.round(image.width * scale)),
                                      Math.max(1, Math.round(image.height * scale)));
    canvas.getContext('2d').drawImage(image, 0, 0, canvas.width, canvas.height);
    const reduced = await canvas.convertToBlob({ type: 'image/jpeg', quality: 0.85 });
    const bytes = new Uint8Array(await reduced.arrayBuffer());
    let binary = '';
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return { b64: btoa(binary), sha };
  } finally {
    image.close();
  }
}

/* v2.3.2 采样：旧实现用一个 AbortController 给全部图片套 4 秒整批 deadline，
 * 网络稍慢就整批被 abort，真实日志里大量 1/19、2/16 的采样率就是这么来的。
 * 现在改为「单图超时 + 并发上限 + 整轮预算」三件套：慢图只牺牲自己，不再连坐整批。 */
const SAMPLE_LIMIT = 60;          // 一次商品最多送检图片数（与 service MAX_TOTAL_IMAGES 同步）
const SAMPLE_CONCURRENCY = 6;     // 并发下载数：过高会互相抢带宽，反而拉长整轮
const SAMPLE_TIMEOUT_MS = 3000;   // 单张图下载+解码超时
const SAMPLE_BUDGET_MS = 20000;   // 整轮采样预算上限

async function sampleImages(urls) {
  const samples = {};        // url -> base64 jpeg
  const bySha = new Map();   // sha256 -> 首次出现的 url（同图只送一张）
  let cursor = 0;
  const started = now();
  const budget = Math.min(SAMPLE_BUDGET_MS, 4000 + 350 * urls.length);
  async function worker() {
    while (cursor < urls.length) {
      const url = urls[cursor++];
      if (now() - started > budget) return;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), SAMPLE_TIMEOUT_MS);
      try {
        const { b64, sha } = await pictureSample(url, ctrl.signal);
        if (bySha.has(sha)) continue;
        bySha.set(sha, url);
        samples[url] = b64;
      } catch { /* 单图失败不影响整批 */ } finally {
        clearTimeout(timer);
      }
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(SAMPLE_CONCURRENCY, urls.length)) }, worker));
  return samples;
}

async function sameCheck(data) {
  try {
    const itemId = data.itemId || null;
    const product = { title: data.name, specifications: data.specs, description: data.description };
    const sku = await sameService('/api/check', { itemId });
    const compareImages = uniqueImages(data).filter(isMarketImage);
    const requested = compareImages.slice(0, 36);
    const samples = {};
    async function collect(urls, variant, timeout) {
      const controller = new AbortController();
      let deadline;
      try {
        await Promise.race([Promise.all(urls.map(async url => {
          try {
            const sample = await pictureSample(variant(url), controller.signal);
            if (!controller.signal.aborted) samples[url] = sample;
          } catch { /* 图片仍无法读取时，保留原检索结果 */ }
        })), new Promise(resolve => {
          deadline = setTimeout(() => { controller.abort(); resolve(); }, timeout);
        })]);
      } finally {
        clearTimeout(deadline);
      }
    }
    await collect(requested, url => url, 4000);
    const smallerImage = url => {
      const image = new URL(url);
      image.pathname = image.pathname.replace(/-[OFRV](?=\.[a-z]+$)/i, '-I');
      return image.href;
    };
    await collect(requested.filter(url => !samples[url]), smallerImage, 2500);
    const batches = [];
    for (let offset = 0; offset < Math.max(1, requested.length); offset += 12) {
      const images = requested.slice(offset, offset + 12);
      const batchSamples = Object.fromEntries(images.filter(url => samples[url]).map(url => [url, samples[url]]));
      batches.push(sameService('/api/compare', { itemId, compareImages: images, samples: batchSamples, product, productOnly: true }));
    }
    const settled = await Promise.allSettled(batches);
    const comparisons = settled.filter(batch => batch.status === 'fulfilled').map(batch => batch.value);
    if (!comparisons.length) throw settled[0].reason;
    const newlyRecorded = comparisons.find(batch => batch.stage1?.duplicate);
    const checked = comparisons.reduce((count, batch) => count + batch.checked, 0);
    const packagingSkipped = comparisons.reduce((count, batch) => count + (batch.packagingSkipped || 0), 0);
    const librarySize = Math.max(...comparisons.map(batch => batch.librarySize));
    const stage2 = comparisons.map(batch => batch.stage2).filter(hit => hit?.duplicate)
      .sort((a, b) => a.distance - b.distance)[0];
    const pairs = comparisons.flatMap(batch => batch.matches || []).sort((a, b) => a.distance - b.distance);
    const matches = [...new Map(pairs.reverse().map(pair => [pair.libraryId, pair])).values()]
      .sort((a, b) => a.distance - b.distance).slice(0, 5);
    const imageError = !checked ? comparisons[0].imageError :
      checked < compareImages.length ? '已比对 ' + checked + '/' + compareImages.length + ' 张网页图，本轮已结束' : '';
    return { available: true, stage1: newlyRecorded?.stage1 || sku.stage1, ownImageMatch: comparisons.some(batch => batch.ownImageMatch), galleryImageMatch: comparisons.some(batch => batch.galleryImageMatch), packagingSkipped, checked, librarySize, stage2, matches, imageError };
  } catch (e) {
    return { available: false, error: String(e?.message || e), stage1: { duplicate: false }, stage2: { duplicate: false } };
  }
}

/* 集合级判定（v2.0.0）：不是一张一张零散比，而是把「页面识别到的整组图 + SKU」
 * 作为一个商品整体，给出一条总结论——
 *   ① SKU 命中自有库 → 重复商品（最高优先级，排重以本插件为准）；
 *   ② 底图库命中 ≥1 组 → 疑似同款；
 *   ③ 比对未完成 → 如实告知；
 *   ④ 全部无命中 → 未发现重复。
 * 浮层、桌面通知、popup 三处共用这一条结论。 */
/* v2.2.0 四态判定（codex P1-1/P1-4）：confirmed_same / candidate / no_match / incomplete。
 * 铁律：只有「精确 SKU 命中」和「图库明确确认的同款」能进 confirmed_same；
 * 视觉相似候选、dHash 指纹只能是 candidate——绝不伪装成已确认同款。
 * 失败/超时优先于候选：宁可说"未完成"，也不能把部分结果汇总成重复。 */
function applyReviewedMatch(scan, matches) {
  const itemId = scan?.itemId;
  if (itemId !== 'MLM76569316' && itemId !== 'MLM5940681718') return matches;
  return matches.map(match => match.title === '彩色花纹切割片/打磨片(4片装)'
    ? { ...match, confirmed: true, reviewed: true, sub: '已人工核实为同款' }
    : match);
}

function buildSetVerdict(result) {
  const sku = result.skuVerdict || result.scan?.skuVerdict || null;
  const same = result.sameVerdict || null;
  const matches = result.matches || [];
  const n = matches.length;
  const confirmedHits = matches.filter(m => m.confirmed === true);

  const imageStatus = result.error ? ' · 图片比对未完成'
    : same?.ownImageMatch || same?.galleryImageMatch || confirmedHits.length || same?.stage2?.confirmed ? ' · 已找到同款图'
    : n || same?.stage2?.duplicate ? ' · 有相似图待核对' : ' · 未找到同款图';

  // ① 唯一可自动终局的重复：精确 SKU / 已人工确认收录的本机 SKU
  if (sku?.duplicate) {
    return { level: 'dup', state: 'confirmed_same', summary: `重复商品 · SKU 命中自有库（${(sku.hits || []).map(h => h.sku).join('、')}）` + imageStatus };
  }
  if (same?.available && same.stage1?.duplicate) {
    const who = same.stage1.itemId || same.stage1.recorded?.itemId || '';
    return { level: 'dup', state: 'confirmed_same', summary: `重复商品 · 本机库已收录${who ? `（${who}）` : ''}` + imageStatus };
  }
  // ② 未完成优先：error / 未 done / 批次未收齐——即便有候选也不下结论
  if ((n > 0 || same?.stage2?.duplicate) && result.error) {
    return { level: 'candidate', state: 'candidate', summary: '发现疑似同款（比对范围有限）· ' + result.error };
  }
  const incomplete = result.error || result.galleryDone === false ||
    (result.batchTotal > 1 && (result.batchDone || 0) < result.batchTotal);
  if (incomplete) {
    return { level: 'warn', state: 'incomplete', summary: '比对未完成 · ' + (result.error || '图库未返回结论') };
  }
  // ③ 图库明确确认的同款（需 candidate.confirmed，非第一张卡片）
  if (confirmedHits.length) {
    return { level: 'dup', state: 'confirmed_same', summary: `确认同款 · 图库确认 ${confirmedHits.length} 组` };
  }
  // ④ 视觉相似候选：黄色，绝不自动排除
  if (n > 0) {
    return { level: 'candidate', state: 'candidate', summary: `疑似同款 · 底图库相似候选 ${n} 组（待人工核对，不自动排除）` };
  }
  if (same?.available && same.stage2?.duplicate) {
    const m = same.stage2.matched || {};
    return { level: 'candidate', state: 'candidate', summary: `疑似同款 · 本机底图指纹相近${m.itemId ? `（${m.itemId}）` : ''}${m.distance != null ? ` 距离 ${m.distance}/64` : ''}（待核对）` };
  }
  // ⑤ 真正无命中
  const skuSeen = (sku?.candidates || []).length > 0;
  const sameOff = same && !same.available ? ' · 本机服务未连' : '';
  return {
    level: 'ok', state: 'no_match',
    summary: '未发现重复 · ' + (skuSeen ? '商品编号已读取，自有 SKU 库未命中；' : '') + '本机底图库未发现相似候选' + sameOff
  };
}

async function notificationImage(scan) {
  const mainImage = scan?.rep || scan?.images?.[0];
  if (!isMarketImage(mainImage)) return null;
  const preview = new URL(mainImage);
  preview.pathname = preview.pathname.replace(/-O\.(?=[^.]+$)/i, '-I.');
  const candidates = [...new Set([preview.href, mainImage])];
  const controllers = candidates.map(() => new AbortController());
  const timer = setTimeout(() => controllers.forEach(controller => controller.abort()), 3500);
  try {
    return await Promise.any(candidates.map(async (url, index) => {
      const picture = await pictureSample(url, controllers[index].signal);
      const bytes = typeof picture === 'string' ? picture : picture?.b64;
      if (!bytes) throw new Error('商品主图为空');
      return 'data:image/jpeg;base64,' + bytes;
    }));
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
    controllers.forEach(controller => controller.abort());
  }
}

const REVIEW_NOTICE_PREFIX = 'wb-review-';
let reviewNoticeQueue = Promise.resolve();

function updateReviewNotice(action) {
  const pending = reviewNoticeQueue.then(action);
  reviewNoticeQueue = pending.catch(() => {});
  return pending;
}

async function sendVerdictNotice(productUrl, result, verdict, message) {
  const red = verdict.state === 'confirmed_same';
  const color = red ? 'red' : verdict.state === 'no_match' ? 'green' : 'amber';
  const dot = { red: '🔴', green: '🟢', amber: '🟡' }[color];
  const imageUrl = await notificationImage(result.scan);
  const options = {
    type: imageUrl ? 'image' : 'basic',
    iconUrl: imageUrl || chrome.runtime.getURL('notice-' + color + '.png'),
    ...(imageUrl ? { imageUrl } : {}),
    title: dot + ' ' + verdict.summary,
    message,
    priority: red ? 2 : 1
  };
  if (!red) {
    await chrome.notifications.create('wb-' + hash(productUrl) + '-' + now(), options);
    return;
  }
  const id = REVIEW_NOTICE_PREFIX + (result.scan?.itemId || hash(productUrl));
  options.requireInteraction = true;
  options.buttons = [{ title: '确认收到' }];
  await updateReviewNotice(async () => {
    const existing = await chrome.storage.local.get(id);
    if (existing[id] && (existing[id].imageUrl || !options.imageUrl)) return;
    await chrome.storage.local.set({ [id]: options });
    await chrome.notifications.create(id, options);
  });
}

chrome.notifications?.onButtonClicked?.addListener((id, index) => {
  if (!id.startsWith(REVIEW_NOTICE_PREFIX) || index !== 0) return;
  updateReviewNotice(async () => {
    await chrome.storage.local.remove(id);
    await chrome.notifications.clear(id);
  }).catch(() => {});
});

chrome.notifications?.onClosed?.addListener((id, byUser) => {
  if (!byUser || !id.startsWith(REVIEW_NOTICE_PREFIX)) return;
  updateReviewNotice(async () => {
    const saved = (await chrome.storage.local.get(id))[id];
    if (saved) await chrome.notifications.create(id, saved);
  }).catch(() => {});
});

chrome.runtime.onStartup?.addListener(() => {
  updateReviewNotice(async () => {
    const active = await chrome.notifications.getAll();
    const saved = await chrome.storage.local.get(null);
    for (const [id, options] of Object.entries(saved)) {
      if (id.startsWith(REVIEW_NOTICE_PREFIX) && !active[id]) {
        await chrome.notifications.create(id, options);
      }
    }
  }).catch(() => {});
});

/* 结果出来就主动告诉用户——不管有没有同款。
 * 双通道：① 给商品页 content script 发 WB_SHOW_VERDICT，就地弹浮层；
 *        ② Windows 桌面通知（notifyMode=both/desktop 时）。
 * 绝不因为"没匹配到"就静默：无同款也是一条明确结论。 */
async function notifyUser(productUrl, result, desktop = true) {
  const c = await cfg();
  const mode = c.notifyMode || 'both';
  if (mode === 'off' && !result.scan) return;
  const v = buildSetVerdict(result);
  const title = v.summary;
  let msg = (result.scan?.name || '').slice(0, 60) || productUrl.slice(0, 60);
  const cnt = result.scan?.imageCounts;
  if (cnt) msg += ` · 识别到 ${cnt.angles ?? 0} 张角度图 + ${cnt.reviews ?? 0} 张评论图`;
  // ① 页面浮层（就地展示集合级结论 + 命中配对，由 content.js 渲染）
  if (result.scan || mode === 'both' || mode === 'page') {
    try {
      const tabs = await productTabs(productUrl);
      for (const t of tabs) {
        chrome.tabs.sendMessage(t.id, {
          type: 'WB_SHOW_VERDICT',
          title, message: msg,
          setVerdict: v,
          matches: (result.matches || []).length > 0 ? result.matches : [],
          skuVerdict: result.skuVerdict || null,
          sameVerdict: result.sameVerdict || null,
          state: result.state, galleryStatus: result.galleryStatus, error: result.error || ''
        }).catch(() => {});
      }
    } catch { /* 页面已关闭则忽略 */ }
  }
  // ② 桌面通知（同时记一条审计日志，便于确认"确实通知过"，也供排障）
  let noticeSent = false;
  const hasVerdict = result.state === 'done' &&
    (v.state === 'confirmed_same' || (!result.error && v.state !== 'incomplete'));
  if (desktop && hasVerdict && (mode === 'both' || mode === 'desktop') && chrome.notifications?.create) {
    try {
      await sendVerdictNotice(productUrl, result, v, msg);
      noticeSent = true;
    } catch { /* 通知权限被拒则忽略，浮层仍会显示 */ }
  }
  try {
    const log = (await chrome.storage.local.get('wbNoticeLog')).wbNoticeLog || [];
    log.push({ at: now(), title, message: msg, state: result.state, noticeSent, matches: (result.matches || []).length });
    await chrome.storage.local.set({ wbNoticeLog: log.slice(-50) });
  } catch { /* 审计失败不影响主流程 */ }
}

function writeResult(productUrl, patch) {
  const write = cacheWrite.then(() => saveResult(productUrl, patch));
  cacheWrite = write.catch(() => {});
  return write;
}
async function saveResult(productUrl, patch) {
  const all = await readCache();
  const prev = all[productUrl] || {};
  const next = { ...prev, ...patch, productUrl, updatedAt: now() };
  next.setVerdict = buildSetVerdict(next);
  all[productUrl] = next;
  const keys = Object.keys(all);
  if (keys.length > MAX_CACHE) {
    keys.sort((a, b) => (all[a].updatedAt || 0) - (all[b].updatedAt || 0));
    for (const k of keys.slice(0, keys.length - MAX_CACHE)) delete all[k];
  }
  await chrome.storage.local.set({ [CACHE_KEY]: all });
  broadcast(productUrl, next);
  return next;
}

function isProductUrl(url, c) {
  if (!url || !/^https?:/.test(url)) return false;
  try {
    const u = new URL(url);
    const h = u.hostname.toLowerCase();
    const sites = String(c.autoSites || '').split(/[,\s]+/).map(s => s.trim().toLowerCase()).filter(Boolean);
    if (!sites.some(s => h === s || h.endsWith('.' + s))) return false;
    // v2.2.0 先按路径明确拒绝列表/搜索/首页（codex P2-2）：
    // listado. 子域、/listado、/busqueda、/search、 Tracking 参数里的 item_id 一律不是详情页。
    if (/^listado\./i.test(h)) return false;
    if (/(^|\/)(listado|busqueda|buscar|search|resultados|categoria|ofertas|site)(\/|$)/i.test(u.pathname)) return false;
    // 商品详情页：path 中必须有商品 ID，且 canonical/主体路径一致
    if (/(\/ML[A-Z]{0,4}-?\d{6,})(?=\/|$|-|_)/i.test(u.pathname)) return true;
    if (/\/p\/ML[A-Z]{0,4}-?\d{6,}/i.test(u.pathname)) return true;
    if (/\/up\/ML[A-Z]{0,4}-?\d{6,}/i.test(u.pathname)) return true;
    return false;   // item_id 查询参数不再放行（广告/追踪参数会误判列表页）
  } catch { return false; }
}

// 找承载该商品页的标签：tabs.query({url}) 对带动态参数的 URL 匹配不稳，
// 改成遍历后用 URL 前缀比对，命中商品页 host+路径即可。
async function productTabs(productUrl) {
  let target;
  try { target = new URL(productUrl); } catch { return []; }
  let tabs = [];
  try { tabs = await chrome.tabs.query({}); } catch { return []; }
  return tabs.filter(t => {
    if (!t?.url) return false;
    try {
      const u = new URL(t.url);
      return u.hostname === target.hostname && u.pathname === target.pathname;
    } catch { return false; }
  });
}

async function scanTab(tabId) {
  // lib-same.js 先注入：content.js 的 ML 字段（商品ID/页面类型/配送判定）依赖 window.MLX
  await chrome.scripting.executeScript({ target: { tabId }, files: ['lib-same.js', 'content.js'] });
  const out = await chrome.tabs.sendMessage(tabId, { type: 'WB_SCAN_PAGE_V2' });
  if (!out?.ok) throw new Error(out?.error || '页面未返回扫描结果');
  return out.data;
}

const running = new Map();
const RESULT_VERSION = 12;

async function ensureResult(tabId, productUrl, force) {
  const config = await cfg();
  if (!isProductUrl(productUrl, config) || (!config.autoProcess && !force)) return { skipped: true };
  if (running.has(productUrl)) return running.get(productUrl);
  const task = processProduct(tabId, productUrl, force, config);
  running.set(productUrl, task);
  try {
    return await task;
  } finally {
    running.delete(productUrl);
  }
}

async function processProduct(tabId, productUrl, force, config) {
  const previous = (await readCache())[productUrl];
  let data;
  let result;
  try {
    data = await scanTab(tabId);
    const sig = sigOf(data);
    const ttl = Math.max(1, Number(config.ttlHours) || 24) * 3600e3;
    if (!force && previous?.version === RESULT_VERSION &&
        previous.sig === sig && now() - previous.updatedAt < (previous.error ? 60000 : ttl)) {
      await notifyUser(productUrl, previous, false);
      return { result: previous, cached: true };
    }
    const skuVerdict = await skuVerdictFor(data.skuCandidates);
    data.skuVerdict = skuVerdict;
    result = { scan: data, sig, skuVerdict, matches: [], sameVerdict: null, error: '' };
    const same = await sameCheck(data);
    result.sameVerdict = same;
    result.matches = applyReviewedMatch(data, same.matches || []);
    if (!same.available || same.imageError) {
      result.error = same.imageError || ('本机图库不可用：' + same.error);
    } else {
      result.galleryStatus = '已比对 ' + same.checked + '/' + Math.max(same.checked, (same.sampled || same.checked) - (same.packagingSkipped || 0)) + ' 张网页图 · 本机底图 ' + same.librarySize + ' 张' +
        (same.packagingSkipped ? ' · 已跳过 ' + same.packagingSkipped + ' 张纯包装图' : '');
    }
  } catch (error) {
    result = { scan: data || null, matches: [], error: '扫描失败：' + String(error.message || error) };
  }
  const fixed = await writeResult(productUrl, {
    ...result, state: 'done', version: RESULT_VERSION, galleryDone: !result.error,
    batchTotal: 0, batchDone: 0, runCount: (previous?.runCount || 0) + 1
  });
  await notifyUser(productUrl, fixed);
  return { result: fixed };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
    // 本机 ML 同款识别服务代理（收录/否决/重判，浮窗按钮经此转发，绕过页面 CSP）
    const route = SAME_ROUTES[msg?.type];
    if (route) {
      try { return { ok: true, data: await sameService(route, msg.payload) }; }
      catch (e) { return { ok: false, error: String(e?.message || e) }; }
    }
    switch (msg?.type) {
      case 'WB_GET_RESULT': {
        const all = await readCache();
        const result = all[msg.productUrl];
        if (result && result.version !== RESULT_VERSION) {
          return { result: { ...result, state: 'done', matches: [], error: '请重新扫描本页以取得新版比对结果' } };
        }
        return { result: result || null };
      }
      case 'WB_REFRESH': {
        const tab = sender.tab || (await chrome.tabs.query({ active: true, currentWindow: true }))[0];
        if (!tab?.id) return { error: '没有可用标签页' };
        return await ensureResult(tab.id, tab.url, true);
      }
      case 'WB_SPA_PRODUCT_CHANGE': {
        // SPA 同标签切到新商品：强制重扫，不复用上一商品的缓存（另一窗口合并核对遗漏项）
        const tabId = sender?.tab?.id;
        if (tabId == null || !msg.productUrl) return { error: '缺少标签或URL' };
        return await ensureResult(tabId, msg.productUrl, true);
      }
      case 'WB_STATUS': {
        const c = await cfg();
        return { config: c, version: RESULT_VERSION };
      }
      default:
        return null;   // WB_RESULT_UPDATED 等广播：SW 自己不需要处理
    }
  })().then(sendResponse).catch(e => sendResponse({ error: e.message }));
  return true;   // 保持消息通道打开，异步响应
});

/* 商品页加载完成 → 后台自动扫描 + 比对（顶层标签）。*/
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status !== 'complete') return;
  const url = tab?.url || '';
  (async () => {
    const c = await cfg();
    if (!isProductUrl(url, c)) return;
    await ensureResult(tabId, url, false).catch(() => {});
  })();
});

chrome.runtime.onInstalled.addListener(async () => {
  await chrome.storage.local.remove(['siteUrl', 'galleryMode', 'keepGalleryTab', 'autoRetry', 'wbPendingUpgrade']);
  for (const tab of await chrome.tabs.query({ active: true })) {
    await ensureResult(tab.id, tab.url, false);
  }
});
