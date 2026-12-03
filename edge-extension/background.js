/* 后台处理引擎（MV3 service worker）
 * 目标：商品页打开后「后台自动扫描 + 后台比对底图库 + 结果固定落盘」，
 *       popup 只读缓存，不再每点一下就从头做一遍。
 *
 * 设计要点：
 *  - 全程 active:false，不抢前台焦点（用户硬规则）。
 *  - SW 30 秒空闲会被回收，所以观察器放在图库标签页内常驻；配对所需的
 *    productUrl / 查询图顺序全部编码在图库 URL 上，SW 不依赖内存态。
 *  - 幂等键 = 商品 URL + 送检图 URL 顺序；同页同图、已出结果、未过期 → 直接返回缓存，不重跑。
 *  - 结果按 productUrl 存 chrome.storage.local，popup 打开即渲染，关闭再打开不重算。
 */

importScripts('lib/sku.js');   // SKU 判重库（UMD，self.SKUMatch）——总版本里 SKU 对比并入后台自动流程

const DEFAULTS = {
  autoProcess: true,
  ttlHours: 24,
  keepGalleryTab: false,
  galleryMode: 'iframe',      // iframe=当前商品页内嵌（默认，不开新标签）；background=后台静默标签
  notifyMode: 'both',         // both=页面浮层+桌面通知；page=仅浮层；desktop=仅桌面；off=不通知
  autoRetry: 2,               // 模型卡住/失败时自动重试次数（如实告知，不假报结果）
  siteUrl: 'https://product-image-match.app.workbuddy.host/?sharecode=MTCP4KDYCY',
  autoSites: 'mercadolibre.com,mercadolibre.com.mx,mercadolibre.com.ar,mercadolibre.com.co,mercadolivre.com.br'
};
const CACHE_KEY = 'wbResults';      // { [productUrl]: result }
const MAX_CACHE = 60;
const GALLERY_MARK = 'wbAuto=1';    // 图库标签 URL 标记，避免把自身当商品页重复处理
const PROCESSING_GUARD_MS = 180000; // 比对进行中 3 分钟内重复事件不重跑（观察器 120s 兜底会收口）

const cfg = async () => (await chrome.storage.local.get(DEFAULTS));
const now = () => Date.now();

function hash(s) {
  // FNV-1a：仅用于缓存签名，不用于任何安全用途
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) { h ^= s.charCodeAt(i); h = Math.imul(h, 16777619); }
  return String(h >>> 0);
}
function sigOf(d) {
  // 图片 URL 变了才允许重跑；商品名/价格变动不触发重新比对
  const imgs = [...(d.images || []), ...(d.reviewImages || [])];
  return hash(JSON.stringify([d.url || '', imgs]));
}
function queryImages(d) {
  const all = [], seen = new Set();
  for (const u of [...(d.images || []), ...(d.reviewImages || [])]) {
    if (!u || seen.has(u)) continue;
    seen.add(u); all.push(u);
    if (all.length >= 12) break;   // 线上工具 autoImportFromQuery 上限 12 张
  }
  return all;
}

/* 内容级去重：卖家常把同一张图上传多次，资产 ID 不同但内容完全一样，
 * imageKey 按资产去重抓不住，面板就会出现"多角度图全是同一张"。
 * 这里下载图片字节算 SHA-256（只读前 256KB 足够判定），视觉重复只留一张。
 * 取不到字节（网络失败/防盗链）按原样保留——宁可多显示也不误删真实角度图。 */
async function hashUrlBytes(u) {
  try {
    const r = await fetch(u, { credentials: 'omit' });
    if (!r.ok) return '';
    const buf = await r.arrayBuffer();
    const d = await crypto.subtle.digest('SHA-256', buf.byteLength > 262144 ? buf.slice(0, 262144) : buf);
    return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, '0')).join('');
  } catch { return ''; }
}
async function dedupeByContent(images, reviewImages) {
  const imgs = images || [], revs = reviewImages || [];
  const [ih, rh] = await Promise.all([
    Promise.all(imgs.map(hashUrlBytes)),
    Promise.all(revs.map(hashUrlBytes))
  ]);
  const seen = new Set();
  const outImgs = [], outRevs = [];
  imgs.forEach((u, i) => {
    const h = ih[i];
    if (h) { if (seen.has(h)) return; seen.add(h); }   // 与前面内容相同 → 丢弃
    outImgs.push(u);
  });
  revs.forEach((u, i) => {
    const h = rh[i];
    if (h) { if (seen.has(h)) return; seen.add(h); }   // 评论图与图库图同内容也去重
    outRevs.push(u);
  });
  return { imgs: outImgs, reviews: outRevs };
}

/* v2.1.1 感知级去重：用户实拍发现"6 张图里还有重复"——那是卖家把同一张图
 * 重复上传，mlstatic 资产 ID 不同、字节也可能不同，SHA-256 抓不到。
 * 用 64bit dHash（9×8 灰度差分）做感知去重：汉明距离 ≤5/64 视为同一张，
 * 只保留先出现的一张（getImages 已保证先出现的质量最好）。取不到哈希就保留（fail-open）。 */
const dhashCache = new Map();   // url -> Promise<hex|null>
const DEDUP_HAMMING = 5;
function hamming64(a, b) {
  let n = 0;
  for (let i = 0; i < 16; i++) {              // 64bit = 16 个 hex 字符，每字符 4 位
    const x = parseInt(a[i], 16) ^ parseInt(b[i], 16);
    n += (x & 1) + ((x >> 1) & 1) + ((x >> 2) & 1) + ((x >> 3) & 1);
  }
  return n;
}
function dHashOf(url) {
  if (!dhashCache.has(url)) {
    dhashCache.set(url, (async () => {
      try {
        if (typeof createImageBitmap !== 'function' || typeof OffscreenCanvas === 'undefined') return null;
        const ctrl = new AbortController();
        const t = setTimeout(() => ctrl.abort(), 10000);
        const res = await fetch(url, { credentials: 'omit', signal: ctrl.signal });
        clearTimeout(t);
        if (!res.ok) return null;
        const bmp = await createImageBitmap(await res.blob());
        const W = 9, H = 8;
        const cv = new OffscreenCanvas(W, H);
        const cx = cv.getContext('2d', { willReadFrequently: true });
        cx.drawImage(bmp, 0, 0, W, H);
        bmp.close?.();
        const d = cx.getImageData(0, 0, W, H).data;
        const g = [];
        for (let i = 0; i < W * H; i++) g.push(0.299 * d[i * 4] + 0.587 * d[i * 4 + 1] + 0.114 * d[i * 4 + 2]);
        let hex = '';
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < H; x++) {
            let bit = g[y * W + x] < g[y * W + x + 1] ? 1 : 0;
            hex += bit;
          }
        }
        // 64 bits -> 16 hex
        let out = '';
        for (let i = 0; i < 64; i += 4) out += parseInt(hex.slice(i, i + 4), 2).toString(16);
        return out;
      } catch { return null; }
    })());
  }
  return dhashCache.get(url);
}
async function dedupePerceptual(list) {
  try {
    if (!Array.isArray(list) || list.length < 2) return list;
    const hashes = await Promise.all(list.map(u => dHashOf(u)));
    const keptH = [], out = [];
    for (let i = 0; i < list.length; i++) {
      const h = hashes[i];
      if (!h) { out.push(list[i]); continue; }               // 取不到哈希 → 保留，不误删
      if (keptH.some(k => hamming64(k, h) <= DEDUP_HAMMING)) continue;
      keptH.push(h);
      out.push(list[i]);
    }
    return out;
  } catch { return list; }                                  // 去重失败不影响主流程
}
/* SKU 判重并入后台流程（v2.0.0 总版本）：以前 SKU 只在 popup 打开时本地算，
 * 自动流程（浮层/通知）完全没做 SKU 对比——用户看到的就是"新插件不比 SKU"。
 * 现在扫描完成即算 skuVerdict 并落盘，浮层、通知、popup 三处共用同一份结论。 */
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

function galleryUrlFor(d, siteUrl, productUrl) {
  const imgs = queryImages(d);
  if (!imgs.length) return null;
  const u = new URL(siteUrl);
  for (const img of imgs) u.searchParams.append('img', img);
  u.searchParams.set('autorun', '1');
  u.searchParams.set('wbAuto', '1');
  u.searchParams.set('wbFor', productUrl);
  u.searchParams.set('wbSig', sigOf(d));
  return { url: u.toString(), imgs, sig: sigOf(d) };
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
async function sameService(path, body) {
  const r = await fetch(SAME_SERVICE + path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined
  });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}
async function sameCheck(data) {
  try {
    const j = await sameService('/api/check', {
      itemId: data.itemId || null,
      title: data.name || '',
      url: data.url || '',
      repImage: (data.images || [])[0] || null,
      pageType: data.pageType || 'other'
    });
    return { available: true, ...j };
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
function buildSetVerdict(result) {
  const sku = result.skuVerdict || result.scan?.skuVerdict || null;
  const same = result.sameVerdict || null;
  const n = (result.matches || []).length;
  if (sku?.duplicate) {
    return { level: 'dup', summary: `重复商品 · SKU 命中自有库（${sku.hits.map(h => h.sku).join('、')}）` };
  }
  // 本机已收录库（ML 同款识别 items.jsonl）：同 SKU 收录过 = 重复，与内置库同级
  if (same?.available && same.stage1?.duplicate) {
    const who = same.stage1.itemId || same.stage1.recorded?.itemId || '';
    return { level: 'dup', summary: `重复商品 · 本机库已收录${who ? `（${who}）` : ''}` };
  }
  if (n > 0) {
    // 只有页面真的识别到了 SKU 且未命中时才注明；页面压根没识别到编号时不硬说"未命中"
    const skuSeen = sku && ((sku.hits?.length || 0) + (sku.candidates?.length || 0) > 0);
    return { level: 'dup', summary: `疑似同款 · 底图库命中 ${n} 组${skuSeen ? '（SKU 未命中）' : ''}` };
  }
  // 本机底图 dHash 命中（编号不同但主图指纹同款）
  if (same?.available && same.stage2?.duplicate) {
    const m = same.stage2.matched || {};
    return { level: 'dup', summary: `疑似同一产品 · 本机底图命中${m.itemId ? `（${m.itemId}）` : ''}${m.distance != null ? ` 距离 ${m.distance}/64` : ''}` };
  }
  if (result.error) {
    return { level: 'warn', summary: '比对未完成 · ' + (result.error || '图库未返回结论') };
  }
  const skuSeen = (sku?.candidates || []).length > 0;
  const sameOff = same && !same.available ? ' · 本机服务未连' : '';
  return {
    level: 'ok',
    summary: '未发现重复 · ' + (skuSeen ? 'SKU 识别到但不在自有库，' : '') + '底图库无同款/相似' + sameOff
  };
}

/* 结果出来就主动告诉用户——不管有没有同款。
 * 双通道：① 给商品页 content script 发 WB_SHOW_VERDICT，就地弹浮层；
 *        ② Windows 桌面通知（notifyMode=both/desktop 时）。
 * 绝不因为"没匹配到"就静默：无同款也是一条明确结论。 */
async function notifyUser(productUrl, result) {
  const c = await cfg();
  const mode = c.notifyMode || 'both';
  if (mode === 'off') return;
  const v = buildSetVerdict(result);
  const title = v.summary;
  let msg = (result.scan?.name || '').slice(0, 60) || productUrl.slice(0, 60);
  const cnt = result.scan?.imageCounts;
  if (cnt) msg += ` · 识别到 ${cnt.angles ?? 0} 张角度图 + ${cnt.reviews ?? 0} 张评论图`;
  // ① 页面浮层（就地展示集合级结论 + 命中配对，由 content.js 渲染）
  if (mode === 'both' || mode === 'page') {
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
          state: result.state, error: result.error || ''
        }).catch(() => {});
      }
    } catch { /* 页面已关闭则忽略 */ }
  }
  // ② 桌面通知（同时记一条审计日志，便于确认"确实通知过"，也供排障）
  let noticeSent = false;
  if ((mode === 'both' || mode === 'desktop') && chrome.notifications?.create) {
    try {
      chrome.notifications.create(`wb-${hash(productUrl)}-${now()}`, {
        type: 'basic',
        iconUrl: chrome.runtime.getURL('icon.png'),
        title: '选品排重助手 · ' + title,
        message: msg,
        priority: 1
      }, () => {});
      noticeSent = true;
    } catch { /* 通知权限被拒则忽略，浮层仍会显示 */ }
  }
  try {
    const log = (await chrome.storage.local.get('wbNoticeLog')).wbNoticeLog || [];
    log.push({ at: now(), title, message: msg, state: result.state, noticeSent, matches: (result.matches || []).length });
    await chrome.storage.local.set({ wbNoticeLog: log.slice(-50) });
  } catch { /* 审计失败不影响主流程 */ }
}

/* 模型加载卡住/失败判定：这类错误是"如实告知 + 自动重试"，不是成功结果。
 * 只有明确拿到候选图（matches>0）或工具报"查找完成"才算成功。 */
function isRetryableFailure(msg) {
  const s = ((msg.error || '') + ' ' + (msg.status || '')).toLowerCase();
  if (msg.done === true) return false;                      // 工具明确完成，即便 0 结果也不重试
  if ((msg.items || []).length > 0) return false;            // 已拿到候选图，不重试
  return /超时|卡住|失败|timeout|模型|加载|导入失败|查找失败|error|network|断流/.test(s);
}
async function writeResult(productUrl, patch) {
  const all = await readCache();
  const prev = all[productUrl] || {};
  const next = { ...prev, ...patch, productUrl, updatedAt: now() };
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

function isGalleryUrl(url) { return !!url && url.includes(GALLERY_MARK); }
function isProductUrl(url, c) {
  if (!url || !/^https?:/.test(url) || isGalleryUrl(url)) return false;
  try {
    const u = new URL(url);
    const h = u.hostname.toLowerCase();
    const sites = String(c.autoSites || '').split(/[,\s]+/).map(s => s.trim().toLowerCase()).filter(Boolean);
    if (!sites.some(s => h === s || h.endsWith('.' + s))) return false;
    // v2.1.1 必须是商品详情页（URL 里带商品 ID 才处理）：
    // 列表/搜索页（listado/搜索词路径、无 MLM 编号）一律不扫描不弹面板，
    // 根治"面板挂在列表页转圈"的问题。口径与 lib-same.parseItemId 一致。
    if (/(\/ML[A-Z]{0,4}-?\d{6,})(?=\/|$|-|_)/i.test(u.pathname)) return true;
    if (/\/p\/ML/i.test(u.pathname)) return true;                    // 目录商品页 /p/MLM...
    if (/\/up\/ML/i.test(u.pathname)) return true;                   // 国际购 /up/MLU...
    if (/[?&](?:item_id|itemId)=ML[A-Z]{0,4}\d{6,}/i.test(u.search)) return true;
    return false;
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
    if (!t?.url || isGalleryUrl(t.url)) return false;
    try {
      const u = new URL(t.url);
      return u.hostname === target.hostname && u.pathname === target.pathname;
    } catch { return false; }
  });
}

async function getGalleryTabId() {
  try { return (await chrome.storage.session.get('galleryTabId')).galleryTabId || null; }
  catch { return null; }
}
async function setGalleryTabId(id) {
  try { await chrome.storage.session.set({ galleryTabId: id }); } catch { /* 忽略 */ }
}
async function openGalleryTab(url) {
  const old = await getGalleryTabId();
  if (old) {
    const t = await chrome.tabs.get(old).catch(() => null);
    if (t) { await chrome.tabs.update(old, { url, active: false }); return old; }
  }
  const t = await chrome.tabs.create({ url, active: false });
  await setGalleryTabId(t.id);
  return t.id;
}

async function scanTab(tabId) {
  // lib-same.js 先注入：content.js 的 ML 字段（商品ID/页面类型/配送判定）依赖 window.MLX
  await chrome.scripting.executeScript({ target: { tabId }, files: ['lib-same.js', 'content.js'] });
  const out = await chrome.tabs.sendMessage(tabId, { type: 'WB_SCAN_PAGE_V2' });
  if (!out?.ok) throw new Error(out?.error || '页面未返回扫描结果');
  return out.data;
}

async function ensureResult(tabId, productUrl, force) {
  const c = await cfg();
  if (!c.autoProcess && !force) return { skipped: 'autoProcess=off' };
  const cache = await readCache();
  const prev = cache[productUrl];
  const ttl = Math.max(1, Number(c.ttlHours) || 24) * 3600e3;
  // 处理中防重：页面重复 complete / SPA 跳转 / 用户连点都不能让后台又从头做一遍
  if (!force && prev && prev.state === 'matching' && prev.updatedAt &&
      (now() - prev.updatedAt < PROCESSING_GUARD_MS)) {
    return { processing: true, result: prev };
  }
  // 幂等：同页同图、结果已固定、未过期 → 直接返回，绝不重新做
  if (!force && prev && prev.state === 'done' && prev.sig &&
      prev.updatedAt && (now() - prev.updatedAt < ttl)) {
    return { cached: true, result: prev };
  }

  const data = await scanTab(tabId);
  // 内容级去重：多角度图里"资产ID不同但内容相同"的重复图只保留一张
  try {
    const dd = await dedupeByContent(data.images, data.reviewImages);
    if (dd.imgs.length !== (data.images || []).length ||
        dd.reviews.length !== (data.reviewImages || []).length) {
      data.images = dd.imgs;
      data.reviewImages = dd.reviews;
      data.contentDeduped = true;
    } else {
      data.images = dd.imgs; data.reviewImages = dd.reviews;
    }
  } catch { /* 去重失败不影响主流程，按原样送检 */ }
  // v2.1.1 感知级去重（dHash）：同一张图被卖家重复上传（资产ID不同、字节不同）也要并成唯一
  try {
    const before = (data.images || []).length;
    data.images = await dedupePerceptual(data.images);
    data.reviewImages = await dedupePerceptual(data.reviewImages);
    if (Array.isArray(data.descImages)) data.descImages = await dedupePerceptual(data.descImages);
    data.dedupRemoved = Math.max(0, before - (data.images || []).length);
    if (data.dedupRemoved > 0) data.perceptualDeduped = true;
    // 整合成唯一集合：角度图 + 介绍图 + 评论实拍，作为「一个商品」整体送底图库，不是一张张零散比
    data.compareImages = [...(data.images || []), ...(data.descImages || []), ...(data.reviewImages || [])];
    data.imageCounts = {
      angles: (data.images || []).length,
      descs: (data.descImages || []).length,
      reviews: (data.reviewImages || []).length
    };
  } catch { /* fail-open */ }
  // SKU 判重 + 本机服务两级去重并入自动流程：扫描完并行出结论，与图片比对统一落盘
  const [skuVerdict, sameVerdict] = await Promise.all([
    skuVerdictFor(data.skuCandidates),
    sameCheck(data)
  ]);
  if (skuVerdict) data.skuVerdict = skuVerdict;
  // v2.1.1 ID 即计入的 SKU：商品ID 命中内置库 / 本机已收录 / dHash 库任一 → 直接出"重复商品"
  // 总结论并通知，不再等 45 秒的线上模型加载（用户要求：没有同 SKU 才去搜图）。
  const decisive = skuVerdict?.duplicate ||
    sameVerdict?.stage1?.duplicate || sameVerdict?.stage2?.duplicate;
  const g = decisive ? null : galleryUrlFor(data, c.siteUrl, productUrl);
  const staged = await writeResult(productUrl, {
    state: g ? 'matching' : 'done',
    scan: data,
    skuVerdict,                        // 顶层同时存一份，浮层/通知/popup 直接读，不用进 scan 翻
    sameVerdict,                       // 本机服务两级去重（SKU 已收录 + 主图 dHash）
    sig: g ? g.sig : sigOf(data),
    queryImages: g ? g.imgs : [],
    matches: [],                       // 重跑时先清空，观察器回传后一次性固定
    galleryStatus: decisive ? 'SKU/本机库已命中，跳过线上比对' : '',
    error: '',
    runCount: (prev?.runCount || 0) + 1
  });
  // SKU 命中（内置库或本机已收录）= 最高优先级结论（排重以本插件为准）：不等图片比对
  //（模型加载约 45 秒），扫描完立即先告知一次；图片比对完成后 finishGallery 再给集合级总结论。
  if (skuVerdict?.duplicate || sameVerdict?.stage1?.duplicate || sameVerdict?.stage2?.duplicate) {
    await notifyUser(productUrl, staged);   // 命中即终局通知（decisive 时 g=null，不会再有第二次）
  }
  if (!g) {
    const r = await writeResult(productUrl, { state: 'done', error: '未扫描到可比对图片', retryCount: 0 });
    await notifyUser(productUrl, r);   // 无可比对图也要告诉用户，不静默
    return { result: r };
  }
  await writeResult(productUrl, { galleryUrl: g.url, retryCount: 0 });
  if (c.galleryMode === 'iframe') {
    // 当前页 iframe 模式：让商品页 content.js 就地嵌入图库 iframe，不新开标签
    try {
      const tabs = await productTabs(productUrl);
      for (const t of tabs) chrome.tabs.sendMessage(t.id, {
        type: 'WB_EMBED_GALLERY', url: g.url, wbFor: productUrl
      }).catch(() => {});
    } catch { /* 页面不可用则回退到后台标签 */ await openGalleryTab(g.url); }
  } else {
    await openGalleryTab(g.url);
  }
  return { started: true, sig: g.sig, mode: c.galleryMode || 'background' };
}

/* 观察器回传：把「查询图 ↔ 图库候选」显式配对后固定，位置不再依赖对端 DOM 顺序。
 * 后台筛选：丢掉没有查询图、没有候选图的空组。 */
async function finishGallery(msg, senderTabId) {
  const all = await readCache();
  const productUrl = msg.wbFor;
  if (!productUrl) return { error: '缺少 wbFor' };
  // v2.1.1 终局保护：SKU/本机库命中后已直接出结论（跳过线上比对），
  // 迟到的图库回包不能再改写已固定的集合级结论。
  const prevAll = all[productUrl];
  if (prevAll?.galleryStatus?.includes('跳过线上比对')) return { ignored: 'decisive-verdict' };
  // 只关闭"真正的图库标签"；当前页 iframe 模式 sender 是商品页 tab，绝不能误关。
  let galleryTabId = null;
  if (senderTabId != null) {
    try {
      const t = await chrome.tabs.get(senderTabId);
      if (isGalleryUrl(t?.url)) galleryTabId = senderTabId;
    } catch { /* 标签已关闭 */ }
  }
  const prev = all[productUrl] || {};
  const imgs = prev.queryImages || msg.imgs || [];
  const angleCount = (prev.scan?.images || []).length;
  const matches = (msg.items || []).map(x => {
    const query = imgs[x.index] || '';
    return {
      index: x.index,
      query,
      kind: x.index >= angleCount ? '买家评论实拍图' : '商品多角度图',
      title: x.title || '图库候选',
      sub: x.sub || '',
      src: x.src || ''
    };
  }).filter(x => x.query && x.src);   // 只固定「有网页图且有图库图」的有效配对，空组/越界组直接丢掉

  const c = await cfg();
  const maxRetry = Math.max(0, Number(c.autoRetry ?? 2) || 0);
  const used = prev.retryCount || 0;

  // 模型卡住/彻底失败：如实告知并在额度内自动重试一次新的图库加载。
  // 关键：绝不把失败伪装成"完成无同款"——用户明确要求不假报。
  if (isRetryableFailure(msg) && used < maxRetry) {
    await writeResult(productUrl, {
      state: 'matching',
      retryCount: used + 1,
      galleryStatus: msg.status || '',
      error: (msg.error || msg.status || '模型加载不稳定') + ` · 正在自动重试 ${used + 1}/${maxRetry}`,
      updatedAt: now()   // 刷新 guard 计时，让重试不被 3 分钟防重挡掉
    });
    // 换 retry 参数重新打开，绕开任何 CDN/内存缓存，重跑观察器
    try {
      const u = new URL(prev.galleryUrl || c.siteUrl);
      u.searchParams.set('wbRetry', String(used + 1));
      const retryUrl = u.toString();
      if (c.galleryMode === 'iframe') {
        const tabs = await productTabs(productUrl);
        for (const t of tabs) chrome.tabs.sendMessage(t.id, {
          type: 'WB_EMBED_GALLERY', url: retryUrl, wbFor: productUrl
        }).catch(() => {});
      } else {
        await openGalleryTab(retryUrl);
      }
    } catch { /* 重开失败由下次兜底收口 */ }
    // 关掉本次的图库标签（仅后台标签模式；iframe 模式 sender 是商品页，绝不能关）
    if (!c.keepGalleryTab && galleryTabId) {
      try { await chrome.tabs.remove(galleryTabId); } catch {}
      if ((await getGalleryTabId()) === galleryTabId) await setGalleryTabId(null);
    }
    return { retry: used + 1, state: 'matching' };
  }

  const finalError = (msg.error || (msg.done ? '' : '图库未完成比对，已固定当前结果'));
  const result = await writeResult(productUrl, {
    state: 'done',
    matches,
    galleryStatus: msg.status || '',
    galleryDone: !!msg.done,
    error: finalError,
    retryCount: used
  });
  // 结果固定（不管有没有同款、成功还是如实报错）都主动通知用户
  await notifyUser(productUrl, result);
  if (!c.keepGalleryTab && galleryTabId) {
    try { await chrome.tabs.remove(galleryTabId); } catch { /* 已关闭 */ }
    if ((await getGalleryTabId()) === galleryTabId) await setGalleryTabId(null);
  }
  return { matches: matches.length, state: result.state, error: finalError };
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
      case 'WB_GALLERY_RESULT':
        return await finishGallery(msg, sender?.tab?.id);
      case 'WB_GET_RESULT': {
        const all = await readCache();
        return { result: all[msg.productUrl] || null };
      }
      case 'WB_REFRESH': {
        const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
        if (!tab?.id) return { error: '没有可用标签页' };
        return await ensureResult(tab.id, msg.productUrl || tab.url, true);
      }
      case 'WB_STATUS': {
        const c = await cfg();
        return { config: c, galleryTabId: await getGalleryTabId() };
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
  // 顶层图库标签就绪 → 注入观察器（iframe 里的图库由下方 webNavigation 注入）
  if (isGalleryUrl(url)) {
    injectGalleryObserver(tabId, 0);
    return;
  }
  (async () => {
    const c = await cfg();
    if (!isProductUrl(url, c)) return;
    await ensureResult(tabId, url, false).catch(() => {});
  })();
});

/* 图库就绪注入观察器：webNavigation 覆盖顶层图库标签 + 当前页内嵌 iframe 两种承载。
 * frameId 精确落到图库那个 frame，商品页自身不会被误注入。 */
function injectGalleryObserver(tabId, frameId) {
  return chrome.scripting.executeScript({
    target: { tabId, frameIds: [frameId] }, files: ['gallery-observer.js']
  }).catch(() => {});
}
if (chrome.webNavigation?.onCompleted) {
  chrome.webNavigation.onCompleted.addListener(d => {
    if (d.frameId == null) return;
    if (isGalleryUrl(d.url)) injectGalleryObserver(d.tabId, d.frameId);
  });
  // iframe 可能在 onCompleted 之后才由 JS 改 src，补充 onReferenceFragmentUpdated 场景
  chrome.webNavigation.onDOMContentLoaded?.addListener(d => {
    if (d.frameId != null && isGalleryUrl(d.url)) injectGalleryObserver(d.tabId, d.frameId);
  });
}

/* 自愈收口：popup 探测到旧 SW 会写 wbPendingUpgrade 标记后 reload。
 * 新 SW 启动读到此标记 → 给已开的图库标签补注入观察器、把已打开的商品页补扫一遍，
 * 并把结果广播给可能重新打开的 popup。标记处理后删除，只补扫一次，不会循环。 */
async function finishPendingUpgrade() {
  let pending;
  try { pending = (await chrome.storage.local.get('wbPendingUpgrade')).wbPendingUpgrade; }
  catch { return; }
  if (!pending) return;
  await chrome.storage.local.remove('wbPendingUpgrade');
  const c = await cfg();
  let tabs = [];
  try { tabs = await chrome.tabs.query({}); } catch { return; }
  for (const t of tabs) {
    const url = t?.url || '';
    if (isGalleryUrl(url)) {
      await chrome.scripting.executeScript({ target: { tabId: t.id }, files: ['gallery-observer.js'] }).catch(() => {});
    } else if (isProductUrl(url, c)) {
      await ensureResult(t.id, url, false).catch(() => {});
    }
  }
}
chrome.runtime.onInstalled.addListener(() => {
  // 升级/新装都强制默认「当前页 iframe」；其余保留用户既有配置
  chrome.storage.local.get(DEFAULTS, cur => chrome.storage.local.set({ ...DEFAULTS, ...(cur || {}), galleryMode: 'iframe' }));
});
/* 一次性迁移：老用户本地存的是 background，改 DEFAULTS 不会覆盖已存值。
 * 升级后启动强制切到 iframe 并打标记；标记存在后不再改，尊重用户之后手动切回。 */
async function migrateIframeDefault() {
  try {
    const st = await chrome.storage.local.get('wbIframeDefaultMigrated');
    if (st.wbIframeDefaultMigrated) return;
    await chrome.storage.local.set({ galleryMode: 'iframe', wbIframeDefaultMigrated: true });
  } catch { /* 忽略 */ }
}
migrateIframeDefault();
finishPendingUpgrade();
