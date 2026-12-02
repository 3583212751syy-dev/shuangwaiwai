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

const DEFAULTS = {
  autoProcess: true,
  ttlHours: 24,
  keepGalleryTab: false,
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
    const h = new URL(url).hostname.toLowerCase();
    const sites = String(c.autoSites || '').split(/[,\s]+/).map(s => s.trim().toLowerCase()).filter(Boolean);
    return sites.some(s => h === s || h.endsWith('.' + s));
  } catch { return false; }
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
  await chrome.scripting.executeScript({ target: { tabId }, files: ['content.js'] });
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
  const g = galleryUrlFor(data, c.siteUrl, productUrl);
  await writeResult(productUrl, {
    state: g ? 'matching' : 'done',
    scan: data,
    sig: g ? g.sig : sigOf(data),
    queryImages: g ? g.imgs : [],
    matches: [],                       // 重跑时先清空，观察器回传后一次性固定
    galleryStatus: '',
    error: '',
    runCount: (prev?.runCount || 0) + 1
  });
  if (!g) {
    return { result: await writeResult(productUrl, { state: 'done', error: '未扫描到可比对图片' }) };
  }
  await openGalleryTab(g.url);
  return { started: true, sig: g.sig };
}

/* 观察器回传：把「查询图 ↔ 图库候选」显式配对后固定，位置不再依赖对端 DOM 顺序。
 * 后台筛选：丢掉没有查询图、没有候选图的空组。 */
async function finishGallery(msg, senderTabId) {
  const all = await readCache();
  const productUrl = msg.wbFor;
  if (!productUrl) return { error: '缺少 wbFor' };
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
  const result = await writeResult(productUrl, {
    state: 'done',
    matches,
    galleryStatus: msg.status || '',
    galleryDone: !!msg.done,
    error: msg.error || ''
  });
  const c = await cfg();
  if (!c.keepGalleryTab && senderTabId) {
    try { await chrome.tabs.remove(senderTabId); } catch { /* 已关闭 */ }
    if ((await getGalleryTabId()) === senderTabId) await setGalleryTabId(null);
  }
  return { matches: matches.length, state: result.state };
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  (async () => {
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

/* 商品页加载完成 → 后台自动扫描 + 比对；图库标签就绪 → 注入完成观察器。*/
chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (changeInfo.status !== 'complete') return;
  const url = tab?.url || '';
  (async () => {
    const c = await cfg();
    if (isGalleryUrl(url)) {
      await chrome.scripting.executeScript({ target: { tabId }, files: ['gallery-observer.js'] }).catch(() => {});
      return;
    }
    if (!isProductUrl(url, c)) return;
    await ensureResult(tabId, url, false).catch(() => {});
  })();
});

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
  chrome.storage.local.get(DEFAULTS, cur => chrome.storage.local.set({ ...DEFAULTS, ...(cur || {}) }));
});
finishPendingUpgrade();
