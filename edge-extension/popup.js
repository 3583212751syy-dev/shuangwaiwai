/* popup：只读后台已固定的结果。
 * 打开面板不再重新扫描/重新加载模型/重新比对；只有显式点「重新扫描本页」才重跑。
 * 图库匹配图由后台按「查询图 ↔ 候选图」显式配对后落盘，位置固定，不依赖对端 DOM 顺序。
 */
const $ = id => document.getElementById(id);
let current = null;
let index = new Map();
let setInfo = null;
let currentUrl = '';
let queryImages = [];   // 保留纯函数供人工复核与回归探针使用

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function zoom(src) {
  const lb = document.getElementById('lightbox');
  document.getElementById('lightbox-img').src = src;
  lb.style.display = 'flex';
}
function zoomAttr() {
  return "onclick=\"event.preventDefault();event.stopPropagation();zoom(this.src)\"";
}
function resetMatches(msg) {
  $('match-panel').classList.remove('hidden');
  $('match-grid').innerHTML = '';
  $('match-status').textContent = msg || '';
}

/* 图片位置固定：每一组独立成行，左边固定是「网页图」，右边固定是「图库匹配图」，
 * 组与组之间有边框分隔；query 与 src 由后台配对给定，不再按索引猜，绝不张冠李戴。 */
function renderMatches(items) {
  if (!items.length) { resetMatches('暂未找到图库匹配图'); return; }
  const sorted = [...items].sort((a, b) => (a.index ?? 0) - (b.index ?? 0));
  $('match-panel').classList.remove('hidden');
  $('match-status').textContent = '共 ' + sorted.length + ' 组（多角度图 + 买家评论图）';
  $('match-grid').innerHTML = sorted.map(x =>
    '<div class="match-row">' +
      '<div class="match-box"><h4>' + esc(x.kind || '商品多角度图') + ' · 网页图</h4>' +
        (x.query ? '<img src="' + esc(x.query) + '" alt="网页图" ' + zoomAttr() + '>' : '<div class="meta">无图</div>') +
      '</div>' +
      '<div class="match-box"><h4>图库匹配图 · ' + esc(x.title || '图库候选') + '</h4>' +
        (x.src ? '<img src="' + esc(x.src) + '" alt="图库匹配图" ' + zoomAttr() + '>' : '<div class="meta">无图</div>') +
        '<div class="meta">' + esc(x.sub || '') + '</div>' +
      '</div>' +
    '</div>').join('');
}

async function loadSet() {
  const built = await fetch(chrome.runtime.getURL('sku-set.json')).then(r => r.json()).catch(() => null);
  const cfg = await chrome.storage.local.get({ customSKUs: [], siteUrl: '' });
  // 表格「主管审核备注」页的表头字段（COUNT/ITEMS/NOTE/SOURCE/VERSION）曾被当成 SKU，
  // 加载时按真实编号格式过滤；原始表格真值文件保持不动可追溯。
  const valid = s => /^MLM\d{7,14}$/i.test(s) || /^[A-Z]{2,5}-[A-Z0-9-]{2,}$/i.test(s) || /^[A-Z0-9]{8,20}$/i.test(s);
  const builtItems = (built?.items || []).filter(x => valid(x.sku));
  const skipped = (built?.items || []).length - builtItems.length;
  const combined = { items: [...builtItems, ...(cfg.customSKUs || []).filter(valid).map(s => ({ sku: s, type: 'custom', sources: [{ sheet: '手动添加' }] }))] };
  setInfo = { built, custom: cfg.customSKUs || [], siteUrl: cfg.siteUrl };
  index = SKUMatch.buildIndex(combined);
  $('footer').textContent = `自有 SKU 集合：${setInfo.built?.count || 0} 条内置（${skipped} 条表头元数据已忽略）+ ${setInfo.custom.length} 条手动 · 数据来自 ${setInfo.built?.source || '—'}`;
}

function render(data) {
  current = data;
  // v2.0.0 总版本：SKU 判重已并入后台自动流程（扫描完即算、浮层/通知/popup 三处共用）。
  // 这里优先用后台统一结论；旧缓存没有 skuVerdict 时才本地兜底重算，保证口径一致。
  const r = data.skuVerdict || SKUMatch.verdict(data.skuCandidates || [], index);
  const v = $('verdict');
  v.className = r.duplicate ? 'dup' : (r.candidates.length ? 'safe' : 'unknown');
  v.innerHTML = esc(r.verdict) + '<small>' + (r.hits.length
    ? '命中：' + r.hits.map(h => esc(h.sku)).join('、')
    : (r.candidates.length ? '扫描到：' + r.candidates.map(c => esc(c.sku)).join('、') : '请在商品详情页使用')) + '</small>';

  const specs = (data.specs || []).map(s => '<li>' + esc(s) + '</li>').join('');
  const thumbs = (list, alt) => (list || []).slice(0, 8).map(u =>
    '<a class="img-link" href="' + esc(u) + '" target="_blank" title="' + esc(u) + '">' +
    '<img class="thumb" src="' + esc(u) + '" alt="' + esc(alt) + '" loading="lazy" ' +
    'onerror="this.style.display=\'none\';this.parentNode.textContent=\'图加载失败·点开\'" ' +
    zoomAttr() +
    '</a>').join('');
  const angleImgs = thumbs(data.images, '商品多角度图');
  const reviewImgs = thumbs(data.reviewImages, '买家评论实拍图');
  const counts = data.imageCounts || {};
  $('product').innerHTML =
    '<h3>商品信息</h3>' +
    '<div class="name">' + esc(data.name || '未识别到名称') + '</div>' +
    '<div class="meta">' + esc(data.url) + (data.price ? ' · 价格 ' + esc(data.price) : '') + '</div>' +
    (angleImgs ? '<h3>商品多角度图（' + (counts.angles ?? (data.images || []).length) + ' 张）</h3><div>' + angleImgs + '</div>' : '') +
    (reviewImgs ? '<h3>买家评论实拍图（' + (counts.reviews ?? (data.reviewImages || []).length) + ' 张）</h3><div>' + reviewImgs + '</div>'
                : '<div class="meta" style="margin-top:8px">该商品暂无买家评论图片</div>') +
    (specs ? '<h3>规格描述</h3><div class="spec"><ul>' + specs + '</ul></div>' : '<div class="meta" style="margin-top:8px">未识别到规格描述</div>') +
    (r.hits.length ? '<h3>重复依据（SKU 命中）</h3>' + r.hits.map(h => {
      const it = h.item || {};
      const src = (it.sources || []).map(x => x.sheet + (x.row ? ' 第' + x.row + '行' : '')).join('、');
      return '<div class="hit"><b>' + esc(h.sku) + '</b> · ' + esc(it.type === 'mlm' ? '平台商品 ID' : '内部 SKU') + (src ? '<br><span class="meta">' + esc(src) + '</span>' : '') + '</div>';
    }).join('') : '');
}

function statusOf(result) {
  if (!result) return '尚未处理本页 · 后台会自动扫描，也可点下方「重新扫描本页」';
  const t = result.updatedAt ? new Date(result.updatedAt).toLocaleString('zh-CN') : '';
  if (result.state === 'matching') return '后台正在比对底图库…（完成后自动固定，无需点击）';
  const n = result.runCount ? '第 ' + result.runCount + ' 次处理 · ' : '';
  return '结果已固定 · ' + n + t + ' · 关闭重开不会重做' + (result.error ? ' · ' + esc(result.error) : '');
}

function showResult(result) {
  if (!result) { $('status').textContent = statusOf(null); resetMatches(''); return; }
  $('status').textContent = statusOf(result);
  if (result.scan) render(result.scan);
  if (result.state === 'done') {
    if (result.matches?.length) renderMatches(result.matches);
    else resetMatches(result.error || '图库对比完成，未找到匹配图');
  } else {
    resetMatches('后台处理中，结果会自动出现…');
  }
}

/* 后台引擎自愈：unpacked 扩展改了 background.js 后，必须 reload 才会换掉旧的
 * service worker；旧 SW 没有 WB_STATUS/WB_REFRESH/WB_GET_RESULT handler，发消息会
 * 报 "Receiving end does not exist."。这里探测到旧引擎就自动 reload，并写标记让
 * 新 SW 启动后把已打开的商品页补扫一遍——全程不需要用户去 edge://extensions 手点。 */
let healing = false;
async function probeEngine() {
  // SW 空闲被回收时第一次消息要唤醒它，给一次重试，避免把「正在唤醒」误判成旧引擎
  for (let i = 0; i < 2; i++) {
    try {
      const r = await Promise.race([
        chrome.runtime.sendMessage({ type: 'WB_STATUS' }),
        new Promise((_, rej) => setTimeout(() => rej(new Error('probe timeout')), 1800))
      ]);
      if (r && r.config) return true;
    } catch { /* 再试一次 */ }
  }
  return false;
}
async function selfHeal() {
  if (healing) return false;
  healing = true;
  try {
    await chrome.storage.local.set({ wbPendingUpgrade: { at: Date.now(), url: currentUrl } });
  } catch {}
  $('status').textContent = '后台引擎版本过旧，正在自动升级；升级后会在后台补扫本页，请稍后重新打开面板。';
  $('verdict').className = 'unknown';
  $('verdict').textContent = '后台升级中';
  setTimeout(() => { try { chrome.runtime.reload(); } catch {} }, 1000);
  return true;
}

async function init() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  currentUrl = tab?.url || '';
  if (!(await probeEngine())) { await selfHeal(); return; }
  const r = await chrome.runtime.sendMessage({ type: 'WB_GET_RESULT', productUrl: currentUrl });
  showResult(r?.result || null);
}

/* 仅显式点击才重跑；后台处理与结果固定均不由此触发。 */
async function refresh() {
  $('scan').disabled = true;
  $('status').textContent = '正在检查后台引擎…';
  try {
    if (!(await probeEngine())) { await selfHeal(); return; }
    $('status').textContent = '已请求重新处理，后台运行中…';
    // MV3 SW 可能在 WB_STATUS 唤醒后又空闲回收，导致首条 WB_REFRESH 报
    // "Receiving end does not exist"；唤醒后重试一次（用户零感知）。
    let r = null;
    for (let i = 0; i < 2; i++) {
      try { r = await chrome.runtime.sendMessage({ type: 'WB_REFRESH', productUrl: currentUrl }); break; }
      catch (e) {
        if (i === 1 || !/Receiving end does not exist/i.test(e?.message || '')) throw e;
        await new Promise(res => setTimeout(res, 1200));
      }
    }
    if (r?.error) throw new Error(r.error);
    $('status').textContent = '后台处理中，完成后自动固定…';
  } catch (e) {
    $('status').textContent = '处理失败：' + (e?.message || e);
  } finally {
    $('scan').disabled = false;
  }
}

/* 人工复核：打开线上工具看完整结果（用户主动点击，才切到前台），不参与后台固定流程。 */
function queryImageList() {
  const all = [], seen = new Set();
  for (const u of [...(current?.images || []), ...(current?.reviewImages || [])]) {
    if (!u || seen.has(u)) continue;
    seen.add(u); all.push(u);
    if (all.length >= 12) break;
  }
  return all;
}
function galleryUrl() {
  queryImages = queryImageList();
  const base = setInfo?.siteUrl || 'https://product-image-match.app.workbuddy.host/?sharecode=MTCP4KDYCY';
  const u = new URL(base);
  for (const img of queryImages) u.searchParams.append('img', img);
  if (queryImages.length) u.searchParams.set('autorun', '1');
  return u.toString();
}
async function openOnlineTool() {
  const url = galleryUrl();
  await chrome.tabs.create({ url, active: true });
  $('status').textContent = '已打开线上工具供人工复核（后台固定结果不变）';
}

$('scan').onclick = refresh;
$('compare').onclick = () => openOnlineTool().catch(e => $('status').textContent = '打开失败：' + e.message);
$('copy').onclick = async () => {
  if (!current) return;
  const text = [
    '商品名称：' + current.name,
    '商品链接：' + current.url,
    'SKU：' + (current.skuCandidates || []).map(x => x.sku).join('、'),
    '规格：', ...(current.specs || []),
    '商品多角度图：', ...(current.images || []),
    '买家评论实拍图：', ...(current.reviewImages || [])
  ].join('\n');
  try { await navigator.clipboard.writeText(text); $('status').textContent = '已复制扫描结果'; }
  catch { $('status').textContent = '复制失败，请手动选择文本'; }
};
$('lightbox').onclick = () => { $('lightbox').style.display = 'none'; $('lightbox-img').src = ''; };

// 后台处理完成/刷新后自动更新本面板，不需要用户再点一次
chrome.runtime.onMessage.addListener(msg => {
  if (msg?.type === 'WB_RESULT_UPDATED' && msg.productUrl === currentUrl) showResult(msg.result);
});

(async () => {
  try { await loadSet(); } catch (e) { $('status').textContent = 'SKU 集合加载失败：' + e.message; }
  try { await init(); } catch (e) { $('status').textContent = '读取后台结果失败：' + e.message; }
})();
