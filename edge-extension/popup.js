const $ = id => document.getElementById(id);
let current = null;
let index = new Map();
let setInfo = null;
let galleryTabId = null;
let queryImages = [];   // 本次送底图库比对的图片顺序（多角度图在前、买家评论图在后）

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
function renderMatches(items) {
  if (!items.length) { resetMatches('暂未找到图库匹配图'); return; }
  $('match-panel').classList.remove('hidden');
  $('match-status').textContent = '共 ' + items.length + ' 组（多角度图 + 买家评论图）';
  $('match-grid').innerHTML = items.map(x => {
    const q = x.query || current?.images?.[0] || '';
    // 来源由结果分组索引自己判定，不依赖调用方额外传字段：前 N 组是图库多角度图，
    // 之后是买家评论图（送检顺序与线上工具 section 顺序一致）。
    const angleCount = (current?.images || []).length;
    const kind = x.kind || (typeof x.index === 'number' && x.index >= angleCount ? '买家评论实拍图' : '商品多角度图');
    return '<div class="match-box"><h4>' + esc(kind) + '</h4>' +
      (q ? '<img src="' + esc(q) + '" alt="网页图" ' + zoomAttr() + '>' : '<div class="meta">无图</div>') +
      '</div><div class="match-box"><h4>' + esc(x.title || '图库候选') + '</h4>' +
      (x.src ? '<img src="' + esc(x.src) + '" alt="图库匹配图" ' + zoomAttr() + '>' : '<div class="meta">无图</div>') +
      '<div class="meta">' + esc(x.sub || '') + '</div></div>';
  }).join('');
}

async function loadSet() {
  const built = await fetch(chrome.runtime.getURL('sku-set.json')).then(r => r.json()).catch(() => null);
  const cfg = await chrome.storage.local.get({ customSKUs: [], siteUrl: '' });
  // 表格「主管审核备注」页的表头字段（COUNT/ITEMS/NOTE/SOURCE/VERSION）曾被当成 SKU，
  // 加载时按真实编号格式过滤，避免脏数据进入判定索引；原始表格真值文件保持不动可追溯。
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
  const r = SKUMatch.verdict(data.skuCandidates || [], index);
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
    (r.hits.length ? '<h3>重复依据</h3>' + r.hits.map(h => {
      const it = h.item || {};
      const src = (it.sources || []).map(x => x.sheet + (x.row ? ' 第' + x.row + '行' : '')).join('、');
      return '<div class="hit"><b>' + esc(h.sku) + '</b> · ' + esc(it.type === 'mlm' ? '平台商品 ID' : '内部 SKU') + (src ? '<br><span class="meta">' + esc(src) + '</span>' : '') + '</div>';
    }).join('') : '');
}

async function scan() {
  $('scan').disabled = true;
  $('status').textContent = '正在扫描页面…';
  try {
    const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
    if (!tab?.id) throw new Error('没有可用标签页');
    await chrome.scripting.executeScript({ target: { tabId: tab.id }, files: ['content.js'] });
    const out = await chrome.tabs.sendMessage(tab.id, { type: 'WB_SCAN_PAGE_V2' });
    if (!out?.ok) throw new Error(out?.error || '页面未返回结果');
    render(out.data);
    $('status').textContent = '扫描完成 · ' + new Date(out.data.scannedAt).toLocaleString('zh-CN');
    // 一键扫描里直接带上图库比对，结果回填到本面板，不抢前台焦点。
    openGalleryCompare();
  } catch (e) {
    $('status').textContent = '扫描失败：' + (e?.message || e) + '（系统页面或商店页面可能不允许注入）';
  } finally {
    $('scan').disabled = false;
  }
}

$('scan').onclick = scan;
$('lightbox').onclick = () => { $('lightbox').style.display = 'none'; $('lightbox-img').src = ''; };
// 图库多角度图 + 买家评论图一起送底图库比对；顺序即结果分组顺序。
function queryImageList() {
  const all = [], seen = new Set();
  for (const u of [...(current?.images || []), ...(current?.reviewImages || [])]) {
    if (!u || seen.has(u)) continue;
    seen.add(u); all.push(u);
    if (all.length >= 12) break;   // 线上工具 autoImportFromQuery 上限 12 张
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
async function pollGallery(tabId, attempt = 0) {
  try {
    const tab = await chrome.tabs.get(tabId);
    if (!tab) return;
    const out = await chrome.scripting.executeScript({
      target: { tabId },
      func: () => {
        // 线上工具为每张导入图生成一个 section.result-block，顺序 = img 参数顺序；
        // 汇总表是 div.summary-panel，不参与计数，故 section 索引可直接映射回查询图。
        const sections = [...document.querySelectorAll('#results > section')];
        const items = [];
        sections.forEach((sec, i) => {
          const card = sec.querySelector('article.card');
          if (!card) return;
          const im = card.querySelector('img');
          items.push({
            index: i,
            title: card.querySelector('h3')?.textContent?.trim() || '图库候选',
            sub: card.querySelector('.body .sub')?.textContent?.trim().slice(0, 90) || '',
            src: im ? new URL(im.currentSrc || im.src, location.href).href : ''
          });
        });
        return { done: /查找完成|导入失败|失败/.test(document.querySelector('#query-status')?.textContent || ''), items };
      }
    });
    const r = out?.[0]?.result;
    if (r?.items?.length) {
      renderMatches(r.items.slice(0, 8).map(x => ({
        ...x,
        query: queryImages[x.index] || current?.images?.[0] || ''
      })));
      return;
    }
    if (r?.done) { resetMatches('图库对比完成，未找到匹配图'); return; }
  } catch { /* 页面尚未加载完，继续等 */ }
  if (attempt < 60) setTimeout(() => pollGallery(tabId, attempt + 1), 2500);
  else resetMatches('图库对比超时，可点“图片对比工具”重试');
}
async function openGalleryCompare() {
  if (!queryImageList().length) { resetMatches('未扫描到商品图或买家评论图'); return; }
  const url = galleryUrl();
  resetMatches('正在后台与图库对比…');
  try {
    if (galleryTabId) await chrome.tabs.update(galleryTabId, { url, active: false });
    else {
      const tab = await chrome.tabs.create({ url, active: false });
      galleryTabId = tab.id;
    }
    setTimeout(() => pollGallery(galleryTabId), 4000);
  } catch (e) { resetMatches('打开图库失败：' + e.message); }
}
$('compare').onclick = openGalleryCompare;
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

loadSet().catch(e => $('status').textContent = 'SKU 集合加载失败：' + e.message);
