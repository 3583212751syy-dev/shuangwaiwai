/* 注入到「图片对比工具」后台标签页。
 * 职责：等待自动检索完成，把「第 i 张查询图 ↔ 第 i 个结果分组」显式配对后回传 SW。
 *
 * 为什么放在标签页里：MV3 service worker 空闲 30 秒会被回收，而线上工具加载
 * 识图模型约需 45 秒；轮询放在 SW 里会被杀掉。观察器随标签页常驻，完成后
 * 用 chrome.runtime.sendMessage 唤醒 SW 一次性回传，SW 无需保存内存态。
 */
(() => {
  if (window.__WB_GALLERY_OBSERVER__) return;
  window.__WB_GALLERY_OBSERVER__ = true;

  const params = new URL(location.href).searchParams;
  const wbFor = params.get('wbFor') || '';
  const wbRun = params.get('wbRun') || '';
  const wbSig = params.get('wbSig') || '';
  const wbBatch = Number(params.get('wbBatch') || 0);
  const imgs = params.getAll('img');
  const statusText = () => (document.getElementById('query-status')?.textContent || '').trim();

  // 线上工具为每张导入图生成一个 section.result-block；汇总表是 div.summary-panel，
  // 不占 section 索引，故 section 的第 i 项就是第 i 张查询图的候选组。
  // v2.2.0：只有图库明确标注"已确认同款/confirmed_same"才置 confirmed=true；
  // 第一张候选卡片绝不等于同款（codex P1-1）。
  const collect = () => {
    const sections = [...document.querySelectorAll('#results > section')];
    const items = [];
    sections.forEach((sec, i) => {
      const card = sec.querySelector('article.card');
      if (!card) return;
      const im = card.querySelector('img');
      const rawVerdict = card.getAttribute('data-verdict') || card.querySelector('[data-verdict]')?.getAttribute('data-verdict') || '';
      const txt = card.textContent || '';
      const confirmed = /已确认同款|确认同款|confirmed_same/i.test(rawVerdict) ||
        /已确认同款|人工确认同款/i.test(txt);
      items.push({
        index: i,
        title: card.querySelector('h3')?.textContent?.trim() || '图库候选',
        sub: card.querySelector('.body .sub')?.textContent?.trim().slice(0, 90) || '',
        src: im ? new URL(im.currentSrc || im.src, location.href).href : '',
        confirmed,
        verdict: confirmed ? 'confirmed_same' : 'candidate'
      });
    });
    return items;
  };

  let sent = false;
  let timer = null, stableTimer = null, obs = null;
  const send = (done, error) => {
    if (sent) return;
    sent = true;
    try {
      chrome.runtime.sendMessage({
        type: 'WB_GALLERY_RESULT',
        wbFor, wbRun, wbSig, wbBatch, imgs,
        items: collect(),
        status: statusText(),
        done: !!done,
        error: error || ''
      });
    } catch (e) { sent = false; return; }
    if (timer) clearTimeout(timer);
    if (stableTimer) clearInterval(stableTimer);
    if (obs) obs.disconnect();
  };

  const check = () => {
    const s = statusText();
    if (/查找完成/.test(s)) { send(true); return; }
    // 覆盖模型下载断流/加载失败等真实错误，让后台能立即如实报错并重试，
    // 而不是干等 120 秒兜底才收口。
    if (/(导入失败|自动导入失败|查找失败|网页图片导入失败|模型加载失败|加载失败|网络断流|下载失败|加载模型.*失败|error|failed)/i.test(s)) { send(false, s); return; }
  };

  obs = new MutationObserver(check);
  obs.observe(document.documentElement || document.body, { childList: true, subtree: true, characterData: true });
  // 兜底 1：120 秒上限（模型加载 + 检索），即使状态没变也把当前结果回传，不让面板永远转圈
  timer = setTimeout(() => send(collect().length > 0, '后台比对超时，已固定当前结果'), 120000);
  // 兜底 2：结果分组已全部生成且连续 12 秒不再增长（状态文案异常时仍能收口）
  let lastCount = -1, stable = 0;
  const expected = imgs.length || 1;
  stableTimer = setInterval(() => {
    if (sent) { clearInterval(stableTimer); return; }
    const n = document.querySelectorAll('#results > section').length;
    if (n >= expected && n === lastCount) {
      if (++stable >= 4) { send(true); clearInterval(stableTimer); }
    } else { stable = 0; lastCount = n; }
  }, 3000);

  check();   // 页面已完成时立即回传（例如复用缓存标签）
})();
