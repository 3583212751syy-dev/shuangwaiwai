const SERVICE = 'http://127.0.0.1:8799';
const $ = s => document.querySelector(s);

async function j(path) {
  const r = await fetch(SERVICE + path);
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}

async function refresh() {
  try {
    const h = await j('/api/health');
    $('#dot').className = 'dot on';
    $('#svc').textContent = '已连接';
    $('#cnt').textContent = h.items + ' 个';
    $('#lib').textContent = h.hashes + ' 张指纹';
    const d = await j('/api/list');
    const items = (d.items || []).slice(-12).reverse();
    $('#list').innerHTML = items.length ? items.map(x =>
      `<div class="it"><b>${esc(x.title || x.itemId)}</b><i>${x.itemId || ''} · ${x.shippingKind || ''} · ${x.price != null ? 'MX$' + x.price : '—'}</i></div>`
    ).join('') : '<div class="it" style="color:#98a2b3">暂无收录</div>';
  } catch (e) {
    $('#dot').className = 'dot off';
    $('#svc').textContent = '未连接（需启动 same_item_server.py）';
    $('#cnt').textContent = '—';
    $('#lib').textContent = '—';
  }
}

function esc(s) {
  return String(s == null ? '' : s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
}

$('#refresh').onclick = refresh;
$('#csv').onclick = () => chrome.tabs.create({ url: SERVICE + '/api/export?fmt=csv' });
refresh();
