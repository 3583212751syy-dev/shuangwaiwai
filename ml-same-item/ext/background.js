/* 后台：代理本机服务请求（绕过页面 CSP），并给 popup 提供统计 */
const SERVICE = 'http://127.0.0.1:8799';
const ROUTES = ['/api/check', '/api/item', '/api/mark-diff', '/api/list', '/api/health'];

async function call(path, body) {
  const r = await fetch(SERVICE + path, {
    method: body ? 'POST' : 'GET',
    headers: { 'Content-Type': 'application/json' },
    body: body ? JSON.stringify(body) : undefined
  });
  if (!r.ok) throw new Error('HTTP ' + r.status);
  return r.json();
}

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || !msg.type) return false;
  if (ROUTES.indexOf(msg.type) >= 0) {
    call(msg.type, msg.payload)
      .then(d => sendResponse({ ok: true, data: d }))
      .catch(e => sendResponse({ ok: false, error: String(e && e.message || e) }));
    return true;
  }
  if (msg.type === 'ping') {
    call('/api/health').then(d => sendResponse({ ok: true, data: d }))
      .catch(e => sendResponse({ ok: false, error: String(e) }));
    return true;
  }
  return false;
});
