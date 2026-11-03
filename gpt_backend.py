# -*- coding: utf-8 -*-
"""
gpt_backend.py — 统一的 GPT 调用后端 (读取本机已有凭据, 不落地任何密钥到仓库)

凭据来源 (按优先级):
  1) 环境变量 OPENAI_API_KEY (sk- 开头)  → 走官方 api.openai.com (最稳, 视觉完善)
  2) 本机 Codex 登录态 .codex/auth.json  → 走 ChatGPT 后端 chatgpt.com/backend-api
     (auth_mode='chatgpt' 的 OAuth 令牌, 非 sk- 平台 Key)

提供:
  load_credentials()        读取凭据, 返回 {mode, ...}
  gpt_chat(system, user)    纯文本对话 (两种后端都支持)
  gpt_vision(prompt, imgs)  多模态视觉抽取 (官方 Key 最稳; OAuth 令牌为尽力实现)
  refresh_chatgpt_token()   用 refresh_token 刷新 (尽力)

⚠️ 安全: 本文件不写、不打印完整密钥; 密钥只从本机文件/环境变量读取, 绝不提交到 git。
"""
import os, re, json, uuid, sys

# ---------- 极简 .env 解析 (不依赖 dotenv 包) ----------
def _load_dotenv(path='D:/ai-tools/.env'):
    if not os.path.exists(path):
        return
    try:
        for line in open(path, encoding='utf-8'):
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    except Exception:
        pass

def load_credentials():
    """返回凭据字典。mode: 'openai_key' | 'chatgpt_oauth' | None"""
    _load_dotenv()
    sk = os.environ.get('OPENAI_API_KEY', '').strip()
    if sk and sk.startswith('sk-'):
        return {'mode': 'openai_key', 'api_key': sk,
                'base_url': os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')}
    # 退而找 Codex 登录态
    cand = [
        os.environ.get('CHATGPT_AUTH_JSON', ''),
        os.path.expanduser('~/.codex/auth.json'),
        'C:/Users/Administrator/.codex/auth.json',
    ]
    for p in cand:
        if p and os.path.exists(p):
            try:
                d = json.load(open(p, encoding='utf-8'))
                tok = d.get('tokens', {})
                at = tok.get('access_token', '')
                rt = tok.get('refresh_token', '')
                if at:
                    return {'mode': 'chatgpt_oauth', 'access_token': at, 'refresh_token': rt,
                            'auth_json': p,
                            'last_refresh': d.get('last_refresh')}
            except Exception:
                continue
    return {'mode': None}

def _mask(s, n=6):
    return (s[:n] + '…' + s[-4:]) if s and len(s) > 12 else '***'

def gpt_chat(system, user, model=None):
    """纯文本对话, 自动选后端。返回 (text, meta) 或抛异常。"""
    creds = load_credentials()
    if creds['mode'] == 'openai_key':
        return _chat_openai(creds, system, user, model or 'gpt-4o-mini')
    if creds['mode'] == 'chatgpt_oauth':
        return _chat_chatgpt(creds, system, user, model or 'gpt-4o-mini')
    raise RuntimeError('无可用 GPT 凭据: 请设置 OPENAI_API_KEY 或确保 .codex/auth.json 存在')

# ---------- 官方 API (sk-) ----------
def _chat_openai(creds, system, user, model):
    import httpx
    H = {'Authorization': f"Bearer {creds['api_key']}", 'Content-Type': 'application/json'}
    body = {'model': model, 'messages': [
        {'role': 'system', 'content': system},
        {'role': 'user', 'content': user},
    ]}
    r = httpx.post(f"{creds['base_url']}/chat/completions", headers=H, json=body, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI API {r.status_code}: {r.text[:200]}")
    return r.json()['choices'][0]['message']['content'], {'backend': 'openai', 'model': model}

# ---------- ChatGPT 后端 (OAuth 令牌) ----------
def _chat_chatgpt(creds, system, user, model):
    import httpx
    at = creds['access_token']
    dev = str(uuid.uuid4())
    H = {
        'Authorization': f'Bearer {at}',
        'Content-Type': 'application/json',
        'Accept': 'text/event-stream',
        'oai-device-id': dev,
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36',
        'Origin': 'https://chatgpt.com',
        'Referer': 'https://chatgpt.com/',
    }
    body = {
        'action': 'next',
        'messages': [
            {'id': str(uuid.uuid4()), 'role': 'system', 'content': {'content_type': 'text', 'parts': [system]}},
            {'id': str(uuid.uuid4()), 'role': 'user', 'content': {'content_type': 'text', 'parts': [user]}},
        ],
        'model': model,
        'parent_message_id': str(uuid.uuid4()),
        'conversation_mode': {'kind': 'primary_assistant'},
        'stream': True,
    }
    with httpx.Client(timeout=90, follow_redirects=True) as c:
        r = c.post('https://chatgpt.com/backend-api/conversation', headers=H, json=body)
        if r.status_code != 200:
            # 401/403 → 尝试刷新; 502 → 本机网络/缺 Cookie
            if r.status_code in (401, 403):
                nt = refresh_chatgpt_token(creds)
                if nt:
                    creds['access_token'] = nt
                    return _chat_chatgpt(creds, system, user, model)
            raise RuntimeError(f"ChatGPT 后端 {r.status_code}: {r.text[:200]}")
        return _parse_sse(r.text), {'backend': 'chatgpt', 'model': model}

def _parse_sse(text):
    """从 chatgpt.com SSE 流中提取最终 message_content。"""
    m = re.findall(r'"message_content":"((?:[^"\\]|\\.)*)"', text)
    if m:
        return re.sub(r'\\(.)', r'\1', m[-1])
    # 退路: 找任意 content 片段
    m2 = re.findall(r'"content":"((?:[^"\\]|\\.)*)"', text)
    return re.sub(r'\\(.)', r'\1', m2[-1]) if m2 else text[-500:]

def refresh_chatgpt_token(creds):
    """用 refresh_token 刷新 access_token (尽力, 返回新 token 或 None)。"""
    import httpx
    rt = creds.get('refresh_token', '')
    if not rt:
        return None
    # OpenAI 账户 OAuth token 端点 (公开已知)
    body = {'refresh_token': rt}
    try:
        r = httpx.post('https://auth.openai.com/api/v1/token/refresh', json=body, timeout=30)
        if r.status_code == 200:
            d = r.json()
            new_at = d.get('access_token')
            if new_at:
                # 回写 auth.json
                try:
                    aj = creds.get('auth_json')
                    if aj and os.path.exists(aj):
                        src = json.load(open(aj, encoding='utf-8'))
                        src.setdefault('tokens', {})['access_token'] = new_at
                        if d.get('refresh_token'):
                            src['tokens']['refresh_token'] = d['refresh_token']
                        src['last_refresh'] = __import__('datetime').datetime.utcnow().isoformat() + 'Z'
                        json.dump(src, open(aj, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
                except Exception:
                    pass
                return new_at
    except Exception:
        pass
    return None

# ---------- 视觉抽取 ----------
def gpt_vision(prompt, image_paths, model=None):
    """
    多模态抽取。优先官方 Key (视觉完善); 仅有 OAuth 令牌时尽力用 chatgpt.com 多模态。
    返回模型原始文本 (通常是 JSON)。
    """
    creds = load_credentials()
    if creds['mode'] == 'openai_key':
        return _vision_openai(creds, prompt, image_paths, model or 'gpt-4o')
    if creds['mode'] == 'chatgpt_oauth':
        return _vision_chatgpt(creds, prompt, image_paths, model or 'gpt-4o')
    raise RuntimeError('无可用 GPT 凭据')

def _vision_openai(creds, prompt, image_paths, model):
    import httpx, base64
    H = {'Authorization': f"Bearer {creds['api_key']}", 'Content-Type': 'application/json'}
    content = [{'type': 'text', 'text': prompt}]
    for ip in (image_paths or []):
        if os.path.exists(ip):
            b64 = base64.b64encode(open(ip, 'rb').read()).decode()
            ext = os.path.splitext(ip)[1].lstrip('.').lower() or 'png'
            content.append({'type': 'image_url',
                            'image_url': {'url': f"data:image/{ext};base64,{b64}"}})
    body = {'model': model, 'messages': [{'role': 'user', 'content': content}]}
    r = httpx.post(f"{creds['base_url']}/chat/completions", headers=H, json=body, timeout=90)
    if r.status_code != 200:
        raise RuntimeError(f"OpenAI vision {r.status_code}: {r.text[:200]}")
    return r.json()['choices'][0]['message']['content']

def _vision_chatgpt(creds, prompt, image_paths, model):
    """OAuth 令牌走 chatgpt.com 多模态 (尽力: 需要本机会话 Cookie 才可能成功)。"""
    import httpx, base64
    at = creds['access_token']
    dev = str(uuid.uuid4())
    content_parts = [prompt]
    for ip in (image_paths or []):
        if os.path.exists(ip):
            b64 = base64.b64encode(open(ip, 'rb').read()).decode()
            content_parts.append({'content_type': 'image_asset_pointer',
                                  'asset_pointer': f"data:image/png;base64,{b64}"})
    H = {
        'Authorization': f'Bearer {at}', 'Content-Type': 'application/json',
        'Accept': 'text/event-stream', 'oai-device-id': dev,
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36',
        'Origin': 'https://chatgpt.com', 'Referer': 'https://chatgpt.com/',
    }
    body = {
        'action': 'next',
        'messages': [{'id': str(uuid.uuid4()), 'role': 'user',
                     'content': {'content_type': 'multimodal_text', 'parts': content_parts}}],
        'model': model, 'parent_message_id': str(uuid.uuid4()),
        'conversation_mode': {'kind': 'primary_assistant'}, 'stream': True,
    }
    with httpx.Client(timeout=90, follow_redirects=True) as c:
        r = c.post('https://chatgpt.com/backend-api/conversation', headers=H, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"ChatGPT vision {r.status_code}: {r.text[:200]}")
        return _parse_sse(r.text)

if __name__ == '__main__':
    c = load_credentials()
    print('凭据模式:', c['mode'], '| 详情:', {k: _mask(str(v)) for k, v in c.items() if k not in ('last_refresh',)})
    if c['mode'] is None:
        print('⚠️ 未找到可用凭据。可设置 OPENAI_API_KEY(sk-) 或确保 .codex/auth.json 存在。')
    else:
        try:
            t, meta = gpt_chat('你是一个简洁助手。', '用三句话以内介绍你是谁。')
            print('对话测试 OK:', meta, '| 回复:', t[:120])
        except Exception as e:
            print('对话测试失败(可能本机需正常网络/会话Cookie):', e)
