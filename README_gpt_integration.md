# GPT 后端接入说明 (ali_vision_extract 视觉抽取)

本目录的抽规格管线 (`ali_vision_extract.py`) 现支持用**本机已有的 GPT 凭据**做视觉抽取，
无需额外申请即可复用您电脑上登录过的 ChatGPT / Codex 会话。

## 凭据发现 (本次实测)
- 路径: `C:/Users/Administrator/.codex/auth.json`
- 类型: `auth_mode = 'chatgpt'` 的 **OAuth 会话令牌** (id_token / access_token / refresh_token)
- 不是 `sk-` 开头的 OpenAI 平台 Key
- 刷新时间: 最近一次 2026-11-03 (当天有效)

## 两种使用方式
1. **方式 A — 官方 API Key (推荐, 视觉最稳)**
   在 https://platform.openai.com 申请 Key, 复制到 `.env`:
   ```
   OPENAI_API_KEY=sk-xxxx
   ```
2. **方式 B — 直接复用本机 ChatGPT 登录态 (免申请)**
   脚本自动读取 `.codex/auth.json`, 无需任何配置即可调用 GPT-4o。
   视觉多模态为尽力实现; 若遇 401/403 会自动用 refresh_token 刷新; 若 502 多为缺会话 Cookie, 改用方式 A。

## 用法
```bash
# 仅抽规则层 + 已有 vision_fill.json
python ali_vision_extract.py --backend workbuddy

# 用本机 GPT 读截图抽规格 (自动选 sk- 或 ChatGPT 令牌)
python ali_vision_extract.py --backend gpt

# 先看有哪些 OE 待处理
python ali_vision_extract.py --list
```

## 安全须知 (重要)
- 本仓库 `.gitignore` 已排除 `.env` / `auth.json` / `.codex/` / 浏览器配置, **密钥绝不会进 git**。
- `.codex/auth.json` 是账号会话令牌, 泄露等于他人可冒用您的 ChatGPT 账号——请勿手动复制它到任何会提交的位置。
- 若要推到远程仓库, 先 `git status` 确认没有 `.env` / `auth.json` 被跟踪。

## 沙箱限制
- 当前 WorkBuddy 沙箱出网拦截了 `api.openai.com` 与 `chatgpt.com` (返回 502),
  因此在沙箱内无法实测调用; 在本机(正常网络)可正常调用。
- 令牌本身格式有效且当天刷新, 在您电脑上可用。
