#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""更新 GitHub 仓库 master 分支的 .ai-sync/board.json（对接板）。
只做两件事：追加一条 completed_task、追加一条 notice 警告。
"""
import base64
import json
import os
import re
import sys
import urllib.request

OWNER = "3583212751syy-dev"
REPO = "shuangwaiwai"
PATH = ".ai-sync/board.json"
BRANCH = "master"


def token():
    p = os.path.expanduser("~/.git-credentials")
    txt = open(p, encoding="utf-8").read()
    m = re.search(r"ghp_[A-Za-z0-9]+", txt)
    if not m:
        sys.exit("no token found in ~/.git-credentials")
    return m.group(0)


TOKEN = token()
API = "https://api.github.com"


def req(method, url, body=None):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    r.add_header("Authorization", "Bearer " + TOKEN)
    r.add_header("Accept", "application/vnd.github+json")
    r.add_header("User-Agent", "workbuddy-ai-sync")
    if data:
        r.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(r, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


url = f"{API}/repos/{OWNER}/{REPO}/contents/{PATH}"
cur = req("GET", url + f"?ref={BRANCH}")
sha = cur["sha"]
board = json.loads(base64.b64decode(cur["content"]).decode("utf-8"))

now = "2026-12-03T07:05:00Z"

task = {
    "ai_name": "wokebuddy",
    "task": "ML同款识别插件(ml-same-item)源码上传：独立MV3插件+本地8799去重服务+利润表落表管线",
    "files_changed": [
        "ml-same-item/ext/manifest.json",
        "ml-same-item/ext/lib.js",
        "ml-same-item/ext/content.js",
        "ml-same-item/ext/background.js",
        "ml-same-item/ext/popup.html",
        "ml-same-item/ext/popup.js",
        "ml-same-item/server/same_item_server.py",
        "ml-same-item/server/build_profit_sheet.py",
        "ml-same-item/install_edge.ps1",
        "ml-same-item/run_tests.py",
        "ml-same-item/tests/",
    ],
    "completed_at": now,
    "result": (
        "此前只在本地 git 提交、仓库未配 remote，从未推到远端——已补：新建分支 ml-same-item，"
        "HEAD 8340308，远端 SHA 已核验一致。内容含 MV3 插件(SKU去重+主图dHash)、127.0.0.1:8799 本机服务、"
        "46列利润表落表管线与回归(利润7+7/去重14/前端21 全绿)。"
        "注：Edge 加载尚未完成（本机 computer-use 需一次性授权，未授权），插件未上线、未做真机浮层验证。"
    ),
}

warn = {
    "id": "W-mlx-dup-20261203",
    "level": "notice",
    "created_at": now,
    "owner": "wokebuddy",
    "status": "awaiting_user_decision",
    "scope": "ML 同款识别存在两套并行实现",
    "message": (
        "分支 ml-same-item 是本窗口的独立插件（美客多商品页浮层，配合本机 8799 服务做 SKU 去重+主图 dHash）；"
        "分支 product-image-match 的 edge-extension 是另一窗口的排重插件（SKU 集合级判定+SHA-256 图片去重，"
        "board 已记「查同款判定以本插件为准」）。两者功能重叠、判定口径不同，请用户决定保留哪一套或如何分工，"
        "避免两套同时上线导致同一商品得出不同结论。"
    ),
}

board.setdefault("completed_tasks", []).insert(0, task)
board.setdefault("warnings", []).append(warn)
board["last_sync"] = now
board["last_actor"] = "wokebuddy"
board["last_commit"] = "8340308"

body = {
    "message": "chore(ai-sync): 记录 ml-same-item 源码上传（分支 ml-same-item 8340308）+ 提示两套同款插件重叠待决策",
    "content": base64.b64encode(
        json.dumps(board, ensure_ascii=False, indent=2).encode("utf-8")
    ).decode("ascii"),
    "sha": sha,
    "branch": BRANCH,
}
res = req("PUT", url, body)
print("OK commit:", res["commit"]["sha"])
print("html:", res["commit"]["html_url"])
print("completed_tasks:", len(board["completed_tasks"]), "warnings:", len(board["warnings"]))
