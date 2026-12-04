#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""更新 .ai-sync/board.json：记录「差异合并进 product-image-match」并关闭重叠告警。"""
import base64
import json
import os
import re
import sys
import urllib.request

OWNER, REPO, PATH, BRANCH = "3583212751syy-dev", "shuangwaiwai", ".ai-sync/board.json", "master"
API = "https://api.github.com"


def token():
    txt = open(os.path.expanduser("~/.git-credentials"), encoding="utf-8").read()
    m = re.search(r"ghp_[A-Za-z0-9]+", txt)
    if not m:
        sys.exit("no token")
    return m.group(0)


TOKEN = token()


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
board = json.loads(base64.b64decode(cur["content"]).decode("utf-8"))
now = "2026-12-04T01:25:00Z"

task = {
    "ai_name": "wokebuddy",
    "task": "ML同款识别归一：按用户选 A 把 ml-same-item 的差异并入 product-image-match，重复识别逻辑不再维护",
    "files_changed": [
        "profit-sheet/README.md",
        "profit-sheet/server/build_profit_sheet.py",
        "profit-sheet/server/template_style.json",
        "profit-sheet/server/profit_261117.py",
        "profit-sheet/tests/test_build_sheet.py",
        "ml-same-item/DEPRECATED.md",
    ],
    "completed_at": now,
    "result": (
        "①FULL 判定经核对已在对方 content.js 的 MLX.shipJudge 中（含 [class*=stock-and-full]），无需再搬。"
        "②真正缺的是 46 列利润表落表管线，已并入 product-image-match 的 profit-sheet/（commit 5365fd6，"
        "8 文件，本地回归 55 项全绿，含缺数据不写公式/图片嵌格/AE 临界点）。"
        "③ml-same-item 分支标注归档（54468a2），本地 ext/ 已被协作方改名为 ext_disabled_20261203 停用。"
        "④约定沿用：同款判定以 product-image-match 的 edge-extension 为准，两套并行到此结束。"
    ),
}

board.setdefault("completed_tasks", []).insert(0, task)

for w in board.get("warnings", []):
    if w.get("id") == "W-mlx-dup-20261203":
        w["status"] = "resolved"
        w["level"] = "resolved"
        w["resolved_at"] = now
        w["resolution"] = (
            "用户 2026-12-04 选 A：只保留一套。识别逻辑以 product-image-match 的 edge-extension(v2.1.1) 为准；"
            "ml-same-item 分支归档（DEPRECATED.md），其独有部分（46 列利润表落表管线）已并入 profit-sheet/ commit 5365fd6。"
        )

board["last_sync"] = now
board["last_actor"] = "wokebuddy"
board["last_commit"] = "54468a2"

body = {
    "message": "chore(ai-sync): 记录同款识别归一（差异并入 product-image-match 5365fd6）+ 关闭重叠告警",
    "content": base64.b64encode(json.dumps(board, ensure_ascii=False, indent=2).encode("utf-8")).decode(),
    "sha": cur["sha"],
    "branch": BRANCH,
}
res = req("PUT", url, body)
print("OK commit:", res["commit"]["sha"])
print("warnings:", [(w["id"], w["status"]) for w in board["warnings"]])
