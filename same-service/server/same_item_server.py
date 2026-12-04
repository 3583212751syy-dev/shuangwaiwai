#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
ML 同款识别 - 本机服务
监听 127.0.0.1:8799，只被本机浏览器插件调用。

职责：
  1) /api/check  两级去重：① 商品ID(SKU) 是否已识别；② 主图 dHash 与底图库比对是否同一产品
  2) /api/item   收录：下载代表图+多角度图（按图片资产ID去重），追加 items.jsonl
  3) /api/mark-diff  人工否决：记录"像但不是同一款"的负样本对
  4) /api/export 导出 CSV/JSON，供落表使用

依赖：Pillow, numpy（本机已装）
启动：python same_item_server.py
"""
import argparse
import csv
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根，非 server/ 目录
DATA = os.path.join(ROOT, "data")
IMGDIR = os.path.join(DATA, "images")
ITEMS = os.path.join(DATA, "items.jsonl")
NEG = os.path.join(DATA, "negative.json")
PORT = 8799

DUP_THRESHOLD = 8     # 汉明距离 <= 8/64 判为同一产品
WEAK_THRESHOLD = 14   # 8 < d <= 14 提示复核，不算重复

_lock = threading.Lock()
_hash_cache = {}   # rep图片URL -> dhash，避免每次开页都重下同一张图（实测单图 ~3.6s）
_items = []       # list[dict]
_hashes = []      # list[(itemId, hexhash)]

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0")


# ---------------- 指纹 ----------------
def _dct_matrix(n):
    k = np.arange(n).reshape(-1, 1)
    x = np.arange(n).reshape(1, -1)
    m = np.cos(np.pi * (2 * x + 1) * k / (2 * n))
    m[0, :] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_DCT32 = _dct_matrix(32)


def dhash_hex(raw):
    """32x32 灰度做 DCT，取左上 8x8 低频与中位数比较，得 64bit 指纹。"""
    im = Image.open(io.BytesIO(raw)).convert("L")
    im = im.resize((32, 32), Image.LANCZOS)
    a = np.asarray(im, dtype=np.float64)
    d = _DCT32 @ a @ _DCT32.T
    low = d[:8, :8].flatten()
    med = np.median(low[1:])          # 去掉直流分量
    bits = (low > med).astype(np.uint8)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return format(val, "016x")


def hamming(h1, h2):
    return bin(int(h1, 16) ^ int(h2, 16)).count("1")


# ---------------- 存储 ----------------
def load():
    global _items, _hashes
    _items, _hashes = [], []
    if os.path.exists(ITEMS):
        with open(ITEMS, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    it = json.loads(line)
                except Exception:
                    continue
                _items.append(it)
                for h in it.get("hashes", []):
                    if h:
                        _hashes.append((it.get("itemId", ""), h))
    os.makedirs(IMGDIR, exist_ok=True)


def append_item(it):
    with _lock:
        _items.append(it)
        for h in it.get("hashes", []):
            if h:
                _hashes.append((it.get("itemId", ""), h))
        with open(ITEMS, "a", encoding="utf-8") as f:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def find_by_id(item_id):
    if not item_id:
        return None
    for it in _items:
        if it.get("itemId") == item_id:
            return it
    return None


def neg_pairs():
    if not os.path.exists(NEG):
        return []
    try:
        with open(NEG, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return []


def is_negated(item_id, hit_id, h):
    for p in neg_pairs():
        if p.get("a") == item_id and p.get("b") == hit_id and p.get("hash") == h:
            return True
    return False


# ---------------- 网络 ----------------
def fetch_image(url, timeout=20):
    if not url or not re.match(r"^https?://", url):
        return None
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "image/*,*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(12 * 1024 * 1024)
    return data


def asset_key(url):
    u = url or ""
    # 与 ext/lib.js 保持同一口径：620101-CBT120698361735_112026（不含 -R/-F/-O 尺寸尾缀）
    m = re.search(r"(\d{3,}-[A-Z]{2,6}\d{5,}_\d{4,6})", u, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"(\d{3,}-ML[A-Z]{0,2}\d+)", u, re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"D_N[QO]_NP_[0-9A-Z]+_([\w-]+)\.(?:jpg|jpeg|png|webp)", u, re.I)
    if m:
        return m.group(1).upper()
    return u.split("/")[-1][:60]


# ---------------- 业务 ----------------
def do_check(payload):
    item_id = (payload.get("itemId") or "").strip()
    title = payload.get("title") or ""
    rep = payload.get("repImage") or ""

    res = {
        "stage1": {"duplicate": False, "matched": None},
        "stage2": {"duplicate": False, "weak": False, "matched": None,
                   "distance": None, "threshold": DUP_THRESHOLD}
    }

    hit = find_by_id(item_id)
    if hit:
        res["stage1"] = {"duplicate": True,
                         "matched": {"itemId": hit.get("itemId"), "title": hit.get("title"),
                                     "url": hit.get("url"), "ts": hit.get("ts")}}
        return res

    if not rep:
        return res
    if rep in _hash_cache:
        h = _hash_cache[rep]
    else:
        try:
            raw = fetch_image(rep)
            h = dhash_hex(raw)
            _hash_cache[rep] = h
        except Exception as e:
            res["stage2"]["error"] = "取图失败: %s" % e
            return res

    best = None
    for iid, hh in _hashes:
        if iid == item_id:
            continue
        if is_negated(item_id, iid, hh):
            continue
        d = hamming(h, hh)
        if best is None or d < best[0]:
            best = (d, iid, hh)

    res["stage2"]["hash"] = h
    if best:
        d, iid, hh = best
        res["stage2"]["distance"] = d
        if d <= DUP_THRESHOLD:
            src = find_by_id(iid) or {}
            res["stage2"].update({
                "duplicate": True,
                "matched": {"itemId": iid, "title": src.get("title"), "url": src.get("url")}
            })
        elif d <= WEAK_THRESHOLD:
            src = find_by_id(iid) or {}
            res["stage2"].update({
                "weak": True,
                "matched": {"itemId": iid, "title": src.get("title"), "url": src.get("url")}
            })
    return res


def do_item(payload):
    item_id = (payload.get("itemId") or "").strip()
    if not item_id:
        raise ValueError("缺少 itemId")
    exist = find_by_id(item_id)
    if exist:
        return {"itemId": item_id, "skipped": True, "reason": "sku_exists"}

    outdir = os.path.join(IMGDIR, item_id)
    os.makedirs(outdir, exist_ok=True)

    cands = []
    seen = set()
    for u in [payload.get("repImage")] + [x.get("url") for x in (payload.get("images") or [])]:
        if not u:
            continue
        k = asset_key(u)
        if k in seen:
            continue
        seen.add(k)
        cands.append((k, u))

    # 并发下载，避免 5 张图串行等待把面板卡在"收录中…"
    def _dl(ku):
        try:
            return fetch_image(ku[1], timeout=12)
        except Exception:
            return None

    raws = []
    if cands:
        with ThreadPoolExecutor(max_workers=6) as ex:
            raws = list(ex.map(_dl, cands))

    saved, hashes = 0, []
    for (k, _u), raw in zip(cands, raws):
        if not raw:
            continue
        if saved == 0:
            try:
                hv = dhash_hex(raw)
                hashes.append(hv)
                _hash_cache[_u] = hv
            except Exception:
                pass
        ext = ".jpg"
        if raw[:4] == b"\x89PNG":
            ext = ".png"
        elif raw[:4] == b"RIFF":
            ext = ".webp"
        fn = os.path.join(outdir, "%02d_%s%s" % (saved + 1, re.sub(r"[^\w-]", "_", k)[:40], ext))
        with open(fn, "wb") as f:
            f.write(raw)
        saved += 1

    it = {
        "itemId": item_id,
        "title": payload.get("title"),
        "url": payload.get("url"),
        "price": payload.get("price"),
        "seller": payload.get("seller"),
        "shippingKind": payload.get("shippingKind"),
        "pageType": payload.get("pageType"),
        "repImage": payload.get("repImage"),
        "images": saved,
        "dir": outdir,
        "hashes": hashes,
        "ts": int(time.time()),
        "iso": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    append_item(it)
    return {"itemId": item_id, "images": saved, "hashes": len(hashes)}


def do_export(fmt):
    rows = []
    for it in _items:
        rows.append({
            "商品ID": it.get("itemId"), "标题": it.get("title"), "价格比索": it.get("price"),
            "卖家": it.get("seller"), "配送": it.get("shippingKind"),
            "链接": it.get("url"), "主图": it.get("repImage"), "图数": it.get("images"),
            "收录时间": it.get("iso"),
        })
    if fmt == "csv":
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()) if rows else ["商品ID"])
        w.writeheader()
        w.writerows(rows)
        return buf.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", "items.csv"
    body = json.dumps(rows, ensure_ascii=False, indent=2).encode("utf-8")
    return body, "application/json; charset=utf-8", "items.json"


# ---------------- HTTP ----------------
class H(BaseHTTPRequestHandler):
    server_version = "MLSameItem/1.0"

    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")

    def _json(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._cors()
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def log_message(self, fmt, *args):
        sys.stdout.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    def do_OPTIONS(self):
        self.send_response(204)
        self._cors()
        self.end_headers()

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/health":
                return self._json({"ok": True, "items": len(_items), "hashes": len(_hashes),
                                   "port": PORT, "threshold": DUP_THRESHOLD})
            if u.path == "/api/list":
                return self._json({"items": _items[-200:]})
            if u.path == "/api/export":
                body, ctype, name = do_export((q.get("fmt") or ["csv"])[0])
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
                self.send_header("Content-Length", str(len(body)))
                self._cors()
                self.end_headers()
                return self.wfile.write(body)
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": str(e)}, 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            p = self._body()
            if u.path == "/api/check":
                return self._json(do_check(p))
            if u.path == "/api/item":
                return self._json(do_item(p))
            if u.path == "/api/mark-diff":
                # v2.2.0 统一人工否决契约（codex P1-6）：
                # 新字段 queryItemId/matchedItemId/matchedImageHash/decision/version 必填；
                # 旧字段 itemId/matched/image 兼容。缺关键字段直接拒绝，避免写入永远匹配不到的负样本。
                a = p.get("queryItemId") or p.get("itemId")
                b = p.get("matchedItemId") or p.get("matched")
                h = p.get("matchedImageHash") or p.get("image")
                decision = p.get("decision") or "not_same"
                version = int(p.get("version") or 1)
                if not a or not b or not h:
                    return self._json({"ok": False,
                                       "error": "missing required fields: queryItemId/matchedItemId/matchedImageHash"}, 400)
                with _lock:
                    pairs = neg_pairs()
                    pairs.append({"a": a, "b": b, "hash": h, "decision": decision,
                                  "version": version, "ts": int(time.time())})
                    with open(NEG, "w", encoding="utf-8") as f:
                        json.dump(pairs, f, ensure_ascii=False, indent=1)
                return self._json({"ok": True, "count": len(pairs)})
            return self._json({"error": "not found"}, 404)
        except Exception as e:
            return self._json({"error": str(e)}, 500)


def main():
    global DATA, IMGDIR, ITEMS, NEG
    parser = argparse.ArgumentParser(description="Run the local ML same-item service.")
    parser.add_argument("--data-dir", default=DATA, help="Existing or new data directory")
    args = parser.parse_args()
    DATA = os.path.abspath(args.data_dir)
    IMGDIR = os.path.join(DATA, "images")
    ITEMS = os.path.join(DATA, "items.jsonl")
    NEG = os.path.join(DATA, "negative.json")
    load()
    print("ML 同款识别服务  http://127.0.0.1:%d  items=%d hashes=%d" % (PORT, len(_items), len(_hashes)))
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
