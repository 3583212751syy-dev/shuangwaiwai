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
import base64
import hashlib
import csv
import io
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, wait
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import numpy as np
from PIL import Image

from visual_gallery import VisualGallery
from product_facts import compare_facts, facts

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 项目根，非 server/ 目录
DATA = os.path.join(ROOT, "data")
IMGDIR = os.path.join(DATA, "images")
ITEMS = os.path.join(DATA, "items.jsonl")
NEG = os.path.join(DATA, "negative.json")
PORT = 8799

DUP_THRESHOLD = 8     # 汉明距离 <= 8/64 判为同一产品
WEAK_THRESHOLD = 14   # 8 < d <= 14 提示复核，不算重复

_lock = threading.Lock()
_item_save_lock = threading.Lock()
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
                register_item(it)
    os.makedirs(IMGDIR, exist_ok=True)


def register_item(it):
    item_id = it.get("itemId", "")
    for index, previous in enumerate(_items):
        if previous.get("itemId") == item_id:
            _items[index] = it
            _hashes[:] = [(key, value) for key, value in _hashes if key != item_id]
            break
    else:
        _items.append(it)
    _hashes.extend((item_id, value) for value in it.get("hashes", []) if value)


def append_item(it):
    with _lock:
        with open(ITEMS, "a", encoding="utf-8") as f:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
        register_item(it)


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


# Manually verified closed-box buyer photos for the pressure-switch listing.
PACKAGING_ASSETS = {"950663-MLA104156426835_012026", "748115-MLA104154981065_012026"}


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
    with _item_save_lock:
        return save_item(payload)


def save_item(payload):
    item_id = (payload.get("itemId") or "").strip()
    if not item_id:
        raise ValueError("缺少 itemId")
    exist = find_by_id(item_id)
    gallery_batch = payload.get("galleryBatch") is True
    supplement = gallery_batch or payload.get("supplement") is True
    if exist and not supplement:
        return {"itemId": item_id, "skipped": True, "reason": "sku_exists"}
    if supplement and not re.fullmatch(r"MLM(?:U)?[0-9]+", item_id, re.I):
        raise ValueError("无效的美客多商品编号")

    outdir = os.path.join(IMGDIR, item_id)
    os.makedirs(outdir, exist_ok=True)

    pictures = payload.get("images") or []
    if gallery_batch and (not isinstance(pictures, list) or len(pictures) > 6):
        raise ValueError("每批最多保存 6 张图片")
    entries = pictures if gallery_batch else [{"url": payload.get("repImage")}, *pictures]
    assets = dict((exist or {}).get("imageAssets") or {})
    digests = set((exist or {}).get("imageDigests") or [])
    if gallery_batch and exist and not digests:
        for previous in Path(outdir).iterdir():
            if previous.is_file():
                digests.add(hashlib.sha256(previous.read_bytes()).hexdigest())
    cands = []
    seen = set()
    skipped, failed, packaging_skipped = 0, 0, 0
    for entry in entries:
        u = entry.get("url") if isinstance(entry, dict) else None
        if not isinstance(u, str) or not u:
            if gallery_batch:
                failed += 1
            continue
        k = asset_key(u)
        if gallery_batch and k in PACKAGING_ASSETS:
            packaging_skipped += 1
            continue
        if k in seen or (gallery_batch and k in assets):
            skipped += 1
            continue
        seen.add(k)
        kind = entry.get("kind")
        cands.append((k, u, kind if kind in ("main", "angle", "review") else "angle"))

    def _dl(ku):
        try:
            if supplement:
                if not is_market_image(ku[1]):
                    return None
                request = urllib.request.Request(ku[1], headers={"User-Agent": UA, "Accept": "image/*"})
                with urllib.request.build_opener(MarketImageRedirect()).open(request, timeout=4) as response:
                    return response.read(8 * 1024 * 1024)
            return fetch_image(ku[1], timeout=12)
        except Exception:
            return None

    raws = []
    if cands:
        with ThreadPoolExecutor(max_workers=6) as ex:
            raws = list(ex.map(_dl, cands))

    classified_packaging = 0
    if gallery_batch and _visual_gallery is None:
        raise ValueError("包装筛查模型不可用，商品图未保存")
    if gallery_batch:
        valid = []
        for index, raw in enumerate(raws):
            if raw:
                try:
                    dhash_hex(raw)
                    valid.append(index)
                except (OSError, ValueError):
                    raws[index] = None
        if valid:
            vectors = _visual_gallery.embed([raws[index] for index in valid])
            for index, packaging in zip(valid, _visual_gallery.packaging_mask(vectors)):
                if packaging:
                    raws[index] = None
                    classified_packaging += 1
    saved, hashes = 0, list((exist or {}).get("hashes", []))
    previous_count = (exist or {}).get("images", 0) or 0
    already_have_images = False
    for (k, _u, kind), raw in zip(cands, raws):
        if not raw:
            failed += 1
            continue
        try:
            hv = dhash_hex(raw)
        except (OSError, ValueError):
            failed += 1
            continue
        digest = hashlib.sha256(raw).hexdigest()
        if gallery_batch and digest in digests:
            skipped += 1
            continue
        if supplement and not gallery_batch and hv in hashes:
            already_have_images = True
            continue
        if hv not in hashes:
            hashes.append(hv)
        _hash_cache[_u] = hv
        ext = ".jpg"
        if raw[:4] == b"\x89PNG":
            ext = ".png"
        elif raw[:4] == b"RIFF":
            ext = ".webp"
        fn = os.path.join(outdir, "%02d_%s%s" % (previous_count + saved + 1, re.sub(r"[^\w-]", "_", k)[:40], ext))
        with open(fn, "wb") as f:
            f.write(raw)
        if gallery_batch:
            assets[k] = {"kind": kind, "file": os.path.basename(fn)}
            digests.add(digest)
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
    if gallery_batch:
        result = {"itemId": item_id, "images": saved, "skippedImages": skipped, "failedImages": failed - classified_packaging,
                  "packagingImages": packaging_skipped + classified_packaging}
        if saved:
            it = {**it, **(exist or {}), "images": previous_count + saved, "hashes": hashes,
                  "imageAssets": assets, "imageDigests": sorted(digests)}
            append_item(it)
        return result
    if supplement and not saved:
        return {"itemId": item_id, "images": 0, "alreadyHaveImages": already_have_images}
    if exist:
        it = {**it, **exist, "images": previous_count + saved, "hashes": hashes}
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


# The archive is read-only. Its derived index stays with the local service data.
INDEX_NAME = "gallery-index.json"
MAX_QUERY_IMAGES = 12
_gallery = {}
_gallery_folder = None
_visual_gallery = None
_gallery_workers = ThreadPoolExecutor(max_workers=12)


def build_gallery_index(archive):
    archive = Path(archive).resolve()
    folder = archive / "images"
    metadata = json.loads((archive / "metadata.json").read_text(encoding="utf-8-sig"))
    indexed = []
    skipped = 0
    for item in metadata:
        name = item["filename"]
        if Path(name).name != name:
            skipped += 1
            continue
        try:
            fingerprint = int(dhash_hex((folder / name).read_bytes()), 16)
        except (OSError, ValueError):
            skipped += 1
            continue
        indexed.append({"file": name, "title": item.get("name") or name,
                        "hash": fingerprint})
    if not indexed:
        raise ValueError("No readable images in the gallery archive")
    output = Path(DATA) / INDEX_NAME
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps({"folder": str(folder), "items": indexed},
                                    ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, output)
    print("Gallery indexed: %d, unreadable: %d" % (len(indexed), skipped))


def load_gallery():
    global _gallery, _gallery_folder, _visual_gallery
    index = Path(DATA) / INDEX_NAME
    if not index.is_file():
        return
    document = json.loads(index.read_text(encoding="utf-8"))
    _gallery_folder = Path(document["folder"])
    if not _gallery_folder.is_dir():
        return
    _gallery = {str(i): item for i, item in enumerate(document["items"])}
    try:
        _visual_gallery = VisualGallery(_gallery_folder.parent, _gallery)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        print("Gallery visual model unavailable: %s" % error)


def is_market_image(url):
    parsed = urlparse(url)
    host = parsed.hostname or ""
    return (parsed.scheme == "https" and (host == "mlstatic.com" or host.endswith(".mlstatic.com"))
            and parsed.username is None and parsed.port in (None, 443))


class MarketImageRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_market_image(newurl):
            raise ValueError("Unexpected image redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


@lru_cache(maxsize=512)
def market_fingerprint(url):
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "image/*"})
    with urllib.request.build_opener(MarketImageRedirect()).open(request, timeout=3) as response:
        return int(dhash_hex(response.read(8 * 1024 * 1024)), 16)


def compare_gallery(payload):
    item_id = (payload.get("itemId") or "").strip()
    result = do_check({"itemId": item_id})
    result.update({"matches": [], "checked": 0, "librarySize": len(_gallery)})
    if payload.get("productOnly") is True and _visual_gallery is None:
        result["imageError"] = "包装筛查模型不可用"
        return result
    if not _gallery and not _hashes:
        result["imageError"] = "本机底图库不可用"
        return result

    supplied = payload.get("compareImages")
    if not isinstance(supplied, list):
        supplied = []
    urls = []
    for url in dict.fromkeys(u for u in supplied if isinstance(u, str)):
        try:
            if is_market_image(url):
                urls.append(url)
        except ValueError:
            continue
    if not urls:
        result["imageError"] = "页面没有可比对的美客多商品图片"
        return result

    visual_samples = {}
    samples = payload.get("samples")
    if isinstance(samples, dict):
        fingerprints = {}
        for url in urls[:MAX_QUERY_IMAGES]:
            sample = samples.get(url)
            if not isinstance(sample, str) or len(sample) > 128 * 1024:
                continue
            try:
                raw = base64.b64decode(sample, validate=True)
                fingerprints[url] = int(dhash_hex(raw), 16)
                visual_samples[url] = raw
            except (OSError, ValueError):
                continue
    else:
        futures = {_gallery_workers.submit(market_fingerprint, url): url
                   for url in urls[:MAX_QUERY_IMAGES]}
        completed, pending = wait(futures, timeout=5)
        for future in pending:
            future.cancel()
        fingerprints = {}
        for future in completed:
            try:
                fingerprints[futures[future]] = future.result()
            except Exception:
                continue

    negatives = {(p.get("b"), p.get("hash")) for p in neg_pairs() if p.get("a") == item_id}
    recorded = [(iid, raw_hash, int(raw_hash, 16)) for iid, raw_hash in _hashes
                if iid != item_id and (iid, raw_hash) not in negatives]
    negated_hashes = {p.get("hash") for p in neg_pairs() if p.get("a") == item_id}
    picture_count = len(fingerprints)
    packaging_skipped = 0
    vectors = None
    known_packaging = {url for url in fingerprints if asset_key(url) in PACKAGING_ASSETS}
    for url in known_packaging:
        fingerprints.pop(url)
        visual_samples.pop(url, None)
    packaging_skipped += len(known_packaging)
    if visual_samples and _visual_gallery is not None:
        try:
            embedded = _visual_gallery.embed(visual_samples.values())
            packaging = _visual_gallery.packaging_mask(embedded)
            for url, is_packaging in zip(list(visual_samples), packaging):
                if is_packaging:
                    visual_samples.pop(url)
                    fingerprints.pop(url)
                    packaging_skipped += 1
            vectors = embedded[~packaging]
        except (OSError, ValueError, RuntimeError) as error:
            print("Packaging check failed: %s" % error)
            result["imageError"] = "包装筛查未完成"
            return result
    result["packagingSkipped"] = packaging_skipped
    if picture_count and not fingerprints:
        result["imageError"] = "网页只有包装图，没有可比对的产品图"
        return result
    profile = payload.get("product") if isinstance(payload.get("product"), dict) else {}
    details = profile.get("specifications")
    if not isinstance(details, list):
        details = []
    query_facts = facts(str(profile.get("title") or "")[:400],
                        [str(profile.get("description") or "")[:1200], *[str(line)[:240] for line in details[:30]]])
    evidence = {key: compare_facts(query_facts, facts(entry["title"])) for key, entry in _gallery.items()}
    conflicts = {key for key, (status, _) in evidence.items() if status == "conflict"}
    if _visual_gallery is not None:
        conflicts |= _visual_gallery.packaging_keys
    result["contentExcluded"] = sum(status == "conflict" for status, _ in evidence.values())
    candidates = []
    own_hashes = [int(raw_hash, 16) for iid, raw_hash in _hashes if iid == item_id]
    result["ownImageMatch"] = any((fingerprint ^ known).bit_count() <= 4
                                  for fingerprint in fingerprints.values() for known in own_hashes)
    result["galleryImageMatch"] = False
    result["checked"] = len(fingerprints)
    for query, fingerprint in fingerprints.items():
        for key, entry in _gallery.items():
            if key in conflicts:
                continue
            distance = (fingerprint ^ entry["hash"]).bit_count()
            if distance == 0 and evidence[key][0] == "supported":
                result["galleryImageMatch"] = True
            if distance <= DUP_THRESHOLD:
                candidates.append((distance, key, {"query": query, "title": entry["title"],
                                    "libraryId": key, "distance": distance, "sub": "图片指纹距离 %d/64" % distance}))
        for iid, raw_hash, known_hash in recorded:
            distance = (fingerprint ^ known_hash).bit_count()
            if distance <= DUP_THRESHOLD:
                incumbent = result["stage2"].get("distance")
                if incumbent is None or distance < incumbent:
                    record = find_by_id(iid) or {}
                    result["stage2"].update({"duplicate": True, "hash": format(fingerprint, "016x"),
                                             "distance": distance, "matchedImageHash": raw_hash,
                                             "matched": {"itemId": iid, "title": record.get("title"),
                                                         "url": record.get("url")}})
    if visual_samples and _visual_gallery is not None:
        excluded = conflicts | {key for key, entry in _gallery.items()
                    if format(entry["hash"], "016x") in negated_hashes}
        try:
            stricter = {key for key, (status, _) in evidence.items() if status == "unknown"}
            for query, key, score in _visual_gallery.candidates(visual_samples, excluded, stricter=stricter, vectors=vectors):
                entry = _gallery[key]
                _, content_note = evidence[key]
                candidates.append((9 + (1 - score), key, {
                    "query": query, "title": entry["title"], "libraryId": key,
                    "distance": 9 + (1 - score), "hash": format(entry["hash"], "016x"),
                    "confirmed": False, "visualScore": round(score, 3),
                    "sub": content_note + " · 视觉相似，待人工核对"
                }))
        except (OSError, ValueError, RuntimeError) as error:
            print("Gallery visual query failed: %s" % error)
            result["imageError"] = "视觉检索未完成"
    elif visual_samples and not candidates and _visual_gallery is None:
        result["imageError"] = "视觉模型不可用，本轮仅检查图片指纹"
    seen = set()
    for _, key, match in sorted(candidates, key=lambda hit: (hit[0], hit[1], hit[2]["query"])):
        if key not in seen:
            seen.add(key)
            try:
                with Image.open(_gallery_folder / _gallery[key]["file"]) as picture:
                    picture.thumbnail((144, 144))
                    thumbnail = io.BytesIO()
                    picture.convert("RGB").save(thumbnail, format="JPEG", quality=70)
                match["src"] = "data:image/jpeg;base64," + base64.b64encode(thumbnail.getvalue()).decode("ascii")
            except OSError:
                pass
            match["contentEvidence"] = evidence[key][1]
            result["matches"].append(match)
        if len(seen) == 5:
            break
    result["librarySize"] += len(recorded)
    if not result["checked"]:
        result["imageError"] = "商品图片读取失败，图片比对未完成"
    elif result["checked"] < min(len(urls), MAX_QUERY_IMAGES):
        result["imageError"] = "仅完成 %d/%d 张网页图，部分图片读取失败" % (result["checked"], len(urls))
    elif len(urls) > MAX_QUERY_IMAGES:
        result["imageError"] = "已比对前 %d/%d 张网页图" % (MAX_QUERY_IMAGES, len(urls))
    return result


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
                                   "port": PORT, "threshold": DUP_THRESHOLD, "gallery": len(_gallery)})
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
            if u.path == "/api/compare":
                origin = self.headers.get("Origin")
                if origin and not re.fullmatch(r"chrome-extension://[a-p]{32}", origin):
                    return self._json({"error": "extension origin required"}, 403)
                if int(self.headers.get("Content-Length") or 0) > 2 * 1024 * 1024:
                    return self._json({"error": "image payload too large"}, 413)
                return self._json(compare_gallery(self._body()))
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
    parser.add_argument("--index-library", help="Build the local index from a retained gallery archive and exit")
    args = parser.parse_args()
    DATA = os.path.abspath(args.data_dir)
    IMGDIR = os.path.join(DATA, "images")
    ITEMS = os.path.join(DATA, "items.jsonl")
    NEG = os.path.join(DATA, "negative.json")
    if args.index_library:
        build_gallery_index(args.index_library)
        return
    load()
    load_gallery()
    print("ML 同款识别服务  http://127.0.0.1:%d  items=%d hashes=%d" % (PORT, len(_items), len(_hashes)))
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()


if __name__ == "__main__":
    main()
