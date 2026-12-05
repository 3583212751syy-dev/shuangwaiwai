#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""本机服务去重逻辑测试（不起端口，直接调函数）"""
import base64
import io
import json
import os
import shutil
import sys
import tempfile
from unittest.mock import patch
from pathlib import Path

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "server"))
import same_item_server as srv  # noqa: E402

tmp = tempfile.mkdtemp(prefix="mlx_test_")
srv.DATA = tmp
srv.IMGDIR = os.path.join(tmp, "images")
srv.ITEMS = os.path.join(tmp, "items.jsonl")
srv.NEG = os.path.join(tmp, "negative.json")
srv.load()


def png(seed, size=320):
    rng = np.random.RandomState(seed)
    a = (rng.rand(size, size, 3) * 255).astype("uint8")
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


IMG_A = png(1)
IMG_A_DIFF = png(2)          # 完全不同的图
IMG_A_SHIFT = None           # 同图轻微改动，模拟同款不同角度/压缩

_img = Image.open(io.BytesIO(IMG_A)).resize((300, 300))
_b = io.BytesIO()
_img.save(_b, "PNG")
IMG_A_SHIFT = _b.getvalue()

MAP = {"img://a": IMG_A, "img://b": IMG_A_DIFF, "img://a2": IMG_A_SHIFT}
srv.fetch_image = lambda url, timeout=20: MAP.get(url)

ok, bad = 0, 0


def check(cond, msg):
    global ok, bad
    if cond:
        ok += 1
    else:
        bad += 1
        print("FAIL:", msg)


# 0) 图片资产ID口径必须与 ext/lib.js 一致，否则 -R 缩略图与 -F 大图会被当成两张
B = "https://http2.mlstatic.com/"
_kr = srv.asset_key(B + "D_Q_NP_669439-CBT115748582559_082026-R-x.webp")
_kf = srv.asset_key(B + "D_NQ_NP_2X_669439-CBT115748582559_082026-F-x.webp")
check(_kr == _kf, "同一图的 -R/-F 变体应同 key: %s vs %s" % (_kr, _kf))
check(_kr == "669439-CBT115748582559_082026", "资产 key 取值: %s" % _kr)
check(srv.asset_key(B + "D_NQ_NP_2X_620101-CBT120698361735_112026-F-x.webp") != _kr, "不同图应不同 key")
check(srv.asset_key(B + "D_NQ_NP_3X_974063-MLM3266931853_092024-O.jpg") == "974063-MLM3266931853_092024",
      "旧格式 -ML 前缀也要取到")

# 1) 新商品：不重复
r = srv.do_check({"itemId": "MLM100000001", "title": "Remache tuerca acero M6", "repImage": "img://a"})
check(r["stage1"]["duplicate"] is False and r["stage2"]["duplicate"] is False, "新商品应判为新")
check(r["stage2"]["hash"] is not None, "应算出主图指纹")

# 2) 收录
w = srv.do_item({"itemId": "MLM100000001", "title": "Remache tuerca acero M6",
                 "url": "https://articulo.mercadolibre.com.mx/MLM-100000001-x",
                 "price": 218, "seller": "X", "shippingKind": "FULL本土",
                 "repImage": "img://a", "images": [{"url": "img://a"}, {"url": "img://a2"}]})
check(w["images"] == 2, "同商品不同 URL 的图都该存（资产ID不同）: %s" % w["images"])
check(os.path.isdir(os.path.join(srv.IMGDIR, "MLM100000001")), "应建立商品图目录")

# 3) 同 SKU 再来 -> 一级去重命中
r = srv.do_check({"itemId": "MLM100000001", "title": "别的标题", "repImage": "img://b"})
check(r["stage1"]["duplicate"] is True, "同 SKU 应由 stage1 判重复")
check(r["stage1"]["matched"]["itemId"] == "MLM100000001", "stage1 应指向原商品")

# 4) 不同 SKU 但主图相同 -> 二级底图命中
r = srv.do_check({"itemId": "MLM100000002", "title": "Remache tuerca M6 igual", "repImage": "img://a"})
check(r["stage2"]["duplicate"] is True, "不同 SKU 同一主图应被 stage2 判同款")
check(r["stage2"]["distance"] <= srv.DUP_THRESHOLD, "距离应在阈值内: %s" % r["stage2"]["distance"])

# 5) 同图轻微改动（尺寸/再压缩）仍应命中
r = srv.do_check({"itemId": "MLM100000003", "title": "Remache tuerca M6", "repImage": "img://a2"})
check(r["stage2"]["duplicate"] is True, "同图轻微改动应仍判同款 d=%s" % r["stage2"]["distance"])

# 6) 完全不同的图 -> 不应误判
r = srv.do_check({"itemId": "MLM100000004", "title": "Faro delantero Ford", "repImage": "img://b"})
check(r["stage2"]["duplicate"] is False, "不同图不应误判同款 d=%s" % r["stage2"]["distance"])

# 7) 重复收录应被拒
w2 = srv.do_item({"itemId": "MLM100000001", "title": "x", "repImage": "img://b"})
check(w2.get("skipped") is True, "重复 SKU 收录应跳过")

# 8) 人工否决后不再命中
srv.do_item({"itemId": "MLM100000005", "title": "Faro", "repImage": "img://b"})
h = srv.do_check({"itemId": "MLM100000006", "title": "Faro", "repImage": "img://b"})["stage2"]
check(h["duplicate"] is True, "否定前应命中")
os.makedirs(os.path.dirname(srv.NEG), exist_ok=True)
with open(srv.NEG, "w", encoding="utf-8") as f:
    json.dump([{"a": "MLM100000006", "b": "MLM100000005", "hash": h["hash"]}], f)
h2 = srv.do_check({"itemId": "MLM100000006", "title": "Faro", "repImage": "img://b"})["stage2"]
check(h2["duplicate"] is False, "人工否决后不应再判同款")

check(len(srv._items) == 2, "收录条数应为 2，实际 %d" % len(srv._items))

root = Path(tmp) / "archive"
(root / "images").mkdir(parents=True)
(root / "images" / "fixture.png").write_bytes(IMG_A)
(root / "metadata.json").write_text(
    json.dumps([{"filename": "fixture.png", "name": "Fixture"}]), encoding="utf-8")
srv.build_gallery_index(root)
srv.load_gallery()
url = "https://http2.mlstatic.com/fixture.png"
srv.market_fingerprint = lambda _url: int(srv.dhash_hex(IMG_A), 16)
encoded = io.BytesIO()
with Image.open(io.BytesIO(IMG_A)) as sample:
    sample.thumbnail((256, 256))
    sample.save(encoded, format="JPEG", quality=85)
gallery = srv.compare_gallery({"itemId": "MLM100000007", "compareImages": [url, url],
                               "samples": {url: base64.b64encode(encoded.getvalue()).decode("ascii")}})
check(gallery["checked"] == 1 and gallery["librarySize"] >= 1, "唯一图片比对次数")
check(len(gallery["matches"]) == 1 and gallery["matches"][0]["title"] == "Fixture",
      "本机图库命中相同图片")
check(gallery["matches"][0]["src"].startswith("data:image/jpeg;base64,"),
      "候选缩略图在本机生成")
check(not gallery["matches"][0].get("confirmed"), "图片指纹只能给出候选")
exact = srv.compare_gallery({"itemId": "MLM100000001", "compareImages": [url],
                             "samples": {url: base64.b64encode(encoded.getvalue()).decode()}})
check(exact["stage1"]["duplicate"] and exact["checked"] == 1 and exact["ownImageMatch"],
      "Known SKU still compares its existing product image")
update = {"itemId": "MLM100000001", "repImage": url, "supplement": True}
with patch.object(srv.urllib.request, "build_opener") as opener:
    opener.return_value.open.side_effect = lambda *args, **kwargs: io.BytesIO(IMG_A_DIFF)
    before = len(srv._items)
    added = srv.do_item(update)
    repeated = srv.do_item(update)
    srv.load()
    check(added["images"] == 1 and repeated["alreadyHaveImages"] and len(srv._items) == before,
          "Supplement saves one image, preserves the SKU record, and is safe to retry")
new_encoded = io.BytesIO()
with Image.open(io.BytesIO(IMG_A_DIFF)) as sample:
    sample.thumbnail((256, 256))
    sample.save(new_encoded, format="JPEG", quality=85)
new_view = srv.compare_gallery({"itemId": "MLM100000001", "compareImages": [url],
                                "samples": {url: base64.b64encode(new_encoded.getvalue()).decode()}})
check(new_view["ownImageMatch"], "Supplemented image remains searchable after reload")
missing = srv.compare_gallery({"itemId": "MLM100000007", "compareImages": ["https://example.com/a"]})
check(bool(missing.get("imageError")), "无法使用的图片必须报告未完成")

class PackagingFixture:
    packaging_keys = set()

    def embed(self, raws):
        return list(raws)

    def packaging_mask(self, vectors):
        return [raw == packaged_fixture for raw in vectors]


packaged_fixture = png(20)
srv._visual_gallery = PackagingFixture()
with patch.object(srv.urllib.request, "build_opener") as opener:
    opener.return_value.open.return_value = io.BytesIO(packaged_fixture)
    omitted = srv.do_item({"galleryBatch": True, "itemId": "MLM100000008",
                           "images": [{"url": url, "kind": "review"}]})
check(omitted["images"] == 0 and omitted["packagingImages"] == 1
      and omitted["failedImages"] == 0 and not srv.find_by_id("MLM100000008"),
      "Packaging photo is skipped without creating a gallery record")

# One click sends each kind, and a retry only adds pictures missing from the first batch.
photo_urls = {kind: "https://http2.mlstatic.com/" + kind + ".png"
              for kind in ("main", "angle", "review")}
photo_bytes = {photo_urls["main"]: png(10), photo_urls["angle"]: png(11)}
batch = {"galleryBatch": True, "itemId": "MLM100000008", "repImage": photo_urls["main"],
         "images": [{"url": url, "kind": kind} for kind, url in photo_urls.items()]}
with patch.object(srv.urllib.request, "build_opener") as opener:
    def download(request, **kwargs):
        if request.full_url not in photo_bytes:
            raise OSError("fixture download failed")
        return io.BytesIO(photo_bytes[request.full_url])
    opener.return_value.open.side_effect = download
    partial = srv.do_item(batch)
    photo_bytes[photo_urls["review"]] = png(12)
    retried = srv.do_item(batch)
    srv.load()
    repeated = srv.do_item(batch)
check((partial["images"], partial["failedImages"]) == (2, 1), "Partial batch reports the failed photo")
check((retried["images"], retried["skippedImages"], retried["failedImages"]) == (1, 2, 0),
      "Retry adds only the missing review photo")
saved_product = srv.find_by_id(batch["itemId"])
check(repeated["skippedImages"] == 3 and saved_product["images"] == 3
      and len(saved_product["hashes"]) == 3
      and {entry["kind"] for entry in saved_product["imageAssets"].values()} == set(photo_urls),
      "All three photo kinds and fingerprints survive restart without duplicate copies")

phone = srv.facts("Soporte de telefono con zapata para camaras y tripodes")
tripod = srv.facts("Tripode de mesa para camara")
check(srv.compare_facts(phone, tripod)[0] == "conflict",
      "A compatible tripod in the title does not make a phone clamp a tripod")
check(srv.compare_facts(phone, srv.facts("Phone clamp with cold shoe"))[0] == "supported",
      "Phone clamp type agrees across Spanish and English")

# Simulate a visually close unnamed workbook photo and a less similar, labeled model.
visual = srv.VisualGallery.__new__(srv.VisualGallery)
visual.keys = ("workbook-row", "labeled-match", "unrelated")
visual.groups = visual.keys
visual.vectors = np.array([[.855, (.999999 - .855**2)**.5],
                           [.714, (.999999 - .714**2)**.5], [.6, .8]])
visual.pixels = lambda raw: [1, 0]
class Model:
    def run(self, outputs, inputs):
        return [np.array([[1., 0.]])]
visual.model = Model()
samples = {"fixture": b"image"}
check(visual.candidates(samples, set())[0][1] == "workbook-row",
      "The old visual-only ranking would surface the unknown workbook row")
check(visual.candidates(samples, set(), stricter={"workbook-row"})[0][1] == "labeled-match",
      "An unknown visual near-match does not displace a text-supported result")

glass_cup = srv.facts("16pcs Ventosa Mesa Para Vidrio De Anticolision Con Tornillos")
check(srv.compare_facts(glass_cup, srv.facts("金属吸盘/吸盘支架"))[0] == "conflict",
      "Threaded glass-table suction cup and metal suction mount are different product types")
check(srv.compare_facts(glass_cup, srv.facts("Glass table suction cups with screws"))[0] == "supported",
      "Matching glass-table suction cups retain cross-language support")
check(srv.compare_facts(glass_cup, srv.facts("Ventosa"))[0] == "unknown",
      "A generic suction-cup label is insufficient to support an item match")

shutil.rmtree(tmp, ignore_errors=True)
print("去重服务测试：%d 通过 / %d 失败" % (ok, bad))
sys.exit(1 if bad else 0)
