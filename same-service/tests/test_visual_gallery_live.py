"""Live local regression for the 4-pack cutting-disc case and two controls."""
import argparse
import base64
import io
import json
from pathlib import Path
from time import monotonic
import urllib.request

from PIL import Image


def compare(path, title=""):
    with Image.open(path) as source:
        image = source.convert("RGB")
    image.thumbnail((256, 256))
    sample = io.BytesIO()
    image.save(sample, format="JPEG", quality=85)
    url = "https://http2.mlstatic.com/D_NQ_NP_618618-MLA114520099182_082026-O.webp"
    payload = {
        "itemId": "MLM5940681718",
        "compareImages": [url],
        "product": {"title": title},
        "samples": {url: base64.b64encode(sample.getvalue()).decode("ascii")},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8799/api/compare", data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    start = monotonic()
    with urllib.request.urlopen(request, timeout=12) as response:
        result = json.load(response)
    assert result["checked"] == 1 and not result.get("imageError"), result.get("imageError")
    print(f"{path.name}: {len(result['matches'])} candidates in {monotonic() - start:.3f}s")
    return result["matches"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("marketplace_image", type=Path)
    args = parser.parse_args()
    metadata = json.loads((args.archive / "metadata.json").read_text(encoding="utf-8-sig"))
    intended_names = {"image1540.jpeg", "image1541.jpeg", "image1542.jpeg"}
    intended = {str(i) for i, m in enumerate(metadata) if m["filename"] in intended_names}
    assert len(intended) == 3, "Unexpected archive layout"

    matches = compare(args.marketplace_image, "Pack de 4 discos de corte de diamante Solaura")
    assert matches and matches[0]["libraryId"] in intended, "The same item was not ranked first"
    assert matches[0].get("visualScore") and matches[0].get("confirmed") is False
    for control in ("image2177.jpeg", "image563.jpeg"):
        assert not any(hit["libraryId"] in intended
                       for hit in compare(args.archive / "images" / control)), control
    print("PASS: same product first, black cutting disc and washer do not match that group")


if __name__ == "__main__":
    main()
