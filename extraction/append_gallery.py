"""Append verified workbook image originals to a separate, local gallery archive."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "same-service" / "server"))
from visual_gallery import VisualGallery


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def copy_original(source, target):
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def merge(archive, extracted, output):
    summary = read(extracted / "summary.json")
    if summary["missing_picture_positions"]:
        raise ValueError("Workbook image extraction is incomplete")
    metadata = read(archive / "metadata.json")
    analyses = read(archive / "analyses.json")
    found = defaultdict(list)
    for item in read(extracted / "occurrences.json"):
        if item["cell"]:
            found[item["file"]].append(item)
    existing = {}
    output.mkdir()
    pictures = output / "images"
    pictures.mkdir()
    for item in metadata:
        name = item["filename"]
        source = archive / "images" / name
        copy_original(source, pictures / name)
        digest = item.get("sha256") or hashlib.sha256(source.read_bytes()).hexdigest()
        existing.setdefault(digest, item)
    model = Path("model-cache/Xenova/clip-vit-base-patch32")
    for name in ("preprocessor_config.json", "onnx/vision_model_quantized.onnx"):
        destination = output / model / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        copy_original(archive / model / name, destination)
    clip = VisualGallery(archive, {str(i): {"file": m["filename"]} for i, m in enumerate(metadata)})
    inventory = read(extracted / "inventory.json")
    additions = []
    duplicate = 0
    for entry in inventory:
        cells = found.get(entry["file"], [])
        record = existing.get(entry["sha256"])
        if record:
            duplicate += 1
        else:
            path = extracted / entry["file"]
            digest = entry["sha256"]
            filename = f"phase2-{digest}{path.suffix.lower()}"
            copy_original(path, pictures / filename)
            rows = sorted({c["row"] for c in cells})
            group = "第二期产品图 · " + (f"第 {rows[0]} 行" if rows else filename)
            record = {"filename": filename, "name": group, "group": group, "sha256": digest}
            metadata.append(record)
            additions.append(filename)
            existing[digest] = record
        record.setdefault("workbookSources", []).append({
            "workbook": summary["source_filename"],
            "cells": [f"{c['sheet']}!{c['cell']}" for c in cells],
        })
    import numpy as np
    for start in range(0, len(additions), 8):
        names = additions[start:start + 8]
        pixels = np.ascontiguousarray([clip.pixels((pictures / n).read_bytes()) for n in names])
        vectors = clip.model.run(["image_embeds"], {"pixel_values": pixels})[0]
        for name, vector in zip(names, vectors):
            analyses[name] = {"embedding": vector.tolist()}
    write(output / "metadata.json", metadata)
    write(output / "analyses.json", analyses)
    details = {
        "added": len(additions), "duplicates": duplicate, "total": len(metadata),
        "occurrences": sum(map(len, found.values())),
        "columns": dict(Counter(c["cell"].rstrip("0123456789") for cells in found.values() for c in cells)),
    }
    write(output / "import-summary.json", details)
    print(json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("extraction", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    merge(args.archive, args.extraction, args.output)
