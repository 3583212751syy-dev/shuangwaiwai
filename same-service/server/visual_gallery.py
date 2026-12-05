import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


class VisualGallery:
    """Retrieve alternate views using the archive's original CLIP model and vectors."""

    def __init__(self, archive, gallery):
        import onnxruntime

        root = Path(archive) / "model-cache" / "Xenova" / "clip-vit-base-patch32"
        analyses = json.loads((Path(archive) / "analyses.json").read_text(encoding="utf-8"))
        metadata = json.loads((Path(archive) / "metadata.json").read_text(encoding="utf-8-sig"))
        groups = {item["filename"]: item.get("group") or item["filename"] for item in metadata}
        rows = []
        for key, item in gallery.items():
            vector = analyses.get(item["file"], {}).get("embedding")
            if isinstance(vector, list) and len(vector) == 512:
                rows.append((key, groups.get(item["file"], item["file"]), vector))
        if not rows:
            raise ValueError("The gallery has no CLIP embeddings")

        self.keys, self.groups, vectors = zip(*rows)
        self.vectors = np.asarray(vectors, dtype=np.float32)
        self.vectors /= np.maximum(np.linalg.norm(self.vectors, axis=1, keepdims=True), 1e-8)
        prompts = json.loads(Path(__file__).with_name("packaging-prompts.json").read_text(encoding="utf-8"))
        self.packaging_prompts = np.asarray(prompts["packaging"], dtype=np.float32).T
        self.product_prompts = np.asarray(prompts["product"], dtype=np.float32).T
        self.packaging_keys = {key for key, excluded in zip(self.keys, self.packaging_mask(self.vectors)) if excluded}

        config = json.loads((root / "preprocessor_config.json").read_text(encoding="utf-8"))
        self.mean = np.asarray(config["image_mean"], dtype=np.float32)
        self.std = np.asarray(config["image_std"], dtype=np.float32)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        self.model = onnxruntime.InferenceSession(
            str(root / "onnx" / "vision_model_quantized.onnx"),
            sess_options=options, providers=["CPUExecutionProvider"])

    def pixels(self, raw):
        with Image.open(io.BytesIO(raw)) as source:
            picture = source.convert("RGB")
        ratio = 224 / min(picture.size)
        width, height = (round(size * ratio) for size in picture.size)
        picture = picture.resize((width, height), Image.Resampling.BICUBIC)
        left, top = (width - 224) // 2, (height - 224) // 2
        values = np.asarray(picture.crop((left, top, left + 224, top + 224)), dtype=np.float32)
        return ((values / 255 - self.mean) / self.std).transpose(2, 0, 1)

    def embed(self, raws):
        pixels = np.ascontiguousarray([self.pixels(raw) for raw in raws])
        vectors = self.model.run(["image_embeds"], {"pixel_values": pixels})[0]
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
        return vectors

    def packaging_mask(self, vectors):
        packaging = (vectors @ self.packaging_prompts).max(axis=1)
        product = (vectors @ self.product_prompts).max(axis=1)
        return (packaging >= 0.20) & (packaging - product >= 0.018)

    def candidates(self, samples, excluded, *, stricter=(), vectors=None):
        queries = list(samples)
        if not queries:
            return []
        if vectors is None:
            vectors = self.embed(samples.values())
        hits = []
        for url, scores in zip(queries, vectors @ self.vectors.T):
            order = [i for i in np.argsort(scores)[::-1] if self.keys[i] not in excluded
                     and (self.keys[i] not in stricter or scores[i] >= 0.90)]
            if not order:
                continue
            best = order[0]
            alternative = next((i for i in order if self.groups[i] != self.groups[best]), None)
            score = float(scores[best])
            gap = score - float(scores[alternative]) if alternative is not None else 0.0
            if score >= 0.65 and gap >= 0.035:
                hits.append((url, self.keys[best], score))
        return sorted(hits, key=lambda hit: -hit[2])
