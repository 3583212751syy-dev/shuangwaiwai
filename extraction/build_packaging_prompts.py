"""Build the local CLIP packaging prompts from the matching text encoder."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

PROMPTS = {
    "packaging": [
        "a photo of only a closed retail product box, the actual product is not visible",
        "a photo of a red printed cardboard retail carton, packaging only",
        "a small red and yellow cardboard pressure switch box with white lettering sitting alone on a floor",
        "a closed brown cardboard shipping box sealed with tape or a shipping label",
        "a closed opaque plastic mailer or sealed product bag with nothing else visible",
        "a photograph of only a retail packaging label, barcode, or printed carton",
    ],
    "product": [
        "a photograph of a real physical product clearly visible outside its packaging",
        "a real product displayed beside its cardboard retail box",
        "a physical product clearly visible through transparent plastic packaging",
        "a photograph of a bare physical tool, device, part or accessory with its shape visible",
        "a product specification or listing photo showing the shape of a physical object",
        "a buyer photograph of a real product being used",
    ],
}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    tokenizer = Tokenizer.from_file(str(options.model / "tokenizer.json"))
    model = onnxruntime.InferenceSession(str(options.model / "onnx/text_model_quantized.onnx"),
                                         providers=["CPUExecutionProvider"])
    result = {}
    for label, prompts in PROMPTS.items():
        vectors = []
        for prompt in prompts:
            ids = np.array([tokenizer.encode(prompt).ids], dtype=np.int64)
            vector = model.run(["text_embeds"], {"input_ids": ids})[0][0]
            vectors.append((vector / np.linalg.norm(vector)).round(6).tolist())
        result[label] = vectors
    options.output.write_text(json.dumps(result, separators=(",", ":")) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
