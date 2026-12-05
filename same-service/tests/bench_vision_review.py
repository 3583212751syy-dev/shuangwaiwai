"""Run labeled product-photo pairs through a local vision model before integration."""

import argparse
import base64
import io
import json
from pathlib import Path
from time import monotonic
from urllib.request import Request, urlopen

from PIL import Image


REVIEW_SCHEMA = {
    "type": "object",
    "properties": {
        "item_a": {"type": "string"},
        "item_b": {"type": "string"},
        "feature": {"type": "string"},
        "verdict": {"type": "string", "enum": ["same", "different", "uncertain"]},
    },
    "required": ["item_a", "item_b", "feature", "verdict"],
    "additionalProperties": False,
}
INSTRUCTION = (
    "Compare the exact products in both images. Ignore boxes, backgrounds, and props. "
    "Identify each physical product and compare its shape, material, and mounting interface. "
    "A different viewpoint or collage alone is not a product difference. Use different for "
    "incompatible construction, same for identifiable matching construction, and uncertain "
    "if the evidence is insufficient. State the most discriminating visible feature."
)


def photo(path):
    with Image.open(path) as original:
        image = original.convert("RGB")
    image.thumbnail((320, 320))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def assess(port, model, path_a, path_b, timeout):
    content = [
        {"type": "text", "text": "Photo A:"},
        photo(path_a),
        {"type": "text", "text": "Photo B:"},
        photo(path_b),
        {"type": "text", "text": INSTRUCTION},
    ]
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": 128,
        "response_format": {"type": "json_schema", "schema": REVIEW_SCHEMA},
    }
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        message = json.load(response)["choices"][0]["message"]["content"]
    if not isinstance(message, str):
        return {"raw": message}
    try:
        result = json.loads(message)
    except (TypeError, ValueError):
        return {"raw": message}
    return result if isinstance(result, dict) else {"raw": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path, help="JSON list with name, a, b and expected fields")
    parser.add_argument("--port", type=int, default=8818)
    parser.add_argument("--model", default="qwen3-vl-2b")
    parser.add_argument("--timeout", type=float, default=90)
    args = parser.parse_args()
    cases = json.loads(args.fixtures.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or {case.get("expected") for case in cases} != {"same", "different"}:
        parser.error("Fixtures must include both confirmed same and different product pairs")
    matches = 0
    for case in cases:
        started = monotonic()
        try:
            review = assess(args.port, args.model, args.fixtures.parent / case["a"],
                            args.fixtures.parent / case["b"], args.timeout)
        except (OSError, ValueError, KeyError, IndexError) as error:
            review = {"error": str(error)}
        usable = all(isinstance(review.get(field), str) and review[field].strip()
                     for field in ("item_a", "item_b", "feature"))
        correct = bool(usable and review.get("verdict") == case["expected"])
        matches += correct
        print(json.dumps({"case": case["name"], "expected": case["expected"], "passed": correct,
                          "seconds": round(monotonic() - started, 2), "review": review}), flush=True)
    print(f"{matches}/{len(cases)} passed")
    return int(matches != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
