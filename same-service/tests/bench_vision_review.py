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
        "verdict": {"type": "string", "enum": ["same", "different", "uncertain"]},
        "item_a": {"type": "string", "minLength": 3, "maxLength": 64},
        "item_b": {"type": "string", "minLength": 3, "maxLength": 64},
        "feature": {"type": "string", "minLength": 3, "maxLength": 100},
    },
    "required": ["verdict", "item_a", "item_b", "feature"],
    "additionalProperties": False,
}
INSTRUCTION = (
    "Compare ONE unit of the physical product in photo A with ONE unit in photo B. "
    "Ignore the number of copies shown, packaging, graphics, props, and camera angle. "
    "Check actual geometry, transparent versus opaque body, and visible connectors. "
    "Do not infer a part that is hidden. Decide same, different, or uncertain. "
    "Use short product names and give one concrete comparison of BOTH units. "
    "Never use generic reasons such as different shapes without naming the visible shape."
)


def photo(path):
    with Image.open(path) as original:
        image = original.convert("RGB")
    image.thumbnail((320, 320))
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    url = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": url}}


def assess(port, model, path_a, path_b, timeout, api_key=None):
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
        "max_tokens": 144,
        "response_format": {"type": "json_schema", "schema": REVIEW_SCHEMA},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(payload).encode(), headers)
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
    parser.add_argument("--api-key-file", type=Path, help="Local file containing one server key")
    args = parser.parse_args()
    api_key = args.api_key_file.read_text(encoding="utf-8").strip() if args.api_key_file else None
    cases = json.loads(args.fixtures.read_text(encoding="utf-8-sig"))
    if not isinstance(cases, list) or {case.get("expected") for case in cases} != {"same", "different"}:
        parser.error("Fixtures must include both confirmed same and different product pairs")
    matches = 0
    for case in cases:
        started = monotonic()
        try:
            review = assess(args.port, args.model, args.fixtures.parent / case["a"],
                            args.fixtures.parent / case["b"], args.timeout, api_key)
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
