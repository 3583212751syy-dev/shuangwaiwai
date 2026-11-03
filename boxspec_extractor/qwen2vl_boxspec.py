# -*- coding: utf-8 -*-
"""
Qwen2-VL → boxspec 端到端示例（本机 GPU 用，沙箱无 GPU 跑不了）
来源：融合 amazon_ml_challenge 的 Qwen2-VL-2B-Instruct 零样本方案 + 本地 boxspec.py
功能：给定商品图，让 VLM 抽 weight/volume/dimensions，拼成规格文本喂给 boxspec 算 AO。
运行环境：本机（RTX 4070 Ti 12G），Python 3.10，已装 torch/transformers/bitsandbytes/qwen-vl-utils
"""
import os
import re
import json
import sys

# 让脚本能 import 同目录的 boxspec
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boxspec  # 规则版箱规提取

from PIL import Image
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch

MODEL_DIR = r"D:\ai-tools\models\Qwen2-VL-2B-Instruct"  # 改成你本机模型路径
USE_4BIT = False  # True=省显存(~1.3GB)，False=FP16(~4.5GB)；12G 建议 False

ATTR_PROMPT = (
    "Look at the product image and extract the requested attribute as JSON only.\n"
    'Schema: {"value": number, "unit": string} or {"value": null} if not present.\n'
    "Attribute: {attribute}"
)

# VLM 属性 → boxspec 文本关键词
ATTR_MAP = {
    "item_weight": "weight",
    "item_volume": "volume",
    "dimensions": "dimensions",
}


def load_model():
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    if USE_4BIT:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
        model = AutoModelForVision2Seq.from_pretrained(
            MODEL_DIR, device_map="auto", quantization_config=quant
        )
    else:
        model = AutoModelForVision2Seq.from_pretrained(
            MODEL_DIR, torch_dtype=torch.float16, device_map="auto"
        )
    return processor, model


def predict(processor, model, image_path, attribute):
    img = Image.open(image_path).convert("RGB")
    prompt = ATTR_PROMPT.format(attribute=attribute)
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", images=[img]
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=64)
    return processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


def parse_json(raw):
    m = re.search(r"\{.*?\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def image_to_boxspec(image_path, title=""):
    """读图 → VLM 抽属性 → 拼规格文本 → boxspec 算 AO。"""
    processor, model = load_model()
    parts = []
    for attr in ATTR_MAP:
        raw = predict(processor, model, image_path, attr)
        d = parse_json(raw)
        if d and d.get("value") is not None:
            parts.append(f"{ATTR_MAP[attr]}: {d['value']} {d.get('unit', '')}")
    text = " ".join(parts)
    # VLM 优先；若抽空，boxspec 内部仍可用正则补（传空则全 None）
    return boxspec.extract_boxspec(text, title=title)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python qwen2vl_boxspec.py <商品图路径> [品名]")
        print("示例: python qwen2vl_boxspec.py D:/img/hammer.jpg 21V冲击钻")
        sys.exit(1)
    img = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else ""
    if not os.path.exists(img):
        print(f"图片不存在: {img}")
        sys.exit(1)
    res = image_to_boxspec(img, title=name)
    print(json.dumps(res, ensure_ascii=False, indent=2))
