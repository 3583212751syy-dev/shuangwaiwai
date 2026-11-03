# Qwen2-VL 规格提取 · 本机运行指南

> 用途：用视觉语言模型（VLM）从**商品图/包装图**里直接抽出重量、容量、尺寸等结构化属性，
> 再把结果喂给 `boxspec.py` 算配重比 AO，替代 9.21 管线里"按重量开三次方反推体积"的估算。
>
> 适用环境：**本机（有 GPU）**。当前 WorkBuddy 沙箱实测无 GPU（`nvidia-smi` 不存在），
> 且美客多实时采集被 403 拦截，所以 VLM 推理和实时采集**都必须放本机跑**。

---

## 0. 现状（先说清楚，避免白忙）

> ⚠️ **重要更正（2026-10-14 实测）**：之前误以为"本机有 RTX 4070 Ti 12G"，那是 image-fission 专用做图机的配置。
> 当前这台**实际运行 WorkBuddy 的机器**实测配置如下，**没有独立显卡**：
> - 主机：JGINYUE（精盈）主板 / 主机名 `PC-20260130KSKK` / Win10 专业版 19045（2026-09-16 新装）
> - CPU：Intel Core i5-8500 @ 3.00GHz（6 核 6 线程）
> - 内存：16 GB（2667MHz）
> - **显卡：仅 Intel UHD Graphics 630 核显（无 NVIDIA / AMD 独显）**，`nvidia-smi` 不存在
>
> 结论：**在当前这台机器上，Qwen2-VL 这类 CUDA 模型无法 GPU 加速**，只能 CPU 慢跑（2B 约几~十几秒/张，勉强可用但不顺）。
> 若你另有一台带独显的机器或云端环境，把本指南步骤搬过去即可；否则 VLM 升档先搁置——
> **`boxspec.py` 规则版（纯 CPU 正则 + pint）在当前机器完全能跑**，不受影响，继续用规则版即可。

| 项 | 当前运行机器（实测） | 备注 |
|---|---|---|
| GPU | ❌ 仅 Intel UHD 630 核显，无独显 | `nvidia-smi` 不存在 |
| 出网采集美客多 | ❌ 沙箱 403 拦截（本机浏览器可） | 采集用本机 Edge |
| 跑 Qwen2-VL | ⚠️ 仅 CPU（慢）/ 需另备独显机或云端 | 2B 勉强，7B 不现实 |
| boxspec 规则版 | ✅ 纯 CPU 可正常跑 | 不依赖 GPU |

---

## 1. 环境前提

- 操作系统：Windows 10/11（本机）
- Python：**3.10**（3.9+ 均可，建议 3.10）
- NVIDIA 驱动 + **CUDA 12.1+** + cuDNN（装了驱动一般自带，用 `nvidia-smi` 能看到 CUDA 版本即OK）
- 显卡：当前机器为 **Intel UHD 630 核显，无 CUDA**；要 GPU 跑 VLM 需另备独显机器/云端（见第 0 节）。仅 CPU 跑 2B 可勉强尝试。

### 显存占用估算（实测前先心里有数）

| 模型 | 精度 | 权重占用 | 推理总占用(估) | 能否在 12G 跑 |
|---|---|---|---|---|
| Qwen2-VL-**2B**-Instruct | FP16/BF16 | ~4.0 GB | ~4.5 GB | ✅ 轻松，还能小批量 |
| Qwen2-VL-**2B**-Instruct | 4-bit (bitsandbytes) | ~1.0 GB | ~1.3 GB | ✅ 极省，精度略降 |
| Qwen2-VL-**7B**-Instruct | FP16/BF16 | ~14 GB | ~15 GB | ❌ 超 12G，会 OOM |
| Qwen2-VL-**7B**-Instruct | 4-bit | ~3.5 GB | ~4.5 GB | ✅ 能跑，速度慢些 |

**建议**：先用 2B-FP16 跑通；若发现印刷体/手写体识别不准，再上 7B-4bit。

---

## 2. 装环境（本机）

```powershell
# 1) 建独立 venv（别污染全局）
cd D:\ai-tools\boxspec_extractor
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2) 装依赖
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install transformers peft accelerate bitsandbytes pillow pytesseract qwen-vl-utils
# 注：flash-attn 在 Windows 编译成本高，跳过；用 PyTorch 自带 SDPA 即可。
# 3) 系统级 Tesseract（OCR 基线用，可选）
#    去 https://github.com/UB-Mannheim/tesseract/wiki 下 installer 装上，并把安装目录加进 PATH
```

> 若 `Activate.ps1` 被 PowerShell 执行策略拦，先 `Set-ExecutionPolicy -Scope Process RemoteSigned`。

---

## 3. 下模型（本机，国内用镜像）

模型 ID：`Qwen/Qwen2-VL-2B-Instruct`（HuggingFace 官方）。

```powershell
# 方式 A：HuggingFace 镜像（推荐国内）
$env:HF_ENDPOINT = "https://hf-mirror.com"
huggingface-cli download Qwen/Qwen2-VL-2B-Instruct --local-dir D:\ai-tools\models\Qwen2-VL-2B-Instruct

# 方式 B：ModelScope（魔塔，国内也快）
pip install modelscope
modelscope download --model Qwen/Qwen2-VL-2B-Instruct --local_dir D:\ai-tools\models\Qwen2-VL-2B-Instruct
```

首次 `from_pretrained` 也会自动下，但本机提前下好更稳、可离线。

---

## 4. 跑推理（完整可跑脚本）

直接看同目录 `qwen2vl_boxspec.py`，已封装好"图片→属性 JSON→boxspec"的端到端流程。
核心推理片段（零样本，不微调也能用）：

```python
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from PIL import Image

MODEL = r"D:\ai-tools\models\Qwen2-VL-2B-Instruct"
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForVision2Seq.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto"
)

PROMPT = (
    "Look at the product image and extract the requested attribute as JSON.\n"
    'Schema: {"value": number, "unit": string} or {"value": null} if not present.\n'
    "Attribute: {attribute}"
)

def predict(image_path, attribute):
    img = Image.open(image_path).convert("RGB")
    msgs = [{"role": "user", "content": [
        {"type": "image"}, {"type": "text", "text": PROMPT.format(attribute=attribute)}
    ]}]
    inputs = processor.apply_chat_template(
        msgs, add_generation_prompt=True, tokenize=True,
        return_tensors="pt", images=[img]
    ).to(model.device)
    out = model.generate(**inputs, max_new_tokens=64)
    return processor.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
```

属性列表（对应 amazon_ml_challenge 的基线）：`item_weight` / `item_volume` / `voltage` / `wattage`，
我们箱规主要用 `item_weight` 和 `item_volume`（液体），尺寸可让模型直接读 `dimensions`。

---

## 5. 怎么接 boxspec（关键）

`boxspec.py` 的入口是 `extract_boxspec(text, title="")`，吃**文本**返回结构化 dict。
VLM 干的事，就是把图片变成这段文本。两种接法：

**接法 A（推荐，最省）：VLM 读图 → 拼成规格文本 → 调 boxspec**

```python
import boxspec, json, re

attrs = {"item_weight": "weight", "item_volume": "volume", "dimensions": "dimensions"}
parts = []
for attr in attrs:
    raw = predict("product.jpg", attr)          # VLM 返回如 '{"value": 500, "unit": "g"}'
    m = re.search(r'\{.*?\}', raw, re.S)
    if m:
        d = json.loads(m.group(0))
        if d.get("value") is not None:
            parts.append(f"{attrs[attr]}: {d['value']} {d['unit']}")
text = " ".join(parts)
result = boxspec.extract_boxspec(text, title="某商品")
print(result)   # 含 weight_kg / vol_cm3 / l_cm... / ao
```

**接法 B（精度更高）：让 VLM 直接输出全部字段 JSON，再 map 进 dict**

让 prompt 一次返回 `{weight_kg, vol_cm3, l_cm, w_cm, h_cm, carton..., pack_qty}`，
然后直接构造 boxspec 的返回结构（跳过正则）。适合外箱/装箱数也印在图上时。

> 注意：`boxspec.py` 里的正则是**后备/校验**层——VLM 抽不准时，1688 规格文本仍可用正则兜底。
> 两端结果以"VLM 优先、正则补全"合并最稳。

---

## 6. 诚实边界（别高估）

- 本仓库 `amazon_ml_challenge` 只是**教学脚手架**：OCR 基线可跑、VLM 零样本可跑，
  但 **LoRA 微调只写了 outline，没有训练循环、没有评估数据、没有准确率数字**。
- 我们**实际落地** = 它的 OCR 正则基线 + 自写 `boxspec.py` 规则版（pint 归一 + 正则）。
  VLM 是**升级选项**，不是必需品；2B 零样本对清晰印刷体规格可用，手写/模糊/反光合体需 7B 或微调。
- `boxspec.py` 当前在沙箱用规则跑通，AO 自测（165/165/168）与 10.14 快照 166.7 吻合；
  接 VLM 是为了把"图片"这个数据源也打通，减少人工看图的环节。

---

## 7. 与 9.21 选品管线对接

目标：把 `build_mx_table_1014.py` 里"按重量开三次方反推体积"的 `est_vol_from_weight` 估算，
替换成 boxspec 的真实体积/AO。

- 优先顺序：外箱尺寸÷装箱数 > 产品实尺寸 > VLM 读图 > 1688 规格文本正则 > 旧估算。
- 改法（待你一句话确认就动手）：在 `build_mx_table_1014.py` 里 import boxspec，
  对每个采集到的商品，先用真实箱规算 AO；只有完全缺失箱规时才回退旧估算并标"待确认/估算"。

---

## 8. 一键检查清单（本机跑前核对）

- [ ] `nvidia-smi` 能看到 RTX 4070 Ti 和 CUDA 版本
- [ ] venv 激活，`pip show torch` 显示 CUDA 可用（`torch.cuda.is_available()` 为 True）
- [ ] 模型已下到 `D:\ai-tools\models\Qwen2-VL-2B-Instruct`
- [ ] 先拿 1 张清晰包装图试 `item_weight`，确认返回 JSON 再批量
- [ ] 批量前用 boxspec 自测样例验证 AO 计算未被破坏
