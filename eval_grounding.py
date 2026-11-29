"""
Đo độ chính xác grounding (click có trúng phần tử không) của ShowUI-2B trên bộ ảnh của bạn.

Cấu trúc thư mục gợi ý:
  eval/
    labels.json
    google.png
    login_page.png
    ...

labels.json là một list, mỗi mục:
  {"image": "google.png", "query": "Search box", "bbox": [x1, y1, x2, y2], "tag": "web"}

  - image: đường dẫn ảnh, tính từ thư mục chứa labels.json (hoặc đường dẫn tuyệt đối)
  - query: mô tả phần tử cần click (giống cách bạn hỏi ở showui_test.py)
  - bbox : khung phần tử đúng, tính bằng PIXEL trên ảnh gốc: góc trên-trái -> góc dưới-phải
           (mở ảnh bằng Paint, rê chuột vào góc sẽ thấy toạ độ pixel ở thanh dưới)
  - tag  : (tuỳ chọn) nhóm để thống kê riêng, ví dụ "web", "desktop", "icon", "text"

Một lần click được tính là TRÚNG nếu điểm model trả về nằm trong bbox.

Cách chạy:
  python eval_grounding.py --data eval/labels.json --4bit                       # baseline
  python eval_grounding.py --data eval/labels.json --4bit --adapter outputs/showui-lora   # sau fine-tune
  python eval_grounding.py --data eval/labels.json --4bit --save-misses         # lưu ảnh các ca trượt

Lưu ý: dùng cùng --max-tokens với lúc fine-tune để so sánh công bằng.
"""
import argparse
import ast
import json
import os
import re
import time
from collections import defaultdict

import torch
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
)

GROUND_SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give "
    "its corresponding location. The coordinate represents a clickable location "
    "[x, y] for an element, which is a relative coordinate on the screenshot, "
    "scaled from 0 to 1."
)


def parse_point(text: str):
    """Đọc '[0.73, 0.21]' -> (0.73, 0.21). Trả None nếu không đọc được."""
    s = text.strip().rstrip(",")
    try:
        v = ast.literal_eval(s)
        if (
            isinstance(v, (list, tuple))
            and len(v) == 2
            and all(isinstance(t, (int, float)) for t in v)
        ):
            return float(v[0]), float(v[1])
    except Exception:
        pass
    nums = re.findall(r"-?\d+\.?\d*|-?\.\d+", s)
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])
    return None


def load_model(model_id, adapter, use_4bit, max_tokens):
    kwargs = {"device_map": "auto"}
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **kwargs)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    model.eval()

    min_px = 256 * 28 * 28
    max_px = max_tokens * 28 * 28
    processor = AutoProcessor.from_pretrained(
        model_id, min_pixels=min_px, max_pixels=max_px
    )
    return model, processor, min_px, max_px


@torch.no_grad()
def predict(model, processor, image, query, min_px, max_px):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": GROUND_SYSTEM},
                {"type": "image", "image": image, "min_pixels": min_px, "max_pixels": max_px},
                {"type": "text", "text": query},
            ],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    device = next(model.parameters()).device
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(device)
    out_ids = model.generate(**inputs, max_new_tokens=32, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def save_miss(image, bbox, pred_px, path):
    img = image.copy()
    d = ImageDraw.Draw(img)
    d.rectangle(bbox, outline="lime", width=4)  # đáp án đúng
    if pred_px is not None:
        r = 10
        d.ellipse((pred_px[0] - r, pred_px[1] - r, pred_px[0] + r, pred_px[1] + r), fill="red")
    img.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="đường dẫn labels.json")
    ap.add_argument("--model", default="showlab/ShowUI-2B")
    ap.add_argument("--adapter", default=None, help="thư mục LoRA adapter (sau fine-tune)")
    ap.add_argument("--4bit", dest="use_4bit", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out-dir", default="eval_out")
    ap.add_argument("--save-misses", action="store_true", help="lưu ảnh các ca trượt (bbox xanh, điểm model đỏ)")
    args = ap.parse_args()

    with open(args.data, encoding="utf-8") as f:
        labels = json.load(f)
    root = os.path.dirname(os.path.abspath(args.data))

    name = os.path.basename(os.path.normpath(args.adapter)) if args.adapter else "baseline"
    os.makedirs(args.out_dir, exist_ok=True)
    miss_dir = os.path.join(args.out_dir, f"misses_{name}")
    if args.save_misses:
        os.makedirs(miss_dir, exist_ok=True)

    print(f"Nạp model ({'+ adapter ' + args.adapter if args.adapter else 'baseline'}) ...")
    model, processor, min_px, max_px = load_model(
        args.model, args.adapter, args.use_4bit, args.max_tokens
    )

    items, by_tag = [], defaultdict(lambda: [0, 0])  # tag -> [trúng, tổng]
    hits = parse_fail = 0
    latencies = []

    for i, row in enumerate(labels):
        path = os.path.join(root, row["image"])
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[{i}] Bỏ qua, không mở được {path}: {e}")
            continue

        t0 = time.time()
        raw = predict(model, processor, image, row["query"], min_px, max_px)
        latencies.append(time.time() - t0)

        pt = parse_point(raw)
        x1, y1, x2, y2 = row["bbox"]
        pred_px, hit = None, False
        if pt is None:
            parse_fail += 1
        else:
            pred_px = (pt[0] * image.width, pt[1] * image.height)
            hit = x1 <= pred_px[0] <= x2 and y1 <= pred_px[1] <= y2

        hits += int(hit)
        tag = row.get("tag", "all")
        by_tag[tag][0] += int(hit)
        by_tag[tag][1] += 1
        items.append(
            {
                "image": row["image"],
                "query": row["query"],
                "tag": tag,
                "bbox": row["bbox"],
                "raw_output": raw,
                "pred_px": pred_px,
                "hit": hit,
            }
        )
        print(f"[{i}] {'TRÚNG' if hit else 'TRƯỢT'} | {row['image']} | '{row['query']}' | {raw.strip()}")

        if args.save_misses and not hit:
            save_miss(image, row["bbox"], pred_px, os.path.join(miss_dir, f"{i}_{os.path.basename(row['image'])}"))

    n = len(items)
    if n == 0:
        print("Không có mẫu nào được đánh giá.")
        return

    summary = {
        "name": name,
        "n": n,
        "accuracy": hits / n,
        "parse_fail": parse_fail,
        "mean_latency_s": sum(latencies) / len(latencies),
        "by_tag": {t: {"hit": h, "total": tot, "acc": h / tot} for t, (h, tot) in by_tag.items()},
    }

    print("\n===== KẾT QUẢ =====")
    print(f"Tổng: {hits}/{n} = {100 * hits / n:.1f}%   (không đọc được output: {parse_fail})")
    for t, (h, tot) in sorted(by_tag.items()):
        print(f"  {t:<12} {h}/{tot} = {100 * h / tot:.1f}%")
    print(f"Thời gian trung bình mỗi mẫu: {summary['mean_latency_s']:.2f}s")
    if torch.cuda.is_available():
        print(f"VRAM đỉnh: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")

    out_path = os.path.join(args.out_dir, f"pred_{name}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "items": items}, f, ensure_ascii=False, indent=2)
    print(f"Đã lưu chi tiết: {out_path}")


if __name__ == "__main__":
    main()
