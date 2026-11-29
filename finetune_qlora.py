"""
Fine-tune QLoRA cho ShowUI-2B (bài toán grounding: mô tả -> toạ độ click) trên GPU ~6GB.

Dữ liệu train: file JSONL, mỗi dòng một mẫu. Hai dạng nhãn đều được:
  {"image": "imgs/a.png", "query": "Search button", "bbox": [x1, y1, x2, y2]}   # pixel, lấy tâm bbox
  {"image": "imgs/a.png", "query": "Search button", "point": [0.73, 0.21]}      # toạ độ tương đối 0..1

  "image" tính từ thư mục chứa file JSONL (hoặc là đường dẫn tuyệt đối).

Cách chạy:
  # chạy thử 50 mẫu để xem VRAM và loss có giảm không
  python finetune_qlora.py --data train/train.jsonl --max-samples 50 --epochs 1

  # chạy thật
  python finetune_qlora.py --data train/train.jsonl --epochs 1 --out outputs/showui-lora

  # đánh giá sau khi train (trên bộ eval RIÊNG, không trùng ảnh train)
  python eval_grounding.py --data eval/labels.json --4bit --adapter outputs/showui-lora

Cần thêm thư viện:  uv pip install peft
Nếu hết VRAM: giảm --max-tokens (vd 768 hoặc 512) và/hoặc --rank (vd 8).
"""
import os

# đặt trước khi import torch
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import inspect
import json
import math
import random
import time

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from PIL import Image
from qwen_vl_utils import process_vision_info
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
    get_cosine_schedule_with_warmup,
)

GROUND_SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give "
    "its corresponding location. The coordinate represents a clickable location "
    "[x, y] for an element, which is a relative coordinate on the screenshot, "
    "scaled from 0 to 1."
)

# Định dạng câu trả lời mà model được dạy sinh ra.
# Nếu output thô ở showui_test.py của bạn có dạng khác (vd '[0.73,0.21]' không có dấu cách), hãy sửa cho khớp.
TARGET_FMT = "[{x:.2f}, {y:.2f}]"

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


class GroundingDataset(Dataset):
    def __init__(self, path, processor, min_px, max_px, max_samples=None):
        with open(path, encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if max_samples:
            self.rows = self.rows[:max_samples]
        self.root = os.path.dirname(os.path.abspath(path))
        self.processor = processor
        self.min_px, self.max_px = min_px, max_px

    def __len__(self):
        return len(self.rows)

    @staticmethod
    def target_point(row, img):
        if "point" in row:
            x, y = row["point"]
        elif "bbox" in row:
            x1, y1, x2, y2 = row["bbox"]
            x, y = (x1 + x2) / 2 / img.width, (y1 + y2) / 2 / img.height
        else:
            raise ValueError("Mẫu cần có 'point' hoặc 'bbox'")
        return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)

    def __getitem__(self, idx):
        row = self.rows[idx]
        try:
            img = Image.open(os.path.join(self.root, row["image"])).convert("RGB")
            x, y = self.target_point(row, img)
            target = TARGET_FMT.format(x=x, y=y)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": GROUND_SYSTEM},
                        {"type": "image", "image": img, "min_pixels": self.min_px, "max_pixels": self.max_px},
                        {"type": "text", "text": row["query"]},
                    ],
                }
            ]
            prompt = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            enc = self.processor(
                text=[prompt], images=image_inputs, videos=video_inputs, return_tensors="pt"
            )
            tgt = self.processor.tokenizer(
                target + "<|im_end|>", add_special_tokens=False, return_tensors="pt"
            ).input_ids

            input_ids = torch.cat([enc.input_ids, tgt], dim=1)
            return {
                "input_ids": input_ids,
                "attention_mask": torch.ones_like(input_ids),
                "pixel_values": enc.pixel_values,
                "image_grid_thw": enc.image_grid_thw,
                "n_target": int(tgt.shape[1]),
            }
        except Exception as e:  # mẫu hỏng -> bỏ qua, không làm sập cả lần train
            print(f"[cảnh báo] bỏ qua mẫu {idx} ({row.get('image')}): {e}")
            return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="file train .jsonl")
    ap.add_argument("--base", default="showlab/ShowUI-2B")
    ap.add_argument("--out", default="outputs/showui-lora")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=8, help="batch hiệu dụng (batch thật luôn = 1)")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024, help="số visual token tối đa mỗi ảnh")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--warmup-steps", type=int, default=10)
    ap.add_argument("--log-every", type=int, default=10, help="in log mỗi N bước cập nhật")
    ap.add_argument("--save-every", type=int, default=200, help="lưu adapter mỗi N bước cập nhật")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "Cần GPU CUDA để fine-tune"
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")

    # ---- model 4-bit + LoRA ----
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    print("Nạp model 4-bit ...")
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.base,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=2 * args.rank,
        lora_dropout=0.05,
        target_modules=LORA_TARGETS,  # chỉ phần ngôn ngữ; vision tower giữ nguyên
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora)
    model.print_trainable_parameters()
    model.train()

    # có hỗ trợ logits_to_keep thì chỉ tính logits cho vài token cuối -> tiết kiệm nhiều VRAM
    use_keep = "logits_to_keep" in inspect.signature(model.get_base_model().forward).parameters
    print(f"logits_to_keep: {'có' if use_keep else 'KHÔNG (sẽ tốn VRAM hơn, hãy giảm --max-tokens nếu OOM)'}")

    # ---- dữ liệu ----
    min_px, max_px = 256 * 28 * 28, args.max_tokens * 28 * 28
    processor = AutoProcessor.from_pretrained(args.base, min_pixels=min_px, max_pixels=max_px)
    ds = GroundingDataset(args.data, processor, min_px, max_px, args.max_samples)
    loader = DataLoader(ds, batch_size=None, shuffle=True, num_workers=args.workers)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    total_steps = math.ceil(len(ds) * args.epochs / args.grad_accum)
    sched = get_cosine_schedule_with_warmup(opt, min(args.warmup_steps, total_steps), total_steps)
    print(f"{len(ds)} mẫu, {args.epochs} epoch, {total_steps} bước cập nhật (grad-accum {args.grad_accum})")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    state = {"micro": 0, "step": 0, "skipped": 0}
    running, t_start = [], time.time()

    def update():
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        state["step"] += 1
        s = state["step"]
        if s % args.log_every == 0 or s == total_steps:
            avg = sum(running) / max(len(running), 1)
            running.clear()
            elapsed = time.time() - t_start
            eta = elapsed / s * (total_steps - s)
            print(
                f"bước {s}/{total_steps} | loss {avg:.4f} | lr {sched.get_last_lr()[0]:.2e} | "
                f"VRAM đỉnh {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB | "
                f"đã chạy {elapsed / 60:.1f} phút, còn ~{eta / 60:.1f} phút"
            )
        if s % args.save_every == 0:
            model.save_pretrained(args.out)

    for epoch in range(args.epochs):
        for sample in loader:
            if sample is None:
                state["skipped"] += 1
                continue

            ids = sample["input_ids"].to(device)
            fwd = dict(
                input_ids=ids,
                attention_mask=sample["attention_mask"].to(device),
                pixel_values=sample["pixel_values"].to(device),
                image_grid_thw=sample["image_grid_thw"].to(device),
                use_cache=False,
            )
            n = sample["n_target"]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                if use_keep:
                    out = model(**fwd, logits_to_keep=n + 1)
                    logits = out.logits[:, :-1, :]  # n vị trí dự đoán n token đáp án cuối
                    loss = F.cross_entropy(
                        logits.float().reshape(-1, logits.size(-1)), ids[:, -n:].reshape(-1)
                    )
                else:
                    labels = ids.clone()
                    labels[:, :-n] = -100  # chỉ tính loss trên phần đáp án
                    loss = model(**fwd, labels=labels).loss

            if not torch.isfinite(loss):
                print("[cảnh báo] loss không hữu hạn, bỏ qua mẫu này")
                opt.zero_grad(set_to_none=True)
                continue

            (loss / args.grad_accum).backward()
            running.append(loss.item())
            state["micro"] += 1
            if state["micro"] % args.grad_accum == 0:
                update()
        print(f"--- xong epoch {epoch + 1}/{args.epochs} ---")

    if state["micro"] % args.grad_accum != 0:  # còn phần dư gradient cuối cùng
        update()

    model.save_pretrained(args.out)
    print(f"Xong. Đã lưu LoRA adapter tại: {args.out}  (bỏ qua {state['skipped']} mẫu hỏng)")


if __name__ == "__main__":
    main()
