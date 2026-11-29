"""
Chạy thử ShowUI-2B (showlab/ShowUI-2B) với 2 chế độ:
  ground : đưa mô tả phần tử -> model trả toạ độ [x, y] (0..1) để click
  nav    : đưa task -> model trả action tiếp theo (CLICK / INPUT / ENTER ...)

Ví dụ:
  python showui_test.py ground --image shot.png --query "Search button"
  python showui_test.py nav    --image shot.png --task "Search the weather for New York city"
  python showui_test.py ground --image screen --query "Start menu"      # tự chụp màn hình hiện tại
  python showui_test.py ground --image shot.png --query "Login" --4bit  # nếu bị hết VRAM
"""
import argparse
import ast
import os
import time

import torch
from PIL import Image, ImageDraw, ImageGrab
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2VLForConditionalGeneration,
)

MODEL_ID = "showlab/ShowUI-2B"

GROUND_SYSTEM = (
    "Based on the screenshot of the page, I give a text description and you give "
    "its corresponding location. The coordinate represents a clickable location "
    "[x, y] for an element, which is a relative coordinate on the screenshot, "
    "scaled from 0 to 1."
)

NAV_SYSTEM = """You are an assistant trained to navigate the {_APP} screen.
Given a task instruction, a screen observation, and an action history sequence,
output the next action and wait for the next observation.
Here is the action space:
{_ACTION_SPACE}
"""

NAV_FORMAT = """
Format the action as a dictionary with the following keys:
{'action': 'ACTION_TYPE', 'value': 'element', 'position': [x,y]}

If value or position is not applicable, set it as `None`.
Position might be [[x1,y1], [x2,y2]] if the action requires a start and end position.
Position represents the relative coordinates on the screenshot and should be scaled to a range of 0-1.
"""

WEB_ACTIONS = """
1. `CLICK`: Click on an element, value is not applicable and the position [x,y] is required.
2. `INPUT`: Type a string into an element, value is a string to type and the position [x,y] is required.
3. `SELECT`: Select a value for an element, value is not applicable and the position [x,y] is required.
4. `HOVER`: Hover on an element, value is not applicable and the position [x,y] is required.
5. `ANSWER`: Answer the question, value is the answer and the position is not applicable.
6. `ENTER`: Enter operation, value and position are not applicable.
7. `SCROLL`: Scroll the screen, value is the direction to scroll and the position is not applicable.
8. `SELECT_TEXT`: Select some text content, value is not applicable and position [[x1,y1], [x2,y2]] is the start and end position of the select operation.
9. `COPY`: Copy the text, value is the text to copy and the position is not applicable.
"""


def load_image(path: str) -> Image.Image:
    if path == "screen":
        return ImageGrab.grab().convert("RGB")  # Windows / macOS
    return Image.open(path).convert("RGB")


def load_model(use_4bit: bool, max_tokens: int):
    kwargs = {"device_map": "auto"}
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    else:
        kwargs["torch_dtype"] = torch.bfloat16

    model = Qwen2VLForConditionalGeneration.from_pretrained(MODEL_ID, **kwargs)
    min_pixels = 256 * 28 * 28
    max_pixels = max_tokens * 28 * 28  # càng nhỏ càng ít tốn VRAM
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=min_pixels, max_pixels=max_pixels
    )
    return model, processor, min_pixels, max_pixels


@torch.no_grad()
def generate(model, processor, messages, max_new_tokens=128) -> str:
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    ).to(model.device)

    out_ids = model.generate(**inputs, max_new_tokens=max_new_tokens)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def next_free_path(path: str) -> str:
    """result.png -> nếu đã có thì result2.png -> result3.png -> ...
    Dùng O_EXCL để giữ chỗ tên file, nên chạy nhiều lệnh song song cũng không đè nhau."""
    stem, ext = os.path.splitext(path)
    candidate, i = path, 1
    while True:
        try:
            fd = os.open(candidate, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.close(fd)
            return candidate
        except FileExistsError:
            i += 1
            candidate = f"{stem}{i}{ext}"


def draw_point(image: Image.Image, point, out_path: str, radius=10):
    img = image.copy()
    x, y = point[0] * img.width, point[1] * img.height
    ImageDraw.Draw(img).ellipse(
        (x - radius, y - radius, x + radius, y + radius), fill="red"
    )
    out_path = next_free_path(out_path)
    img.save(out_path)
    print(f"Đã lưu ảnh có điểm click: {out_path}")


def safe_parse(s: str):
    s = s.strip().rstrip(",")
    try:
        return ast.literal_eval(s)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ground", "nav"])
    ap.add_argument("--image", required=True, help="đường dẫn ảnh, hoặc 'screen' để chụp màn hình")
    ap.add_argument("--query", help="(ground) mô tả phần tử cần tìm")
    ap.add_argument("--task", help="(nav) nhiệm vụ cần làm")
    ap.add_argument("--4bit", dest="use_4bit", action="store_true", help="nạp model 4-bit để tiết kiệm VRAM")
    ap.add_argument("--max-tokens", type=int, default=1344, help="số visual token tối đa (giảm nếu OOM, vd 768)")
    ap.add_argument("--out", default="result.png")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("Cảnh báo: không thấy CUDA, sẽ chạy rất chậm trên CPU.")

    image = load_image(args.image)
    model, processor, min_px, max_px = load_model(args.use_4bit, args.max_tokens)

    if args.mode == "ground":
        assert args.query, "Cần --query cho chế độ ground"
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": GROUND_SYSTEM},
                {"type": "image", "image": image, "min_pixels": min_px, "max_pixels": max_px},
                {"type": "text", "text": args.query},
            ],
        }]
    else:
        assert args.task, "Cần --task cho chế độ nav"
        system = NAV_SYSTEM.format(_APP="web", _ACTION_SPACE=WEB_ACTIONS) + NAV_FORMAT
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": system},
                {"type": "text", "text": f"Task: {args.task}"},
                {"type": "image", "image": image, "min_pixels": min_px, "max_pixels": max_px},
            ],
        }]

    t0 = time.time()
    output = generate(model, processor, messages)
    dt = time.time() - t0
    print(f"Output thô ({dt:.1f}s): {output}")

    parsed = safe_parse(output)
    point = None
    if args.mode == "ground" and isinstance(parsed, (list, tuple)) and len(parsed) == 2:
        point = parsed
    elif args.mode == "nav" and isinstance(parsed, dict):
        pos = parsed.get("position")
        if isinstance(pos, (list, tuple)) and len(pos) == 2 and not isinstance(pos[0], (list, tuple)):
            point = pos

    if point:
        print(f"Toạ độ tương đối: {point}  ->  pixel: "
              f"({point[0] * image.width:.0f}, {point[1] * image.height:.0f})")
        draw_point(image, point, args.out)

    if torch.cuda.is_available():
        print(f"VRAM đỉnh: {torch.cuda.max_memory_allocated() / 1024**3:.2f} GB")


if __name__ == "__main__":
    main()