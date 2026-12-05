"""
Gemma 4 (google/gemma-4-E4B-it) で画像の概要を英語で抽出し、画像と同名の .txt に保存する。

出力形式 (1行, カンマ区切り):
    <style>, <one-sentence description>
    例: anime style, A girl with long silver hair stands on a beach at sunset.

使い方:
    python3 abstract_images.py ./images/target/
    python3 abstract_images.py ./images/target/ -r            # 再帰的に処理
    python3 abstract_images.py ./images/target/ -r --overwrite # 既存の .txt も作り直す
"""
import argparse
import json
import re
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForMultimodalLM, AutoProcessor

MODEL_ID = "google/gemma-4-E4B-it"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

PROMPT = """Analyze this image and answer in English.
Return ONLY a JSON object with exactly these two keys:
{"style": "...", "description": "..."}

- "style": the visual style / rendering of the image in 2-4 words,
  e.g. "cinematic style", "anime style", "painting style", "watercolor style",
  "oil painting style", "photorealistic style", "3d render style", "sketch style", "pixel art style".
  Do not use commas.
- "description": exactly ONE sentence describing the content of the image
  (main subject, what it is doing, and the setting). Do not use commas."""


def find_images(target: Path, recursive: bool):
    pattern = "**/*" if recursive else "*"
    return sorted(p for p in target.glob(pattern) if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def parse_response(text: str):
    """モデルの出力から (style, description) を取り出す。JSON で取れなければフォールバック。"""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            style = str(data.get("style", "")).strip()
            desc = str(data.get("description", "")).strip()
            if style and desc:
                return style, desc
        except json.JSONDecodeError:
            pass
    # フォールバック: "style, description" 形式で返ってきた場合
    line = text.strip().splitlines()[0] if text.strip() else ""
    if "," in line:
        style, desc = line.split(",", 1)
        return style.strip(), desc.strip()
    return "unknown style", line.strip()


def clean(text: str) -> str:
    """1行に収め、カンマ区切りが崩れないようにする。"""
    text = " ".join(text.split())
    return text.replace(",", "").strip().strip('"')


class Abstractor:
    def __init__(self, model_id: str, max_new_tokens: int):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            # Hub の外部カーネル (kernels-community/*) は読み込まない。
            # 有効だと信頼確認で失敗したり、リモートのコードを実行することになるため。
            use_kernels=False,
        )
        self.model.eval()
        self.max_new_tokens = max_new_tokens

    @torch.inference_mode()
    def __call__(self, image: Image.Image):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": PROMPT},
                ],
            }
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[-1]
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.processor.decode(output[0][input_len:], skip_special_tokens=True)
        style, desc = parse_response(text)
        return clean(style), clean(desc), text


def main():
    parser = argparse.ArgumentParser(description="Extract image abstracts (style, description) with Gemma 4")
    parser.add_argument("target", type=str, help="対象フォルダ")
    parser.add_argument("-r", "--recursive", action="store_true", help="サブフォルダも再帰的に処理")
    parser.add_argument("--overwrite", action="store_true", help="既存の .txt を上書きする")
    parser.add_argument("--model", type=str, default=MODEL_ID, help="モデル ID またはローカルパス")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    args = parser.parse_args()

    target = Path(args.target)
    if not target.is_dir():
        parser.error(f"not a directory: {target}")

    images = find_images(target, args.recursive)
    if not args.overwrite:
        images = [p for p in images if not p.with_suffix(".txt").exists()]
    print(f"{len(images)} images to process")
    if not images:
        return

    abstractor = Abstractor(args.model, args.max_new_tokens)

    for i, path in enumerate(images, 1):
        try:
            image = Image.open(path).convert("RGB")
        except Exception as e:
            print(f"[{i}/{len(images)}] SKIP {path}: {e}")
            continue
        style, desc, raw = abstractor(image)
        if not desc:
            print(f"[{i}/{len(images)}] FAILED {path}: {raw!r}")
            continue
        line = f"{style}, {desc}"
        path.with_suffix(".txt").write_text(line + "\n", encoding="utf-8")
        print(f"[{i}/{len(images)}] {path} -> {line}")


if __name__ == "__main__":
    main()
