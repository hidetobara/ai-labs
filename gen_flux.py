"""
FLUX で入力フォルダの画像をプロンプトに従って編集する。

  --arch flux3 (既定): FLUX.3 Image Klein (diffusers ModularPipeline)
  --arch flux2       : FLUX.2 klein (Flux2KleinPipeline)

使用例は末尾を参照。
"""
import argparse
import os
import re
import sys
from pathlib import Path

import torch
from diffusers.utils import load_image

DEFAULT_MODELS = {
    # 蒸留版: 16 steps / guidance なし。生成・編集向け
    "flux3": "black-forest-labs/flux-3-image-klein",
    "flux2": "black-forest-labs/FLUX.2-klein-base-4B",
}
FLUX3_BASE_MODEL = "black-forest-labs/flux-3-image-klein-base"  # 50 steps / guidance 3.5。LoRA 学習向け

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp'}

DEFAULT_SIZE = 1024  # 出力画像の縦横 (px)


# ---------------------------------------------------------------------------
# モデル読み込み
# ---------------------------------------------------------------------------

def load_flux3(model, device, no_pup=False, offload=True, guidance=None):
    from diffusers import ComponentsManager, ModularPipeline

    # VRAM 48GB では prompt upsampler (9B) + text encoder + transformer が同時に載らないため、
    # 既定で ComponentsManager の自動 CPU オフロードを使う (必要な時だけ GPU に載せ替える)。
    components = None
    if offload:
        components = ComponentsManager()
        components.enable_auto_cpu_offload(device=device)

    if no_pup:
        # prompt upsampler を外す。プロンプトが既に詳細なキャプションの場合だけ推奨。
        blocks = ModularPipeline.from_pretrained(model).blocks
        blocks.sub_blocks.pop("prompt_upsampler")
        pipe = blocks.init_pipeline(model, components_manager=components)
    else:
        pipe = ModularPipeline.from_pretrained(model, components_manager=components)

    pipe.load_components(dtype={"vae": torch.float32, "default": torch.bfloat16})
    if not offload:
        pipe.to(device)

    if guidance is not None:
        # guidance はベースモデル (klein-base) のみ有効。蒸留版は guidance を使わない。
        if getattr(pipe, "guider", None) is None:
            print(f"WARN: this model has no guider; --guidance {guidance} is ignored")
        else:
            from diffusers import ClassifierFreeGuidance
            pipe.update_components(guider=ClassifierFreeGuidance(guidance_scale=guidance))
    return pipe


def load_flux2(model, device):
    from diffusers import Flux2KleinPipeline

    pipe = Flux2KleinPipeline.from_pretrained(model, torch_dtype=torch.bfloat16)
    pipe.enable_model_cpu_offload(device=device)  # save some VRAM by offloading the model to CPU
    return pipe


def apply_loras(pipe, loras):
    """--loras path[:weight] ... を読み込んで fuse する。"""
    table = {}
    for lora in loras:
        cells = lora.split(":")
        path = cells[0]
        name = os.path.splitext(os.path.basename(path))[0]
        weight = 1.0
        if len(cells) > 1:
            try:
                weight = float(cells[1])
            except ValueError:
                print("WARN=", cells)
        if os.path.isfile(path):
            pipe.load_lora_weights(path, adapter_name=name, prefix=None)
            table[name] = weight
        else:
            print(f"WARN: LoRA not found: {path}")
    if table:
        pipe.set_adapters(list(table.keys()), adapter_weights=list(table.values()))
        pipe.fuse_lora()


# ---------------------------------------------------------------------------
# 推論
# ---------------------------------------------------------------------------

def generate(pipe, arch, prompt, images, steps, guidance, seed, size=DEFAULT_SIZE):
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    if arch == "flux3":
        kwargs = dict(prompt=prompt, image=images, generator=generator, output="images",
                      height=size, width=size)
        if steps is not None:  # 未指定ならモデルの既定 (蒸留版 16 / base 50)
            kwargs["num_inference_steps"] = steps
        return pipe(**kwargs)[0]
    else:
        return pipe(
            prompt=prompt,
            image=images,
            height=size,
            width=size,
            num_inference_steps=steps if steps is not None else 15,
            guidance_scale=guidance if guidance is not None else 4,
            generator=generator,
        ).images[0]


def inference(pipe, arch, input_dir, output_dir, prompt, reference=None, start=0, limit=20,
              steps=None, guidance=None, seed=None, size=DEFAULT_SIZE):
    """
    入力画像に対してプロンプトを適用して画像を生成

    Args:
        pipe: FLUX パイプライン
        arch (str): "flux3" or "flux2"
        input_dir (str): 入力画像のディレクトリ
        output_dir (str): 出力画像のディレクトリ
        prompt (str): 生成プロンプト
        reference (str): 参照画像 (2枚目の画像として渡す)
        start (int): 開始インデックス
        limit (int): 処理する画像数の上限
        size (int): 出力画像の縦横 (px)。16 の倍数
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    input_path = Path(input_dir)
    image_files = sorted(f for f in input_path.iterdir()
                         if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)
    if not image_files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(image_files)} images")
    image_files = image_files[start: start + limit]

    ref_image = load_image(reference) if reference and os.path.isfile(reference) else None

    for idx, image_file in enumerate(image_files, 1):
        print(f"Processing {idx}/{len(image_files)}: {image_file.name}")
        try:
            images = [load_image(str(image_file))]
            if ref_image:
                images.append(ref_image)

            output_image = generate(pipe, arch, prompt, images, steps, guidance, seed, size)

            output_file_path = output_path / f"{image_file.stem}.{arch}.jpg"
            output_image.save(str(output_file_path))
            #print(f"Saved: {output_file_path}")
        except Exception as e:
            print(f"Error processing {image_file.name}: {e}")
            continue

    print("Processing complete!")


def image_size(value):
    size = int(value)
    if size <= 0 or size % 16 != 0:
        raise argparse.ArgumentTypeError(f"size must be a positive multiple of 16: {value}")
    return size


def expand_size_option(argv):
    """--s1280 のような短縮形を --size=1280 に展開する。"""
    return [re.sub(r"^--s(\d+)$", r"--size=\1", arg) for arg in argv]


def main():
    parser = argparse.ArgumentParser(description='Edit images with FLUX.3 Image Klein / FLUX.2 klein')
    parser.add_argument('--input', required=True, help='Input folder containing images')
    parser.add_argument('--output', required=True, help='Output folder for processed images')
    parser.add_argument('--prompt', required=True, help='Prompt (edit instruction)')
    parser.add_argument('--ref', help='Reference image (passed as image2)')
    parser.add_argument('--arch', choices=['flux3', 'flux2'], default='flux3', help='Model family (default: flux3)')
    parser.add_argument('--model', help='Model repo id or local path (default depends on --arch)')
    parser.add_argument('--base', action='store_true', help=f'flux3: use the base model ({FLUX3_BASE_MODEL})')
    parser.add_argument('--loras', nargs='*', help='LoRA files: path[:weight] ...')
    parser.add_argument('--steps', type=int, help='Inference steps (default: flux3 model default, flux2 15)')
    parser.add_argument('--guidance', type=float, help='Guidance scale (flux3 base only / flux2 default 4)')
    parser.add_argument('--seed', type=int, help='Random seed')
    parser.add_argument('--size', type=image_size, default=DEFAULT_SIZE,
                        help=f'Output width and height in px, multiple of 16. --s1280 is short for --size 1280 (default: {DEFAULT_SIZE})')
    parser.add_argument('--no_pup', action='store_true',
                        help='flux3: disable the prompt upsampler (only for prompts that are already full captions)')
    parser.add_argument('--no_offload', action='store_true', help='flux3: keep all components on GPU')
    parser.add_argument('--start', default=0, type=int, help='Start index (optional)')
    parser.add_argument('--limit', default=20, type=int, help='Limit number of images (optional)')
    args = parser.parse_args(expand_size_option(sys.argv[1:]))

    device = "cuda:0"
    model = args.model or (FLUX3_BASE_MODEL if args.arch == 'flux3' and args.base else DEFAULT_MODELS[args.arch])

    print(f"Loading model: {model}")
    if args.arch == 'flux3':
        pipe = load_flux3(model, device, no_pup=args.no_pup, offload=not args.no_offload, guidance=args.guidance)
    else:
        pipe = load_flux2(model, device)

    if args.loras:
        # FLUX.2 用の LoRA は FLUX.3 には使えない (アーキテクチャが異なる)
        apply_loras(pipe, args.loras)

    inference(pipe, args.arch, args.input, args.output, args.prompt, args.ref, args.start, args.limit,
              steps=args.steps, guidance=args.guidance, seed=args.seed, size=args.size)


if __name__ == "__main__":
    main()

# 使用例:
#
# FLUX.3 Image Klein (既定):
# python3 gen_flux.py --input /images/_transfer1280/_vrc26/game_scene/  --output /images/_transfer1280/_vrc26/cyberpunk_style/ --prompt "change image1 into oil painting style like Kandinsky art" --limit 3
# python3 gen_flux.py --input ./images/_crop/_s1002/ --ref ./images/_ref/style_spo_a.png --output ./output --prompt "change image1 into a realistic photo using Bokeh, she wears Japanese gym uniform in image2" --limit 3
# 出力サイズを 1280x1280 にする (未指定なら 1024x1024):
# python3 gen_flux.py --s1280 --input ./images/_crop/_s1002/ --output ./output --prompt "..." --limit 3
# FLUX.3 Image Klein base (50 steps, guidance 3.5):
# python3 gen_flux.py --base --input ./images/_crop/_s101x/ --output ./output/ --prompt "..." --limit 3
#
# FLUX.2 klein (従来):
# python3 gen_flux.py --arch flux2 --input ./images/_crop/_s101x/ --output ./output/ \
#     --loras ./models/flux2-klein-spo.safetensors --prompt "change image into a realistic photo, she wears v neck shirt and red shorts" --limit 3
