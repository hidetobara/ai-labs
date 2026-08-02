import torch
from diffusers import Flux2Pipeline, AutoModel
from diffusers import Flux2KleinPipeline
from transformers import Mistral3ForConditionalGeneration
from diffusers.utils import load_image
import argparse
from pathlib import Path
from PIL import Image
import os
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from tqdm import tqdm


def inference(pipe, input_dir, output_dir, prompt, reference=None, start=0, limit=20):
    """
    推論モード：入力画像に対してプロンプトを適用して画像を生成

    Args:
        pipe: FLUX2パイプライン
        input_dir (str): 入力画像のディレクトリ
        output_dir (str): 出力画像のディレクトリ
        prompt (str): 生成プロンプト
        reference (str): 参照画像
        start (int): 開始インデックス
        limit (int): 処理する画像数の上限
    """
    pipe.enable_model_cpu_offload()  # save some VRAM by offloading the model to CPU

    # Create output directory if it doesn't exist
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Supported image extensions
    image_extensions = {'.jpg', '.jpeg', '.png', '.webp'}

    # Get all image files from input folder
    input_path = Path(input_dir)
    image_files = [f for f in input_path.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions]

    if not image_files:
        print(f"No image files found in {input_dir}")
        return

    print(f"Found {len(image_files)} images to process")
    if len(image_files) >= limit:
        image_files = image_files[start: start+limit]

    ref_image = load_image(reference) if reference and os.path.isfile(reference) else None

    # Process each image
    for idx, image_file in enumerate(image_files, 1):
        print(f"Processing {idx}/{len(image_files)}: {image_file.name}")

        try:
            # Load input image
            images = []
            images.append(load_image(str(image_file)))
            if ref_image:
                images.append(ref_image)

            # Generate output image
            output_image = pipe(
                prompt=prompt,
                image=images,
                num_inference_steps=15,
                guidance_scale=4,
            ).images[0]

            # Save with original filename (keeping extension)
            output_filename = f"{image_file.stem}.flux2.jpg"
            output_file_path = output_path / output_filename
            output_image.save(str(output_file_path))
            print(f"Saved: {output_file_path}")

        except Exception as e:
            print(f"Error processing {image_file.name}: {e}")
            continue

    print("Processing complete!")

def main():
    parser = argparse.ArgumentParser(description='Process images with FLUX.2-dev or fine-tune the model')
    parser.add_argument('--input', help='Input folder containing images for inference')
    parser.add_argument('--output', help='Output folder for processed images')
    parser.add_argument('--prompt', help='Prompt for image generation (inference mode)')
    parser.add_argument('--ref', help='Reference image')
    parser.add_argument('--model', help='Model path')
    parser.add_argument('--loras', nargs='*', help='using some loras')
    parser.add_argument('--start', default=0, type=int, help='Start index (optional)')
    parser.add_argument('--limit', default=20, type=int, help='Limit number of images (optional)')
        
    args = parser.parse_args()

    device = "cuda:0"
    torch_dtype = torch.bfloat16

    # Load model from specified path or download from repo
    print("Loading model...")
    if args.model:
        pipe = Flux2KleinPipeline.from_pretrained(args.model, torch_dtype=torch_dtype)
    else:
        pipe = Flux2KleinPipeline.from_pretrained("black-forest-labs/FLUX.2-klein-base-4B", torch_dtype=torch_dtype)
    if args.loras:
        table = {}
        for lora in args.loras:
            cells = lora.split(":")
            path = cells[0]
            name = os.path.splitext(os.path.basename(path))[0]
            weight = 1.0
            if len(cells) > 1:
                try:
                    weight = float(cells[1])
                except:
                    print("WARN=", cells)
            if os.path.isfile(path):
                pipe.load_lora_weights(path, adapter_name=name, prefix=None)
                table[name] = weight
        names = []
        values = []
        for k, v in table.items():
            names.append(k)
            values.append(v)
        pipe.set_adapters(names, adapter_weights=values)
        pipe.fuse_lora()

    pipe.to(device)

    # 推論モード
    if not args.input or not args.output or not args.prompt:
        print("Error: --input, --output, and --prompt are required for inference mode")
        return

    inference(pipe, args.input, args.output, args.prompt, args.ref, args.start, args.limit)

if __name__ == "__main__":
    main()

# 使用例:
#
# 推論:
# python3 flux2.py --input ./images/_crop/_s1002/ --ref ./images/_ref/style_spo_a.png --output ./output --prompt "change image1 into a realistic photo using Bokeh, she wears Japanese gym uniform in image2" --limit 3
# python3 flux2.py --input /pictures27/_raw/schol100x/ --ref /pictures27/_ref/style_spo_f.png --output ./output/100x_f/ --prompt "change image1 into a realistic photo, she wears Japanese gym uniform in image2" --limit 300
# python3 flux2.py --input ./images/_crop/_s101x/ --output ./output/ --loras ./models/flux2-klein-spo.safetensors --prompt "change image into a realistic photo, she wears v neck shirt and red shorts" --limit 3
