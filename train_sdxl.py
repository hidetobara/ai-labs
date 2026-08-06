import argparse
import os
import datetime
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from diffusers import StableDiffusionXLPipeline, StableDiffusionXLImg2ImgPipeline
from torchvision import transforms
from PIL import Image
from safetensors.torch import load_file, save_file

# 1e-5 だと高い？
LEARNING_RATE = 5e-6
DEVICE = "cuda:0"
DTYPE = torch.bfloat16
TOKEN = os.environ.get("HF_TOKEN", "")
NUM_STEPS = 20
# ノイズ無い状態
TIMESTEP_START = 0
# ノイズだらけの状態 最高1000
TIMESTEP_END = 1000
POSITIVE = "masterpiece, best quality, best composition, "
NEGATIVE = "low quality, bad anatomy, nsfw, many human, credit, sign, cap, lowres, text, error, missing fingers, cropped, worst quality, low quality, jpeg artifacts, signature, watermark, username, missing fingers"

# データセットの定義
class ImageFolderDataset(Dataset):
    def __init__(self, root_dirs, tokenizer, tokenizer_2, size=1024):
        self.image_paths = []
        self.prompts = []
        self.size = size

        for root_dir in root_dirs:
            for dirpath, _, filenames in os.walk(root_dir):
                for file in filenames:
                    if not file.lower().endswith(('png', 'jpg', 'jpeg')):
                        continue

                    cells = []
                    for cell in dirpath.split("/")[1:]:
                        if cell.startswith("__"):
                            cells = []
                            break
                        elif cell.startswith("_"):
                            continue
                        cells.append(cell.replace('_', ' '))
                    if len(cells) == 0:
                        continue

                    prompt = ", ".join(cells)
                    img_path = os.path.join(dirpath, file)
                    cap_path = Path(img_path).with_suffix(".cap")
                    if os.path.exists(cap_path):
                        with open(cap_path, 'r') as f:
                            for line in f:
                                prompt = line.strip()
                                if len(prompt) > 0 and not prompt.startswith("#"):
                                    print("prompt found=", prompt)
                                    break

                    self.image_paths.append(img_path)
                    self.prompts.append(prompt)
        print("length=", len(self.image_paths), "size=", size, "an example of paths=", dirpath)
        print("prompts=", set(self.prompts), flush=True)

        self.tokenizer = tokenizer
        self.tokenizer_2 = tokenizer_2
        self.transform = transforms.Compose([
            transforms.Resize(self.size),
            transforms.CenterCrop(self.size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert("RGB")
        image = self.transform(image).to(DTYPE)
        text = self.prompts[idx]
        return {"image": image, "text": text}

# トレーニングループ
def train(args):
    # モデルのロード（UNet のみ学習対象）
    model_id = "stabilityai/stable-diffusion-xl-base-1.0" if args.load_model is None else args.load_model
    kwargs = {}
    if TOKEN:
        kwargs["token"] = TOKEN
    pipeline = StableDiffusionXLPipeline.from_pretrained(model_id, torch_dtype=DTYPE, **kwargs).to(DEVICE)

    # VAE と 2つのテキストエンコーダを フリーズ
    for param in pipeline.vae.parameters():
        param.requires_grad = False
    for param in pipeline.text_encoder.parameters():
        param.requires_grad = False
    for param in pipeline.text_encoder_2.parameters():
        param.requires_grad = False

    unet = pipeline.unet.to(DEVICE)
    if args.unet:
        unet.load_state_dict(load_file(args.unet, device=DEVICE), strict=False)
    unet.train()

    # フォルダからデータセットをロード
    size = args.image_size if args.image_size else 1024
    dataset = ImageFolderDataset(args.images, pipeline.tokenizer, pipeline.tokenizer_2, size=size)
    dataloader = DataLoader(dataset, batch_size=args.batch, shuffle=True)

    # オプティマイザとスケジューラ
    optimizer = torch.optim.AdamW(unet.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

    start_time = time.time()
    for epoch in range(args.epoch):
        sum_loss = 0
        for batch in dataloader:
            images = batch["image"].to(DEVICE)
            prompts = batch["text"]

            timesteps = torch.randint(TIMESTEP_START, TIMESTEP_END, (images.shape[0],), device=DEVICE).long()

            latents = pipeline.vae.encode(images).latent_dist.sample()
            latents = latents * 0.13025
            noise = torch.randn_like(latents).to(DEVICE)

            # テキストエンコード（2つのテキストエンコーダを使用）
            with torch.no_grad():
                # 1つめのテキストエンコーダ
                text_inputs_1 = pipeline.tokenizer(
                    prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
                )
                prompt_embeds_1 = pipeline.text_encoder(text_inputs_1["input_ids"].to(DEVICE))
                prompt_embeds_1 = prompt_embeds_1.last_hidden_state

                # 2つめのテキストエンコーダ
                text_inputs_2 = pipeline.tokenizer_2(
                    prompts, padding="max_length", max_length=77, truncation=True, return_tensors="pt"
                )
                output_2 = pipeline.text_encoder_2(text_inputs_2["input_ids"].to(DEVICE))
                prompt_embeds_2 = output_2.last_hidden_state
                pooled_prompt_embeds = output_2.text_embeds

                # 2つのエンベッディングを結合
                prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)

            noisy_latents = pipeline.scheduler.add_noise(latents, noise, timesteps).to(DTYPE)

            # time_ids の作成（画像サイズ情報）
            batch_size = images.shape[0]
            time_ids = torch.tensor(
                [[size, size, 0, 0, size, size] for _ in range(batch_size)],
                dtype=prompt_embeds.dtype,
                device=DEVICE
            )

            noise_pred = unet(
                noisy_latents,
                timesteps,
                encoder_hidden_states=prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled_prompt_embeds, "time_ids": time_ids}
            )["sample"]

            loss = F.mse_loss(noise_pred, noise)
            sum_loss += loss.item()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        passed = (time.time() - start_time) / 60
        print(f"Epoch [{epoch}], Loss: {sum_loss:.2f}, LR: {scheduler.get_last_lr()[0]:.6f}, Passed: {passed:.1f} min", flush=True)
        scheduler.step()

    # 学習済み UNet を統合して SDXL モデルとして保存
    save_path = args.save_model
    pipeline.unet = unet.to(dtype=DTYPE)
    pipeline.save_pretrained(save_path)
    print(f"Full fine-tuned SDXL model saved at {save_path}")

def read_prompts(path) -> list:
    prompt_list = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if len(line) == 0 or line.startswith("#"):
                continue
            prompt_list.append(line)
    return prompt_list

def save_images(images: list, output: str):
    now = datetime.datetime.now()
    header = now.strftime("%y%m%d-%H%M%S")
    for i, image in enumerate(images):
        output_path = f"{output}_{header}_{i:02}.png"
        image.save(output_path)

def generate_image(args):
    if args.prompt:
        prompt_list = [args.prompt]
    elif args.prompt_file:
        prompt_list = read_prompts(args.prompt_file)
    else:
        raise Exception("No prompts !")
    negatives = [NEGATIVE for _ in range(args.batch)]
    size = args.image_size if args.image_size else 1024

    kwargs = {}
    if TOKEN:
        kwargs["token"] = TOKEN

    # モデルをロード
    if args.init_image:
        init_images = [Image.open(args.init_image).convert("RGB").resize((size, size)) for _ in range(args.batch)]
        pipeline = StableDiffusionXLImg2ImgPipeline.from_pretrained(args.load_model, torch_dtype=DTYPE, safety_checker=None, **kwargs).to(DEVICE)
        for prompt in prompt_list:
            with torch.autocast(DEVICE, dtype=DTYPE):
                prompts = [POSITIVE + prompt for _ in range(args.batch)]
                images = pipeline(prompts, negative_prompt=negatives, image=init_images, num_inference_steps=NUM_STEPS, guidance_scale=5.0, strength=0.8).images
                save_images(images, args.output)
    else:
        pipeline = StableDiffusionXLPipeline.from_pretrained(args.load_model, torch_dtype=DTYPE, safety_checker=None, **kwargs).to(DEVICE)
        for prompt in prompt_list:
            with torch.autocast(DEVICE, dtype=DTYPE):
                prompts = [POSITIVE + prompt for _ in range(args.batch)]
                images = pipeline(prompts, negative_prompt=negatives, height=size, width=size, num_inference_steps=NUM_STEPS, guidance_scale=7.0).images
                save_images(images, args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine Tuning SDXL")
    parser.add_argument('--image_size', default=1024, type=int, help="image size")
    parser.add_argument('--unet', default=None, help="load unet")
    parser.add_argument('--images', nargs='*', help="training images")
    parser.add_argument('--epoch', default=5, type=int, help="epoch")
    parser.add_argument('--batch', default=2, type=int, help="Batch")
    parser.add_argument('--save_model', default="./tuned/sdxl", help="save SDXL")
    parser.add_argument('--load_model', default=None)
    parser.add_argument('--init_image', default=None)
    parser.add_argument('--prompt', default=None)
    parser.add_argument('--prompt_file', default=None)
    parser.add_argument('--output', default="./output/sdxl", help="dump image path")
    args = parser.parse_args()

    if args.images:
        train(args)
    elif args.load_model and (args.prompt or args.prompt_file):
        generate_image(args)

# python3 train_sdxl.py --image_size 1024 --images images/ --epoch 20 > train.out &
# python3 train_sdxl.py --load_model ./tuned/sdxl/ --prompt_file ./data/test_prompts.txt --image_size 1024
# python3 train_sdxl.py --load_model ./tuned/sdxl/ --prompt "masterpiece, best quality, girl, anime style, lalafell"
# python3 train_sdxl.py --image_size 1024 --images images/_v2/ --epoch 15 --load_model ./tuned/sdxl/
