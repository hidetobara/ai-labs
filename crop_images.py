import argparse
import hashlib
from pathlib import Path
from PIL import Image

def to_rgb(img: Image.Image) -> Image.Image:
    """JPEG で保存できるよう RGB に変換する。透過部分は白で塗りつぶす。"""
    if img.mode in ("RGBA", "LA", "PA") or "transparency" in img.info:
        rgba = img.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return img.convert("RGB")


def crop_and_save_images(input_folder: str, output_folder: str, size: int, use_hash: bool = False, to_jpg: bool = False):
    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for img_path in input_path.glob("*.*"):
        if img_path.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    min_dim = min(width, height)
                    left = (width - min_dim) // 2
                    top = (height - min_dim) // 2
                    right = left + min_dim
                    bottom = top + min_dim
                    
                    convert = to_jpg and img_path.suffix.lower() not in ['.jpg', '.jpeg']
                    source = to_rgb(img) if convert else img
                    cropped_img = source.crop((left, top, right, bottom)).resize((size, size))
                    
                    suffix = ".jpg" if convert else img_path.suffix
                    output_name = img_path.stem + suffix
                    if use_hash:
                        digest = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()
                        output_name = digest[:16] + suffix
                    output_file = output_path / output_name
                    cropped_img.save(output_file, **({"quality": 95} if convert else {}))
                    print(f"Processed: {img_path.name} -> {output_name}")
            except Exception as e:
                print(f"Error processing {img_path.name}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop images")
    parser.add_argument('--size', default=1024, type=int, help="Size")
    parser.add_argument('--inputs', nargs='*', help="input path")
    parser.add_argument('--output', default="images/tmp/", help="output path")
    parser.add_argument('--hash', action='store_true', help="Save as the first 16 chars of the MD5 of the input path")
    parser.add_argument('--jpg', action='store_true', help="Convert non-JPEG images to JPEG (.jpg)")
    args = parser.parse_args()

    if args.inputs:
        for i in args.inputs:
            crop_and_save_images(i, args.output, args.size, args.hash, args.jpg)
