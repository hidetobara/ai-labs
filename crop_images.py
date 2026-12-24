import argparse
import hashlib
from pathlib import Path
from PIL import Image

def crop_and_save_images(input_folder: str, output_folder: str, size: int, use_hash: bool = False):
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
                    
                    cropped_img = img.crop((left, top, right, bottom)).resize((size, size))
                    
                    output_name = img_path.name
                    if use_hash:
                        digest = hashlib.md5(str(img_path).encode("utf-8")).hexdigest()
                        output_name = digest[:16] + img_path.suffix
                    output_file = output_path / output_name
                    cropped_img.save(output_file)
                    print(f"Processed: {img_path.name} -> {output_name}")
            except Exception as e:
                print(f"Error processing {img_path.name}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop images")
    parser.add_argument('--size', default=1024, type=int, help="Size")
    parser.add_argument('--inputs', nargs='*', help="input path")
    parser.add_argument('--output', default="images/tmp/", help="output path")
    parser.add_argument('--hash', action='store_true', help="Save as the first 16 chars of the MD5 of the input path")
    args = parser.parse_args()

    if args.inputs:
        for i in args.inputs:
            crop_and_save_images(i, args.output, args.size, args.hash)
