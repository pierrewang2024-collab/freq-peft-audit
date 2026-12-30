#!/usr/bin/env python3
"""Post-process a PNG/JPG produced by an image-generation model into a PDF for the paper.

Usage: python3 scripts/figs/postprocess_fig1.py --input <generated.png>
      [--output paper/figs/fig1_method_overview.pdf]
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="PNG/JPG produced by the image-generation model")
    p.add_argument("--output", default=str(ROOT / "paper" / "figs" / "fig1_method_overview.pdf"))
    p.add_argument("--crop_white", action="store_true", default=True)
    args = p.parse_args()

    try:
        from PIL import Image, ImageOps
    except ImportError:
        print("[err] pip install Pillow")
        return

    img = Image.open(args.input)
    if img.mode != "RGB": img = img.convert("RGB")
    if args.crop_white:
        # Crop the border automatically (pixels > 240 count as white)
        bg = Image.new("RGB", img.size, (255, 255, 255))
        diff = ImageOps.invert(ImageOps.grayscale(Image.eval(img, lambda x: 255 - x)))
        bbox = ImageOps.invert(ImageOps.grayscale(img)).getbbox()
        if bbox: img = img.crop(bbox)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix.lower() == ".pdf":
        img.save(out, "PDF", resolution=300)
    else:
        img.save(out)
    print(f"[ok] {out}  size={img.size}")


if __name__ == "__main__":
    main()
