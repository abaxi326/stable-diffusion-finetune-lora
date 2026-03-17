"""
Dataset preparation helper.

Validates your dataset folder and optionally generates captions using
BLIP-2 (if you don't have captions yet).

Usage:
    # Validate existing dataset
    python prepare_dataset.py --dir ./dataset --validate

    # Auto-generate captions with BLIP-2 (requires transformers + GPU)
    python prepare_dataset.py --dir ./dataset --auto_caption
"""

import argparse
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def validate_dataset(dataset_dir: str):
    d = Path(dataset_dir)
    if not d.exists():
        print(f"ERROR: Directory '{dataset_dir}' does not exist.")
        return

    images = sorted([p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    print(f"\nDataset: {dataset_dir}")
    print(f"  Images found: {len(images)}")

    missing_captions = []
    for img in images:
        txt = img.with_suffix(".txt")
        if not txt.exists():
            missing_captions.append(img.name)

    if missing_captions:
        print(f"  Missing captions ({len(missing_captions)}):")
        for name in missing_captions[:10]:
            print(f"    {name}")
        if len(missing_captions) > 10:
            print(f"    ... and {len(missing_captions) - 10} more")
        print("\n  Hint: Run with --auto_caption to generate captions automatically,")
        print("  or create .txt files manually (one caption per file).")
    else:
        print(f"  All images have captions.")

    print(f"\n  Recommendation: 20-200 images is a good range for LoRA fine-tuning.")
    if len(images) < 10:
        print("  WARNING: Very few images. Consider adding more for better results.")


def auto_caption(dataset_dir: str):
    """Generate captions using BLIP-2."""
    print("Loading BLIP-2 captioning model...")
    try:
        import torch
        from PIL import Image
        from transformers import Blip2Processor, Blip2ForConditionalGeneration
    except ImportError:
        print("ERROR: Install transformers and Pillow: pip install transformers Pillow")
        return

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained(
        "Salesforce/blip2-opt-2.7b",
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    d = Path(dataset_dir)
    images = sorted([p for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])
    print(f"Generating captions for {len(images)} images...")

    for img_path in images:
        txt_path = img_path.with_suffix(".txt")
        if txt_path.exists():
            continue  # Skip if caption already exists

        img = Image.open(img_path).convert("RGB")
        inputs = processor(images=img, return_tensors="pt").to(device, torch.float16)
        generated_ids = model.generate(**inputs, max_new_tokens=50)
        caption = processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        txt_path.write_text(caption, encoding="utf-8")
        print(f"  {img_path.name}: {caption}")

    print("Done!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Dataset preparation")
    parser.add_argument("--dir", required=True, help="Dataset directory")
    parser.add_argument("--validate", action="store_true", help="Validate dataset structure")
    parser.add_argument("--auto_caption", action="store_true", help="Auto-generate captions with BLIP-2")
    args = parser.parse_args()

    if args.validate or not args.auto_caption:
        validate_dataset(args.dir)

    if args.auto_caption:
        auto_caption(args.dir)
