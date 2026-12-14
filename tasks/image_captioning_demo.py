"""Week 3 Task 2: Multimodal VLM Image Captioning Demo (Gemini Vision + optional BLIP)."""

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.vision_captioner import (  # noqa: E402
    caption_with_blip,
    caption_with_gemini,
    ensure_sample_images,
)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Vision-Language Model Image Captioning Demo")
    parser.add_argument("--image", default="", help="Optional path to a PNG/JPG image")
    parser.add_argument("--local-blip", action="store_true", help="Use local Salesforce/blip-image-captioning-base")
    args = parser.parse_args()

    sample_paths = ensure_sample_images()
    target_image = Path(args.image) if args.image else sample_paths[0]
    print(f"Sample images available: {[p.name for p in sample_paths]}")
    print(f"Target image: {target_image}\n")

    if args.local_blip:
        result = caption_with_blip(target_image)
    elif os.getenv("GEMINI_API_KEY", "").strip():
        result = caption_with_gemini(target_image)
    else:
        print("GEMINI_API_KEY not set and --local-blip not passed; skipping remote VLM call.")
        print("Pass GEMINI_API_KEY in `.env` or run with `--local-blip` to caption locally.")
        return

    print(f"Backend      : {result.backend}")
    print(f"Short Caption: {result.short_caption}")
    print(f"Description  : {result.detailed_description}")
    print(f"Alt-Text     : {result.alt_text}")
    print(f"Visual Tags  : {', '.join(result.visual_tags)}")


if __name__ == "__main__":
    main()
