"""Multimodal VLM image captioning (Gemini Vision primary + lazy-loaded BLIP optional)."""

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from google.genai import types
from PIL import Image, ImageDraw

from src.config import DEFAULT_GEMINI_MODEL, SAMPLE_IMAGES_DIR, create_genai_client

_BLIP_CACHE: dict[str, Any] = {}


@dataclass(frozen=True)
class VisionCaptionResult:
    """Structured image captioning output returned to the UI or CLI."""

    backend: str
    short_caption: str
    detailed_description: str
    alt_text: str
    visual_tags: tuple[str, ...]


def ensure_sample_images(output_dir: Path = SAMPLE_IMAGES_DIR) -> list[Path]:
    """Generate 3 lightweight, visually distinct PNG sample images using Pillow."""
    output_dir.mkdir(parents=True, exist_ok=True)
    specs = (
        ("rag_pipeline_diagram.png", _draw_rag_diagram),
        ("lora_training_chart.png", _draw_lora_chart),
        ("neural_workspace_scene.png", _draw_workspace_scene),
    )
    paths: list[Path] = []
    for filename, painter in specs:
        target = output_dir / filename
        if not target.exists() or target.stat().st_size == 0:
            img = Image.new("RGB", (760, 420), color=(11, 17, 34))
            painter(ImageDraw.Draw(img))
            img.save(target, format="PNG")
        paths.append(target)
    return paths


def _draw_rag_diagram(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle([24, 24, 736, 396], outline=(59, 130, 246), width=3)
    draw.text((48, 42), "BriefAI & CiteAI RAG Architecture Flow", fill=(191, 219, 254))
    boxes = [
        (48, 145, 195, 255, (30, 64, 175), "1. Documents\n(PDF / Web)"),
        (225, 145, 372, 255, (109, 40, 217), "2. Embeddings\n& Vector DB"),
        (402, 145, 549, 255, (15, 118, 110), "3. Top-K\nRetrieval"),
        (579, 145, 712, 255, (29, 78, 216), "4. Gemini\nCited Brief"),
    ]
    for x1, y1, x2, y2, fill, label in boxes:
        draw.rounded_rectangle([x1, y1, x2, y2], radius=14, fill=fill, outline=(147, 197, 253), width=2)
        draw.text((x1 + 16, y1 + 36), label, fill=(248, 250, 252))
    for ax in (197, 374, 551):
        draw.line([(ax, 200), (ax + 26, 200)], fill=(125, 211, 252), width=4)


def _draw_lora_chart(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle([24, 24, 736, 396], outline=(139, 92, 246), width=3)
    draw.text((48, 42), "LoRA Fine-Tuning Training Loss Curve (GPT-2 + PEFT)", fill=(221, 214, 254))
    # Axes
    draw.line([(90, 95), (90, 340), (690, 340)], fill=(148, 163, 184), width=3)
    draw.text((42, 100), "3.5", fill=(148, 163, 184))
    draw.text((42, 215), "2.0", fill=(148, 163, 184))
    draw.text((42, 325), "0.8", fill=(148, 163, 184))
    draw.text((340, 355), "Training Steps (0 -> 24)", fill=(148, 163, 184))
    points = [(110, 115), (210, 155), (320, 205), (440, 248), (560, 285), (670, 305)]
    draw.line(points, fill=(56, 189, 248), width=5)
    for px, py in points:
        draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(167, 139, 250))


def _draw_workspace_scene(draw: ImageDraw.ImageDraw) -> None:
    # Sky / ambient backdrop shapes
    draw.ellipse([520, 45, 670, 195], fill=(245, 158, 11))
    draw.rectangle([0, 290, 760, 420], fill=(30, 41, 59))
    # Monitor & stand
    draw.rounded_rectangle([170, 80, 470, 265], radius=16, fill=(15, 23, 42), outline=(96, 165, 250), width=4)
    draw.rectangle([295, 265, 345, 300], fill=(100, 116, 139))
    draw.rectangle([245, 300, 395, 316], fill=(148, 163, 184))
    draw.text((210, 130), "BriefAI Studio\nMulti-Agent + VLM", fill=(186, 230, 253))
    # Coffee mug on desk
    draw.rounded_rectangle([540, 245, 610, 315], radius=10, fill=(239, 68, 68), outline=(254, 202, 202), width=2)
    draw.arc([600, 258, 632, 298], start=270, end=90, fill=(254, 202, 202), width=4)


def _load_pil_image(image_input: Path | str | Image.Image) -> Image.Image:
    if isinstance(image_input, Image.Image):
        return image_input.convert("RGB")
    return Image.open(image_input).convert("RGB")


def _parse_json_caption(raw_text: str) -> dict[str, Any]:
    stripped = raw_text.strip()
    match = re.match(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)\n```$", stripped, flags=re.DOTALL)
    candidate = match.group(1).strip() if match else stripped
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {
        "short_caption": stripped.splitlines()[0][:140] if stripped else "No caption returned.",
        "detailed_description": stripped,
        "alt_text": stripped[:140],
        "visual_tags": [],
    }


def caption_with_gemini(
    image_input: Path | str | Image.Image,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    custom_focus: str = "",
    client: Any | None = None,
) -> VisionCaptionResult:
    """Caption an image using Gemini Vision (`google-genai`) and return structured fields."""
    image = _load_pil_image(image_input)
    genai_client = client or create_genai_client(api_key)
    chosen_model = model.strip() or DEFAULT_GEMINI_MODEL

    focus_line = f"Extra user focus: {custom_focus.strip()}\n" if custom_focus.strip() else ""
    prompt = (
        "Analyze this image accurately and return ONLY valid JSON with keys:\n"
        "- `short_caption`: 1 concise sentence.\n"
        "- `detailed_description`: 2-4 sentences covering visible subjects, text, colors, and layout.\n"
        "- `alt_text`: clean accessibility alt-text without 'image of'.\n"
        "- `visual_tags`: array of 4-7 lowercase keyword tags.\n"
        f"{focus_line}"
        "Only describe what is actually visible."
    )

    response = genai_client.models.generate_content(
        model=chosen_model,
        contents=[prompt, image],
        config=types.GenerateContentConfig(
            temperature=0.2,
            response_mime_type="application/json",
        ),
    )
    parsed = _parse_json_caption(getattr(response, "text", "") or "")
    tags = parsed.get("visual_tags") or []
    return VisionCaptionResult(
        backend=f"Gemini Vision ({chosen_model})",
        short_caption=str(parsed.get("short_caption") or "").strip(),
        detailed_description=str(parsed.get("detailed_description") or "").strip(),
        alt_text=str(parsed.get("alt_text") or "").strip(),
        visual_tags=tuple(str(t).strip() for t in tags if str(t).strip()),
    )


def caption_with_blip(
    image_input: Path | str | Image.Image,
    *,
    model_id: str = "Salesforce/blip-image-captioning-base",
) -> VisionCaptionResult:
    """Lazy-load Hugging Face BLIP locally when the user selects Local VLM mode."""
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    image = _load_pil_image(image_input)
    if model_id not in _BLIP_CACHE:
        processor = BlipProcessor.from_pretrained(model_id)
        model = BlipForConditionalGeneration.from_pretrained(model_id)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        _BLIP_CACHE[model_id] = (processor, model, device)

    processor, model, device = _BLIP_CACHE[model_id]
    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=45)
    caption = processor.decode(output_ids[0], skip_special_tokens=True).strip()

    return VisionCaptionResult(
        backend=f"Local BLIP ({model_id} on {device})",
        short_caption=caption,
        detailed_description=f"Local BLIP caption: {caption}",
        alt_text=caption,
        visual_tags=("local-vlm", "blip", "image-captioning"),
    )
