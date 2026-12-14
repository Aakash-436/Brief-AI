"""Central settings, Gemini model options, paths, and API key helpers for BriefAI."""

import os
from pathlib import Path

from google import genai
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CUSTOM_QA_DATASET_PATH = DATA_DIR / "custom_qa_dataset.json"
SAMPLE_IMAGES_DIR = DATA_DIR / "sample_images"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"

DEFAULT_GEMINI_MODEL = "gemini-3-flash-preview"
RECOMMENDED_GEMINI_MODELS: tuple[str, ...] = (
    "gemini-3-flash-preview",
    "gemini-3.8-flash",
    "gemini-3-pro-preview",
)
GEMINI_API_VERSION = "v1beta"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class ConfigError(RuntimeError):
    """Raised when required configuration (such as GEMINI_API_KEY) is missing."""


def resolve_api_key(explicit_key: str | None = None) -> str:
    """Return a non-empty Gemini API key from UI input or `GEMINI_API_KEY` env var."""
    key = (explicit_key or "").strip() or os.getenv("GEMINI_API_KEY", "").strip()
    if not key:
        raise ConfigError(
            "Missing Gemini API key. Add GEMINI_API_KEY to `.env` or paste it in the UI header."
        )
    return key


def create_genai_client(explicit_key: str | None = None) -> genai.Client:
    """Create a `google-genai` Client configured with `v1beta` so preview models work reliably."""
    api_key = resolve_api_key(explicit_key)
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(api_version=GEMINI_API_VERSION),
    )
