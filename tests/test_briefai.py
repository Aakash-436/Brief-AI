"""Unit tests for BriefAI (LoRA, Vision, AutoGen research pipeline, Function Calling, Gradio UI)."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from autogen_ext.models.replay import ReplayChatCompletionClient
from peft import get_peft_model
import pytest
from transformers import GPT2Config, GPT2LMHeadModel

import app as briefai_app
from src.config import CUSTOM_QA_DATASET_PATH, ConfigError, resolve_api_key
from src.function_calling import (
    get_current_weather,
    get_github_repo_info,
    run_gemini_function_calling,
    search_wikipedia,
)
from src.lora_finetuner import (
    build_lora_config,
    count_trainable_parameters,
    format_qa_prompt,
    load_qa_dataset,
)
from src.research_agents import run_research_sync
from src.vision_captioner import caption_with_gemini, ensure_sample_images


def test_qa_dataset_and_lora_peft_wrapping() -> None:
    examples = load_qa_dataset(CUSTOM_QA_DATASET_PATH)
    assert len(examples) >= 40
    assert "Question:" in format_qa_prompt(examples[0].question, examples[0].answer)

    tiny_cfg = GPT2Config(n_layer=2, n_head=2, n_embd=32, vocab_size=128)
    tiny_model = GPT2LMHeadModel(tiny_cfg)
    peft_model = get_peft_model(tiny_model, build_lora_config(r=4, lora_alpha=8))

    trainable, total, pct = count_trainable_parameters(peft_model)
    assert trainable > 0
    assert trainable < total
    assert 0.0 < pct < 25.0


def test_sample_images_and_mocked_gemini_vision(tmp_path: Path) -> None:
    paths = ensure_sample_images(tmp_path / "sample_images")
    assert len(paths) == 3
    for p in paths:
        assert p.exists() and p.stat().st_size > 500

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "short_caption": "Architecture flowchart of a four-stage RAG pipeline.",
                "detailed_description": "Four connected boxes show Documents, Embeddings, Retrieval, and Gemini.",
                "alt_text": "Four-step RAG pipeline diagram on a dark blue canvas.",
                "visual_tags": ["rag", "architecture", "flowchart", "gemini"],
            }
        )
    )

    res = caption_with_gemini(paths[0], client=fake_client)
    assert "RAG" in res.short_caption
    assert len(res.visual_tags) == 4


def test_external_rest_apis_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_get(url: str, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if "geocoding-api.open-meteo.com" in url:
            resp.json.return_value = {
                "results": [{"name": "Tokyo", "country": "Japan", "latitude": 35.68, "longitude": 139.76}]
            }
        elif "api.open-meteo.com" in url:
            resp.json.return_value = {
                "current": {
                    "temperature_2m": 18.5,
                    "relative_humidity_2m": 60,
                    "wind_speed_10m": 12.0,
                    "weather_code": 1,
                }
            }
        elif "wikipedia.org" in url:
            resp.json.return_value = {
                "title": "Low-rank adaptation",
                "description": "Parameter-efficient fine-tuning method",
                "extract": "LoRA freezes base weights and trains low-rank matrices.",
                "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/LoRA"}},
            }
        elif "api.github.com" in url:
            resp.json.return_value = {
                "full_name": "huggingface/peft",
                "description": "Parameter-Efficient Fine-Tuning",
                "stargazers_count": 19000,
                "forks_count": 2100,
                "open_issues_count": 120,
                "language": "Python",
                "html_url": "https://github.com/huggingface/peft",
            }
        return resp

    monkeypatch.setattr("src.function_calling.requests.get", fake_get)

    weather = get_current_weather("Tokyo")
    assert weather["city"] == "Tokyo"
    assert weather["temperature_c"] == 18.5

    wiki = search_wikipedia("Low-rank adaptation")
    assert wiki["title"] == "Low-rank adaptation"

    repo = get_github_repo_info("huggingface", "peft")
    assert repo["stars"] == 19000


def test_gemini_native_function_calling_loop_with_trace() -> None:
    call_response = SimpleNamespace(
        function_calls=[SimpleNamespace(name="get_github_repo_info", args={"owner": "huggingface", "repo": "peft"})],
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model", parts=[]))],
        text="",
    )
    final_response = SimpleNamespace(
        function_calls=[],
        candidates=[],
        text="The huggingface/peft repository has 19,000 stars and uses Python.",
    )

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [call_response, final_response]

    result = run_gemini_function_calling(
        "Check huggingface/peft stats",
        client=fake_client,
        tool_registry={
            "get_github_repo_info": lambda owner, repo: {"full_name": f"{owner}/{repo}", "stars": 19000}
        },
    )
    assert "19,000" in result.answer
    assert len(result.traces) == 1
    assert result.traces[0].function_name == "get_github_repo_info"
    assert result.traces[0].api_response["stars"] == 19000


def test_three_agent_autogen_pipeline_with_replay_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("src.research_agents.OUTPUTS_DIR", tmp_path)
    replay_client = ReplayChatCompletionClient(
        chat_completions=[
            "Researcher Notes:\n- LoRA adapts frozen weights via low-rank matrices (https://example.com/lora).",
            "Summarizer Synthesis:\n- Core Theme: Memory efficiency.\n- Reference: https://example.com/lora",
            "# LoRA Research Brief\n\n## Executive Summary\nLoRA cuts VRAM usage.\n\n## References\n- https://example.com/lora",
        ],
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": False,
            "family": "unknown",
            "structured_output": False,
        },
    )

    res = run_research_sync(
        "LoRA fine-tuning",
        model_client=replay_client,
        search_fn=lambda q: f"[1] Mock result for {q}",
        save_to_disk=True,
    )
    assert "Researcher Notes" in res.researcher_notes
    assert "Summarizer Synthesis" in res.summarizer_notes
    assert "# LoRA Research Brief" in res.final_report
    assert res.report_path is not None and res.report_path.exists()


def test_gradio_ui_builds_and_api_key_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    demo = briefai_app.build_demo()
    assert demo.title == "BriefAI — Multi-Agent Research Assistant & Fine-Tuning Studio"

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        resolve_api_key("")
    assert resolve_api_key("my-key") == "my-key"
