"""BriefAI — Multi-Agent Research Assistant & Fine-Tuning Studio (Gradio Glassmorphism UI)."""

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import gradio as gr

from src.config import (
    CUSTOM_QA_DATASET_PATH,
    DEFAULT_GEMINI_MODEL,
    RECOMMENDED_GEMINI_MODELS,
    ConfigError,
)
from src.function_calling import run_gemini_function_calling
from src.lora_finetuner import load_qa_dataset, run_lora_finetune
from src.research_agents import run_research_sync
from src.vision_captioner import (
    caption_with_blip,
    caption_with_gemini,
    ensure_sample_images,
)

load_dotenv()

GLASS_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

body, .gradio-container {
    font-family: 'Inter', system-ui, -apple-system, sans-serif !important;
    background:
        radial-gradient(circle at 12% 16%, rgba(56, 189, 248, 0.18), transparent 36%),
        radial-gradient(circle at 86% 12%, rgba(139, 92, 246, 0.22), transparent 40%),
        radial-gradient(circle at 74% 84%, rgba(20, 184, 166, 0.14), transparent 38%),
        linear-gradient(135deg, #070b16 0%, #0d1326 52%, #0a1020 100%) !important;
    color: #e8eefc !important;
    min-height: 100vh;
}

.gradio-container {
    max-width: 1260px !important;
    margin: 0 auto !important;
    padding: 1.25rem 1.5rem 2.5rem 1.5rem !important;
}

.glass-hero {
    background: linear-gradient(135deg, rgba(255, 255, 255, 0.085), rgba(255, 255, 255, 0.03));
    backdrop-filter: blur(22px) saturate(150%);
    -webkit-backdrop-filter: blur(22px) saturate(150%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 20px;
    padding: 1.35rem 1.7rem;
    margin-bottom: 1rem;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.18);
}

.glass-badge {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #93c5fd;
    background: rgba(59, 130, 246, 0.16);
    border: 1px solid rgba(147, 197, 253, 0.35);
    padding: 0.25rem 0.72rem;
    border-radius: 999px;
    margin-bottom: 0.55rem;
}

.glass-hero h1 {
    margin: 0;
    font-size: 1.85rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    background: linear-gradient(90deg, #ffffff 0%, #bae6fd 55%, #c4b5fd 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.glass-hero p {
    margin: 0.4rem 0 0 0;
    color: rgba(226, 232, 240, 0.78);
    font-size: 0.93rem;
}

.glass-panel, .gr-box, .gr-panel, .gr-form, .accordion {
    background: rgba(255, 255, 255, 0.055) !important;
    backdrop-filter: blur(18px) saturate(140%) !important;
    -webkit-backdrop-filter: blur(18px) saturate(140%) !important;
    border: 1px solid rgba(255, 255, 255, 0.13) !important;
    border-radius: 16px !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.11) !important;
}

input, textarea, select {
    background: rgba(15, 23, 42, 0.62) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
}

label span, .prose, .prose * {
    color: #e2e8f0 !important;
}

button.primary {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.88), rgba(139, 92, 246, 0.88)) !important;
    border: 1px solid rgba(255, 255, 255, 0.28) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 6px 20px rgba(59, 130, 246, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.24) !important;
}

button.secondary {
    background: rgba(255, 255, 255, 0.08) !important;
    border: 1px solid rgba(255, 255, 255, 0.16) !important;
    border-radius: 12px !important;
    color: #e2e8f0 !important;
}

.tab-nav button {
    background: rgba(255, 255, 255, 0.04) !important;
    border-radius: 12px 12px 0 0 !important;
    color: rgba(226, 232, 240, 0.8) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
}

.tab-nav button.selected {
    background: rgba(255, 255, 255, 0.11) !important;
    color: #ffffff !important;
    border-bottom: 2px solid #60a5fa !important;
}
"""


def _handle_research(
    topic: str,
    audience: str,
    depth: str,
    api_key: str,
    model: str,
    temperature: float,
) -> tuple[str, str | None, str, str, str]:
    try:
        res = run_research_sync(
            topic,
            audience=audience,
            depth=depth,
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
        dl_path = str(res.report_path) if res.report_path and res.report_path.exists() else None
        return (
            res.final_report,
            dl_path,
            res.researcher_notes,
            res.summarizer_notes,
            res.final_report,
        )
    except (ConfigError, ValueError, Exception) as err:  # noqa: BLE001
        msg = f"**Error:** {err}"
        return msg, None, "", "", ""


def _handle_lora_train(
    base_model: str,
    r: int,
    lora_alpha: int,
    epochs: int,
    max_steps: int,
    custom_question: str,
) -> tuple[str, list[list[str]]]:
    try:
        questions = [
            "What is LoRA in LLM fine-tuning?",
            "What do the LoRA hyperparameters r and lora_alpha control?",
        ]
        if custom_question.strip():
            questions.append(custom_question.strip())

        res = run_lora_finetune(
            base_model_name=base_model,
            r=int(r),
            lora_alpha=int(lora_alpha),
            epochs=int(epochs),
            max_steps=int(max_steps),
            eval_questions=questions,
        )
        summary = (
            f"### LoRA Training Summary\n"
            f"- **Base Model:** `{res.base_model_name}`\n"
            f"- **Device:** `{res.device}`\n"
            f"- **Dataset Size:** `{res.dataset_size}` Q&A pairs\n"
            f"- **Trainable Parameters:** `{res.trainable_params:,}` / `{res.total_params:,}` "
            f"(`{res.trainable_percent}%`)\n"
            f"- **Loss Progression:** `{list(res.loss_history)}`\n"
            f"- **Checkpoint Saved:** `{res.checkpoint_dir}`"
        )
        rows = [[q, base_ans, lora_ans] for q, base_ans, lora_ans in res.comparisons]
        return summary, rows
    except Exception as err:  # noqa: BLE001
        return f"**LoRA Training Error:** {err}", []


def _handle_vision_caption(
    image_path: str | None,
    backend: str,
    custom_focus: str,
    api_key: str,
    model: str,
) -> tuple[str, str, str, str, str]:
    if not image_path:
        return "Please upload an image or click one of the 3 sample PNG buttons.", "", "", "", ""
    try:
        if backend.startswith("Local BLIP"):
            res = caption_with_blip(image_path)
        else:
            res = caption_with_gemini(
                image_path,
                api_key=api_key,
                model=model,
                custom_focus=custom_focus,
            )
        return (
            res.backend,
            res.short_caption,
            res.detailed_description,
            res.alt_text,
            ", ".join(res.visual_tags),
        )
    except (ConfigError, Exception) as err:  # noqa: BLE001
        return f"Error ({err})", "", "", "", ""


def _handle_function_calling(
    prompt: str,
    api_key: str,
    model: str,
) -> tuple[str, dict[str, Any]]:
    try:
        res = run_gemini_function_calling(prompt, api_key=api_key, model=model)
        trace_payload = {
            "prompt": res.prompt,
            "tool_calls_count": len(res.traces),
            "steps": [
                {
                    "step": t.step_index,
                    "function": t.function_name,
                    "arguments": t.arguments,
                    "api_response": t.api_response,
                }
                for t in res.traces
            ],
        }
        return res.answer, trace_payload
    except (ConfigError, ValueError, Exception) as err:  # noqa: BLE001
        return f"**Function Calling Error:** {err}", {"error": str(err)}


def build_demo() -> gr.Blocks:
    """Construct the 4-tab Gradio Frosted Glassmorphism UI."""
    sample_images = ensure_sample_images()
    qa_examples = load_qa_dataset(CUSTOM_QA_DATASET_PATH)
    qa_preview_rows = [[ex.question, ex.answer] for ex in qa_examples[:8]]

    with gr.Blocks(title="BriefAI — Multi-Agent Research Assistant & Fine-Tuning Studio") as demo:
        gr.HTML(
            """
            <div class="glass-hero">
                <span class="glass-badge">Week 3 Project • AutoGen + LoRA + Vision + Function Calling</span>
                <h1>BriefAI — Multi-Agent Research Assistant &amp; Fine-Tuning Studio</h1>
                <p>Frosted Glass Gradio UI • 3-Agent Web Research Team • GPT-2 PEFT LoRA Lab • Multimodal Vision Captioning • Native Gemini External APIs</p>
            </div>
            """
        )

        with gr.Row(elem_classes=["glass-panel"]):
            env_has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
            api_key_input = gr.Textbox(
                label="Gemini API Key",
                type="password",
                placeholder="Loaded from .env" if env_has_key else "Paste your Gemini API key (session only)",
                scale=2,
            )
            model_dropdown = gr.Dropdown(
                label="Gemini Model",
                choices=list(RECOMMENDED_GEMINI_MODELS),
                value=DEFAULT_GEMINI_MODEL,
                allow_custom_value=True,
                scale=1,
            )
            temp_slider = gr.Slider(
                label="Temperature",
                minimum=0.0,
                maximum=1.2,
                value=0.2,
                step=0.1,
                scale=1,
            )

        with gr.Tabs():
            # ---------------- TAB 1: Multi-Agent Research ----------------
            with gr.Tab("🤖 Multi-Agent Research"):
                gr.Markdown(
                    "**3-Agent AutoGen Pipeline:** `Web Researcher` (DuckDuckGo) → "
                    "`Findings Summarizer` → `Structured Report Writer`."
                )
                with gr.Row():
                    research_topic = gr.Textbox(
                        label="Research Topic",
                        value="LoRA vs QLoRA for fine-tuning open-weight LLMs on consumer GPUs",
                        placeholder="Enter any AI, tech, or research topic...",
                        scale=3,
                    )
                    research_audience = gr.Dropdown(
                        label="Target Audience",
                        choices=[
                            "Engineering & AI Leaders",
                            "Students & Beginners",
                            "Product & Business",
                        ],
                        value="Engineering & AI Leaders",
                        scale=1,
                    )
                    research_depth = gr.Dropdown(
                        label="Report Depth",
                        choices=["Concise Summary", "Standard Brief", "Deep Technical Report"],
                        value="Standard Brief",
                        scale=1,
                    )

                run_research_btn = gr.Button("🚀 Run 3-Agent Research Pipeline", variant="primary")

                with gr.Row():
                    report_download = gr.DownloadButton(
                        label="⬇️ Download Final Report (.md)",
                        value=None,
                    )

                final_report_md = gr.Markdown(
                    label="Structured Research Report",
                    value="*Run the 3-agent team above to generate a cited Markdown brief.*",
                )

                with gr.Accordion("🔍 Inspect Step-by-Step Agent Outputs", open=False):
                    with gr.Tabs():
                        with gr.Tab("1. Web Researcher"):
                            researcher_out = gr.Markdown()
                        with gr.Tab("2. Findings Summarizer"):
                            summarizer_out = gr.Markdown()
                        with gr.Tab("3. Report Writer (Raw Markdown)"):
                            writer_raw_out = gr.Code(language="markdown")

                run_research_btn.click(
                    fn=_handle_research,
                    inputs=[
                        research_topic,
                        research_audience,
                        research_depth,
                        api_key_input,
                        model_dropdown,
                        temp_slider,
                    ],
                    outputs=[
                        final_report_md,
                        report_download,
                        researcher_out,
                        summarizer_out,
                        writer_raw_out,
                    ],
                )

            # ---------------- TAB 2: LoRA Fine-Tuning Lab ----------------
            with gr.Tab("🧬 LoRA Fine-Tuning Lab"):
                gr.Markdown(
                    f"**Task 1 — PEFT LoRA Fine-Tuning on `{len(qa_examples)}` Custom GenAI Q&A Pairs** "
                    "*(auto-uses CUDA GPU if available, otherwise CPU)*."
                )
                with gr.Accordion(f"📚 Preview Custom Q&A Dataset (8 of {len(qa_examples)} rows)", open=False):
                    gr.Dataframe(
                        headers=["Question", "Target Answer"],
                        value=qa_preview_rows,
                        interactive=False,
                        wrap=True,
                    )

                with gr.Row():
                    lora_model = gr.Dropdown(
                        label="Base Model",
                        choices=["distilgpt2", "gpt2"],
                        value="distilgpt2",
                    )
                    lora_r = gr.Slider(label="LoRA Rank (r)", minimum=2, maximum=32, value=8, step=2)
                    lora_alpha = gr.Slider(label="LoRA Alpha", minimum=4, maximum=64, value=16, step=4)
                    lora_epochs = gr.Slider(label="Epochs", minimum=1, maximum=4, value=2, step=1)
                    lora_steps = gr.Slider(label="Max Steps (Demo Cap)", minimum=8, maximum=40, value=16, step=4)

                lora_eval_q = gr.Textbox(
                    label="Custom Test Question (optional)",
                    value="What is PEFT in the Hugging Face ecosystem?",
                )
                run_lora_btn = gr.Button("⚡ Run LoRA Fine-Tuning & Compare", variant="primary")
                lora_summary_md = gr.Markdown()
                lora_compare_df = gr.Dataframe(
                    headers=["Evaluation Prompt", "Base Model Output", "LoRA Fine-Tuned Output"],
                    interactive=False,
                    wrap=True,
                )

                run_lora_btn.click(
                    fn=_handle_lora_train,
                    inputs=[lora_model, lora_r, lora_alpha, lora_epochs, lora_steps, lora_eval_q],
                    outputs=[lora_summary_md, lora_compare_df],
                )

            # ---------------- TAB 3: Vision Captioning ----------------
            with gr.Tab("🖼️ Vision Captioning"):
                gr.Markdown(
                    "**Task 2 — Multimodal VLM Captioning:** Use **Gemini Vision** (fast default) "
                    "or lazy-load local **BLIP** (`Salesforce/blip-image-captioning-base`)."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        vision_img = gr.Image(label="Upload or Select Sample Image", type="filepath")
                        with gr.Row():
                            s_btn_1 = gr.Button("Sample 1: RAG Diagram", size="sm")
                            s_btn_2 = gr.Button("Sample 2: LoRA Chart", size="sm")
                            s_btn_3 = gr.Button("Sample 3: Workspace", size="sm")
                    with gr.Column(scale=1):
                        vision_backend = gr.Radio(
                            label="Vision Backend",
                            choices=[
                                "Gemini Vision (Fast Primary)",
                                "Local BLIP (Salesforce/blip-image-captioning-base)",
                            ],
                            value="Gemini Vision (Fast Primary)",
                        )
                        vision_focus = gr.Textbox(
                            label="Optional Caption Focus",
                            placeholder="e.g., Focus on diagram boxes and text labels",
                        )
                        run_vision_btn = gr.Button("👁️ Generate Structured Captions", variant="primary")

                        out_backend = gr.Textbox(label="Backend Used", interactive=False)
                        out_short = gr.Textbox(label="Short Caption", interactive=False)
                        out_detail = gr.Textbox(label="Detailed Description", lines=3, interactive=False)
                        out_alt = gr.Textbox(label="Accessibility Alt-Text", interactive=False)
                        out_tags = gr.Textbox(label="Visual Tags", interactive=False)

                s_btn_1.click(fn=lambda: str(sample_images[0]), outputs=vision_img)
                s_btn_2.click(fn=lambda: str(sample_images[1]), outputs=vision_img)
                s_btn_3.click(fn=lambda: str(sample_images[2]), outputs=vision_img)

                run_vision_btn.click(
                    fn=_handle_vision_caption,
                    inputs=[vision_img, vision_backend, vision_focus, api_key_input, model_dropdown],
                    outputs=[out_backend, out_short, out_detail, out_alt, out_tags],
                )

            # ---------------- TAB 4: Function Calling & APIs ----------------
            with gr.Tab("🔌 Function Calling & APIs"):
                gr.Markdown(
                    "**Task 4 — Native Gemini Function Calling** wired to 3 live no-key external REST APIs: "
                    "`get_current_weather` (Open-Meteo), `search_wikipedia` (Wikipedia REST), and "
                    "`get_github_repo_info` (GitHub Public API)."
                )
                with gr.Row():
                    ex1 = gr.Button("🌤️ Weather in Bengaluru", size="sm")
                    ex2 = gr.Button("📖 Wikipedia: Transformer", size="sm")
                    ex3 = gr.Button("⭐ GitHub: huggingface/peft", size="sm")
                    ex4 = gr.Button("🔗 All 3 APIs Combined", size="sm")

                fc_prompt = gr.Textbox(
                    label="Prompt for Gemini Function Calling",
                    value=(
                        "What is the current weather in Tokyo, summarize Low-rank adaptation from Wikipedia, "
                        "and check GitHub stars for huggingface/peft."
                    ),
                    lines=2,
                )
                run_fc_btn = gr.Button("⚡ Call External APIs via Gemini", variant="primary")
                fc_answer_md = gr.Markdown(label="Final Natural-Language Answer")
                with gr.Accordion("🛠️ Tool Call & External API Trace (JSON)", open=True):
                    fc_trace_json = gr.JSON(label="Live Function Call Trace")

                ex1.click(fn=lambda: "What is the current weather in Bengaluru right now?", outputs=fc_prompt)
                ex2.click(fn=lambda: "Search Wikipedia for 'Transformer (deep learning architecture)' and summarize it.", outputs=fc_prompt)
                ex3.click(fn=lambda: "Look up GitHub repository stats for huggingface/peft.", outputs=fc_prompt)
                ex4.click(
                    fn=lambda: (
                        "What is the current weather in Tokyo, summarize Low-rank adaptation from Wikipedia, "
                        "and check GitHub stars for huggingface/peft."
                    ),
                    outputs=fc_prompt,
                )

                run_fc_btn.click(
                    fn=_handle_function_calling,
                    inputs=[fc_prompt, api_key_input, model_dropdown],
                    outputs=[fc_answer_md, fc_trace_json],
                )

    return demo


def main() -> None:
    """Launch the BriefAI Gradio application with Glassmorphism theme & CSS."""
    demo = build_demo()
    demo.launch(
        theme=gr.themes.Soft(),
        css=GLASS_CSS,
    )


if __name__ == "__main__":
    main()
