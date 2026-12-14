# BriefAI — Multi-Agent Research Assistant & Fine-Tuning Studio (Week 3)

A dark **Frosted Glassmorphism Gradio Studio** built with **Python**, **Gradio**, **AutoGen (`autogen-agentchat`)**, **Hugging Face Transformers + PEFT (LoRA)**, **Pillow**, and **Google Gemini API** (`google-genai`) for the **Skill Nexis Generative AI & LLMs Internship (Week 3)**.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------------+
|                     Gradio 6 Frosted Glassmorphism UI                         |
|  [Multi-Agent Research]  [LoRA Lab]  [Vision Captioning]  [Function Calling]  |
+------------+------------------+----------------+--------------------+---------+
             |                  |                |                    |
             v                  v                v                    v
  +--------------------+  +------------+  +--------------+  +-------------------+
  | AutoGen 3-Agent    |  | GPT-2 +    |  | Gemini VLM   |  | Native Gemini     |
  | RoundRobinGroupChat|  | PEFT LoRA  |  | + Optional   |  | Function Calling  |
  | 1. Web Researcher  |  | Trainer    |  | Local BLIP   |  | 1. Open-Meteo     |
  | 2. Summarizer      |  | (CUDA/CPU) |  | (3 Sample    |  | 2. Wikipedia REST |
  | 3. Report Writer   |  |            |  |  PNGs)       |  | 3. GitHub API     |
  +---------+----------+  +-----+------+  +------+-------+  +---------+---------+
            |                   |                |                    |
            v                   v                v                    v
    Live DuckDuckGo       40 Custom Q&A     Structured JSON      Raw API JSON +
    + .md Report          + Base vs LoRA    Caption + Tags       Execution Trace
```

---

## Week 3 Deliverables Included

1. **Mini Project + Task 3 — Multi-Agent Research Assistant (`🤖 Multi-Agent Research` tab + `tasks/multi_agent_research_demo.py`):**
   - Uses **AutoGen (`autogen-agentchat` 0.7.5)** `RoundRobinGroupChat` (Python 3.14 compatible) wired to Gemini (`v1beta` OpenAI-compatible endpoint).
   - 3 specialized agents: **Web Researcher** (live DuckDuckGo search tool), **Findings Summarizer**, and **Structured Report Writer** producing downloadable `.md` briefs.
2. **Task 1 — LoRA Fine-Tuning on Custom Q&A Dataset (`🧬 LoRA Fine-Tuning Lab` tab + `tasks/lora_finetune_gpt2.py`):**
   - 40 curated GenAI & Engineering Q&A pairs in `data/custom_qa_dataset.json`.
   - Applies `peft.LoraConfig` (`TaskType.CAUSAL_LM`) to `distilgpt2` / `gpt2`, auto-detects CUDA GPU or falls back to CPU, logs trainable parameter percentage & loss curve, and compares Base vs. LoRA outputs side-by-side.
3. **Task 2 — Vision-Language Model Image Captioning (`🖼️ Vision Captioning` tab + `tasks/image_captioning_demo.py`):**
   - **Gemini Vision** (`google-genai` multimodal) returning structured `short_caption`, `detailed_description`, `alt_text`, and `visual_tags`, plus optional lazy-loaded **Local BLIP** (`Salesforce/blip-image-captioning-base`).
   - Includes 3 auto-generated sample PNGs in `data/sample_images/`.
4. **Task 4 — Native Gemini Function Calling with External APIs (`🔌 Function Calling & APIs` tab + `tasks/function_calling_demo.py`):**
   - Connects Gemini tool declarations (`types.GenerateContentConfig(tools=...)`) to 3 live, no-key REST APIs: **Open-Meteo Weather**, **Wikipedia REST Summary**, and **GitHub Public Repo API**, displaying a full JSON execution trace.

---

## Project Structure

```text
briefai-research-studio/
├── app.py                            # Gradio Frosted Glassmorphism UI (4 tabs)
├── src/
│   ├── __init__.py
│   ├── config.py                     # Settings, Gemini v1beta client, API key resolution
│   ├── web_search.py                 # DuckDuckGo wrapper with safe offline fallback
│   ├── research_agents.py            # 3-agent AutoGen team + report exporter
│   ├── lora_finetuner.py             # GPT-2 + PEFT LoRA training & Base vs LoRA comparison
│   ├── vision_captioner.py           # Gemini Vision + lazy-loaded BLIP + sample PNGs
│   └── function_calling.py           # Gemini native function calling + 3 external REST APIs
├── tasks/
│   ├── __init__.py
│   ├── lora_finetune_gpt2.py         # Task 1 standalone CLI script
│   ├── image_captioning_demo.py      # Task 2 standalone CLI script
│   ├── multi_agent_research_demo.py  # Task 3 standalone CLI script
│   └── function_calling_demo.py      # Task 4 standalone CLI script
├── data/
│   ├── custom_qa_dataset.json        # 40 custom GenAI Q&A pairs
│   └── sample_images/                # 3 generated sample PNGs
├── tests/
│   └── test_briefai.py               # Unit tests & Gradio smoke test
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup & Run Locally

1. **Create & activate virtual environment**
   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```
   *(Optional CUDA acceleration for NVIDIA GPUs: install `torch` from `https://download.pytorch.org/whl/cu128` first.)*
3. **Configure Gemini API key**
   - Copy `.env.example` to `.env` and set `GEMINI_API_KEY=...` (or paste it in the Gradio UI header).
4. **Launch Gradio Studio**
   ```powershell
   python app.py
   ```

## Run Standalone Task Scripts & Tests
```powershell
pytest -v
python tasks/lora_finetune_gpt2.py
python tasks/image_captioning_demo.py
python tasks/multi_agent_research_demo.py
python tasks/function_calling_demo.py
```

---

## Interview Walkthrough Talking Points
- **AutoGen vs. CrewAI on Python 3.14:** `autogen-agentchat` supports Python 3.14 natively, whereas CrewAI currently caps Python `<3.14`; AutoGen's `RoundRobinGroupChat` provides deterministic turn-taking across Researcher → Summarizer → Writer.
- **LoRA Efficiency:** Only ~1% of GPT-2's weights (`c_attn` adapter matrices) are updated while base weights stay frozen, avoiding catastrophic forgetting and keeping memory low.
- **Native Function Calling vs. Regex Parsing:** Gemini emits typed function call payloads matched against real Python signatures, returning raw external API JSON cleanly into an auditable trace.
