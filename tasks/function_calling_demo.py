"""Week 3 Task 4: Gemini Native Function Calling + 3 Live External REST APIs."""

import argparse
import json
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.function_calling import (  # noqa: E402
    get_current_weather,
    get_github_repo_info,
    run_gemini_function_calling,
    search_wikipedia,
)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Gemini Native Function Calling Demo")
    parser.add_argument(
        "--prompt",
        default=(
            "What is the current weather in Tokyo, what does Wikipedia say about LoRA (AI), "
            "and how many stars does huggingface/peft have on GitHub?"
        ),
        help="Prompt triggering external API function calls",
    )
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY not set — calling all 3 live external REST APIs directly:\n")
        print("[1] Open-Meteo Weather (Tokyo):")
        print(json.dumps(get_current_weather("Tokyo"), indent=2) + "\n")
        print("[2] Wikipedia Summary (Low-rank adaptation):")
        print(json.dumps(search_wikipedia("Low-rank adaptation"), indent=2) + "\n")
        print("[3] GitHub Repo Info (huggingface/peft):")
        print(json.dumps(get_github_repo_info("huggingface", "peft"), indent=2))
        return

    res = run_gemini_function_calling(args.prompt)
    print("=== Gemini Answer ===\n" + res.answer + "\n")
    print("=== Tool Call & External API Trace ===")
    for trace in res.traces:
        print(f"Step {trace.step_index}: {trace.function_name}({trace.arguments})")
        print(json.dumps(trace.api_response, indent=2) + "\n")


if __name__ == "__main__":
    main()
