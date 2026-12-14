"""Week 3 Task 3: 3-Agent AutoGen Collaborative Research Assistant Demo."""

import argparse
import os
from pathlib import Path
import sys

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.research_agents import run_research_sync  # noqa: E402
from src.web_search import format_search_results, search_web  # noqa: E402


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="BriefAI Multi-Agent Research Assistant Demo")
    parser.add_argument(
        "--topic",
        default="LoRA vs QLoRA for fine-tuning open-weight LLMs on consumer GPUs",
        help="Research topic",
    )
    parser.add_argument("--audience", default="AI Engineering Students", help="Target audience")
    parser.add_argument("--depth", default="Standard Brief", help="Report depth")
    args = parser.parse_args()

    if not os.getenv("GEMINI_API_KEY", "").strip():
        print("GEMINI_API_KEY not set — testing Web Researcher DuckDuckGo retrieval offline:\n")
        snippets, err = search_web(args.topic, max_results=4)
        print(format_search_results(snippets, err))
        print("\nSet GEMINI_API_KEY in `.env` to run the full 3-agent AutoGen pipeline.")
        return

    report = run_research_sync(args.topic, audience=args.audience, depth=args.depth)
    print("=== 1. Web Researcher Notes ===\n" + report.researcher_notes + "\n")
    print("=== 2. Findings Summarizer ===\n" + report.summarizer_notes + "\n")
    print("=== 3. Structured Final Report ===\n" + report.final_report + "\n")
    if report.report_path:
        print(f"Saved Markdown report to: {report.report_path}")


if __name__ == "__main__":
    main()
