"""3-Agent collaborative research pipeline using AutoGen (`autogen-agentchat`) & Gemini."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.conditions import MaxMessageTermination
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core.models import ModelFamily
from autogen_ext.models.openai import OpenAIChatCompletionClient

from src.config import (
    DEFAULT_GEMINI_MODEL,
    GEMINI_OPENAI_BASE_URL,
    OUTPUTS_DIR,
    resolve_api_key,
)
from src.web_search import format_search_results, search_web


@dataclass(frozen=True)
class AgentStepOutput:
    """Captured output from one agent in the collaborative team."""

    agent_name: str
    role_title: str
    content: str


@dataclass(frozen=True)
class ResearchReportResult:
    """Complete output of the 3-agent research pipeline."""

    topic: str
    audience: str
    depth: str
    researcher_notes: str
    summarizer_notes: str
    final_report: str
    report_path: Path | None = None


def build_autogen_gemini_client(
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.2,
) -> OpenAIChatCompletionClient:
    """Create an AutoGen model client pointing at Gemini's OpenAI-compatible `v1beta` endpoint."""
    resolved_key = resolve_api_key(api_key)
    chosen_model = model.strip() or DEFAULT_GEMINI_MODEL
    return OpenAIChatCompletionClient(
        model=chosen_model,
        api_key=resolved_key,
        base_url=GEMINI_OPENAI_BASE_URL,
        temperature=temperature,
        model_info={
            "vision": True,
            "function_calling": True,
            "json_output": True,
            "family": ModelFamily.UNKNOWN,
            "structured_output": True,
        },
    )


def _extract_message_text(msg: Any) -> str:
    content = getattr(msg, "content", msg)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = [str(item) for item in content]
        return "\n".join(parts).strip()
    return str(content).strip()


def create_research_team(
    model_client: Any,
    *,
    search_fn: Callable[[str], str] | None = None,
) -> RoundRobinGroupChat:
    """Assemble the 3-agent AutoGen RoundRobinGroupChat team."""

    def web_search_tool(query: str) -> str:
        """Search DuckDuckGo for recent facts, statistics, and source URLs on a research query."""
        if search_fn is not None:
            return search_fn(query)
        snippets, err = search_web(query, max_results=5)
        return format_search_results(snippets, err)

    web_researcher = AssistantAgent(
        name="web_researcher",
        model_client=model_client,
        tools=[web_search_tool],
        reflect_on_tool_use=True,
        description="Gathers live web facts, stats, and source URLs using DuckDuckGo.",
        system_message=(
            "You are the Web Researcher Agent. Use `web_search_tool` once or twice to gather "
            "up-to-date facts, concrete numbers, and source URLs about the user's topic. "
            "Present clean bulleted raw findings with exact URLs. Do not write the final report."
        ),
    )

    findings_summarizer = AssistantAgent(
        name="findings_summarizer",
        model_client=model_client,
        description="Deduplicates and synthesizes raw web findings into key themes.",
        system_message=(
            "You are the Findings Summarizer Agent. Read `web_researcher`'s notes and synthesize "
            "them into: (1) Core Themes, (2) Verified Facts & Stats, (3) Trade-offs / Open Questions, "
            "and (4) Deduplicated Reference URLs. Be concise and preserve source attribution."
        ),
    )

    report_writer = AssistantAgent(
        name="report_writer",
        model_client=model_client,
        description="Writes the polished Markdown research brief.",
        system_message=(
            "You are the Structured Report Writer Agent. Using the Summarizer's synthesis, write "
            "a publication-ready Markdown report with these exact sections:\n"
            "1. `# <Report Title>`\n"
            "2. `## Executive Summary`\n"
            "3. `## Key Findings`\n"
            "4. `## Analysis & Trends`\n"
            "5. `## Risks & Limitations`\n"
            "6. `## Actionable Takeaways`\n"
            "7. `## References` (include real URLs from the researcher)\n"
            "Match the requested depth and target audience cleanly."
        ),
    )

    # 1 initial task message + 3 agent responses = 4 messages total.
    return RoundRobinGroupChat(
        participants=[web_researcher, findings_summarizer, report_writer],
        termination_condition=MaxMessageTermination(max_messages=4),
    )


async def run_research_async(
    topic: str,
    *,
    audience: str = "Engineering & AI Leaders",
    depth: str = "Standard Brief",
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    temperature: float = 0.2,
    model_client: Any | None = None,
    search_fn: Callable[[str], str] | None = None,
    save_to_disk: bool = True,
) -> ResearchReportResult:
    """Execute the 3-agent AutoGen research pipeline asynchronously."""
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        raise ValueError("Please provide a research topic.")

    client = model_client or build_autogen_gemini_client(
        api_key=api_key,
        model=model,
        temperature=temperature,
    )
    team = create_research_team(client, search_fn=search_fn)
    task_prompt = (
        f"Research Topic: {cleaned_topic}\n"
        f"Target Audience: {audience}\n"
        f"Depth Level: {depth}\n\n"
        "Collaborate sequentially: Web Researcher gathers live sources -> "
        "Findings Summarizer synthesizes themes -> Report Writer produces the final Markdown report."
    )

    result = await team.run(task=task_prompt)

    by_source: dict[str, str] = {}
    for msg in getattr(result, "messages", []):
        src = str(getattr(msg, "source", ""))
        if src in {"web_researcher", "findings_summarizer", "report_writer"}:
            by_source[src] = _extract_message_text(msg)

    if model_client is None and hasattr(client, "close"):
        await client.close()

    final_report = by_source.get("report_writer") or by_source.get("findings_summarizer") or ""
    report_path: Path | None = None
    if save_to_disk and final_report:
        OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
        slug = "".join(ch.lower() if ch.isalnum() else "_" for ch in cleaned_topic)[:40].strip("_") or "report"
        report_path = OUTPUTS_DIR / f"briefai_{slug}.md"
        report_path.write_text(final_report, encoding="utf-8")

    return ResearchReportResult(
        topic=cleaned_topic,
        audience=audience,
        depth=depth,
        researcher_notes=by_source.get("web_researcher", "(No researcher output captured)"),
        summarizer_notes=by_source.get("findings_summarizer", "(No summarizer output captured)"),
        final_report=final_report or "(No report generated)",
        report_path=report_path,
    )


def run_research_sync(topic: str, **kwargs: Any) -> ResearchReportResult:
    """Synchronous wrapper safe inside both CLI scripts and running Gradio event loops."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(run_research_async(topic, **kwargs))

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(run_research_async(topic, **kwargs))).result()
