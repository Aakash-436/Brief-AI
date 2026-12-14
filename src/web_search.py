"""DuckDuckGo web search wrapper with structured results and graceful offline fallback."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SearchSnippet:
    """One normalized search result returned from DuckDuckGo."""

    title: str
    url: str
    snippet: str


def search_web(query: str, *, max_results: int = 5) -> tuple[list[SearchSnippet], str | None]:
    """Run a live DuckDuckGo text search.

    Returns `(results, error_message)` where `error_message` is None on success.
    """
    cleaned = query.strip()
    if not cleaned:
        return [], "Search query cannot be empty."

    try:
        from ddgs import DDGS

        raw_items = list(DDGS().text(cleaned, max_results=max_results))
    except Exception as exc:  # noqa: BLE001 - Keep multi-agent pipeline resilient offline.
        return [], f"Web search unavailable ({exc})."

    snippets = [
        SearchSnippet(
            title=str(item.get("title") or "Untitled").strip(),
            url=str(item.get("href") or "").strip(),
            snippet=str(item.get("body") or "").strip(),
        )
        for item in raw_items
        if isinstance(item, dict)
    ]
    return snippets, None


def format_search_results(results: list[SearchSnippet], error: str | None = None) -> str:
    """Format search snippets as numbered Markdown references for LLM agents."""
    if error:
        return f"[Search Notice] {error}"
    if not results:
        return "[Search Notice] No live search results returned."

    blocks: list[str] = []
    for idx, item in enumerate(results, start=1):
        blocks.append(f"[{idx}] {item.title}\nURL: {item.url}\nSnippet: {item.snippet}")
    return "\n\n".join(blocks)
