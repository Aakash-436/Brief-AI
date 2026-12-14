"""Native Google Gemini API function calling connected to 3 live no-key external REST APIs."""

from dataclasses import dataclass
from typing import Any, Callable

from google.genai import types
import requests

from src.config import DEFAULT_GEMINI_MODEL, create_genai_client

HTTP_TIMEOUT_SECONDS = 10
HTTP_HEADERS = {"User-Agent": "BriefAI-Research-Studio/1.0 (Internship-Project)"}

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    51: "Light drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Light snow",
    80: "Rain showers",
    95: "Thunderstorm",
}


def get_current_weather(city: str) -> dict[str, Any]:
    """Fetch live current weather for a city using the free Open-Meteo Geocoding + Forecast APIs."""
    cleaned_city = city.strip()
    if not cleaned_city:
        return {"error": "City name cannot be empty."}
    try:
        geo_resp = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": cleaned_city, "count": 1, "language": "en", "format": "json"},
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        geo_resp.raise_for_status()
        results = geo_resp.json().get("results") or []
        if not results:
            return {"error": f"City not found: {cleaned_city}"}

        loc = results[0]
        weather_resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
            },
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        weather_resp.raise_for_status()
        current = weather_resp.json().get("current") or {}
        code = int(current.get("weather_code", -1))
        return {
            "city": loc.get("name", cleaned_city),
            "country": loc.get("country", ""),
            "latitude": loc.get("latitude"),
            "longitude": loc.get("longitude"),
            "temperature_c": current.get("temperature_2m"),
            "humidity_percent": current.get("relative_humidity_2m"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "condition": _WMO_WEATHER_CODES.get(code, f"WMO code {code}"),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Open-Meteo request failed: {exc}"}


def search_wikipedia(topic: str) -> dict[str, Any]:
    """Fetch a live encyclopedic summary from Wikipedia's free public REST API."""
    cleaned = topic.strip()
    if not cleaned:
        return {"error": "Topic cannot be empty."}
    slug = cleaned.replace(" ", "_")
    try:
        resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{slug}",
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if resp.status_code == 404:
            # Resolve closest page title via MediaWiki search when exact title differs.
            search_resp = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={"action": "opensearch", "search": cleaned, "limit": 1, "format": "json"},
                headers=HTTP_HEADERS,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
            search_resp.raise_for_status()
            titles = search_resp.json()[1] if len(search_resp.json()) > 1 else []
            if not titles:
                return {"error": f"No Wikipedia article found for '{cleaned}'."}
            resp = requests.get(
                f"https://en.wikipedia.org/api/rest_v1/page/summary/{titles[0].replace(' ', '_')}",
                headers=HTTP_HEADERS,
                timeout=HTTP_TIMEOUT_SECONDS,
            )
        resp.raise_for_status()
        data = resp.json()
        return {
            "title": data.get("title", cleaned),
            "description": data.get("description", ""),
            "extract": data.get("extract", ""),
            "url": (data.get("content_urls") or {}).get("desktop", {}).get("page", ""),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"Wikipedia request failed: {exc}"}


def get_github_repo_info(owner: str, repo: str) -> dict[str, Any]:
    """Fetch live public GitHub repository metadata (stars, forks, language, description)."""
    clean_owner = owner.strip()
    clean_repo = repo.strip()
    if not clean_owner or not clean_repo:
        return {"error": "Both owner and repo name are required."}
    try:
        resp = requests.get(
            f"https://api.github.com/repos/{clean_owner}/{clean_repo}",
            headers=HTTP_HEADERS,
            timeout=HTTP_TIMEOUT_SECONDS,
        )
        if resp.status_code == 404:
            return {"error": f"Repository '{clean_owner}/{clean_repo}' not found."}
        resp.raise_for_status()
        data = resp.json()
        return {
            "full_name": data.get("full_name", f"{clean_owner}/{clean_repo}"),
            "description": data.get("description") or "",
            "stars": data.get("stargazers_count"),
            "forks": data.get("forks_count"),
            "open_issues": data.get("open_issues_count"),
            "language": data.get("language"),
            "html_url": data.get("html_url", ""),
        }
    except Exception as exc:  # noqa: BLE001
        return {"error": f"GitHub API request failed: {exc}"}


@dataclass(frozen=True)
class FunctionCallTrace:
    """One captured Gemini function call + its live REST API JSON output."""

    step_index: int
    function_name: str
    arguments: dict[str, Any]
    api_response: dict[str, Any]


@dataclass(frozen=True)
class FunctionCallingResult:
    """Final natural-language response paired with external API call traces."""

    prompt: str
    answer: str
    traces: tuple[FunctionCallTrace, ...]


def run_gemini_function_calling(
    prompt: str,
    *,
    api_key: str | None = None,
    model: str = DEFAULT_GEMINI_MODEL,
    client: Any | None = None,
    tool_registry: dict[str, Callable[..., dict[str, Any]]] | None = None,
    max_rounds: int = 4,
) -> FunctionCallingResult:
    """Execute Gemini native function calling and return both final answer and API JSON traces."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        raise ValueError("Please enter a question.")

    genai_client = client or create_genai_client(api_key)
    chosen_model = model.strip() or DEFAULT_GEMINI_MODEL

    registry = tool_registry or {
        "get_current_weather": get_current_weather,
        "search_wikipedia": search_wikipedia,
        "get_github_repo_info": get_github_repo_info,
    }
    tool_declarations = [get_current_weather, search_wikipedia, get_github_repo_info]

    contents: list[Any] = [
        types.Content(role="user", parts=[types.Part.from_text(text=cleaned_prompt)])
    ]
    traces: list[FunctionCallTrace] = []
    config = types.GenerateContentConfig(
        tools=tool_declarations,
        temperature=0.1,
        system_instruction=(
            "You have access to external REST API tools for live weather, Wikipedia summaries, "
            "and GitHub repository stats. Call the appropriate tool(s) before answering, and "
            "summarize the returned JSON accurately."
        ),
    )

    final_answer = ""
    for _ in range(max_rounds):
        response = genai_client.models.generate_content(
            model=chosen_model,
            contents=contents,
            config=config,
        )
        function_calls = getattr(response, "function_calls", None) or []
        if not function_calls:
            final_answer = (getattr(response, "text", None) or "").strip()
            break

        # Append the model's function-call turn before sending tool responses back.
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None) is not None:
            contents.append(candidates[0].content)

        response_parts: list[Any] = []
        for call in function_calls:
            fn_name = str(getattr(call, "name", ""))
            fn_args = dict(getattr(call, "args", {}) or {})
            fn = registry.get(fn_name)
            api_result = fn(**fn_args) if fn is not None else {"error": f"Unknown tool: {fn_name}"}
            traces.append(
                FunctionCallTrace(
                    step_index=len(traces) + 1,
                    function_name=fn_name,
                    arguments=fn_args,
                    api_response=api_result,
                )
            )
            response_parts.append(
                types.Part.from_function_response(name=fn_name, response=api_result)
            )

        contents.append(types.Content(role="user", parts=response_parts))

    return FunctionCallingResult(
        prompt=cleaned_prompt,
        answer=final_answer or "No text summary returned by Gemini.",
        traces=tuple(traces),
    )
