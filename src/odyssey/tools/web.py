import html as html_lib
import re
from urllib.parse import parse_qs, quote, urljoin, urlsplit

import httpx

# Bound how much of a remote response is copied into memory before the visible
# cap is applied. A page can be arbitrarily large; reading ``resp.text`` first
# would decode and retain the whole body even though only 8,000 characters are
# displayed.
MAX_URL_BYTES = 2_000_000
MAX_SEARCH_BYTES = 512_000
MAX_URL_TEXT_CHARS = 8_000
SEARCH_URL = "https://html.duckduckgo.com/html/"
USER_AGENT = "Mozilla/5.0 (compatible; OdysseyAgent/1.0)"


async def _read_bounded(response, limit):
    """Stream at most ``limit`` bytes and report whether the body was cut."""
    chunks, total = [], 0
    truncated = False
    async for chunk in response.aiter_bytes():
        if total + len(chunk) > limit:
            chunks.append(chunk[:limit - total])
            total = limit
            truncated = True
            break
        chunks.append(chunk)
        total += len(chunk)
    encoding = response.encoding or "utf-8"
    return b"".join(chunks).decode(encoding, errors="replace"), truncated


class SearchError(Exception):
    """A search backend did not answer, which is not the same as finding nothing."""


async def web_search(query: str, max_results: int = 5) -> str:
    results = await _search_duckduckgo(query, max_results)
    if not results:
        try:
            results = await _search_fallback(query, max_results)
        except SearchError as e:
            # "No results found." here told the agent that nothing exists on the topic.
            return f"Search failed: {e}. This does not mean there are no results."
    if not results:
        return "No results found."

    lines = []
    for i, r in enumerate(results[:max_results], 1):
        lines.append(f"{i}. {r.get('title', 'No title')}")
        lines.append(f"   URL: {r.get('href', r.get('url', 'No URL'))}")
        lines.append(f"   {r.get('body', r.get('snippet', ''))}")
        lines.append("")
    return "\n".join(lines)


async def _search_duckduckgo(query: str, max_results: int) -> list[dict] | None:
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        return results if results else None
    except Exception:
        return None


def _result_url(href: str) -> str:
    """Absolute target of a result link, unwrapping DuckDuckGo's /l/?uddg= redirect.

    The raw href is HTML-escaped and may have no scheme, so read_url could not open it.
    """
    url = urljoin(SEARCH_URL, html_lib.unescape(href))
    parts = urlsplit(url)
    host = parts.hostname or ""
    if parts.path == "/l/" and (host == "duckduckgo.com" or host.endswith(".duckduckgo.com")):
        return parse_qs(parts.query).get("uddg", [url])[0]
    return url


def _plain_text(markup: str) -> str:
    return html_lib.unescape(re.sub(r'<[^>]+>', '', markup)).strip()


async def _search_fallback(query: str, max_results: int) -> list[dict]:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=10.0) as client:
            async with client.stream("GET", f"{SEARCH_URL}?q={quote(query)}",
                                     headers={"User-Agent": USER_AGENT}) as resp:
                resp.raise_for_status()
                status = resp.status_code
                page, _ = await _read_bounded(resp, MAX_SEARCH_BYTES)
    except httpx.HTTPStatusError as e:
        raise SearchError(f"DuckDuckGo returned HTTP {e.response.status_code}") from e
    except Exception as e:  # also httpx.InvalidURL from a bad proxy setting, not an HTTPError
        raise SearchError(f"could not reach DuckDuckGo ({type(e).__name__})") from e
    # A rate-limited client gets a "select all ducks" page with status 202.
    if status != 200 or "anomaly-modal" in page:
        raise SearchError("DuckDuckGo asked for a human check (rate limited)")
    results = []
    for match in re.finditer(
        r'<a[^>]*class="result__a"[^>]*href="([^"]*)"[^>]*>(.*?)</a>.*?'
        r'<a[^>]*class="result__snippet"[^>]*>(.*?)</a>',
        page, re.DOTALL
    ):
        results.append({
            "href": _result_url(match.group(1)),
            "title": _plain_text(match.group(2)),
            "body": _plain_text(match.group(3)),
        })
    return results[:max_results]


async def read_url(url: str) -> str:
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15.0) as client:
            async with client.stream("GET", url, headers={"User-Agent": USER_AGENT}) as resp:
                resp.raise_for_status()
                text, download_cut = await _read_bounded(resp, MAX_URL_BYTES)
        text = re.sub(r'<script[^>]*>.*?</script>', '', text, flags=re.DOTALL)
        text = re.sub(r'<style[^>]*>.*?</style>', '', text, flags=re.DOTALL)
        text = re.sub(r'<[^>]+>', ' ', text)
        text = re.sub(r'\s+', ' ', text).strip()
        if len(text) > MAX_URL_TEXT_CHARS:
            text = text[:MAX_URL_TEXT_CHARS] + "... [truncated]"
        elif download_cut:
            text = (text + " ... [download truncated at 2 MB]") if text else "(page download truncated at 2 MB)"
        return text
    except Exception as e:
        return f"Failed to read URL: {e}"
