"""Internet access for the playground.

Nothing in a 15.7M-parameter checkpoint trained on TinyStories can browse: the
weights contain no knowledge of what happened yesterday, and no amount of
further training would change that. Search is a *tool*. This module fetches
results from the network and the playground shows them to you.

Two keyless sources:

  * Wikipedia search and article summaries (MediaWiki + REST API);
  * DuckDuckGo Instant Answers, which covers entities and definitions.

Both are standard library HTTP. Failures raise WebError with a readable
message, so the playground prints a line instead of a traceback.
"""

from __future__ import annotations

import html
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

USER_AGENT = "mini-gpt-playground/1.0 (+https://github.com/Masood-Umair/mini-gpt)"
TIMEOUT = 12.0

DDG_API = ("https://api.duckduckgo.com/?q={query}&format=json"
           "&no_html=1&skip_disambig=1")
WIKI_API = ("https://en.wikipedia.org/w/api.php?action=query&list=search"
            "&format=json&srlimit={limit}&srsearch={query}")
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/{title}"


class WebError(RuntimeError):
    """A request failed in a way worth showing the user."""


@dataclass(frozen=True)
class Hit:
    title: str
    url: str
    snippet: str
    source: str = "web"


def _get(url: str) -> str:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"},
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            charset = response.headers.get_content_charset() or "utf-8"
            return response.read().decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        raise WebError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).netloc}") from exc
    except urllib.error.URLError as exc:
        raise WebError(f"network error: {exc.reason}") from exc
    except TimeoutError as exc:
        raise WebError("request timed out") from exc


def _plain(fragment: str) -> str:
    """Strip tags and entities from a snippet of HTML."""
    text = re.sub(r"<[^>]+>", "", fragment)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def parse_instant_answer(payload: str) -> list[Hit]:
    """Read the DuckDuckGo Instant Answer JSON into hits.

    The API is for entities, not crawling: it answers questions like "who was
    Grace Hopper" but returns nothing for "weather in Paris" without a location
    extension. Whatever it does return is a genuine live lookup.
    """
    data = json.loads(payload)
    hits: list[Hit] = []
    abstract = (data.get("AbstractText") or "").strip()
    if abstract:
        hits.append(Hit(
            title=(data.get("Heading") or "answer").strip(),
            url=(data.get("AbstractURL") or "").strip(),
            snippet=abstract,
            source="duckduckgo",
        ))
    answer = (data.get("Answer") or "").strip()
    if answer:
        hits.append(Hit(title="quick answer", url="", snippet=answer, source="duckduckgo"))
    for topic in data.get("RelatedTopics", []):
        group = topic.get("Topics") if isinstance(topic, dict) else None
        for item in group or [topic]:
            if not isinstance(item, dict):
                continue
            text = (item.get("Text") or "").strip()
            if text:
                hits.append(Hit(
                    title=text.split(" - ")[0][:80],
                    url=(item.get("FirstURL") or "").strip(),
                    snippet=text,
                    source="duckduckgo",
                ))
    return hits


def instant_answer(query: str) -> list[Hit]:
    return parse_instant_answer(_get(DDG_API.format(query=urllib.parse.quote(query))))


def parse_wiki_search(payload: str, limit: int = 5) -> list[Hit]:
    """Read the list=search JSON payload into hits."""
    data = json.loads(payload)
    hits: list[Hit] = []
    for item in data.get("query", {}).get("search", [])[:limit]:
        title = item.get("title", "")
        if not title:
            continue
        slug = urllib.parse.quote(title.replace(" ", "_"))
        hits.append(Hit(
            title=title,
            url=f"https://en.wikipedia.org/wiki/{slug}",
            snippet=_plain(item.get("snippet", "")),
            source="wikipedia",
        ))
    return hits


def wiki_search(query: str, limit: int = 5) -> list[Hit]:
    url = WIKI_API.format(limit=limit, query=urllib.parse.quote(query))
    return parse_wiki_search(_get(url), limit=limit)


def wiki_summary(title: str) -> tuple[str, str, str]:
    """Return (title, extract, url) for an article."""
    slug = urllib.parse.quote(title.replace(" ", "_"))
    data = json.loads(_get(WIKI_SUMMARY.format(title=slug)))
    if data.get("type") == "disambiguation":
        raise WebError(f"{title!r} is a disambiguation page; try a more specific name")
    extract = (data.get("extract") or "").strip()
    if not extract:
        raise WebError(f"no summary for {title!r}")
    page = data.get("content_urls", {}).get("desktop", {}).get("page", "")
    return data.get("title", title), extract, page


def search(query: str, limit: int = 5) -> list[Hit]:
    """Instant answers first, then Wikipedia, so a plain question works."""
    hits: list[Hit] = []
    failures: list[str] = []
    for lookup in (instant_answer, wiki_search):
        try:
            if lookup is wiki_search:
                hits.extend(lookup(query, limit=limit))
            else:
                hits.extend(lookup(query))
        except WebError as exc:
            failures.append(str(exc))
    if not hits:
        if failures:
            raise WebError(f"search unavailable: {failures[0]}")
        raise WebError(f"nothing found for {query!r}")
    return hits[:limit]