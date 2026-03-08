"""
web_search_tool.py
------------------
100% FREE web search using DuckDuckGo — no API key, no account, no cost.

MEMORY STRATEGY
===============
Results are cached in memory["web_cache"] as {query_str → result_list}.
Trigger mechanism:
  if query in memory["web_cache"]:   # cache hit → zero network calls
      return cached_result
  else:                              # cache miss → search, then store
      results = ddg_search(query)
      memory["web_cache"][query] = results

This deduplicates searches across the recursive ACTION loop. If the
planner generates two tasks with the same query (e.g. a retry), the
second call is served from memory with no latency or rate-limit risk.

FALLBACK CHAIN
==============
  1. DuckDuckGo text search   (primary)
  2. DuckDuckGo news search   (if text returns nothing)
  3. Graceful error response  (if library unavailable or rate-limited)

IMPROVEMENTS OVER ORIGINAL
===========================
1. cache_hits counter updated in memory for observability.
2. Result content truncated to configurable DDG_CONTENT_CHARS.
3. Backoff is configurable via DDG_BACKOFF_S env var.
4. All search results include a 'source' field for attribution.
5. Full timing logged for network latency diagnostics.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

DDG_MAX_RESULTS   = int(os.getenv("DDG_MAX_RESULTS",   "5"))
DDG_CONTENT_CHARS = int(os.getenv("DDG_CONTENT_CHARS", "600"))
_BACKOFF_S        = float(os.getenv("DDG_BACKOFF_S",   "2.0"))


# ── DuckDuckGo search functions ───────────────────────────────────

def _ddg_text_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """
    Primary: DuckDuckGo text search via duckduckgo-search library.

    Args:
        query:       Search query string.
        max_results: Maximum number of results to return.

    Returns:
        List of {title, url, content, source} dicts.
    """
    from duckduckgo_search import DDGS

    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(query, max_results=max_results):
            results.append({
                "title":   r.get("title", ""),
                "url":     r.get("href", ""),
                "content": r.get("body", "")[:DDG_CONTENT_CHARS],
                "source":  "ddg_text",
            })
    return results


def _ddg_news_search(query: str, max_results: int) -> List[Dict[str, str]]:
    """
    Fallback: DuckDuckGo news search — useful for recent events.

    Returns:
        List of {title, url, content, source, date} dicts.
    """
    from duckduckgo_search import DDGS

    results = []
    with DDGS() as ddgs:
        for r in ddgs.news(query, max_results=max_results):
            results.append({
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "content": r.get("body", r.get("excerpt", ""))[:DDG_CONTENT_CHARS],
                "source":  r.get("source", "ddg_news"),
                "date":    r.get("date", ""),
            })
    return results


def _search_with_retry(query: str, max_results: int) -> List[Dict[str, str]]:
    """
    Try text search first; fall back to news on empty result or error.
    One automatic retry with exponential backoff on rate-limit exceptions.

    Args:
        query:       Search query.
        max_results: Maximum results to return.

    Returns:
        List of result dicts (may be empty on persistent failure).

    Raises:
        Exception: on non-rate-limit errors after exhausting retries.
    """
    for attempt in range(2):
        try:
            t0      = time.perf_counter()
            results = _ddg_text_search(query, max_results)
            elapsed = round((time.perf_counter() - t0) * 1000, 1)
            if results:
                logger.info(
                    "web_search_tool: text search returned %d results in %.0fms",
                    len(results), elapsed,
                )
                return results

            # Empty result — try news as fallback
            logger.debug("web_search_tool: text search returned 0 results, trying news")
            news = _ddg_news_search(query, max_results)
            if news:
                logger.info(
                    "web_search_tool: news search returned %d results in %.0fms",
                    len(news), elapsed,
                )
                return news

            return []

        except Exception as exc:
            err_str = str(exc).lower()
            is_rate_limit = "ratelimit" in err_str or "202" in err_str or "429" in err_str

            if is_rate_limit and attempt == 0:
                logger.warning(
                    "web_search_tool: rate-limited, backing off %.1fs before retry",
                    _BACKOFF_S,
                )
                time.sleep(_BACKOFF_S)
                continue

            logger.error(
                "web_search_tool: search error on attempt %d: %s",
                attempt + 1, exc,
            )
            raise

    return []


# ── Execute (tool entry point) ─────────────────────────────────────

def execute(args: Dict[str, Any], memory: Dict) -> Tuple[str, Dict]:
    """
    Entry point called by executor._dispatch().

    Caching: results stored in memory["web_cache"][query] so identical
    queries within a session incur zero network cost.

    Args:
        args:   Must contain "query". Optional "max_results" overrides default.
        memory: Current MemoryStore dict. Returns updated copy.

    Returns:
        (result_json_str, updated_memory)
    """
    query       = args.get("query", "").strip()
    max_results = int(args.get("max_results", DDG_MAX_RESULTS))

    if not query:
        logger.warning("web_search_tool: empty query received")
        return json.dumps({"error": "Empty query provided"}), memory

    web_cache: Dict = dict(memory.get("web_cache", {}))

    # Cache hit
    if query in web_cache:
        cache_hits = dict(memory.get("cache_hits", {}))
        cache_hits["web_cache"] = cache_hits.get("web_cache", 0) + 1
        memory = {**memory, "cache_hits": cache_hits}
        logger.info(
            "web_search_tool: cache HIT for %r (hits=%d)",
            query, cache_hits["web_cache"],
        )
        return json.dumps(web_cache[query], indent=2, ensure_ascii=False), memory

    # Cache miss — perform live search
    logger.info("web_search_tool: searching DuckDuckGo for %r (max=%d)", query, max_results)
    t0 = time.perf_counter()

    try:
        results = _search_with_retry(query, max_results)
    except ImportError:
        logger.error("duckduckgo-search not installed. Run: pip install duckduckgo-search")
        results = [{
            "title":   f"[OFFLINE] Web search unavailable for: {query}",
            "url":     "",
            "content": "Install: pip install duckduckgo-search",
            "source":  "mock",
        }]
    except Exception as exc:
        logger.error("web_search_tool: unrecoverable error: %s", exc)
        results = [{
            "title":   "Search error",
            "url":     "",
            "content": str(exc),
            "source":  "error",
        }]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info(
        "web_search_tool: completed query=%r results=%d elapsed=%.0fms",
        query, len(results), elapsed_ms,
    )

    # Store in cache
    web_cache[query] = results
    memory = {**memory, "web_cache": web_cache}

    return json.dumps(results, indent=2, ensure_ascii=False), memory
