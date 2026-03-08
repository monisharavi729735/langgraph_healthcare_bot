"""
user_data_tool.py
-----------------
Trigger-based, lazy-loading tool for patient health JSON data.

MEMORY STRATEGY
===============
Two-level caching for JSON files of 1,000–2,000 lines:

Level 1 — Global user index (trigger: all_users_loaded)
  On first call, ALL user records are loaded from disk and indexed by user_id.
    memory["user_index"]        = {user_id → full JSON}
    memory["patient_index"]     = {user_id → summary}   (shared with patient_lookup_tool)
    memory["all_users_loaded"]  = True
  Subsequent calls skip disk I/O entirely — O(1) dict lookup.

Level 2 — Per-user chunk cache (trigger: cache_key not in memory)
  On first query for a specific user, their JSON is flattened into
  [{key, value}] pairs, then chunked into pages of CHUNK_SIZE (default 50).
    memory[f"user_chunks_{user_id}"] = List[List[Dict]]
    memory[f"user_raw_{user_id}"]    = raw JSON dict
  Search scans pages sequentially and short-circuits at top_k hits.

SEARCH STRATEGY
===============
  1. Keyword match on flattened key path   (e.g. "resting_heart_rate")
  2. Keyword match on serialised value     (e.g. "72")
  3. Early exit when top_k hits found      (avoids full scan on large data)
  4. Fallback to top-level keys            (gives LLM structural context)

IMPROVEMENTS OVER ORIGINAL
===========================
1. cache_hits counter incremented in memory for observability.
2. _flatten handles deeply nested structures more robustly.
3. search_user_data returns a structured result dict with metadata.
4. execute() logs timing for both disk load and search phases.
5. search supports multi-term queries (all terms must match).
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

CHUNK_SIZE       = int(os.getenv("CHUNK_SIZE",           "50"))
MULTI_USER_PATH  = os.getenv("MULTI_USER_DATA_PATH",     "data/users.json")
SINGLE_USER_PATH = os.getenv("USER_DATA_PATH",           "data/example.json")
DEFAULT_TOP_K    = int(os.getenv("USER_DATA_TOP_K",      "20"))


# ── Flatten + chunk ───────────────────────────────────────────────

def _flatten(obj: Any, prefix: str = "", max_depth: int = 12) -> List[Dict[str, Any]]:
    """
    Recursively flatten nested JSON into [{key, value}] pairs.

    Handles dicts, lists, and scalar values. Skips None values.
    max_depth prevents runaway recursion on pathological inputs.

    Example:
      {"metadata": {"name": "Aryan", "age": 28}}
      → [{"key": "metadata.name", "value": "Aryan"},
         {"key": "metadata.age",  "value": 28}]

    Args:
        obj:       JSON-parsed Python object.
        prefix:    Dot-path prefix accumulated via recursion.
        max_depth: Maximum recursion depth before truncation.

    Returns:
        List of {"key": str, "value": Any} dicts.
    """
    items: List[Dict[str, Any]] = []

    if max_depth <= 0:
        items.append({"key": prefix, "value": str(obj)[:200]})
        return items

    if isinstance(obj, dict):
        for k, v in obj.items():
            if v is None:
                continue
            full_key = f"{prefix}.{k}" if prefix else k
            if isinstance(v, (dict, list)):
                items.extend(_flatten(v, full_key, max_depth - 1))
            else:
                items.append({"key": full_key, "value": v})

    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            if v is None:
                continue
            items.extend(_flatten(v, f"{prefix}[{i}]", max_depth - 1))

    elif obj is not None:
        items.append({"key": prefix, "value": obj})

    return items


def _chunk(flat_items: List[Dict]) -> List[List[Dict]]:
    """Slice flat items into pages of CHUNK_SIZE."""
    return [
        flat_items[i: i + CHUNK_SIZE]
        for i in range(0, len(flat_items), CHUNK_SIZE)
    ]


# ── Disk loaders ──────────────────────────────────────────────────

def _load_all_users_from_disk() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Load the user data file from disk (called at most once per session).

    Supports:
      - data/users.json  (multi-user list format)
      - data/example.json (single-user fallback)

    Returns:
        (user_index, patient_index)
          user_index:    {user_id → full user JSON dict}
          patient_index: {user_id → lightweight summary for patient_lookup_tool}

    Raises:
        FileNotFoundError: if neither data file exists.
    """
    t0 = time.perf_counter()

    if os.path.exists(MULTI_USER_PATH):
        path = MULTI_USER_PATH
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        users_list = data.get("users", [])
    elif os.path.exists(SINGLE_USER_PATH):
        path = SINGLE_USER_PATH
        logger.warning(
            "user_data_tool: multi-user file not found at %s, falling back to %s",
            MULTI_USER_PATH, path,
        )
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        users_list = [data]
    else:
        raise FileNotFoundError(
            f"No data file found. Expected {MULTI_USER_PATH} or {SINGLE_USER_PATH}. "
            "Set MULTI_USER_DATA_PATH or USER_DATA_PATH env vars to override."
        )

    user_index:    Dict[str, Any] = {}
    patient_index: Dict[str, Any] = {}

    for u in users_list:
        root = u.get("long_term_memory_supabase", u)
        uid  = root.get("user_id", "unknown")
        meta = root.get("metadata", {})
        mp   = root.get("master_profile", {})
        user_index[uid] = u
        patient_index[uid] = {
            "user_id":  uid,
            "name":     meta.get("name", "Unknown"),
            "age":      meta.get("age", "—"),
            "gender":   meta.get("gender", "—"),
            "goal":     mp.get("primary_goal", "—"),
            "location": meta.get("location", "—"),
        }

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    logger.info(
        "user_data_tool: loaded %d users from %s in %.0fms (CHUNK_SIZE=%d)",
        len(user_index), path, elapsed_ms, CHUNK_SIZE,
    )
    return user_index, patient_index


# ── Search ────────────────────────────────────────────────────────

def search_user_data(
    query:  str,
    raw:    Optional[Dict[str, Any]],
    chunks: List[List[Dict]],
    top_k:  int = DEFAULT_TOP_K,
) -> str:
    """
    Multi-term keyword search across chunked KV pages.

    Supports space-separated query terms — ANY term matching either
    the key path or the serialised value for an item to be included (OR logic).
    This enables multi-metric queries like "resting_heart_rate hrv" where metrics
    are in different parts of the JSON structure.
    Scans pages sequentially and exits as soon as top_k hits are found.
    Falls back to top-level keys if no hits found.

    Args:
        query:  Natural language or keyword query string.
        raw:    Raw user JSON dict (used for fallback key listing).
        chunks: List of KV page lists (from _chunk(_flatten(raw))).
        top_k:  Maximum number of hits to return.

    Returns:
        JSON string of hit dicts and metadata summary.
    """
    terms = [t.strip().lower() for t in query.lower().split() if t.strip()]
    if not terms:
        terms = [""]  # match everything if query is empty

    hits: List[Dict] = []

    for chunk in chunks:
        for item in chunk:
            key_str = item["key"].lower()
            val_str = str(item["value"]).lower()
            combined = key_str + " " + val_str
            # Use OR logic: match if ANY term is found (enables multi-metric queries)
            if any(term in combined for term in terms):
                hits.append(item)
                if len(hits) >= top_k:
                    break
        if len(hits) >= top_k:
            break

    if not hits and raw:
        # Fallback: surface top-level keys so the LLM knows data structure
        hits = [
            {"key": k, "value": str(v)[:200]}
            for k, v in raw.items()
        ]
        logger.debug(
            "user_data_tool: no hits for %r — returning %d top-level keys",
            query, len(hits),
        )

    result = {
        "query":      query,
        "hit_count":  len(hits),
        "results":    hits,
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


# ── Execute (tool entry point) ─────────────────────────────────────

def execute(args: Dict[str, Any], memory: Dict) -> Tuple[str, Dict]:
    """
    Entry point called by executor._dispatch().

    TRIGGER FLOW (two levels):
    1. if not memory["all_users_loaded"]  →  load entire user index from disk
    2. if cache_key not in memory         →  flatten + chunk this user's data

    Both conditions are True at most once per user per session.
    All subsequent calls are pure in-memory operations (O(1)).

    Args:
        args:   Must contain "user_id" (injected by executor) and "query".
        memory: Current MemoryStore dict. Returns updated copy.

    Returns:
        (result_json_str, updated_memory)
    
    Raises:
        ValueError: if user_id is missing or "unknown" — indicates patient context
                   not loaded yet. Planner should run patient_lookup_tool first.
    """
    query   = args.get("query", "").strip()
    user_id = args.get("user_id", "unknown")   # injected by executor

    # ── Validate user_id before proceeding ─────────────────────────
    if not user_id or user_id == "unknown":
        raise ValueError(
            "No patient loaded. Use patient_lookup_tool to select a patient first."
        )

    logger.info(
        "user_data_tool: execute user=%s query=%r",
        user_id, query,
    )

    # ── Level 1: Load global user index (once per session) ────────
    if not memory.get("all_users_loaded"):
        logger.info("user_data_tool: TRIGGER — loading all users from disk")
        try:
            user_index, patient_index = _load_all_users_from_disk()
        except FileNotFoundError as exc:
            logger.error("user_data_tool: disk load failed: %s", exc)
            return json.dumps({"error": str(exc)}), memory

        memory = {
            **memory,
            "all_users_loaded": True,
            "user_index":       user_index,
            "patient_index":    patient_index,
        }
    else:
        # Increment cache hit counter
        cache_hits = dict(memory.get("cache_hits", {}))
        cache_hits["user_index"] = cache_hits.get("user_index", 0) + 1
        memory = {**memory, "cache_hits": cache_hits}
        logger.debug("user_data_tool: global index cache HIT (hits=%d)", cache_hits["user_index"])
        user_index = memory["user_index"]

    # ── Level 2: Flatten + chunk this user's data (once per user) ─
    cache_key = f"user_chunks_{user_id}"

    if cache_key not in memory:
        if user_id not in user_index:
            available = sorted(user_index.keys())
            logger.warning(
                "user_data_tool: user_id=%r not found. Available: %s",
                user_id, available,
            )
            result = json.dumps({
                "error":     f"User '{user_id}' not found in the data file.",
                "available": available,
                "hint":      "Use patient_lookup_tool to find the correct user_id.",
            })
            return result, memory

        logger.info("user_data_tool: TRIGGER — chunking data for user %s", user_id)
        t0 = time.perf_counter()

        user_raw    = user_index[user_id]
        flat_items  = _flatten(user_raw)
        user_chunks = _chunk(flat_items)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        logger.info(
            "user_data_tool: %s → %d KV pairs → %d chunks of %d in %.0fms",
            user_id, len(flat_items), len(user_chunks), CHUNK_SIZE, elapsed_ms,
        )

        memory = {
            **memory,
            cache_key:                user_chunks,
            f"user_raw_{user_id}":    user_raw,
        }
    else:
        cache_hits = dict(memory.get("cache_hits", {}))
        key_name   = f"user_chunks_{user_id}"
        cache_hits[key_name] = cache_hits.get(key_name, 0) + 1
        memory = {**memory, "cache_hits": cache_hits}
        logger.debug(
            "user_data_tool: chunk cache HIT for %s (hits=%d)",
            user_id, cache_hits[key_name],
        )

    user_chunks = memory[cache_key]
    user_raw    = memory.get(f"user_raw_{user_id}")

    # ── Search ─────────────────────────────────────────────────────
    t0     = time.perf_counter()
    result = search_user_data(query, user_raw, user_chunks)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    hit_count = json.loads(result).get("hit_count", 0)
    logger.info(
        "user_data_tool: search complete user=%s query=%r hits=%d elapsed=%.0fms",
        user_id, query, hit_count, elapsed_ms,
    )

    return result, memory
