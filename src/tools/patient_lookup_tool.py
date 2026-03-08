"""
patient_lookup_tool.py
----------------------
Resolves a patient name or ID from natural language into a confirmed user_id.

MEMORY STRATEGY
===============
Uses the shared patient_index in memory (populated by user_data_tool or
by this tool's own disk load). Avoids duplicate disk reads — if user_data_tool
has already run, patient_lookup_tool gets the index for free.

Trigger:
  if not memory.get("all_users_loaded"):   # index not yet in memory
      load from disk, populate user_index + patient_index + all_users_loaded
  else:
      patient_index = memory["patient_index"]   # O(1) lookup

SCORING
=======
Match quality is scored so the best candidate is returned first:
  Exact user_id match        → 100 pts
  Partial ID match (prefix)  → 60 pts
  Exact full name (case-ins) → 90 pts
  All query words match name → 70 pts
  Any query word matches     → 40 pts

Returns one of three shapes:
  {found: true,  confirmed: true,  patient: {...}}       — single clear match
  {found: true,  confirmed: false, candidates: [...]}    — ambiguous, ask to clarify
  {found: false, all_patients: [...]}                    — no match found

IMPROVEMENTS OVER ORIGINAL
===========================
1. Scoring considers ID prefix match separately from substring match.
2. cache_hits counter updated for observability.
3. Result includes score field (visible to LLM for confidence indication).
4. All disk loading uses the shared _load_index_from_disk helper
   consistent with user_data_tool to prevent divergence.
5. all_patients list limited to 20 entries to avoid token bloat.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Tuple

logger = logging.getLogger(__name__)

MULTI_USER_PATH  = os.getenv("MULTI_USER_DATA_PATH", "data/users.json")
SINGLE_USER_PATH = os.getenv("USER_DATA_PATH",       "data/example.json")
MAX_CANDIDATES   = int(os.getenv("LOOKUP_MAX_CANDIDATES", "5"))

# Filler words to strip before scoring (layer 2 defence)
_FILLER_WORDS = {
    "load", "show", "switch", "patient", "me", "to", "the",
    "a", "is", "get", "fetch", "lookup", "find", "retrieve",
}


def _strip_fillers(query: str) -> str:
    """
    Remove common filler words from query before scoring.
    
    Handles both:
      - "load patient NL-9982" → "NL-9982"
      - "switch to Aryan Mehta" → "Aryan Mehta"
    
    Args:
        query: Raw query string (typically from LLM args).
    
    Returns:
        Query with filler words removed, rejoined by spaces.
    """
    tokens = query.lower().split()
    clean = [t for t in tokens if t not in _FILLER_WORDS]
    return " ".join(clean).strip()


def _load_index_from_disk() -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    Fallback disk load — used only when patient_lookup_tool is called
    before user_data_tool has run. Populates both user_index and patient_index
    so subsequent calls to user_data_tool also share the cache.

    Returns:
        (user_index, patient_index) — empty dicts if no file found.
    """
    if os.path.exists(MULTI_USER_PATH):
        with open(MULTI_USER_PATH, encoding="utf-8") as f:
            data = json.load(f)
        users_list = data.get("users", [])
    elif os.path.exists(SINGLE_USER_PATH):
        logger.warning(
            "patient_lookup_tool: multi-user file not found, falling back to %s",
            SINGLE_USER_PATH,
        )
        with open(SINGLE_USER_PATH, encoding="utf-8") as f:
            data = json.load(f)
        users_list = [data]
    else:
        logger.error(
            "patient_lookup_tool: no data file found at %s or %s",
            MULTI_USER_PATH, SINGLE_USER_PATH,
        )
        return {}, {}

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

    logger.info(
        "patient_lookup_tool: loaded %d patients from disk",
        len(patient_index),
    )
    return user_index, patient_index


def _score(query: str, record: Dict) -> int:
    """
    Score a patient record against the query string.

    Higher score = better match. Returns 0 if no match found.

    Scoring tiers:
      100 — exact user_id match
       90 — exact full name match (case-insensitive)
       70 — all query words present in name
       60 — ID starts with or contains query
       40 — any single query word present in name
    """
    q     = query.lower().strip()
    name  = record.get("name", "").lower()
    uid   = record.get("user_id", "").lower()
    score = 0

    if q == uid:
        score += 100
    elif uid.startswith(q) or q in uid:
        score += 60

    if q == name:
        score += 90
    elif all(part in name for part in q.split()):
        score += 70
    elif any(part in name for part in q.split()):
        score += 40

    return score


def execute(args: Dict[str, Any], memory: Dict) -> Tuple[str, Dict]:
    """
    Entry point called by executor._dispatch().

    Trigger: if all_users_loaded is False, loads from disk and populates
    both user_index and patient_index so other tools benefit immediately.

    Args:
        args:   Must contain "query" (patient name or ID string).
        memory: Current MemoryStore dict. Returns updated copy.

    Returns:
        (result_json_str, updated_memory)
    
    Raises:
        ValueError: if query is empty or missing.
    """
    raw_query = args.get("query", "").strip()
    if not raw_query:
        raise ValueError("Patient query is required (name or ID)")

    # Layer 2: Strip filler words server-side (defence against LLM producing "load patient NL-9982")
    query = _strip_fillers(raw_query)
    if not query:
        query = raw_query  # Fallback if stripping removed everything
    
    logger.info("patient_lookup_tool: looking up %r (stripped from %r)", query, raw_query)

    # ── Trigger: ensure patient index is in memory ─────────────────
    if not memory.get("all_users_loaded"):
        logger.info("patient_lookup_tool: TRIGGER — loading patient index from disk")
        user_index, patient_index = _load_index_from_disk()
        memory = {
            **memory,
            "all_users_loaded": True,
            "user_index":       user_index,
            "patient_index":    patient_index,
        }
    else:
        cache_hits = dict(memory.get("cache_hits", {}))
        cache_hits["patient_index"] = cache_hits.get("patient_index", 0) + 1
        memory = {**memory, "cache_hits": cache_hits}
        logger.debug(
            "patient_lookup_tool: patient index cache HIT (hits=%d)",
            cache_hits["patient_index"],
        )
        patient_index = memory.get("patient_index", {})

    # ── Score all patients against query ──────────────────────────
    scored = [
        (uid, _score(query, rec), rec)
        for uid, rec in patient_index.items()
    ]
    scored = [(uid, s, r) for uid, s, r in scored if s > 0]
    scored.sort(key=lambda x: x[1], reverse=True)

    # Take top candidates (limited to avoid token bloat)
    top_scored = scored[:MAX_CANDIDATES]
    results    = [{**r, "match_score": s} for _, s, r in top_scored]

    logger.info(
        "patient_lookup_tool: query=%r → %d candidates (top score=%d)",
        query,
        len(results),
        top_scored[0][1] if top_scored else 0,
    )

    if not results:
        all_pts = [
            {"user_id": v["user_id"], "name": v["name"]}
            for v in list(patient_index.values())[:20]  # limit to 20
        ]
        return json.dumps({
            "found":        False,
            "query":        query,
            "message":      f"No patient matching '{query}' found.",
            "all_patients": all_pts,
        }), memory

    top_uid, top_score, top_rec = top_scored[0]

    # Confirmed if: exact ID match, exact name match, or only one candidate
    is_confirmed = (
        top_rec.get("name", "").lower() == query.lower()
        or top_rec.get("user_id", "").lower() == query.lower()
        or top_score >= 90
        or len(results) == 1
    )

    if is_confirmed:
        logger.info(
            "patient_lookup_tool: CONFIRMED %s (score=%d)",
            top_uid, top_score,
        )
        return json.dumps({
            "found":       True,
            "confirmed":   True,
            "patient":     {**top_rec, "match_score": top_score},
        }), memory

    logger.info(
        "patient_lookup_tool: AMBIGUOUS — %d candidates for %r",
        len(results), query,
    )
    return json.dumps({
        "found":      True,
        "confirmed":  False,
        "candidates": results,
        "message":    f"Found {len(results)} patients matching '{query}'. Please clarify.",
    }), memory
