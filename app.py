"""
app.py
------
Streamlit UI for the LangGraph Health AI Agent.

Patient identification is done conversationally — the bot asks which
clinician wants to review and resolves the patient from the response.
No dropdown or manual user selection in the UI.

IMPROVEMENTS OVER ORIGINAL
===========================
1. Per-message memory_stats panel: cache hits, tool timings, error counts.
2. Sidebar shows performance metrics (avg tool latency, cache hit rates).
3. Confidence badge shown next to intent in the agent trace.
4. Better error UX: full trace on unexpected crashes.
5. Observability tab in sidebar: memory keys loaded, chunk counts.
6. Session stats (total queries, total tool calls, total elapsed).
7. Cleaner spinner text showing which tool is running.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import uuid
from typing import Any, Dict, List, Optional

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Configure logging for terminal output ──────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)

# Suppress noisy loggers in Streamlit context
for _mod in ("httpx", "httpcore", "urllib3", "duckduckgo_search"):
    logging.getLogger(_mod).setLevel(logging.WARNING)

st.set_page_config(
    page_title="Health AI Agent",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── LLM provider status check ─────────────────────────────────────
import requests as _requests
from src.llm_provider import provider_status as _provider_status

_pstatus = _provider_status()
_ollama_url      = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_planner_model   = os.getenv("PLANNER_MODEL",   "qwen2.5:1.5b")
_responder_model = os.getenv("RESPONDER_MODEL",  "qwen2.5:3b")
_active_provider = _pstatus["active_provider"]

if _active_provider == "gemini":
    # Gemini is configured — show status but don't block on Ollama
    st.sidebar.success(f"🤖 LLM: Gemini ({_pstatus['gemini_model']})", icon="✨")
else:
    # Gemini not configured (or no key) — check Ollama is running
    try:
        _r = _requests.get(f"{_ollama_url}/api/tags", timeout=3)
        _available_models = [m["name"] for m in _r.json().get("models", [])]
        _missing = [m for m in [_planner_model, _responder_model] if m not in _available_models]
        if _missing:
            st.warning(
                f"⚠️ Missing Ollama models: {', '.join(_missing)}\n\n"
                + "\n".join([f"Run: `ollama pull {m}`" for m in _missing])
                + f"\n\nAvailable: {', '.join(_available_models) or 'none'}"
            )
    except Exception:
        st.error(
            "⚠️ **Ollama is not running** and no Gemini key is configured.\n\n"
            "Either:\n"
            "• Set GEMINI_API_KEY in .env and USE_GEMINI_API=true\n"
            "• Or run `ollama serve` and `ollama pull qwen2.5:1.5b`\n\n"
            f"Ollama expected at: `{_ollama_url}`"
        )
        st.stop()


# ── Graph (cached — avoids recompile on every Streamlit rerun) ─────
@st.cache_resource(show_spinner="Initialising agent graph…")
def load_graph():
    from src.graph.workflow import GRAPH
    from src.state.graph_state import initial_state
    return GRAPH, initial_state

GRAPH, initial_state = load_graph()


# ── User index (cached — loaded from disk once per server start) ───
@st.cache_data(show_spinner=False)
def load_all_users(path: str = "data/users.json") -> dict:
    """Build a lightweight summary index for sidebar display."""
    fallback = "data/example.json"
    try:
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            users_list = data.get("users", [])
        elif os.path.exists(fallback):
            with open(fallback, encoding="utf-8") as f:
                data = json.load(f)
            users_list = [data]
        else:
            return {}

        index = {}
        for u in users_list:
            root = u.get("long_term_memory_supabase", u)
            uid  = root.get("user_id", "unknown")
            meta = root.get("metadata", {})
            mp   = root.get("master_profile", {})
            bvb  = mp.get("biological_vitals_baseline", {})
            rc   = bvb.get("respiratory_cardiac", {})
            sv   = bvb.get("structural", {})
            index[uid] = {
                "name":     meta.get("name", "Unknown"),
                "age":      meta.get("age", "—"),
                "gender":   meta.get("gender", "—"),
                "location": meta.get("location", "—"),
                "blood":    meta.get("blood_group", "—"),
                "tier":     meta.get("membership_tier", "—"),
                "goal":     mp.get("primary_goal", "—"),
                "rhr":      rc.get("resting_heart_rate_bpm", "—"),
                "vo2":      rc.get("vo2_max", "—"),
                "bp":       rc.get("resting_bp", "—"),
                "bmi":      sv.get("bmi", "—"),
                "weight":   sv.get("base_weight_kg", "—"),
                "body_fat": sv.get("body_fat_pct", "—"),
            }
        return index
    except Exception as exc:
        logging.getLogger(__name__).warning("load_all_users failed: %s", exc)
        return {}

ALL_USERS = load_all_users()


# ── Session state initialisation ──────────────────────────────────
_DEFAULTS = {
    "messages":       [],
    "session_id":     str(uuid.uuid4())[:8],
    "active_patient": None,
    "session_stats": {
        "total_queries":    0,
        "total_tool_calls": 0,
        "total_elapsed_s":  0.0,
        "intents":          {},
    },
    "last_memory_stats": {},
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ── PATIENT_LOADED signal parser ──────────────────────────────────
_PATIENT_RE = re.compile(r"PATIENT_LOADED:(\{.*?\})", re.DOTALL)


def extract_patient_signal(answer: str):
    """
    The responder appends a structured marker when confirming a patient:
      PATIENT_LOADED:{"user_id":"NL-9983","name":"Vikram",...}

    Returns (clean_answer_text, patient_dict_or_None).
    """
    m = _PATIENT_RE.search(answer)
    if not m:
        return answer, None
    try:
        patient = json.loads(m.group(1))
    except json.JSONDecodeError:
        return answer, None
    clean = answer[: m.start()].strip()
    return clean, patient


def apply_patient_signal(patient: dict) -> None:
    """Merge the identified patient into the full ALL_USERS profile."""
    uid    = patient.get("user_id", "unknown")
    full   = ALL_USERS.get(uid, {})
    merged = {**patient, **full}   # full profile overrides minimal responder payload
    st.session_state.active_patient = merged


# ── Core query runner ──────────────────────────────────────────────
def run_query(user_input: str) -> dict:
    """
    Execute a single user message through the LangGraph workflow.

    Returns a result dict with answer, intent, performance stats, and task trace.
    Updates st.session_state.last_memory_stats for the sidebar observability panel.
    """
    session_id = st.session_state.session_id
    patient    = st.session_state.active_patient or {}
    uid        = patient.get("user_id", "unknown")

    state = initial_state(
        uid, session_id, user_input,
        user_name=    patient.get("name",     ""),
        user_age=     patient.get("age",      "unknown"),
        user_gender=  patient.get("gender",   "unknown"),
        user_goal=    patient.get("goal",     "General Health"),
        user_location=patient.get("location", ""),
    )

    t0     = time.time()
    result = GRAPH.invoke(state)
    elapsed = round(time.time() - t0, 2)

    answer = result.get("final_answer", "No answer generated.")
    answer, patient_signal = extract_patient_signal(answer)
    if patient_signal:
        apply_patient_signal(patient_signal)

    tasks    = result.get("tasks", [])
    task_log = result.get("task_log", [])
    memory   = result.get("memory", {})
    meta     = result.get("metadata", {})

    tasks_done = sum(1 for t in tasks if t.get("status") == "done")
    tasks_fail = sum(1 for t in tasks if t.get("status") == "failed")
    tool_count = meta.get("tool_call_count", 0)
    confidence = result.get("confidence", 0.0)

    # Update session stats
    stats = st.session_state.session_stats
    stats["total_queries"]    += 1
    stats["total_tool_calls"] += tool_count
    stats["total_elapsed_s"]  = round(stats["total_elapsed_s"] + elapsed, 2)
    intent = result.get("intent", "unknown")
    stats["intents"][intent]  = stats["intents"].get(intent, 0) + 1

    # Persist memory stats for sidebar observability panel
    st.session_state.last_memory_stats = {
        "users_loaded":     len(memory.get("user_index", {})),
        "web_cache":        len(memory.get("web_cache", {})),
        "computation_cache": len(memory.get("computation_cache", {})),
        "cache_hits":       memory.get("cache_hits", {}),
        "tool_timings":     memory.get("tool_timings", {}),
        "error_counts":     memory.get("error_counts", {}),
    }

    return {
        "answer":       answer,
        "intent":       intent,
        "confidence":   confidence,
        "phase":        result.get("phase", ""),
        "tasks_done":   tasks_done,
        "tasks_failed": tasks_fail,
        "tool_calls":   tool_count,
        "elapsed_s":    elapsed,
        "reasoning":    meta.get("plan_reasoning", ""),
        "planner_ms":   meta.get("planner_elapsed", 0),
        "responder_ms": meta.get("responder_elapsed", 0),
        "task_detail": [
            {
                "tool":       e.get("tool", ""),
                "status":     e.get("status", "done"),
                "desc":       e.get("desc", "")[:90],
                "result_snippet": e.get("result", "")[:200],
                "elapsed_ms": e.get("elapsed_ms"),
            }
            for e in task_log
        ],
    }


# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🩺 Health AI Agent")
    _prov_label = f"Gemini ({_pstatus['gemini_model']})" if _active_provider == "gemini" else f"Ollama {_planner_model}+{_responder_model}"
    st.caption(f"LangGraph · {_prov_label} · DuckDuckGo")
    st.divider()

    patient = st.session_state.active_patient
    if patient:
        # ── Active patient card ────────────────────────────────────
        st.markdown(f"### 👤 {patient.get('name', 'Patient')}")
        st.caption(f"ID: `{patient.get('user_id', '—')}`")

        c1, c2 = st.columns(2)
        with c1:
            st.metric("Age",        patient.get("age",      "—"))
            st.metric("BMI",        patient.get("bmi",      "—"))
            st.metric("Resting HR", f"{patient.get('rhr', '—')} bpm")
        with c2:
            st.metric("VO₂ Max",   patient.get("vo2",      "—"))
            st.metric("Body Fat",  f"{patient.get('body_fat', '—')}%")
            st.metric("Weight",    f"{patient.get('weight', '—')} kg")

        st.caption(f"📍 {patient.get('location', '—')}")
        st.caption(f"🩸 Blood: {patient.get('blood', '—')}")
        st.caption(f"🎯 Goal: {patient.get('goal', '—')}")
        st.caption(f"⭐ Tier: {patient.get('tier', '—')}")

        st.divider()

        # ── Quick queries ──────────────────────────────────────────
        st.markdown("### ⚡ Quick Queries")
        SUGGESTED = [
            "What is the resting heart rate and HRV?",
            "What are the upcoming appointments?",
            "What are the patient's allergies?",
            "What is the VO2 max?",
            "Calculate the BMI",
            "Show latest cardiovascular readings",
            "Latest research on intermittent fasting",
            "What are the fitness PRs?",
        ]
        for q in SUGGESTED:
            if st.button(q, key=f"qbtn_{q[:25]}", use_container_width=True):
                st.session_state["pending_input"] = q

        st.divider()

        # ── Session stats ──────────────────────────────────────────
        stats = st.session_state.session_stats
        st.markdown("### 📊 Session Stats")
        sc1, sc2 = st.columns(2)
        sc1.metric("Queries",    stats["total_queries"])
        sc2.metric("Tool calls", stats["total_tool_calls"])
        sc1.metric("Time (s)",   stats["total_elapsed_s"])
        sc2.metric("Session",    f"`{st.session_state.session_id}`")

        # ── Observability ──────────────────────────────────────────
        mem = st.session_state.last_memory_stats
        if mem:
            with st.expander("🔬 Memory & Cache", expanded=False):
                st.caption(f"Users indexed: **{mem.get('users_loaded', 0)}**")
                st.caption(f"Web cache entries: **{mem.get('web_cache', 0)}**")
                st.caption(f"Computation cache: **{mem.get('computation_cache', 0)}**")

                hits = mem.get("cache_hits", {})
                if hits:
                    st.caption("**Cache hits:**")
                    for k, v in hits.items():
                        st.caption(f"  • `{k}`: {v}")

                timings = mem.get("tool_timings", {})
                if timings:
                    st.caption("**Avg tool latency:**")
                    for tool, ms_list in timings.items():
                        avg = sum(ms_list) / len(ms_list)
                        st.caption(f"  • `{tool}`: {avg:.0f}ms avg ({len(ms_list)} calls)")

                err = mem.get("error_counts", {})
                if err:
                    st.caption("**Tool errors:**")
                    for tool, count in err.items():
                        st.caption(f"  ⚠️ `{tool}`: {count} error(s)")

        st.divider()

        if st.button("🔄 Switch patient", use_container_width=True):
            st.session_state.active_patient = None
            st.session_state.messages       = []
            st.session_state.session_id     = str(uuid.uuid4())[:8]
            st.session_state.session_stats  = _DEFAULTS["session_stats"].copy()
            st.rerun()

    else:
        # ── No patient loaded yet ──────────────────────────────────
        st.info(
            "No patient loaded yet.\n\n"
            "Type a patient **name** or **ID** in the chat to get started.\n\n"
            f"**{len(ALL_USERS)} patients** available in the system."
        )

        if ALL_USERS:
            with st.expander("📋 Available patients", expanded=False):
                for uid, info in list(ALL_USERS.items())[:15]:
                    st.caption(f"**{info['name']}** (`{uid}`) — {info.get('goal', '—')}")
                if len(ALL_USERS) > 15:
                    st.caption(f"…and {len(ALL_USERS) - 15} more")

    if st.button("🗑️ Clear conversation", use_container_width=True):
        st.session_state.messages      = []
        st.session_state.session_id    = str(uuid.uuid4())[:8]
        st.session_state.session_stats = _DEFAULTS["session_stats"].copy()
        st.rerun()


# ── Main chat area ─────────────────────────────────────────────────
st.title("🩺 Health AI Agent")
patient = st.session_state.active_patient
if patient:
    st.caption(
        f"Active patient: **{patient.get('name')}** "
        f"(`{patient.get('user_id')}`) · {patient.get('goal', '')}"
    )
else:
    st.caption(
        f"No patient loaded — tell the bot which patient to look at. "
        f"({len(ALL_USERS)} patients available)"
    )


def _render_agent_trace(meta: dict, expanded: bool = False) -> None:
    """Render the agent trace expander for a message."""
    with st.expander("🔍 Agent trace", expanded=expanded):
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Intent",      meta.get("intent", "—"))
        c2.metric("Confidence",  f"{meta.get('confidence', 0):.0%}")
        c3.metric("Tasks done",  meta.get("tasks_done", 0))
        c4.metric("Tool calls",  meta.get("tool_calls", 0))
        c5.metric("Time",        f"{meta.get('elapsed_s', 0)}s")

        if meta.get("reasoning"):
            st.caption(f"**Planner reasoning:** {meta['reasoning']}")

        timing_parts = []
        if meta.get("planner_ms"):
            timing_parts.append(f"Planner: {meta['planner_ms']:.0f}ms")
        if meta.get("responder_ms"):
            timing_parts.append(f"Responder: {meta['responder_ms']:.0f}ms")
        if timing_parts:
            st.caption(" · ".join(timing_parts))

        if meta.get("task_detail"):
            st.markdown("**Task execution:**")
            for t in meta["task_detail"]:
                icon = (
                    "✅" if t["status"] == "done"
                    else "❌" if t["status"] == "failed"
                    else "⏳"
                )
                ms_str = f" `{t['elapsed_ms']:.0f}ms`" if t.get("elapsed_ms") else ""
                st.markdown(f"{icon} **`{t['tool']}`**{ms_str} — {t['desc']}")
                if t.get("result_snippet") and t["tool"] != "summariser_tool":
                    st.code(t["result_snippet"], language="json")

        if meta.get("tasks_failed", 0) > 0:
            st.error(f"{meta['tasks_failed']} task(s) failed. Check the task execution above.")


# ── Render chat history ────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("meta"):
            _render_agent_trace(msg["meta"], expanded=False)


# ── Sidebar quick-query injection ──────────────────────────────────
pending = st.session_state.pop("pending_input", None)

# ── Chat input ─────────────────────────────────────────────────────
placeholder = (
    "Ask about the patient's data, request a web search, or run a calculation…"
    if st.session_state.active_patient
    else "Which patient would you like to look at? (name or ID)"
)
user_input = st.chat_input(placeholder) or pending

if user_input:
    with st.chat_message("user"):
        st.markdown(user_input)
    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                result = run_query(user_input)
            except Exception as exc:
                logging.getLogger(__name__).exception("run_query crashed")
                result = {
                    "answer":       f"❌ An unexpected error occurred: {exc}",
                    "intent":       "error",
                    "confidence":   0.0,
                    "phase":        "fail",
                    "tasks_done":   0,
                    "tasks_failed": 1,
                    "tool_calls":   0,
                    "elapsed_s":    0.0,
                    "reasoning":    str(exc),
                    "planner_ms":   0,
                    "responder_ms": 0,
                    "task_detail":  [],
                }

        st.markdown(result["answer"])
        _render_agent_trace(result, expanded=False)

    st.session_state.messages.append({
        "role":    "assistant",
        "content": result["answer"],
        "meta":    result,
    })

    # Sidebar will refresh automatically on next user interaction.
    # We removed the forced st.rerun() here because it was causing a race
    # where the session state appeared to reset before the next query
    # could read the newly-set active_patient. The PATIENT_LOADED marker
    # is now emitted deterministically (see responder.py), so the patient
    # is reliably in session_state for the very next run_query() call.
