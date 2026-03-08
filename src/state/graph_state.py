"""
graph_state.py
--------------
Core state schema for the LangGraph Health AI Agent.

MEMORY ARCHITECTURE
===================
All in-process caching lives in AgentState["memory"] (a MemoryStore dict).
Memory is threaded through every executor return — it accumulates across
the recursive ACTION loop so each tool call builds on prior results.

Memory fields and their lifecycle:
┌─────────────────────────┬─────────────────────────────────────────────────┐
│ Field                   │ Purpose / lifecycle                             │
├─────────────────────────┼─────────────────────────────────────────────────┤
│ all_users_loaded        │ Trigger flag — False until user index is read   │
│                         │ from disk. Set True on first patient_lookup or  │
│                         │ user_data call. Never reset within a session.   │
│ user_index              │ {user_id → full user JSON} for all patients.    │
│ patient_index           │ {user_id → summary} used by patient_lookup_tool │
│ user_data_loaded        │ Legacy single-user flag (kept for compat).      │
│ user_data_raw           │ Raw JSON dict for a single user (legacy).       │
│ user_data_chunks        │ Chunked KV pages for legacy single-user path.   │
│ user_chunks_{uid}       │ Per-user chunked KV pages (dynamic key).        │
│ user_raw_{uid}          │ Raw JSON for a specific user (dynamic key).     │
│ web_cache               │ {query → result_list} — deduplicates searches.  │
│ computation_cache       │ {expr → result} — avoids repeated calculations. │
│ tool_timings            │ {tool_name → [elapsed_ms]} — perf log.         │
│ error_counts            │ {tool_name → int} — tracks per-tool failures.   │
│ cache_hits              │ {cache_name → hit count} — observability.       │
└─────────────────────────┴─────────────────────────────────────────────────┘

STATE MACHINE (FSM) — Valid transitions:
  PROCESS → ACTION   planner built a task list
  PROCESS → FAIL     planner error / LLM failure
  ACTION  → ACTION   more pending tasks remain (recursive loop)
  ACTION  → SUCCESS  all tasks complete, responder needed
  ACTION  → FAIL     tool failed after max retries
  SUCCESS → END      responder synthesised final answer
  FAIL    → END      error surfaced to user
"""
from __future__ import annotations

import logging
import time
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional, Annotated
from typing_extensions import TypedDict
import operator

logger = logging.getLogger(__name__)


# ── Phase / Status enums ───────────────────────────────────────────

class WorkflowPhase(str, Enum):
    PROCESS = "process"
    ACTION  = "action"
    SUCCESS = "success"
    FAIL    = "fail"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"
    SKIPPED = "skipped"


# ── Data models ────────────────────────────────────────────────────

class Task(TypedDict, total=False):
    """
    A single unit of work dispatched by the planner and run by the executor.

    Fields
    ------
    task_id     : UUID-based identifier for audit/log correlation.
    description : Human-readable description (shown in logs and UI).
    tool        : Registered tool name (must exist in executor registry).
    args        : Tool-specific arguments injected by the planner.
    status      : TaskStatus value (pending → running → done/failed/skipped).
    result      : Serialised tool output (str). None until execution completes.
    error       : Error message if status=failed.
    retries     : Retry count. Executor retries up to MAX_RETRIES before failing.
    created_at  : Unix timestamp (float) when the task was created.
    updated_at  : Unix timestamp (float) of last status change.
    elapsed_ms  : Wall-clock time (ms) for the tool call. Set on DONE.
    priority    : Optional priority hint (lower = higher priority). Default 0.
    """
    task_id:     str
    description: str
    tool:        str
    args:        Dict[str, Any]
    status:      str
    result:      Any
    error:       Optional[str]
    retries:     int
    created_at:  float
    updated_at:  float
    elapsed_ms:  Optional[float]
    priority:    int


class MemoryStore(TypedDict, total=False):
    """
    In-process memory store threaded through all ACTION ticks.

    TRIGGER-BASED LOADING
    ─────────────────────
    Fields are populated lazily — only when the relevant tool first executes.
    Trigger flags gate disk reads so subsequent calls are pure memory ops.

    LARGE DATASET HANDLING
    ──────────────────────
    JSON files of 1000-2000 lines are handled via chunked paging:
      1. _flatten(raw_json) → List[{key, value}]   (O(n) one-time cost)
      2. Chunk into pages of CHUNK_SIZE items        (default 50)
      3. search_user_data() scans pages, exits at top_k hits
      4. Pages cached per-user under dynamic keys:
           memory["user_chunks_{user_id}"]
           memory["user_raw_{user_id}"]

    OBSERVABILITY
    ─────────────
    tool_timings, error_counts, and cache_hits accumulate across the session.
    They are surfaced in the Streamlit sidebar for performance diagnostics.
    """

    # Global patient index
    all_users_loaded:   bool
    user_index:         Dict[str, Any]     # {user_id → full user JSON}
    patient_index:      Dict[str, Any]     # {user_id → summary}

    # Legacy single-user path (kept for backward compat)
    user_data_loaded:   bool
    user_data_raw:      Optional[Dict[str, Any]]
    user_data_chunks:   List[List[Dict[str, Any]]]

    # Caches
    web_cache:          Dict[str, Any]     # {query_str → result_list}
    computation_cache:  Dict[str, Any]     # {expression → result}

    # Observability counters (accumulated across turns)
    tool_timings:       Dict[str, List[float]]   # {tool_name → [elapsed_ms, ...]}
    error_counts:       Dict[str, int]           # {tool_name → failure count}
    cache_hits:         Dict[str, int]           # {cache_name → hit count}


class AgentState(TypedDict, total=False):
    """
    Complete mutable state threaded through every LangGraph node.

    Reducer semantics (set via Annotated):
      messages   → operator.add  (append-only conversation log)
      tool_calls → operator.add  (append-only audit trail)
      task_log   → operator.add  (append-only task completion log)
      tasks      → plain replace (mutable work queue — shrinks as tasks complete)

    WARNING: Do NOT apply operator.add to `tasks`. The queue must replace the
    prior state on every tick so PENDING items are consumed. Using append
    semantics would cause the router to loop infinitely because old PENDING
    entries are never removed from the view.
    """

    # Session identity
    session_id:       str
    user_id:          str
    user_name:        str
    user_age:         Any
    user_gender:      str
    user_goal:        str
    user_location:    str

    # Conversation
    messages:         Annotated[List[Dict[str, str]], operator.add]
    current_input:    str

    # FSM
    phase:            str
    previous_phase:   str

    # Planning
    intent:           str
    plan:             List[str]       # ordered tool names (for display)
    confidence:       float           # planner confidence score 0.0–1.0

    # Task queue — replace semantics (see docstring)
    tasks:            List[Task]
    current_task_idx: int

    # Execution
    tool_calls:       Annotated[List[Dict], operator.add]
    task_log:         Annotated[List[Dict], operator.add]
    active_tool:      Optional[str]
    recursion_depth:  int
    max_recursion:    int

    # Memory / cache
    memory:           MemoryStore

    # Output
    final_answer:     Optional[str]
    error_message:    Optional[str]
    metadata:         Dict[str, Any]

    # Resilience
    planner_retries:  int
    last_tool_error:  Optional[str]


# ── Factory ───────────────────────────────────────────────────────

def initial_state(
    user_id:    str,
    session_id: str,
    user_input: str,
    **kwargs,
) -> AgentState:
    """
    Factory — creates a clean slate for every new conversation turn.

    Memory fields are pre-initialised so tools never encounter KeyError.
    Dynamic per-user keys (user_chunks_{uid}, user_raw_{uid}) are written
    by tools at runtime and don't need pre-declaration here.

    Args:
        user_id:    Patient identifier (e.g. "NL-9982").
        session_id: Short UUID for log correlation.
        user_input: Raw user message.
        **kwargs:   Optional profile overrides (user_name, user_age,
                    user_gender, user_goal, user_location).
    """
    now = time.time()
    logger.debug(
        "initial_state: session=%s user=%s input=%.80r",
        session_id, user_id, user_input,
    )
    return AgentState(
        # Identity
        session_id=session_id,
        user_id=user_id,
        user_name=kwargs.get("user_name", ""),
        user_age=kwargs.get("user_age", "unknown"),
        user_gender=kwargs.get("user_gender", "unknown"),
        user_goal=kwargs.get("user_goal", "General Health"),
        user_location=kwargs.get("user_location", ""),

        # Conversation
        messages=[{"role": "user", "content": user_input}],
        current_input=user_input,

        # FSM
        phase=WorkflowPhase.PROCESS.value,
        previous_phase="",

        # Planning
        intent="",
        plan=[],
        confidence=0.0,

        # Task queue
        tasks=[],
        current_task_idx=0,

        # Execution
        tool_calls=[],
        task_log=[],
        active_tool=None,
        recursion_depth=0,
        max_recursion=10,

        # Memory
        memory=MemoryStore(
            all_users_loaded=False,
            user_index={},
            patient_index={},
            user_data_loaded=False,
            user_data_raw=None,
            user_data_chunks=[],
            web_cache={},
            computation_cache={},
            tool_timings={},
            error_counts={},
            cache_hits={},
        ),

        # Output
        final_answer=None,
        error_message=None,
        metadata={
            "start_time":      now,
            "tool_call_count": 0,
            "session_id":      session_id,
            "user_id":         user_id,
        },

        # Resilience
        planner_retries=0,
        last_tool_error=None,
    )


# ── Task helpers ──────────────────────────────────────────────────

def make_task(
    tool:        str,
    description: str,
    args:        Dict[str, Any] | None = None,
    priority:    int = 0,
) -> Task:
    """
    Construct a fresh Task in PENDING state.

    Args:
        tool:        Registered tool name.
        description: Human-readable description (shown in logs and UI).
        args:        Tool-specific arguments. Defaults to empty dict.
        priority:    Execution priority hint (lower = higher priority).
    """
    now = time.time()
    return Task(
        task_id=str(uuid.uuid4())[:8],
        description=description,
        tool=tool,
        args=args or {},
        status=TaskStatus.PENDING.value,
        result=None,
        error=None,
        retries=0,
        created_at=now,
        updated_at=now,
        elapsed_ms=None,
        priority=priority,
    )


def mark_task(
    tasks:      List[Task],
    idx:        int,
    status:     TaskStatus,
    result:     Any = None,
    error:      str | None = None,
    elapsed_ms: float | None = None,
) -> List[Task]:
    """
    Return a new task list with the task at `idx` updated (immutable update).

    Never mutates the input list. Returns a new list with the target task
    replaced — consistent with LangGraph's state merging semantics.

    Args:
        tasks:      Current task list from state.
        idx:        Index of the task to update.
        status:     New TaskStatus value.
        result:     Tool result string (set on DONE).
        error:      Error message (set on FAILED).
        elapsed_ms: Wall-clock execution time in milliseconds.
    """
    if not (0 <= idx < len(tasks)):
        logger.warning(
            "mark_task: idx %d out of range (len=%d) — no update applied",
            idx, len(tasks),
        )
        return list(tasks)

    tasks = list(tasks)
    tasks[idx] = {
        **tasks[idx],
        "status":     status.value,
        "result":     result,
        "error":      error,
        "elapsed_ms": elapsed_ms,
        "updated_at": time.time(),
    }
    logger.debug(
        "mark_task: tasks[%d] → status=%s elapsed_ms=%s",
        idx, status.value, f"{elapsed_ms:.1f}" if elapsed_ms else "—",
    )
    return tasks


def get_pending_tasks(tasks: List[Task]) -> List[tuple]:
    """
    Return (index, task) pairs for all PENDING tasks, sorted by priority.

    Lower priority value → executed first.
    Tasks with the same priority preserve insertion order (stable sort).

    Args:
        tasks: Full task list from state.
    Returns:
        Sorted list of (original_index, task) tuples.
    """
    pending = [
        (i, t)
        for i, t in enumerate(tasks)
        if t.get("status") == TaskStatus.PENDING.value
    ]
    pending.sort(key=lambda x: x[1].get("priority", 0))
    return pending


def summarise_tasks(tasks: List[Task]) -> Dict[str, int]:
    """
    Return counts of tasks keyed by status string.

    Example: {"done": 2, "pending": 1, "failed": 0, "running": 0, "skipped": 0}
    """
    counts: Dict[str, int] = {s.value: 0 for s in TaskStatus}
    for t in tasks:
        s = t.get("status", TaskStatus.PENDING.value)
        counts[s] = counts.get(s, 0) + 1
    return counts


def validate_state(state: AgentState) -> List[str]:
    """
    Perform lightweight sanity checks on a state dict.

    Returns a list of human-readable error strings (empty = valid).
    Intended for use in tests and debug builds — not called in hot path.

    Checks:
      - Required fields are present and non-empty.
      - phase is a known WorkflowPhase value.
      - tasks contains dicts with required keys.
      - recursion_depth does not exceed max_recursion.
    """
    errors: List[str] = []

    for field in ("session_id", "user_id", "current_input", "phase", "memory"):
        if not state.get(field):
            errors.append(f"Missing or empty required field: '{field}'")

    phase = state.get("phase", "")
    valid_phases = {p.value for p in WorkflowPhase}
    if phase and phase not in valid_phases:
        errors.append(f"Unknown phase '{phase}'. Valid: {valid_phases}")

    depth = state.get("recursion_depth", 0)
    max_r = state.get("max_recursion", 10)
    if depth > max_r:
        errors.append(
            f"recursion_depth ({depth}) exceeds max_recursion ({max_r})"
        )

    for i, task in enumerate(state.get("tasks", [])):
        for key in ("tool", "status", "task_id"):
            if key not in task:
                errors.append(f"tasks[{i}] missing required key '{key}'")

    return errors
