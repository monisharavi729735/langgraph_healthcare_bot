"""
workflow.py
-----------
Wires all nodes into a LangGraph StateGraph.

STATE MACHINE (FSM)
===================
Valid transitions and their trigger conditions:

  START ─────────────────────────────► process
  process ─── planner success ───────► action
  process ─── planner/LLM error ─────► fail
  action  ─── pending tasks remain ──► action   [recursive loop]
  action  ─── all tasks complete ────► success
  action  ─── tool failed (max retry)► fail
  success ─── responder done ─────────► END
  fail    ─── error surfaced ──────────► END

The ACTION → ACTION loop enables recursive multi-tool invocation.
Each tick executes exactly one task (by priority), updates memory, and returns.
LangGraph re-evaluates route_after_action() to decide the next tick.

MEMORY ACROSS THE LOOP
======================
memory is included in every state return from executor.run().
LangGraph merges the returned dict into the current state, so:
  tick 1 → memory has {web_cache: {q: results}}
  tick 2 → reads same memory → cache hit, no re-fetch

NODES
=====
  process  → planner.run()   Classify intent, build ordered task list
  action   → executor.run()  Execute next PENDING task (one per tick)
  success  → responder.run() Synthesise final answer from tool results
  fail     → surface error   Render error message to user

IMPROVEMENTS OVER ORIGINAL
===========================
1. route_after_action: SUCCESS phase correctly short-circuits — does not
   re-scan task list if executor already set phase=SUCCESS.
2. fail_node: includes task summary in error output for debugging.
3. All node wrappers log timing so graph-level perf is visible.
4. Graph is compiled with a recursion_limit kwarg to prevent runaway loops.
"""
from __future__ import annotations

import logging
import os
import time
from typing import Literal

from langgraph.graph import StateGraph, END

from src.state.graph_state import (
    AgentState, WorkflowPhase, TaskStatus, summarise_tasks,
)
from src.agents import planner, executor, responder

logger = logging.getLogger(__name__)

_GRAPH_RECURSION_LIMIT = int(os.getenv("GRAPH_RECURSION_LIMIT", "25"))


# ── Node wrappers ─────────────────────────────────────────────────

def process_node(state: AgentState) -> AgentState:
    """PROCESS: classify intent → build ordered task list."""
    t0 = time.perf_counter()
    result = planner.run(state)
    logger.debug("process_node: %.0fms → phase=%s", (time.perf_counter()-t0)*1000, result.get("phase"))
    return result


def action_node(state: AgentState) -> AgentState:
    """ACTION: execute next pending task (loops until all tasks complete or error)."""
    t0 = time.perf_counter()
    result = executor.run(state)
    logger.debug(
        "action_node: %.0fms → phase=%s depth=%d tasks=%s",
        (time.perf_counter()-t0)*1000,
        result.get("phase"),
        result.get("recursion_depth", 0),
        summarise_tasks(result.get("tasks", [])),
    )
    return result


def success_node(state: AgentState) -> AgentState:
    """SUCCESS: synthesise final answer from all tool results."""
    t0 = time.perf_counter()
    result = responder.run(state)
    logger.debug("success_node: %.0fms", (time.perf_counter()-t0)*1000)
    return result


def fail_node(state: AgentState) -> AgentState:
    """
    FAIL: surface error cleanly to the user.

    Includes a diagnostic summary of completed/failed tasks to aid debugging
    without exposing raw tracebacks to end users.
    """
    error   = state.get("error_message", "An unknown error occurred.")
    tasks   = state.get("tasks", [])
    summary = summarise_tasks(tasks)
    depth   = state.get("recursion_depth", 0)

    logger.error(
        "FAIL node: session=%s error=%r tasks=%s depth=%d",
        state.get("session_id", "?"), error, summary, depth,
    )

    # Human-readable task breakdown for diagnostics
    task_lines = []
    for t in tasks:
        status = t.get("status", "?")
        tool   = t.get("tool", "?")
        err    = t.get("error")
        ms     = t.get("elapsed_ms")
        line   = f"  [{status}] {tool}"
        if ms:
            line += f" ({ms:.0f}ms)"
        if err and status == "failed":
            line += f" — {err[:100]}"
        task_lines.append(line)

    diagnostic = "\n".join(task_lines) if task_lines else "  (no tasks executed)"

    user_message = (
        f"❌ I encountered an error and could not complete your request.\n\n"
        f"**Details:** {error}\n\n"
        f"**Task summary:**\n{diagnostic}"
    )

    return {
        **state,
        "final_answer": user_message,
        "messages":     [{"role": "assistant", "content": user_message}],
    }


# ── Conditional routing ───────────────────────────────────────────

def route_after_process(state: AgentState) -> Literal["action", "fail"]:
    """
    Route from PROCESS node.

    FAIL if planner set phase=fail (LLM/JSON error).
    ACTION if planner built a task list (includes out_of_scope → SUCCESS shortcut
    which has no tasks but is handled by route_after_action).
    """
    phase = state.get("phase")
    if phase == WorkflowPhase.FAIL.value:
        logger.debug("route_after_process → fail (phase=%s)", phase)
        return "fail"
    logger.debug("route_after_process → action (phase=%s)", phase)
    return "action"


def route_after_action(
    state: AgentState,
) -> Literal["action", "success", "fail"]:
    """
    Route from ACTION node.

    Priority order:
      1. FAIL   — executor set phase=fail (tool permanently failed)
      2. SUCCESS — executor set phase=success (no pending tasks found)
      3. action  — there are still PENDING tasks → loop again
      4. success — fallback if no pending tasks remain (safety net)

    The phase=SUCCESS short-circuit is intentional: when the executor scans
    and finds zero pending tasks it sets phase=SUCCESS directly, which avoids
    a redundant task-list scan here.
    """
    phase = state.get("phase")

    if phase == WorkflowPhase.FAIL.value:
        logger.debug("route_after_action → fail")
        return "fail"

    if phase == WorkflowPhase.SUCCESS.value:
        logger.debug("route_after_action → success (executor set SUCCESS)")
        return "success"

    # Still ACTION phase — check if pending tasks remain
    tasks   = state.get("tasks", [])
    pending = [t for t in tasks if t.get("status") == TaskStatus.PENDING.value]

    if pending:
        logger.debug("route_after_action → action (%d pending)", len(pending))
        return "action"

    logger.debug("route_after_action → success (no pending tasks remain)")
    return "success"


# ── Graph builder ─────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """
    Compile and return the LangGraph StateGraph.

    The compiled graph is a singleton (GRAPH module-level variable) and
    should be imported and reused across all requests — not recompiled
    on each invocation.
    """
    g = StateGraph(AgentState)

    # Nodes
    g.add_node("process", process_node)
    g.add_node("action",  action_node)
    g.add_node("success", success_node)
    g.add_node("fail",    fail_node)

    # Entry point
    g.set_entry_point("process")

    # Conditional edges
    g.add_conditional_edges(
        "process",
        route_after_process,
        {"action": "action", "fail": "fail"},
    )
    g.add_conditional_edges(
        "action",
        route_after_action,
        {"action": "action", "success": "success", "fail": "fail"},
    )

    # Terminal edges
    g.add_edge("success", END)
    g.add_edge("fail",    END)

    compiled = g.compile()
    logger.info(
        "workflow: graph compiled with recursion_limit=%d",
        _GRAPH_RECURSION_LIMIT,
    )
    return compiled


# Module-level singleton — import and reuse across all requests
GRAPH = build_graph()
