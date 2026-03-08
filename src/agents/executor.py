"""
executor.py
-----------
ACTION node: executes one pending task per tick with retry, timing,
and comprehensive observability logging.

EXECUTION MODEL
===============
LangGraph calls action_node(state) once per tick. The node:
  1. Reads current memory from state (carries ALL prior tool mutations)
  2. Picks the highest-priority PENDING task (not just sequential scan)
  3. Dispatches to the appropriate tool
  4. Records wall-clock timing and updates memory.tool_timings
  5. Writes updated memory + task list back to state

Because memory is returned in every state update, it accumulates correctly
across the recursive ACTION → ACTION loop:
  tick 1: user_data_tool writes user_chunks_NL-9982 into memory
  tick 2: web_search_tool reads web_cache (empty), writes results back
  tick 3: summariser_tool skipped — both results already in memory

MEMORY THREADING
================
Every return path MUST include "memory": memory to prevent cache loss.
A return that uses **state without explicit "memory": memory will carry
the memory from the START of the tick, discarding any mutations made.

IMPROVEMENTS OVER ORIGINAL
===========================
1. Priority-aware task selection (get_pending_tasks sorts by priority).
2. Wall-clock timing per task — stored in task.elapsed_ms and memory.tool_timings.
3. error_counts in memory updated on FAILED tasks.
4. last_tool_error populated for adaptive re-planning on failure.
5. active_tool set at task start and cleared on completion.
6. Tool result truncation uses configurable RESULT_TRUNCATE env var.
7. Summariser tasks are correctly marked DONE (not just deferred silently).
8. Task summary logged at end of every tick.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
import uuid
from typing import Any, Dict, Tuple, List

from src.state.graph_state import (
    AgentState, WorkflowPhase, TaskStatus,
    mark_task, get_pending_tasks, summarise_tasks,
)

logger = logging.getLogger(__name__)

MAX_RETRIES      = int(os.getenv("EXECUTOR_MAX_RETRIES", "2"))
_RESULT_TRUNCATE = int(os.getenv("RESULT_TRUNCATE_CHARS", "500"))


# ── Tool registry ─────────────────────────────────────────────────

def _get_registry() -> Dict[str, Any]:
    """
    Lazily import tool modules to avoid circular imports at module load time.
    All tools expose an execute(args, memory) → (str, dict) interface.
    """
    from src.tools import (
        user_data_tool,
        web_search_tool,
        calculator_tool,
        patient_lookup_tool,
    )
    return {
        "user_data_tool":      user_data_tool.execute,
        "web_search_tool":     web_search_tool.execute,
        "calculator_tool":     calculator_tool.execute,
        "patient_lookup_tool": patient_lookup_tool.execute,
    }


def _dispatch(
    tool_name: str,
    args:      Dict[str, Any],
    memory:    Dict,
) -> Tuple[str, Dict]:
    """
    Dispatch args to the named tool function.

    Args:
        tool_name: Registered tool name.
        args:      Tool-specific arguments.
        memory:    Current MemoryStore dict (passed by reference semantics).

    Returns:
        (result_str, updated_memory) — memory may contain new cache entries.

    Raises:
        KeyError: if tool_name is not in the registry.
        Any:      re-raises tool-internal exceptions for the retry handler.
    """
    registry = _get_registry()
    fn = registry.get(tool_name)
    if fn is None:
        known = ", ".join(sorted(registry.keys()))
        raise KeyError(
            f"Unknown tool '{tool_name}'. Registered tools: {known}"
        )
    return fn(args, memory)


def _record_timing(memory: Dict, tool_name: str, elapsed_ms: float) -> Dict:
    """
    Append elapsed_ms to memory.tool_timings[tool_name].
    Returns updated memory dict (immutable-style copy).
    """
    timings = dict(memory.get("tool_timings", {}))
    tool_list = list(timings.get(tool_name, []))
    tool_list.append(round(elapsed_ms, 1))
    timings[tool_name] = tool_list
    return {**memory, "tool_timings": timings}


def _increment_error_count(memory: Dict, tool_name: str) -> Dict:
    """Increment memory.error_counts[tool_name] by 1."""
    counts = dict(memory.get("error_counts", {}))
    counts[tool_name] = counts.get(tool_name, 0) + 1
    return {**memory, "error_counts": counts}


async def _execute_task_async(
    task_idx: int,
    task: Dict[str, Any],
    user_id: str,
    memory: Dict,
) -> Tuple[int, Dict, str, float, Exception | None]:
    """
    Execute a single task asynchronously. Returns (task_idx, updated_memory, result_str, elapsed_ms, error).
    This runs in a thread pool to avoid blocking on I/O.
    """
    tool_name = task.get("tool", "")
    args = dict(task.get("args", {}))
    
    # Inject user_id for user_data_tool
    if tool_name == "user_data_tool":
        args["user_id"] = user_id
    
    t_start = time.perf_counter()
    try:
        loop = asyncio.get_event_loop()
        # Run in executor (thread pool) to avoid blocking
        result_str, updated_memory = await loop.run_in_executor(
            None, lambda: _dispatch(tool_name, args, memory)
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        return (task_idx, updated_memory, result_str, elapsed_ms, None)
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 1)
        return (task_idx, memory, "", elapsed_ms, exc)


# ── Main node ─────────────────────────────────────────────────────

def run(state: AgentState) -> AgentState:
    """
    ACTION node entry point. Executes the highest-priority pending task.

    Returns a new state dict. Caller (LangGraph) merges it into the current
    state using the reducer annotations defined in AgentState.

    Logging contract:
      INFO  — task start, task completion with timing
      WARNING — retry events, recursion guard
      ERROR — permanent task failure
      DEBUG — cache hits, memory keys
    """
    tasks   = list(state.get("tasks", []))
    memory  = dict(state.get("memory", {}))
    depth   = state.get("recursion_depth", 0)
    max_rec = state.get("max_recursion", 10)
    meta    = dict(state.get("metadata", {}))
    user_id = state.get("user_id", "unknown")
    session = state.get("session_id", "?")

    logger.debug(
        "Executor: tick session=%s depth=%d/%d tasks=%s",
        session, depth, max_rec, summarise_tasks(tasks),
    )

    # ── Recursion guard ───────────────────────────────────────────
    if depth >= max_rec:
        logger.warning(
            "Executor: max recursion %d reached — aborting session=%s",
            max_rec, session,
        )
        return {
            **state,
            "phase":         WorkflowPhase.FAIL.value,
            "error_message": (
                f"Max recursion depth ({max_rec}) exceeded. "
                "The query may require too many tool calls. "
                "Try breaking it into smaller questions."
            ),
            "memory":        memory,
            "active_tool":   None,
        }

    # ── Find tasks at same priority level for parallel execution ───
    pending = get_pending_tasks(tasks)  # sorted by priority ascending

    if not pending:
        logger.info("Executor: no pending tasks → SUCCESS session=%s", session)
        return {
            **state,
            "phase":       WorkflowPhase.SUCCESS.value,
            "memory":      memory,
            "active_tool": None,
        }

    # Get the minimum priority and all tasks at that priority
    min_priority = pending[0][1].get("priority", 0)
    tasks_to_run: List[Tuple[int, Dict]] = []
    
    for task_idx, task in pending:
        if task.get("priority", 0) != min_priority:
            break  # Stop at next priority level
        
        tool_name = task.get("tool", "")
        
        # Defer summariser_tool to responder node
        if tool_name == "summariser_tool":
            continue
        
        tasks_to_run.append((task_idx, task))

    # Handle case where only summariser tasks remain at this priority
    if not tasks_to_run:
        # Mark any summariser tasks as deferred
        for task_idx, task in pending:
            if task.get("tool") == "summariser_tool":
                tasks = mark_task(tasks, task_idx, TaskStatus.DONE, result="[deferred to responder]")
                logger.debug("Executor: summariser_tool deferred to RESPONDER node")
        
        return {
            **state,
            "tasks":            tasks,
            "recursion_depth":  depth + 1,
            "active_tool":      None,
            "memory":           memory,
        }

    # ── Execute tasks in parallel ─────────────────────────────────
    logger.info(
        "Executor: → running %d tasks in parallel at priority %d depth=%d",
        len(tasks_to_run), min_priority, depth,
    )

    # Mark all tasks as RUNNING
    for task_idx, task in tasks_to_run:
        tasks = mark_task(tasks, task_idx, TaskStatus.RUNNING)

    # Run tasks concurrently
    async def run_all_tasks():
        coroutines = [
            _execute_task_async(task_idx, task, user_id, memory)
            for task_idx, task in tasks_to_run
        ]
        return await asyncio.gather(*coroutines)

    try:
        # Execute all tasks in parallel
        results = asyncio.run(run_all_tasks())
    except RuntimeError as e:
        # If there's already a running event loop, run in executor instead
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            results = loop.run_until_complete(run_all_tasks())
        finally:
            loop.close()

    # ── Process results ───────────────────────────────────────────
    tool_calls = []
    task_log = []
    found_error = False
    found_error_msg = None

    for task_idx, updated_memory, result_str, elapsed_ms, error in results:
        task = tasks[task_idx]
        tool_name = task.get("tool", "")

        if error is None:
            # Success
            memory = updated_memory
            memory = _record_timing(memory, tool_name, elapsed_ms)
            
            tasks = mark_task(
                tasks, task_idx, TaskStatus.DONE,
                result=result_str,
                elapsed_ms=elapsed_ms,
            )
            meta["tool_call_count"] = meta.get("tool_call_count", 0) + 1

            logger.info(
                "Executor: ✓ task[%d] tool=%s elapsed=%.0fms result_len=%d",
                task_idx, tool_name, elapsed_ms, len(result_str),
            )

            tool_record = {
                "call_id":    str(uuid.uuid4())[:8],
                "tool":       tool_name,
                "args":       {k: v for k, v in task.get("args", {}).items() if k != "user_id"},
                "result":     result_str[:_RESULT_TRUNCATE],
                "error":      None,
                "elapsed_ms": elapsed_ms,
                "timestamp":  time.time(),
            }
            log_entry = {
                "tool":       tool_name,
                "status":     TaskStatus.DONE.value,
                "desc":       task.get("description", "")[:120],
                "result":     result_str[:_RESULT_TRUNCATE],
                "elapsed_ms": elapsed_ms,
            }
            tool_calls.append(tool_record)
            task_log.append(log_entry)
        else:
            # Error
            retries = task.get("retries", 0)

            if retries < MAX_RETRIES:
                logger.warning(
                    "Executor: ✗ task[%d] tool=%s retry %d/%d after %.0fms: %s",
                    task_idx, tool_name, retries + 1, MAX_RETRIES, elapsed_ms, error,
                )
                tasks[task_idx] = {
                    **tasks[task_idx],
                    "retries": retries + 1,
                    "status":  TaskStatus.PENDING.value,
                    "error":   str(error),
                }
            else:
                # Permanent failure
                logger.error(
                    "Executor: ✗✗ task[%d] tool=%s permanently failed after %d retries: %s",
                    task_idx, tool_name, MAX_RETRIES, error,
                )
                memory = _increment_error_count(memory, tool_name)
                tasks = mark_task(
                    tasks, task_idx, TaskStatus.FAILED,
                    error=str(error),
                    elapsed_ms=elapsed_ms,
                )
                found_error = True
                found_error_msg = f"Tool '{tool_name}' failed after {MAX_RETRIES} retries: {error}"
                
                tool_record = {
                    "call_id":    str(uuid.uuid4())[:8],
                    "tool":       tool_name,
                    "args":       {k: v for k, v in task.get("args", {}).items() if k != "user_id"},
                    "result":     None,
                    "error":      str(error),
                    "elapsed_ms": elapsed_ms,
                    "timestamp":  time.time(),
                }
                tool_calls.append(tool_record)

    # If any task has permanent failures, bail out
    if found_error:
        return {
            **state,
            "tasks":         tasks,
            "phase":         WorkflowPhase.FAIL.value,
            "error_message": found_error_msg,
            "last_tool_error": found_error_msg,
            "tool_calls":    tool_calls,
            "memory":        memory,
            "active_tool":   None,
        }

    # All tasks completed successfully (or are retrying)
    return {
        **state,
        "tasks":            tasks,
        "recursion_depth":  depth + 1,
        "tool_calls":       tool_calls,   # operator.add → appended
        "task_log":         task_log,     # operator.add → appended
        "memory":           memory,
        "active_tool":      None,
        "last_tool_error":  None,         # clear previous error on success
        "metadata":         meta,
    }
