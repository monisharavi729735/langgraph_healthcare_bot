"""
main.py
-------
CLI entrypoint — interactive REPL and single-query mode.

Usage:
    python main.py                                         # interactive REPL
    python main.py -q "What is my resting heart rate?"    # single query
    python main.py -q "Calculate my BMI" --json           # JSON output
    python main.py --demo                                  # run demo queries
    python main.py --list-users                            # list all patients
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import uuid
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()

# ── Logging setup ──────────────────────────────────────────────────
log_level = os.getenv("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=getattr(logging, log_level, logging.INFO),
    format="%(asctime)s [%(levelname)-8s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stderr),
    ],
)

# Suppress noisy third-party loggers
for _noisy in ("httpx", "httpcore", "urllib3", "duckduckgo_search"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

from src.graph.workflow import GRAPH
from src.state.graph_state import initial_state, summarise_tasks, validate_state

logger = logging.getLogger(__name__)

# ── Demo queries showcasing all routing paths ──────────────────────
DEMO_QUERIES = [
    ("hello",                                                  "unknown"),
    ("load patient NL-9982",                                   "unknown"),
    ("What is my resting heart rate, HRV, and blood pressure?", "NL-9982"),
    ("What are my upcoming medical appointments?",              "NL-9982"),
    ("What are my known allergies and how severe are they?",    "NL-9982"),
    ("Calculate my BMI",                                        "NL-9982"),
    ("What are the latest guidelines for treating Type 2 diabetes?", "NL-9982"),
]


def _load_user_profile(user_id: str, users_path: str = "data/users.json") -> Dict[str, Any]:
    """
    Load lightweight profile metadata for a user from the data file.

    Used to initialise AgentState with the correct display name, age, etc.
    Returns empty dict if the file is missing or the user_id is not found.

    Args:
        user_id:    Patient identifier string.
        users_path: Path to the multi-user JSON file.

    Returns:
        Dict with keys: user_name, user_age, user_gender, user_goal, user_location.
    """
    if user_id in ("unknown", ""):
        return {}

    if not os.path.exists(users_path):
        logger.debug("_load_user_profile: %s not found — returning empty profile", users_path)
        return {}

    try:
        with open(users_path, encoding="utf-8") as f:
            data = json.load(f)
        all_users: Dict[str, Any] = {}
        for u in data.get("users", []):
            root = u.get("long_term_memory_supabase", u)
            uid  = root.get("user_id")
            if uid:
                all_users[uid] = root

        if user_id not in all_users:
            logger.warning("_load_user_profile: user_id=%r not in %s", user_id, users_path)
            return {}

        root = all_users[user_id]
        mp   = root.get("master_profile", {})
        meta = root.get("metadata", {})
        return {
            "user_name":     meta.get("name", "User"),
            "user_age":      meta.get("age", "unknown"),
            "user_gender":   meta.get("gender", "unknown"),
            "user_goal":     mp.get("primary_goal", "General Health"),
            "user_location": meta.get("location", ""),
        }
    except Exception as exc:
        logger.warning("_load_user_profile: failed to load profile for %r: %s", user_id, exc)
        return {}


def run_query(
    user_input: str,
    user_id:    str = "unknown",
    verbose:    bool = False,
) -> Dict[str, Any]:
    """
    Execute a single query through the LangGraph workflow.

    Args:
        user_input: Raw user message text.
        user_id:    Patient identifier. "unknown" if no patient loaded.
        verbose:    If True, includes full task list and tool_calls in output.

    Returns:
        Dict with keys: answer, intent, phase, tasks_done, tasks_failed,
        tool_calls, elapsed_s, session_id, memory_stats.
    """
    session_id   = str(uuid.uuid4())[:8]
    user_profile = _load_user_profile(user_id)

    state = initial_state(user_id, session_id, user_input, **user_profile)

    # Validate initial state in debug mode
    if log_level == "DEBUG":
        errors = validate_state(state)
        if errors:
            logger.warning("initial_state validation errors: %s", errors)

    logger.info(
        "run_query: session=%s user=%r input=%.60r",
        session_id, user_id, user_input,
    )

    t0     = time.time()
    result = GRAPH.invoke(state)
    elapsed = round(time.time() - t0, 2)

    tasks      = result.get("tasks", [])
    tool_calls = result.get("tool_calls", [])
    memory     = result.get("memory", {})
    task_sum   = summarise_tasks(tasks)

    # Memory stats for diagnostics
    memory_stats = {
        "all_users_loaded": memory.get("all_users_loaded", False),
        "users_in_index":   len(memory.get("user_index", {})),
        "web_cache_entries": len(memory.get("web_cache", {})),
        "computation_cache_entries": len(memory.get("computation_cache", {})),
        "cache_hits":       memory.get("cache_hits", {}),
        "tool_timings":     {
            k: f"{sum(v)/len(v):.0f}ms avg over {len(v)} call(s)"
            for k, v in memory.get("tool_timings", {}).items()
        },
        "error_counts": memory.get("error_counts", {}),
    }

    output = {
        "session_id":   session_id,
        "answer":       result.get("final_answer", "No answer generated."),
        "intent":       result.get("intent", "unknown"),
        "confidence":   result.get("confidence", 0.0),
        "phase":        result.get("phase", ""),
        "tasks_done":   task_sum.get("done", 0),
        "tasks_failed": task_sum.get("failed", 0),
        "tool_calls":   len(tool_calls),
        "elapsed_s":    elapsed,
        "memory_stats": memory_stats,
    }

    if verbose:
        output["task_detail"] = [
            {
                "tool":       t.get("tool"),
                "status":     t.get("status"),
                "elapsed_ms": t.get("elapsed_ms"),
                "error":      t.get("error"),
            }
            for t in tasks
        ]
        output["tool_call_log"] = tool_calls

    logger.info(
        "run_query: ✓ session=%s intent=%s phase=%s elapsed=%.2fs tasks=%s",
        session_id, output["intent"], output["phase"], elapsed, task_sum,
    )

    return output


def _print_result(output: Dict[str, Any], as_json: bool = False) -> None:
    """Pretty-print a run_query result to stdout."""
    if as_json:
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return

    print("\n" + "═" * 60)
    print(f"  Session: {output.get('session_id', '?')} | "
          f"Intent: {output.get('intent', '?')} | "
          f"Confidence: {output.get('confidence', 0):.0%}")
    print("═" * 60)
    print(output.get("answer", "No answer."))
    print("─" * 60)
    print(
        f"  Tasks done: {output.get('tasks_done', 0)} | "
        f"Failed: {output.get('tasks_failed', 0)} | "
        f"Tool calls: {output.get('tool_calls', 0)} | "
        f"Elapsed: {output.get('elapsed_s', 0):.2f}s"
    )
    if output.get("task_detail"):
        print("\n  Task breakdown:")
        for t in output["task_detail"]:
            ms  = f" ({t.get('elapsed_ms', 0):.0f}ms)" if t.get("elapsed_ms") else ""
            err = f" ← {t.get('error', '')[:60]}" if t.get("error") else ""
            print(f"    [{t.get('status','?'):8}] {t.get('tool','?')}{ms}{err}")
    print()


def _cmd_list_users(users_path: str = "data/users.json") -> None:
    """Print a table of all available patients."""
    if not os.path.exists(users_path):
        print(f"Error: {users_path} not found.")
        return
    with open(users_path, encoding="utf-8") as f:
        data = json.load(f)
    users = data.get("users", [])
    print(f"\n{'ID':<12} {'Name':<22} {'Age':>4} {'Gender':<8} {'Goal'}")
    print("─" * 75)
    for u in users:
        root = u.get("long_term_memory_supabase", u)
        uid  = root.get("user_id", "?")
        meta = root.get("metadata", {})
        mp   = root.get("master_profile", {})
        print(
            f"{uid:<12} {meta.get('name','?'):<22} "
            f"{str(meta.get('age','?')):>4} {meta.get('gender','?'):<8} "
            f"{mp.get('primary_goal','?')}"
        )
    print(f"\n{len(users)} patient(s) available.\n")


def _repl(default_user_id: str = "unknown") -> None:
    """
    Interactive REPL loop.

    Commands:
      /exit, /quit    — exit the REPL
      /user <id>      — switch active patient
      /users          — list all available patients
      /verbose        — toggle verbose output
      /debug          — print last state summary
    """
    print("\n🩺 Health AI Agent — Interactive Mode")
    print("   Type your health question, or use /user <id> to switch patients.")
    print("   Commands: /exit /quit /user <id> /users /verbose\n")

    current_user = default_user_id
    verbose      = False

    while True:
        try:
            user_input = input(f"[{current_user}] You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue

        # Commands
        if user_input.lower() in ("/exit", "/quit"):
            print("Goodbye.")
            break
        if user_input.lower().startswith("/user "):
            current_user = user_input[6:].strip()
            print(f"  → Switched to user: {current_user}\n")
            continue
        if user_input.lower() == "/users":
            _cmd_list_users()
            continue
        if user_input.lower() == "/verbose":
            verbose = not verbose
            print(f"  → Verbose mode: {'ON' if verbose else 'OFF'}\n")
            continue

        # Run query
        output = run_query(user_input, user_id=current_user, verbose=verbose)
        _print_result(output)

        # If a patient was loaded via conversational identify, update REPL context
        answer = output.get("answer", "")
        if "PATIENT_LOADED:" in answer:
            try:
                marker = answer.split("PATIENT_LOADED:")[-1].strip().split("\n")[0]
                loaded = json.loads(marker)
                current_user = loaded.get("user_id", current_user)
                print(f"  → Patient context updated: {current_user}\n")
            except Exception:
                pass


# ── CLI entry point ───────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="LangGraph Health AI Agent CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("-q", "--query",   help="Single query to run (non-interactive)")
    parser.add_argument("-u", "--user",    default="unknown", help="Patient user_id")
    parser.add_argument("--json",          action="store_true", help="Output raw JSON")
    parser.add_argument("--verbose",       action="store_true", help="Include task detail")
    parser.add_argument("--demo",          action="store_true", help="Run all demo queries")
    parser.add_argument("--list-users",    action="store_true", help="List all patients and exit")

    args = parser.parse_args()

    if args.list_users:
        _cmd_list_users()
        return

    if args.demo:
        print("\n🩺 Running demo queries...\n")
        for query, uid in DEMO_QUERIES:
            print(f"Query: {query!r} (user={uid})")
            output = run_query(query, user_id=uid, verbose=args.verbose)
            _print_result(output, as_json=args.json)
        return

    if args.query:
        output = run_query(args.query, user_id=args.user, verbose=args.verbose)
        _print_result(output, as_json=args.json)
        return

    # Interactive REPL
    _repl(default_user_id=args.user)


if __name__ == "__main__":
    main()
