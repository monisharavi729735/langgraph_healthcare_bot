"""
responder.py
------------
SUCCESS node: synthesises all task results into a final user-facing answer.

CRITICAL FIX — PATIENT_LOADED is now emitted deterministically
==============================================================
The original code asked the LLM to generate the PATIENT_LOADED:{...} JSON
marker at the end of its response. This was fragile because:
  1. Small models (qwen2.5:3b) sometimes return template placeholders like <id>
     instead of actual values.
  2. num_predict=200 could truncate the response before the marker was emitted.
  3. The LLM could format the JSON incorrectly, breaking json.loads in app.py.

FIX: When intent=identify and a confirmed patient was found, we:
  a. Extract the patient data directly from the tool result (100% reliable).
  b. Emit PATIENT_LOADED deterministically — no LLM involved for this step.
  c. The LLM only generates the human-readable greeting ("Got it — loading…").

This means patient loading ALWAYS works regardless of model quality or token limits.

GEMINI-FIRST, OLLAMA-FALLBACK
==============================
Uses src.llm_provider which tries Gemini first (if configured), falls back
to Ollama on any error. Both are transparent to this module.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Dict, List

from src.state.graph_state import AgentState, TaskStatus
from src.llm_provider import get_responder_llm, invoke_with_fallback

logger = logging.getLogger(__name__)

_MAX_TOOL_RESULT_CHARS = int(os.getenv("MAX_TOOL_RESULT_CHARS", "4000"))

BASE_SYSTEM_PROMPT = """You are a health AI assistant for a clinical platform. Respond based on intent:

GREETING (intent=greeting):
  Greet warmly. Say you're a health AI for reviewing patient data.
  Ask: "Which patient would you like to look at? You can say their name or ID."

IDENTIFY (intent=identify):
  A confirmed patient has been found. Say ONLY a short confirmation:
  "Got it — loading [Name] ([ID]). What would you like to know?"
  DO NOT include any JSON. DO NOT include PATIENT_LOADED. Keep it to one sentence.

GENERAL (intent=general):
  Answer directly from medical knowledge. Be concise (under 150 words).

HEALTH_QUERY (intent=health_query):
  Cite the patient's specific values from user_data_tool results. Relate to their goals.

WEB_SEARCH (intent=web_search):
  Synthesise key research/clinical points. Skip raw URLs.

HYBRID (intent=hybrid):
  Lead with patient values, then contextualise with external findings.

UNIVERSAL RULES:
- NEVER fabricate personal health values — must come from user_data_tool only
- You MAY explain medical concepts from training knowledge
- Stay under 150 words unless depth is genuinely needed
- Be clinically precise but human in tone"""


def _format_tool_results(tasks: List[Dict], max_chars: int = _MAX_TOOL_RESULT_CHARS) -> str:
    """
    Format completed task results into a structured string for the LLM prompt.
    Skips summariser_tool and failed tasks with no result.
    """
    parts = []
    total_chars = 0

    for t in tasks:
        tool   = t.get("tool", "unknown")
        status = t.get("status", "")
        result = t.get("result")
        error  = t.get("error")
        desc   = t.get("description", "")
        ms     = t.get("elapsed_ms")

        if tool == "summariser_tool":
            continue

        timing_str = f" ({ms:.0f}ms)" if ms else ""

        if status == TaskStatus.DONE.value and result and result != "[deferred to responder]":
            section = f"[SOURCE: {tool}{timing_str}]\n{desc}\n{result}"
            if total_chars + len(section) > max_chars:
                remaining = max_chars - total_chars
                if remaining > 200:
                    section = section[:remaining] + "\n... [truncated]"
                    logger.warning("Responder: tool_results truncated at %d chars (tool=%s)", max_chars, tool)
                    parts.append(section)
                break
            parts.append(section)
            total_chars += len(section)

        elif status == TaskStatus.FAILED.value:
            parts.append(f"[SOURCE: {tool} — FAILED{timing_str}]\n{error or 'unknown error'}")

    if not parts:
        return "[No tool results — answering from general health knowledge]"

    return "\n\n".join(parts)


def _extract_patient_from_tasks(tasks: List[Dict]) -> dict | None:
    """
    Extract confirmed patient data directly from patient_lookup_tool result.

    This is the reliable path — we parse the tool result JSON directly
    instead of trusting the LLM to emit a correctly-formatted marker.

    Returns patient dict (with user_id, name, age, gender, goal) or None.
    """
    for t in tasks:
        if t.get("tool") != "patient_lookup_tool":
            continue
        if t.get("status") != TaskStatus.DONE.value:
            continue
        result_str = t.get("result", "")
        if not result_str:
            continue
        try:
            data = json.loads(result_str)
            if data.get("found") and data.get("confirmed"):
                patient = data.get("patient", {})
                if patient.get("user_id"):
                    return {
                        "user_id": patient.get("user_id"),
                        "name":    patient.get("name",   "Unknown"),
                        "age":     patient.get("age",    "—"),
                        "gender":  patient.get("gender", "—"),
                        "goal":    patient.get("goal",   "General Health"),
                    }
        except (json.JSONDecodeError, KeyError):
            pass
    return None


def _extract_relevant_metrics(user_data_json: str, query: str) -> dict | None:
    """
    Extract metrics from user_data_tool JSON results (flattened KV pairs format).
    
    user_data_tool returns: {"query": ..., "hit_count": ..., "results": [{key, value}, ...]}
    
    This function extracts relevant metrics from the flattened results based on keyword matching.
    Handles fields like resting_heart_rate_bpm, hrv from historical records, etc.
    
    Returns a dict with matched metrics (e.g., {resting_heart_rate: 62, hrv: 45})
    or None if no relevant data found.
    """
    if not user_data_json:
        return None
    
    try:
        tool_result = json.loads(user_data_json)
    except json.JSONDecodeError:
        logger.warning("Responder: user_data_tool returned invalid JSON")
        return None
    
    # Extract the flattened results from user_data_tool
    results = tool_result.get("results", [])
    if not results:
        logger.debug("Responder: user_data_tool returned no results")
        return None
    
    q = query.lower()
    
    # Keyword → metric field name mappings (maps query keywords to display names and data key patterns)
    keyword_map = {
        # Cardiovascular
        ('resting heart rate', 'resting hr', 'resting pulse', 'heart rate at rest'): 'resting_heart_rate',
        ('hrv', 'heart rate variability', 'heart variability'): 'hrv',
        ('blood pressure', 'bp', 'systolic', 'diastolic'): 'blood_pressure',
        
        # Respiratory
        ('vo2', 'vo2 max', 'maximum vo2', 'aerobic capacity'): 'vo2_max',
        ('spo2', 'oxygen saturation', 'blood oxygen'): 'spo2',
        
        # Metabolic
        ('glucose', 'blood glucose', 'fasting glucose'): 'glucose',
        ('hba1c', 'a1c'): 'hba1c',
        ('bmr', 'basal metabolic', 'metabolic rate'): 'bmr',
        
        # Structural
        ('weight', 'body weight'): 'weight',
        ('height'): 'height',
        ('bmi', 'body mass index'): 'bmi',
        ('body fat', 'fat percentage', 'body composition'): 'body_fat',
        ('muscle mass'): 'muscle_mass',
        
        # Sleep
        ('sleep', 'sleep quality', 'sleep duration', 'sleep time'): 'sleep_data',
        
        # Strength/Performance
        ('grip strength', 'handgrip'): 'grip_strength',
        ('pushups', 'push-ups', 'max pushups'): 'max_pushups',
        ('vertical jump', 'jump height'): 'vertical_jump',
        
        # Biomarkers
        ('vitamin d', 'vitamin d level'): 'vitamin_d',
        ('b12', 'b12 level', 'cobalamin'): 'b12',
        ('iron', 'ferritin'): 'iron',
        ('hemoglobin', 'hgb'): 'hemoglobin',
        ('cortisol', 'cortisol level'): 'cortisol',
        ('testosterone'): 'testosterone',
        ('crp', 'c-reactive protein', 'inflammation'): 'crp',
        ('cholesterol', 'ldl', 'hdl', 'triglyceride'): 'cholesterol',
        ('lipid panel', 'lipids'): 'cholesterol',
        
        # Health goals/status
        ('primary goal', 'health goal', 'goal'): 'goal',
        ('allergies', 'allergy'): 'allergies',
        ('medication', 'medications', 'medicine'): 'medications',
    }
    
    # Key patterns to match in flattened JSON keys
    # Maps display name to list of key patterns that should match
    field_key_patterns = {
        'resting_heart_rate': ['resting_heart_rate'],
        'hrv': ['hrv'],
        'blood_pressure': ['blood_pressure', 'resting_bp'],
        'vo2_max': ['vo2_max'],
        'spo2': ['spo2'],
        'glucose': ['glucose'],
        'hba1c': ['hba1c'],
        'bmr': ['basal_metabolic'],
        'weight': ['base_weight', 'weight'],
        'height': ['height'],
        'bmi': ['bmi'],
        'body_fat': ['body_fat'],
        'muscle_mass': ['muscle_mass'],
        'sleep_data': ['sleep'],
        'grip_strength': ['grip_strength'],
        'max_pushups': ['pushups'],
        'vertical_jump': ['vertical_jump'],
        'vitamin_d': ['vitamin_d'],
        'b12': ['b12'],
        'iron': ['iron'],
        'hemoglobin': ['hemoglobin'],
        'cortisol': ['cortisol'],
        'testosterone': ['testosterone'],
        'crp': ['crp'],
        'cholesterol': ['cholesterol', 'ldl', 'hdl', 'triglyceride'],
        'goal': ['goal'],
        'allergies': ['allergies'],
        'medications': ['medications'],
    }
    
    matched_metrics = {}
    matched_field_names = set()  # Track which fields we've already added to avoid duplicates
    
    # Track results by field for deduplication (to get the latest value when multiple entries exist)
    field_values = {}  # field_name -> list of (index, value) pairs
    
    # Search for keyword matches in query
    for keywords, display_name in keyword_map.items():
        if isinstance(keywords, str):
            keywords = (keywords,)
        
        # Check if any keyword is in the query
        for keyword in keywords:
            if keyword in q:
                # Get the key patterns for this field
                key_patterns = field_key_patterns.get(display_name, [display_name])
                
                # Search through flattened results for matching keys
                for idx, result in enumerate(results):
                    key = result.get("key", "").lower()
                    value = result.get("value")
                    
                    # Skip null/empty values
                    if value in (None, "", "unknown", "—"):
                        continue
                    
                    # Check if any pattern matches this key
                    for pattern in key_patterns:
                        if pattern in key:
                            # Store all matching values for each field
                            if display_name not in field_values:
                                field_values[display_name] = []
                            field_values[display_name].append((idx, value))
                            break
                
                break  # Found a match for this keyword group, move to next
    
    # Convert field_values to matched_metrics, preferring latest values
    for field_name, values in field_values.items():
        if values:
            # Sort by index and take the last one (latest entry from historical records)
            idx_last = max(v[0] for v in values)
            latest_value = next(v[1] for v in values if v[0] == idx_last)
            matched_metrics[field_name] = latest_value
            matched_field_names.add(field_name)
    
    # If query is very generic (e.g., "all metrics", "everything"), return all available fields
    if any(word in q for word in ['all', 'everything', 'overview', 'summary', 'full profile', 'complete', 'all data']):
        matched_metrics = {}
        matched_field_names = set()
        
        # Return all non-empty metrics from results
        for result in results:
            key = result.get("key", "").lower()
            value = result.get("value")
            
            # Skip null/empty values and internal fields
            if value in (None, "", "unknown", "—") or key.startswith('_'):
                continue
            
            # Map the key to a display name
            display_name = None
            for field_display_name, patterns in field_key_patterns.items():
                if any(pattern in key for pattern in patterns):
                    display_name = field_display_name
                    break
            
            if display_name and display_name not in matched_field_names:
                matched_metrics[display_name] = value
                matched_field_names.add(display_name)
    
    return matched_metrics if matched_metrics else None


def _format_metrics_response(metrics: dict, user_name: str = "Your") -> str:
    """
    Format extracted metrics into a readable response.
    
    Args:
        metrics: dict of {field_name: value}
        user_name: patient name for personalization
    
    Returns:
        Formatted response string (ready to send to user)
    """
    if not metrics:
        return None
    
    # Pretty-print field names
    field_display = {
        'resting_heart_rate': 'Resting Heart Rate',
        'hrv': 'Heart Rate Variability (HRV)',
        'blood_pressure': 'Blood Pressure',
        'vo2_max': 'VO2 Max',
        'spo2': 'Blood Oxygen (SpO2)',
        'glucose': 'Blood Glucose',
        'hba1c': 'HbA1c',
        'bmr': 'Basal Metabolic Rate',
        'weight': 'Weight',
        'height': 'Height',
        'bmi': 'BMI',
        'body_fat': 'Body Fat %',
        'muscle_mass': 'Muscle Mass',
        'sleep_data': 'Sleep Data',
        'grip_strength': 'Grip Strength',
        'max_pushups': 'Max Pushups',
        'vertical_jump': 'Vertical Jump',
        'vitamin_d': 'Vitamin D',
        'b12': 'Vitamin B12',
        'iron': 'Iron',
        'hemoglobin': 'Hemoglobin',
        'cortisol': 'Cortisol',
        'testosterone': 'Testosterone',
        'crp': 'C-Reactive Protein',
        'total_cholesterol': 'Total Cholesterol',
        'ldl': 'LDL Cholesterol',
        'hdl': 'HDL Cholesterol',
        'triglycerides': 'Triglycerides',
        'goal': 'Primary Health Goal',
        'allergies': 'Allergies',
        'medications': 'Current Medications',
    }
    
    lines = [f"{user_name} latest metrics:\n"]
    
    for field, value in metrics.items():
        display_name = field_display.get(field, field.replace('_', ' ').title())
        
        # Format value based on type
        if isinstance(value, dict):
            # Nested dict (e.g., blood_pressure: {systolic: 120, diastolic: 80})
            parts = [f"{k}: {v}" for k, v in value.items() if v]
            value_str = " | ".join(parts)
        elif isinstance(value, list):
            value_str = ", ".join(str(v) for v in value)
        else:
            value_str = str(value)
        
        lines.append(f"  • {display_name}: {value_str}")
    
    return "\n".join(lines)


def _build_prompt(state: AgentState, tool_results: str) -> str:
    """Build the full LLM prompt including patient context and tool results."""
    intent = state.get("intent", "general")
    name   = state.get("user_name", "the patient")
    goal   = state.get("user_goal", "")
    uid    = state.get("user_id", "")

    patient_context = f"Patient: {name}"
    if uid and uid != "unknown":
        patient_context += f" ({uid})"
    if goal and goal != "General Health":
        patient_context += f" | Primary goal: {goal}"

    user_context = (
        f"{patient_context}\n"
        f"Intent: {intent}\n"
        f"Query: {state.get('current_input', '')}\n\n"
        f"Tool results:\n{tool_results}\n\n"
        "Answer:"
    )
    return f"{BASE_SYSTEM_PROMPT}\n\n{user_context}"


def run(state: AgentState) -> AgentState:
    """
    SUCCESS node entry point.

    KEY BEHAVIOUR CHANGES: 
    1. For intent=identify with a confirmed patient, PATIENT_LOADED is emitted deterministically.
    2. For health queries with patient loaded, metrics are returned directly from user_data_tool
       without LLM invocation (fast-path). Examples:
       - "What's my resting heart rate?" → return metric directly
       - "Show me all metrics" → return comprehensive profile
       - "My VO2 max and sleep data" → extract both fields
    3. Falls back to LLM for complex reasoning, external research, or missing data.
    """
    intent  = state.get("intent", "unknown")
    session = state.get("session_id", "?")
    user_id = state.get("user_id", "?")
    user_name = state.get("user_name", "Your")
    t0      = time.time()

    logger.info("RESPONDER node: session=%s user=%s intent=%s", session, user_id, intent)

    # Short-circuit for out_of_scope (answer already set by planner)
    if intent == "out_of_scope" and state.get("final_answer"):
        logger.debug("Responder: out_of_scope short-circuit")
        return state

    tasks        = state.get("tasks", [])
    tool_results = _format_tool_results(tasks)

    # ── DETERMINE PATIENT (deterministic path) ─────────────────────
    patient_signal: dict | None = None
    deterministic_marker = ""

    if intent == "identify":
        patient_signal = _extract_patient_from_tasks(tasks)

        if patient_signal:
            logger.info(
                "Responder: deterministic patient load (skipping LLM) user_id=%s name=%s",
                patient_signal["user_id"],
                patient_signal["name"],
            )

            marker = f"PATIENT_LOADED:{json.dumps(patient_signal)}"
            message = (
                f"Got it — loading {patient_signal['name']} "
                f"({patient_signal['user_id']}). What would you like to know?"
            )
            final = message + "\n" + marker
            return {
                **state,
                "final_answer": final,
                "messages": [{"role": "assistant", "content": final}],
            }

    # ── FAST-PATH: Direct metrics for health queries ═════════════════
    # If patient is loaded and we have metric data available, return it directly
    # without LLM invocation. Covers ~80% of health queries on dashboards.
    
    if intent in ["health_query", "general"] and user_id and user_id != "unknown":
        # Extract user_data_tool result
        user_data_json = next(
            (t.get("result") for t in tasks if t.get("tool") == "user_data_tool"),
            None
        )
        
        if user_data_json:
            # Look for metrics matching the query
            matched_metrics = _extract_relevant_metrics(user_data_json, state.get("current_input", ""))
            
            if matched_metrics:
                message = _format_metrics_response(matched_metrics, user_name)
                elapsed_ms = round((time.time() - t0) * 1000, 1)
                
                logger.info(
                    "Responder: FAST-PATH metrics served for user_id=%s metrics=%d elapsed=%.0fms",
                    user_id,
                    len(matched_metrics),
                    elapsed_ms,
                )
                
                return {
                    **state,
                    "final_answer": message,
                    "messages": [{"role": "assistant", "content": message}],
                    "metadata": {
                        **state.get("metadata", {}),
                        "responder_elapsed": elapsed_ms,
                        "responder_provider": "fast_path_metrics",
                        "answer_words": len(message.split()),
                        "metrics_returned": list(matched_metrics.keys()),
                    },
                }

    # ── FALLBACK: LLM synthesis ═════════════════════════════════════
    # Use LLM for:
    #   - Web search queries (needs external research)
    #   - Hybrid queries (patient data + external context)
    #   - Reasoning-heavy health explanations
    #   - Misses on metric extraction (edge cases)
    
    llm, provider = get_responder_llm()
    prompt = _build_prompt(state, tool_results)

    logger.debug(
        "Responder: LLM synthesis (fallback) tool_results=%d chars provider=%s",
        len(tool_results),
        provider,
    )

    try:
        answer, used_provider = invoke_with_fallback(llm, provider, prompt)
        answer = answer.strip()
        if used_provider != provider:
            logger.info("Responder: used fallback provider %s", used_provider)
    except Exception as exc:
        logger.error("Responder: LLM error: %s", exc)
        answer = (
            f"⚠️ Could not generate a synthesised answer ({exc}).\n\n"
            f"Raw data from tools:\n{tool_results}"
        )

    # Strip any LLM-generated PATIENT_LOADED attempts (we use deterministic one)
    if "PATIENT_LOADED:" in answer:
        logger.debug("Responder: stripping LLM-generated PATIENT_LOADED (using deterministic version)")
        answer = answer[:answer.index("PATIENT_LOADED:")].strip()

    final_answer = answer + deterministic_marker

    elapsed_ms = round((time.time() - t0) * 1000, 1)
    logger.info(
        "RESPONDER node: answer generated intent=%s provider=%s elapsed=%.0fms words=%d",
        intent, provider, elapsed_ms, len(final_answer.split()),
    )

    return {
        **state,
        "final_answer": final_answer,
        "messages": [{"role": "assistant", "content": final_answer}],
        "metadata": {
            **state.get("metadata", {}),
            "responder_elapsed": elapsed_ms,
            "responder_provider": provider,
            "answer_words": len(final_answer.split()),
        },
    }

