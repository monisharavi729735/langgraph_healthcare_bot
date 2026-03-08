"""
planner.py
----------
PROCESS node: classifies user intent and builds an ordered task list.
Uses Ollama (local, free, no API key) via langchain-ollama.

IMPROVEMENTS OVER ORIGINAL
===========================
1. Structured logging with timing and confidence metrics.
2. Retry loop with exponential backoff for transient Ollama failures.
3. planner_retries counter threaded back into state for observability.
4. confidence field populated from LLM response (if present).
5. last_tool_error injected into prompt context for adaptive re-planning.
6. _validate_and_repair now logs every repair it makes.
7. Tool args sanitised — removes None/empty values before task build.
8. Priority field on tasks: user_data_tool runs before web_search_tool.

Domain scope: health, fitness, nutrition, medicine, wellness, sleep,
mental health, body composition, medical appointments/history.
Off-topic queries are rejected cleanly before any tools are called.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import uuid
from typing import Any, Dict, List

from src.state.graph_state import (
    AgentState, WorkflowPhase, Task, TaskStatus, make_task,
)
from src.llm_provider import get_planner_llm, invoke_with_fallback

logger = logging.getLogger(__name__)

_PLANNER_RETRIES = int(os.getenv("PLANNER_RETRIES", "2"))
_PLANNER_BACKOFF = float(os.getenv("PLANNER_BACKOFF_S", "1.5"))


# ── Fast-path regex patterns (skip LLM entirely) ───────────────────
def _detect_patient_lookup_fast_path(query: str) -> Dict[str, Any] | None:
    """
    Detect if user is requesting a patient lookup (by name or ID) using regex.
    
    Examples:
      "load patient NL-9983"      → intent="identify", query="NL-9983"
      "switch to NL-9991"         → intent="identify", query="NL-9991"
      "show me Priya Nair"         → intent="identify", query="Priya Nair"
      "Rohan"                      → intent="identify", query="Rohan"
    
    Returns:
      dict with {intent, confidence, query, reasoning} if match found,
      or None if query requires LLM analysis.
    
    This avoids ~75s LLM call for deterministic patient ID/name extraction.
    """
    q = query.strip().lower()
    
    # Pattern 1: Patient ID (NL-9983, NL-9991, etc)
    patient_id_match = re.search(r'\bNL-(\d+)\b', query, re.IGNORECASE)
    if patient_id_match:
        patient_id = patient_id_match.group(0)
        logger.info("Planner: fast-path detected patient ID '%s'", patient_id)
        return {
            "intent": "identify",
            "in_domain": True,
            "confidence": 0.98,
            "needs_user_data": False,
            "needs_web_search": False,
            "needs_calculation": False,
            "tasks": [
                {
                    "description": f"Look up patient {patient_id}",
                    "tool": "patient_lookup_tool",
                    "args": {"query": patient_id},
                    "priority": 0,
                },
            ],
            "reasoning": f"User requested patient lookup by ID: {patient_id}. Skipped LLM via regex fast-path.",
        }
    
    # Pattern 2: Keywords like "load patient", "switch to", "show me", "fetch" + next word(s)
    # Extract name/ID after these keywords
    keywords = r'\b(?:load|switch|show|fetch|lookup|pull|open|select)\s+(?:patient|me|to|the)?\s*'
    match = re.search(keywords + r'([\w\s-]+?)(?:\s*$|\s+(?:please|thanks|now))', q)
    if match:
        extracted = match.group(1).strip()
        logger.info("Planner: fast-path detected patient keyword + name '%s'", extracted)
        return {
            "intent": "identify",
            "in_domain": True,
            "confidence": 0.96,
            "needs_user_data": False,
            "needs_web_search": False,
            "needs_calculation": False,
            "tasks": [
                {
                    "description": f"Look up patient {extracted}",
                    "tool": "patient_lookup_tool",
                    "args": {"query": extracted},
                    "priority": 0,
                },
            ],
            "reasoning": f"User requested patient lookup by name: {extracted}. Skipped LLM via regex fast-path.",
        }
    
    # Pattern 3: Single word/name lookup (e.g., just "Rohan" or "Priya")
    # Only if string is short and looks like a name (not a health question)
    if len(q) < 50 and not any(
        keyword in q for keyword in [
            'what', 'how', 'why', 'tell', 'show', 'my', 'is', 'are',
            'has', 'have', 'does', 'do', 'can', 'should', 'would',
            'medication', 'symptom', 'disease', 'condition',
        ]
    ):
        # Looks like a name lookup
        if re.match(r'^[A-Za-z\s-]+$', q):
            logger.info("Planner: fast-path detected simple name '%s'", q)
            return {
                "intent": "identify",
                "in_domain": True,
                "confidence": 0.85,
                "needs_user_data": False,
                "needs_web_search": False,
                "needs_calculation": False,
                "tasks": [
                    {
                        "description": f"Look up patient {q}",
                        "tool": "patient_lookup_tool",
                        "args": {"query": q},
                        "priority": 0,
                    },
                ],
                "reasoning": f"User provided short input that looks like a name: {q}. Interpreted as patient lookup.",
            }
    
    # No fast-path match → return None to signal LLM analysis needed
    return None


# ── Metric keyword → search term translation ──────────────────────
# Maps natural language terms the user might say to the keyword tokens
# that actually appear in JSON key paths (e.g. 'resting_heart_rate_bpm').
#
# WHY THIS EXISTS:
# user_data_tool.search_user_data() splits args.query by spaces and requires
# ALL tokens to match. Passing the raw natural language query ("What is the
# resting heart rate and HRV?") produces terms like ['what','is','the'] which
# never appear in any JSON key → 0 hits → LLM gets only top-level key names
# instead of actual metric values.
#
# FIX: _detect_health_metric_fast_path calls extract_search_terms() to convert
# the natural language query into targeted keyword tokens before passing to
# user_data_tool.

_METRIC_KEYWORD_MAP = [
    # (trigger_phrases_in_query,                          search_tokens_for_user_data)
    (['resting heart rate', 'resting hr', 'rhr'],        'resting_heart_rate_bpm'),
    (['hrv', 'heart rate variability', 'heart variability'], 'hrv'),
    (['heart rate'],                                      'heart_rate'),
    (['blood pressure', 'bp', 'systolic', 'diastolic'],  'resting_bp'),
    (['vo2', 'vo2max', 'vo2 max', 'oxygen uptake'],      'vo2_max'),
    (['spo2', 'oxygen saturation'],                      'spo2'),
    (['glucose', 'blood sugar'],                         'glucose'),
    (['hba1c', 'haemoglobin a1c', 'hemoglobin a1c'],    'hba1c'),
    (['bmi', 'body mass index'],                         'bmi'),
    (['body fat', 'fat percentage', 'fat pct'],         'body_fat'),
    (['muscle mass'],                                    'muscle_mass'),
    (['weight', 'body weight'],                          'weight'),
    (['height'],                                         'height'),
    (['vitamin d'],                                      'vitamin_d'),
    (['vitamin b12', 'b12'],                            'b12'),
    (['cortisol'],                                       'cortisol'),
    (['testosterone'],                                   'testosterone'),
    (['cholesterol', 'ldl', 'hdl', 'triglyceride', 'lipid'], 'cholesterol ldl hdl triglyceride'),
    (['sleep'],                                          'sleep'),
    (['grip strength', 'grip'],                         'grip_strength'),
    (['pushup', 'push up', 'push-up'],                  'pushups'),
    (['vertical jump'],                                  'vertical_jump'),
    (['bmr', 'basal metabolic'],                        'bmr'),
    (['allerg'],                                         'allerg'),
    (['appointment', 'visit'],                          'appointment'),
    (['medication', 'medicine', 'prescription'],        'medication'),
    (['vaccin', 'immunis', 'immuniz'],                  'vaccin'),
    (['surgery', 'surgical', 'operation'],              'surgery'),
    (['dental', 'teeth', 'tooth'],                      'dental'),
    (['fitness', 'performance', 'athletic'],            'fitness'),
    (['metrics', 'vitals', 'readings', 'health data',
      'my data', 'everything', 'all data'],             'health metrics vitals'),
]

_SEARCH_STOPWORDS = {
    'what', 'is', 'are', 'the', 'my', 'me', 'i', 'show', 'tell', 'give',
    'get', 'fetch', 'find', 'check', 'display', 'and', 'or', 'for', 'of',
    'a', 'an', 'to', 'how', 'can', 'could', 'would', 'should', 'please',
    'latest', 'current', 'recent', 'now', 'today', 'value', 'values',
    'reading', 'result', 'results', 'level', 'levels', 'number', 'numbers',
}


def _extract_search_terms(query: str) -> str:
    """
    Convert a natural language query into keyword tokens suitable for
    user_data_tool.search_user_data().

    user_data_tool splits args.query by spaces and requires ALL tokens to
    appear in either the JSON key path or the serialised value. Natural
    language words like 'what', 'is', 'the' never appear in JSON keys,
    so the search returns 0 hits and falls back to top-level key listing.

    Strategy:
      1. Scan the query against _METRIC_KEYWORD_MAP — return mapped tokens
         when a known metric phrase is detected.
      2. Fall back to stopword-stripped query tokens for unmapped queries.

    Examples:
      "What is the resting heart rate and HRV?" → "resting_heart_rate hrv heart_rate"
      "Show me my blood pressure"               → "blood_pressure"
      "What is my VO2 max?"                     → "vo2_max"
      "What are my upcoming appointments?"      → "appointment"
    """
    q = query.lower()
    matched: list[str] = []

    for triggers, search_term in _METRIC_KEYWORD_MAP:
        for trigger in triggers:
            if trigger in q:
                for token in search_term.split():
                    if token not in matched:
                        matched.append(token)
                break  # one trigger per group is sufficient

    if matched:
        result = ' '.join(matched)
        logger.debug("extract_search_terms: %r → %r (via keyword map)", query, result)
        return result

    # Fallback: strip stopwords and punctuation
    _PUNCT = '?!.,;:\'"'
    tokens = [
        t.strip(_PUNCT)
        for t in q.split()
        if t.strip(_PUNCT) not in _SEARCH_STOPWORDS and len(t.strip(_PUNCT)) > 2
    ]
    result = ' '.join(tokens) if tokens else query
    logger.debug("extract_search_terms: %r → %r (via stopword strip)", query, result)
    return result



def _detect_health_metric_fast_path(query: str, user_id: str) -> Dict[str, Any] | None:
    """
    Detect if user is asking for a health metric (resting HR, blood pressure, glucose, etc.)
    when a patient is already loaded.
    
    This is ONLY triggered when user_id is known/loaded (not "unknown").
    
    Examples:
      "What is my resting heart rate?"  → intent="health_query", user_data needed
      "Show me my VO2 max"               → intent="health_query", user_data needed
      "My blood pressure"                → intent="health_query", user_data needed
      "How are my metrics?"              → intent="general", user_data needed
    
    Returns:
      dict with {intent: "health_query", tasks: [user_data_tool]} if match found,
      or None if query is not clearly a metric question.
    
    This skips ~75s LLM call for simple "show me my metric" queries.
    """
    if not user_id or user_id == "unknown":
        return None  # Only if patient is loaded
    
    q = query.strip().lower()
    
    # Patterns that clearly indicate metric queries
    metric_keywords = [
        # Cardiovascular
        'resting heart rate', 'resting hr', 'heart rate', 'hrv', 'heart variability',
        'blood pressure', 'heart',
        # Respiratory
        'vo2', 'oxygen', 'spo2',
        # Metabolic
        'glucose', 'blood sugar', 'hba1c', 'bmr', 'metabolic',
        # Structural
        'weight', 'height', 'bmi', 'body fat', 'muscle mass',
        # Sleep
        'sleep',
        # Performance
        'grip strength', 'pushups', 'vertical jump',
        # Biomarkers
        'vitamin d', 'b12', 'iron', 'hemoglobin', 'cortisol', 'testosterone',
        'cholesterol', 'ldl', 'hdl', 'triglyceride', 'lipid',
        # Generic metric queries
        'metrics', 'vital', 'measurements', 'readings', 'health data', 'my data',
        'everything', 'all data', 'all metrics', 'all my', 'summary',
        # Medical history / appointments
        'appointment', 'visit', 'medication', 'medicine', 'prescription',
        'allerg', 'dental', 'teeth', 'surgery', 'vaccin', 'immunis',
        # Fitness / lifestyle
        'fitness', 'performance', 'athletic', 'workout', 'diet', 'nutrition',
        'calorie', 'protein', 'supplement',
    ]
    
    # Check if query is asking for metrics
    has_metric_keyword = any(keyword in q for keyword in metric_keywords)
    logger.debug("Metric fast-path: has_metric_keyword=%s (query_lower='%s')", has_metric_keyword, q)
    
    if not has_metric_keyword:
        logger.debug("Metric fast-path: no metric keywords found, falling through to LLM")
        return None  # Not a metric query
    
    # Exclude queries about general health knowledge (not personal data)
    is_general_knowledge = any(word in q for word in [
        'explain', 'define', 'what is a', 'healthy', 'normal', 'good',
        'what about', 'tell me about', 'how does',
    ])
    logger.debug("Metric fast-path: is_general_knowledge=%s", is_general_knowledge)
    
    if is_general_knowledge:
        # Could be a general health question or definition request
        # This should go to LLM for context
        logger.debug("Metric fast-path: marked as general knowledge, falling through to LLM")
        return None
    
    # SMART INFERENCE: If patient is loaded AND query contains metric keywords
    # AND it's not a general knowledge question, assume it's a personal query.
    # This allows queries like:
    #   - "What is the resting heart rate and HRV?" (not "my" but clearly personal)
    #   - "Show the metrics" (imperative, clearly personal when patient is loaded)
    #   - "How's my glucose?" (with "my")
    
    # The key insight: if patient is loaded and they ask about metrics,
    # they're asking about THEIR metrics, not hypothetical metrics.

    logger.info(
        "Planner: FAST-PATH detected metric query for user_id=%s: %.80r",
        user_id, query
    )
    
    return {
        "intent": "health_query",
        "in_domain": True,
        "confidence": 0.95,
        "needs_user_data": True,
        "needs_web_search": False,
        "needs_calculation": False,
        "tasks": [
            {
                "description": "Fetch patient health metrics from profile",
                "tool": "user_data_tool",
                "args": {"query": _extract_search_terms(query)},  # Convert to keyword tokens for user_data_tool
                "priority": 0,
            },
        ],
        "reasoning": f"User requested personal health metrics. Skipped LLM via metric fast-path (user_id={user_id}).",
    }



# ── Few-shot examples covering every routing path ─────────────────
FEW_SHOT_EXAMPLES = """
EXAMPLE 1 — personal health data only:
Query: "What is my resting heart rate?"
{
  "intent": "health_query",
  "in_domain": true,
  "confidence": 0.97,
  "needs_user_data": true,
  "needs_web_search": false,
  "needs_calculation": false,
  "tasks": [
    {"description": "Fetch resting heart rate from health profile", "tool": "user_data_tool", "args": {"query": "resting_heart_rate"}, "priority": 0},
    {"description": "Synthesise answer", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "Personal health value available in the user JSON."
}

EXAMPLE 2 — external health/medical information only:
Query: "What are the latest guidelines for treating an impacted wisdom tooth?"
{
  "intent": "web_search",
  "in_domain": true,
  "confidence": 0.93,
  "needs_user_data": false,
  "needs_web_search": true,
  "needs_calculation": false,
  "tasks": [
    {"description": "Search clinical guidelines for impacted wisdom tooth treatment", "tool": "web_search_tool", "args": {"query": "impacted wisdom tooth removal clinical guidelines 2024"}, "priority": 0},
    {"description": "Synthesise answer", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "Requires current external medical information."
}

EXAMPLE 3 — personal data AND external context combined:
Query: "My VO2 max is 48.5 — how does that compare to other men my age and how can I improve it?"
{
  "intent": "hybrid",
  "in_domain": true,
  "confidence": 0.95,
  "needs_user_data": true,
  "needs_web_search": true,
  "needs_calculation": false,
  "tasks": [
    {"description": "Fetch VO2 max and fitness profile", "tool": "user_data_tool", "args": {"query": "vo2_max fitness endurance"}, "priority": 0},
    {"description": "Search VO2 max norms and improvement strategies", "tool": "web_search_tool", "args": {"query": "VO2 max norms by age endurance training improvement strategies"}, "priority": 1},
    {"description": "Synthesise answer", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "Needs personal VO2 value plus external benchmarks and research."
}

EXAMPLE 4 — health concept, model knowledge sufficient:
Query: "What does HRV mean and why does it matter for recovery?"
{
  "intent": "general",
  "in_domain": true,
  "confidence": 0.99,
  "needs_user_data": false,
  "needs_web_search": false,
  "needs_calculation": false,
  "tasks": [
    {"description": "Synthesise answer from model knowledge", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "General health concept the model can explain directly."
}

EXAMPLE 5 — greeting or conversational opener:
Query: "hello" or "hi" or "hey"
{
  "intent": "greeting",
  "in_domain": true,
  "confidence": 1.0,
  "needs_user_data": false,
  "needs_web_search": false,
  "needs_calculation": false,
  "tasks": [
    {"description": "Respond to greeting and ask which patient to load", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "Conversational greeting — respond warmly, ask for patient name or ID."
}

EXAMPLE 6 — user mentions a patient name or ID:
Query: "show me patient NL-9983" or "load Priya Nair" or "switch to Rohan"
{
  "intent": "identify",
  "in_domain": true,
  "confidence": 0.98,
  "needs_user_data": false,
  "needs_web_search": false,
  "needs_calculation": false,
  "tasks": [
    {"description": "Look up patient by name or ID", "tool": "patient_lookup_tool", "args": {"query": "Rohan"}, "priority": 0},
    {"description": "Confirm patient identity and load profile", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "User is requesting to switch to or load a specific patient. NOTE: args.query contains ONLY the name/ID with filler words stripped (e.g. 'load patient NL-9983' → 'NL-9983'). See ROUTING RULES point 2 for extraction examples."
}

EXAMPLE 7 — clearly off-topic:
Query: "Write me a poem about the ocean." or "Who won the cricket world cup?"
{
  "intent": "out_of_scope",
  "in_domain": false,
  "confidence": 0.99,
  "needs_user_data": false,
  "needs_web_search": false,
  "needs_calculation": false,
  "tasks": [
    {"description": "Synthesise answer", "tool": "summariser_tool", "args": {}, "priority": 99}
  ],
  "reasoning": "No connection to health, fitness, medicine, or wellness."
}
"""

_VALID_TOOLS = {
    "user_data_tool",
    "web_search_tool",
    "calculator_tool",
    "summariser_tool",
    "patient_lookup_tool",
}

_REJECTION_MESSAGES = [
    "That's outside my scope. I'm a health AI — try asking about vitals, lab results, appointments, medications, or any health and wellness topic.",
    "I can only help with health, fitness, medicine, and wellness topics. Try asking about patient data, a medical concept, or a health research question.",
    "Out of domain. Ask me about health metrics, clinical data, nutrition, exercise, or medical history instead.",
]
_rejection_idx = 0


def _rejection_message() -> str:
    global _rejection_idx
    msg = _REJECTION_MESSAGES[_rejection_idx % len(_REJECTION_MESSAGES)]
    _rejection_idx += 1
    return msg


def build_system_prompt(
    user_id:    str,
    user_name:  str,
    user_age:   Any,
    user_gender: str,
    user_goal:  str,
    last_error: str | None = None,
) -> str:
    """
    Build a fully generic planning prompt scoped to the current patient.
    All identity comes from the loaded user profile — no hardcoded values.

    Args:
        user_id:     Patient ID.
        user_name:   Patient display name.
        user_age:    Patient age (int or "unknown").
        user_gender: Patient gender string.
        user_goal:   Primary health goal.
        last_error:  Previous tool error, injected for adaptive re-planning.
    """
    identity = f"patient {user_name} (ID: {user_id})"
    if user_age and user_age != "unknown":
        identity += f", {user_age} years old"
    if user_gender and user_gender != "unknown":
        identity += f", {user_gender}"
    if user_goal and user_goal != "General Health":
        identity += f". Primary health goal: {user_goal}"

    error_context = ""
    if last_error:
        error_context = (
            f"\n\nPREVIOUS TOOL ERROR (adapt your plan to avoid this):\n"
            f"  {last_error}\n"
        )

    return (
        f"You are a task planner for a clinical health AI assistant. "
        f"The currently selected patient is {identity}.\n\n"

        "DOMAIN SCOPE — handle these:\n"
        "  - Greetings, conversational openers → always in_domain=true, intent=greeting\n"
        "  - Any health concept, disease, medication, symptom, anatomy → in_domain=true\n"
        "  - Fitness, nutrition, medicine, wellness, sleep, mental health → in_domain=true\n"
        "  - Patient personal data, appointments, lab results → in_domain=true\n"
        "  - Research, clinical guidelines, medical literature → in_domain=true\n\n"

        "OUT OF SCOPE — only reject if there is ZERO health relevance:\n"
        "  coding help, political opinions, sports scores, creative writing,\n"
        "  financial advice, entertainment news. When in doubt, treat as in_domain=true.\n\n"

        "The patient's health data is stored in JSON and available via user_data_tool. Key categories:\n"
        "  structural: height, weight, BMI, body fat, muscle mass\n"
        "  metabolic: BMR, glucose, HbA1c, lipid panel\n"
        "  respiratory_cardiac: VO2 max, resting HR, blood pressure, SpO2\n"
        "  biomarkers: vitamin D, B12, haemoglobin, cortisol, testosterone, CRP\n"
        "  physical_performance: grip strength, vertical jump, max pushups\n"
        "  allergies: list of substances and severity\n"
        "  preferences: diet type, workout schedule, recovery tools\n"
        "  dental_vault: dental visit history\n"
        "  cardiovascular_matrix: HR, HRV, ECG history\n"
        "  fitness_milestones: run times, lift PRs, biomechanics\n"
        "  medical_interventions: appointments, vaccinations, surgeries\n\n"

        "ROUTING RULES:\n"
        "1. Greetings → intent=greeting, in_domain=true, summariser_tool only\n"
        "2. Patient name/ID lookup → intent=identify, patient_lookup_tool first\n"
        "   CRITICAL: Extract only the patient name or ID into args.query.\n"
        "   Strip filler words: 'load', 'patient', 'show', 'switch', 'me', 'to', 'the'.\n"
        "   Example: 'load patient NL-9982' → args.query: 'NL-9982'\n"
        "   Example: 'switch to Aryan Mehta' → args.query: 'Aryan Mehta'\n"
        "3. Health concept/disease/definition → intent=general, summariser_tool only\n"
        "4. Patient's personal values, history, appointments → user_data_tool\n"
        "5. Research, guidelines, external medical info → web_search_tool\n"
        "6. Needs patient data AND external context → use both tools\n"
        "7. Calculations → calculator_tool (presets: bmi, max_hr, bmr_male, bmr_female)\n"
        "8. Only set in_domain=false for queries with ZERO health relevance\n"
        "9. Include a 'confidence' field (0.0–1.0) reflecting your classification certainty\n"
        "10. Include a 'priority' field on each task (lower = runs first; summariser_tool always 99)\n\n"
        + error_context
        + FEW_SHOT_EXAMPLES
        + "\nPlan this query. Return ONLY valid JSON matching the examples above, no other text:"
    )


def _extract_json(text: str) -> str:
    """Strip markdown fences and extract the outermost JSON object."""
    text = re.sub(r"```(?:json)?", "", text).strip()
    # Try to find a full JSON object
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return match.group(0) if match else text


def _validate_and_repair(plan_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate the LLM plan and apply repairs to common failure modes.

    Repairs applied:
      - Remove unknown tools (logs each removal).
      - Remove tasks with empty tool field.
      - Ensure exactly one summariser_tool task at the end.
      - Ensure task args is always a dict.
      - Clamp priority values to [0, 99].
      - Validate tool-specific required arguments (e.g., preset for calculator_tool).
    """
    tasks = plan_data.get("tasks", [])
    repaired: List[Dict] = []

    for t in tasks:
        tool = t.get("tool", "")
        if not tool:
            logger.warning("Planner repair: removing task with empty tool field: %r", t)
            continue
        if tool not in _VALID_TOOLS:
            logger.warning("Planner repair: unknown tool %r removed from plan", tool)
            continue
        if tool == "summariser_tool":
            continue  # will be added at end

        # Sanitise args
        raw_args = t.get("args", {}) or {}
        clean_args = {k: v for k, v in raw_args.items() if v is not None and v != ""}
        
        # ── Tool-specific validation ───────────────────────────────
        
        # calculator_tool requires a preset
        if tool == "calculator_tool":
            if not clean_args.get("preset"):
                logger.warning(
                    "Planner repair: calculator_tool task has no preset — removing"
                )
                continue
        
        # patient_lookup_tool requires a query
        if tool == "patient_lookup_tool":
            if not clean_args.get("query"):
                logger.warning(
                    "Planner repair: patient_lookup_tool task has no query — removing"
                )
                continue
        
        # user_data_tool requires a query
        if tool == "user_data_tool":
            if not clean_args.get("query"):
                logger.warning(
                    "Planner repair: user_data_tool task has no query — removing"
                )
                continue
        
        t = {**t, "args": clean_args}

        # Clamp priority
        pri = t.get("priority", 0)
        if not isinstance(pri, int) or not (0 <= pri <= 98):
            t = {**t, "priority": max(0, min(98, int(pri or 0)))}

        repaired.append(t)

    # Always append summariser_tool last
    repaired.append({
        "description": "Synthesise final answer",
        "tool":        "summariser_tool",
        "args":        {},
        "priority":    99,
    })

    plan_data["tasks"] = repaired
    logger.debug(
        "Planner repair: %d original → %d repaired tasks",
        len(tasks), len(repaired),
    )
    return plan_data


def _build_tasks(raw_tasks: List[Dict]) -> List[Task]:
    """Convert raw plan dicts into Task TypedDicts with full metadata."""
    return [
        make_task(
            tool=t["tool"],
            description=t.get("description", ""),
            args=t.get("args", {}),
            priority=t.get("priority", 0),
        )
        for t in raw_tasks
    ]


def run(state: AgentState) -> AgentState:
    """
    PROCESS node entry point.

    Classifies the user query, builds an ordered task list, and transitions
    to ACTION (or FAIL on unrecoverable errors).

    Observability:
      - Logs intent, confidence, task count, and planning duration.
      - Updates metadata with planner_model and plan_reasoning.
      - Increments planner_retries on each retry attempt.
      
    OPTIMIZATION:
      - First checks for deterministic patient lookup patterns (regex).
      - If matched, returns immediately without LLM call (~40ms vs ~75s).
    """
    query = state.get("current_input", "")
    logger.info(
        "PROCESS node: session=%s user=%s input=%.80r",
        state.get("session_id", "?"),
        state.get("user_id", "?"),
        query,
    )
    t0 = time.time()

    # ── FAST PATH 1: Detect patient lookups (regex) ──────────────────
    fast_path = _detect_patient_lookup_fast_path(query)
    if fast_path:
        elapsed_ms = round((time.time() - t0) * 1000, 1)
        plan_data = fast_path
        
        # Append summariser_tool
        plan_data["tasks"] = list(plan_data.get("tasks", [])) + [
            {
                "description": "Confirm patient identity and load profile",
                "tool": "summariser_tool",
                "args": {},
                "priority": 99,
            }
        ]
        
        tasks = _build_tasks(plan_data.get("tasks", []))
        
        logger.info(
            "Planner: FAST-PATH intent=%s confidence=%.2f tasks=%d elapsed=%.0fms",
            plan_data.get("intent"),
            plan_data.get("confidence", 0.0),
            len(tasks),
            elapsed_ms,
        )
        
        return {
            **state,
            "phase":            WorkflowPhase.ACTION.value,
            "intent":           plan_data.get("intent", "unknown"),
            "confidence":       float(plan_data.get("confidence", 0.0)),
            "tasks":            tasks,
            "planner_retries":  state.get("planner_retries", 0),
            "metadata": {
                **state.get("metadata", {}),
                "plan_reasoning":  plan_data.get("reasoning", "Fast-path patient lookup via regex"),
                "planner_model":   "regex_fast_path/patient_id",
                "planner_elapsed": elapsed_ms,
            },
        }

    # ── FAST PATH 2: Detect metric queries (patient must be loaded) ───
    user_id = state.get("user_id", "unknown")
    if user_id and user_id != "unknown":
        fast_path = _detect_health_metric_fast_path(query, user_id)
        
        if fast_path:
            elapsed_ms = round((time.time() - t0) * 1000, 1)
            plan_data = fast_path
            
            # Append summariser_tool
            plan_data["tasks"] = list(plan_data.get("tasks", [])) + [
                {
                    "description": "Synthesise final answer",
                    "tool": "summariser_tool",
                    "args": {},
                    "priority": 99,
                }
            ]
            
            tasks = _build_tasks(plan_data.get("tasks", []))
            
            logger.info(
                "Planner: FAST-PATH metric query intent=%s confidence=%.2f tasks=%d elapsed=%.0fms",
                plan_data.get("intent"),
                plan_data.get("confidence", 0.0),
                len(tasks),
                elapsed_ms,
            )
            
            return {
                **state,
                "phase":            WorkflowPhase.ACTION.value,
                "intent":           plan_data.get("intent", "unknown"),
                "confidence":       float(plan_data.get("confidence", 0.0)),
                "tasks":            tasks,
                "planner_retries":  state.get("planner_retries", 0),
                "metadata": {
                    **state.get("metadata", {}),
                    "plan_reasoning":  plan_data.get("reasoning", "Fast-path metric query via regex"),
                    "planner_model":   "regex_fast_path/metric_query",
                    "planner_elapsed": elapsed_ms,
                },
            }

    # ── LLM FALLBACK: Standard planner (for complex intents) ────────

    prompt = build_system_prompt(
        user_id=state.get("user_id", "unknown"),
        user_name=state.get("user_name", "the patient"),
        user_age=state.get("user_age", "unknown"),
        user_gender=state.get("user_gender", "unknown"),
        user_goal=state.get("user_goal", "General Health"),
        last_error=state.get("last_tool_error"),
    ) + "\n\nQuery: " + query

    # ── LLM call with retry (Gemini-first, Ollama-fallback) ────────────────
    plan_data: Dict[str, Any] | None = None
    last_exc: Exception | None = None
    current_retries = state.get("planner_retries", 0)
    _llm, _provider = get_planner_llm()

    for attempt in range(_PLANNER_RETRIES + 1):
        try:
            raw_text, _used = invoke_with_fallback(_llm, _provider, prompt)
            raw_text  = _extract_json(raw_text)
            plan_data = json.loads(raw_text)
            if _used != _provider:
                logger.info("Planner: used fallback provider %s", _used)
            break
        except json.JSONDecodeError as exc:
            logger.warning(
                "Planner: JSON parse error attempt %d/%d: %s | raw=%.120r",
                attempt + 1, _PLANNER_RETRIES + 1, exc, raw_text,
            )
            last_exc = exc
        except Exception as exc:
            logger.warning(
                "Planner: LLM error attempt %d/%d: %s",
                attempt + 1, _PLANNER_RETRIES + 1, exc,
            )
            last_exc = exc

        if attempt < _PLANNER_RETRIES:
            backoff = _PLANNER_BACKOFF * (2 ** attempt)
            logger.info("Planner: backing off %.1fs before retry", backoff)
            time.sleep(backoff)

    if plan_data is None:
        logger.error("Planner: all %d attempts failed: %s", _PLANNER_RETRIES + 1, last_exc)
        return {
            **state,
            "phase":          WorkflowPhase.FAIL.value,
            "error_message":  (
                f"Planner failed after {_PLANNER_RETRIES + 1} attempts: {last_exc}. "
                f"Check GEMINI_API_KEY or run `ollama serve`."
            ),
            "planner_retries": current_retries + _PLANNER_RETRIES + 1,
        }

    elapsed_ms = round((time.time() - t0) * 1000, 1)
    intent     = plan_data.get("intent", "unknown")
    confidence = float(plan_data.get("confidence", 0.0))

    logger.info(
        "Planner: intent=%s confidence=%.2f in_domain=%s tasks=%d elapsed=%.0fms",
        intent,
        confidence,
        plan_data.get("in_domain", True),
        len(plan_data.get("tasks", [])),
        elapsed_ms,
    )

    # ── Domain gate ────────────────────────────────────────────────
    if not plan_data.get("in_domain", True) or intent == "out_of_scope":
        rejection = _rejection_message()
        logger.info("PROCESS node: out-of-scope query rejected (confidence=%.2f)", confidence)
        return {
            **state,
            "phase":          WorkflowPhase.SUCCESS.value,
            "intent":         "out_of_scope",
            "confidence":     confidence,
            "tasks":          [],
            "final_answer":   rejection,
            "messages":       [{"role": "assistant", "content": rejection}],
            "planner_retries": current_retries,
            "metadata": {
                **state.get("metadata", {}),
                "plan_reasoning":  plan_data.get("reasoning", "out of scope"),
                "planner_model":   _provider,
                "planner_elapsed": elapsed_ms,
            },
        }

    plan_data = _validate_and_repair(plan_data)
    tasks     = _build_tasks(plan_data.get("tasks", []))

    # ── Check if user_data_tool is needed but no patient loaded ─────
    user_id = state.get("user_id", "unknown")
    has_user_data_task = any(t["tool"] == "user_data_tool" for t in tasks)
    
    if has_user_data_task and (not user_id or user_id == "unknown"):
        # Redirect to patient lookup
        logger.warning(
            "Planner: user_data_tool requested but no patient loaded. "
            "Redirecting to patient_lookup_tool (ask user which patient)."
        )
        return {
            **state,
            "phase":            WorkflowPhase.SUCCESS.value,
            "intent":           "identify",
            "confidence":       0.85,
            "tasks":            [],
            "final_answer":     "Which patient would you like to look at? Say their name or ID.",
            "messages":         [{"role": "assistant", "content": "Which patient would you like to look at? Say their name or ID."}],
            "planner_retries":  current_retries,
            "metadata": {
                **state.get("metadata", {}),
                "plan_reasoning":  "User queried patient data without loading a patient first.",
                "planner_model":   _provider,
                "planner_elapsed": elapsed_ms,
            },
        }

    logger.info(
        "PROCESS node: built %d tasks for intent=%s → ACTION",
        len(tasks), intent,
    )

    return {
        **state,
        "phase":            WorkflowPhase.ACTION.value,
        "previous_phase":   WorkflowPhase.PROCESS.value,
        "intent":           intent,
        "confidence":       confidence,
        "plan":             [t["tool"] for t in plan_data.get("tasks", [])],
        "tasks":            tasks,
        "current_task_idx": 0,
        "planner_retries":  current_retries,
        "metadata": {
            **state.get("metadata", {}),
            "plan_reasoning":  plan_data.get("reasoning", ""),
            "planner_model":   _provider,
            "planner_elapsed": elapsed_ms,
        },
    }
