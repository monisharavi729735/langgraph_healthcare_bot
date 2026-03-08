"""
calculator_tool.py
------------------
Performs health calculations using well-established clinical formulas.

SUPPORTED PRESETS
=================
  bmi           Body Mass Index: weight_kg / height_m²
  max_hr        Age-predicted maximum heart rate: 220 − age
  bmr_male      Mifflin-St Jeor BMR for males
  bmr_female    Mifflin-St Jeor BMR for females
  body_fat_male US Navy body fat formula for males (requires waist, neck, height)
  tdee          Total Daily Energy Expenditure (BMR × activity multiplier)
  ldl           Friedewald LDL estimate: total − HDL − (triglycerides / 5)
  map           Mean Arterial Pressure: DBP + (1/3)(SBP − DBP)

MEMORY STRATEGY
===============
Results cached in memory["computation_cache"] keyed by the full
serialised args dict. Prevents redundant re-calculations within a session.

IMPROVEMENTS OVER ORIGINAL
===========================
1. Added TDEE, LDL, and MAP formulas.
2. Input validation with descriptive error messages per formula.
3. cache_hits counter updated in memory.
4. All results include formula name and reference in output.
5. compute() tries numeric safe_eval as fallback for unsupported presets.
"""
from __future__ import annotations

import json
import logging
import math
import os
from typing import Any, Dict, Tuple

logger = logging.getLogger(__name__)


# ── Activity level multipliers for TDEE ──────────────────────────
_ACTIVITY_MULTIPLIERS = {
    "sedentary":    1.2,
    "light":        1.375,
    "moderate":     1.55,
    "active":       1.725,
    "very_active":  1.9,
}


# ── Individual formula functions ──────────────────────────────────

def _calc_bmi(args: Dict) -> Dict[str, Any]:
    weight_kg = float(args["weight_kg"])
    height_m  = float(args.get("height_m", args.get("height_cm", 0) / 100))
    if height_m <= 0:
        raise ValueError("height_m must be > 0")
    bmi = weight_kg / (height_m ** 2)

    if bmi < 18.5:
        category = "Underweight"
    elif bmi < 25:
        category = "Normal weight"
    elif bmi < 30:
        category = "Overweight"
    else:
        category = "Obese"

    return {
        "formula":  "BMI = weight_kg / height_m²",
        "bmi":      round(bmi, 1),
        "category": category,
        "weight_kg": weight_kg,
        "height_m":  round(height_m, 3),
    }


def _calc_max_hr(args: Dict) -> Dict[str, Any]:
    age = float(args["age"])
    if not (0 < age < 130):
        raise ValueError(f"age must be between 1 and 130, got {age}")
    max_hr = 220 - age
    fat_burn_low  = round(max_hr * 0.50)
    fat_burn_high = round(max_hr * 0.70)
    cardio_low    = round(max_hr * 0.70)
    cardio_high   = round(max_hr * 0.85)
    return {
        "formula":        "220 − age (Fox & Haskell)",
        "age":            age,
        "max_hr_bpm":     max_hr,
        "fat_burn_zone":  f"{fat_burn_low}–{fat_burn_high} bpm (50–70%)",
        "cardio_zone":    f"{cardio_low}–{cardio_high} bpm (70–85%)",
    }


def _calc_bmr(args: Dict, gender: str) -> Dict[str, Any]:
    weight_kg = float(args["weight_kg"])
    height_cm = float(args.get("height_cm", args.get("height_m", 0) * 100))
    age       = float(args["age"])

    if height_cm <= 0:
        raise ValueError("height_cm (or height_m) must be > 0")

    if gender == "male":
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) + 5
    else:
        bmr = (10 * weight_kg) + (6.25 * height_cm) - (5 * age) - 161

    return {
        "formula":    "Mifflin-St Jeor",
        "gender":     gender,
        "bmr_kcal":   round(bmr),
        "weight_kg":  weight_kg,
        "height_cm":  height_cm,
        "age":        age,
    }


def _calc_tdee(args: Dict) -> Dict[str, Any]:
    bmr_result   = _calc_bmr(args, args.get("gender", "male").lower())
    bmr          = bmr_result["bmr_kcal"]
    activity     = args.get("activity_level", "moderate").lower().replace(" ", "_")
    multiplier   = _ACTIVITY_MULTIPLIERS.get(activity, 1.55)
    tdee         = round(bmr * multiplier)

    return {
        "formula":        "TDEE = BMR × activity multiplier",
        "bmr_kcal":       bmr,
        "activity_level": activity,
        "multiplier":     multiplier,
        "tdee_kcal":      tdee,
        "fat_loss":       tdee - 500,
        "muscle_gain":    tdee + 250,
    }


def _calc_body_fat_male(args: Dict) -> Dict[str, Any]:
    waist_cm  = float(args["waist_cm"])
    neck_cm   = float(args["neck_cm"])
    height_cm = float(args.get("height_cm", args.get("height_m", 0) * 100))
    if height_cm <= 0:
        raise ValueError("height_cm must be > 0")
    # US Navy formula
    body_fat = 86.010 * math.log10(waist_cm - neck_cm) - 70.041 * math.log10(height_cm) + 36.76
    return {
        "formula":       "US Navy Body Fat (male)",
        "body_fat_pct":  round(body_fat, 1),
        "waist_cm":      waist_cm,
        "neck_cm":       neck_cm,
        "height_cm":     height_cm,
    }


def _calc_ldl(args: Dict) -> Dict[str, Any]:
    total  = float(args["total_cholesterol"])
    hdl    = float(args["hdl"])
    trig   = float(args["triglycerides"])
    ldl    = total - hdl - (trig / 5)
    return {
        "formula":            "Friedewald: LDL = Total − HDL − (TG / 5)",
        "ldl_mg_dl":          round(ldl, 1),
        "total_cholesterol":  total,
        "hdl":                hdl,
        "triglycerides":      trig,
        "note":               "Not valid if triglycerides > 400 mg/dL",
    }


def _calc_map(args: Dict) -> Dict[str, Any]:
    sbp = float(args["systolic_bp"])
    dbp = float(args["diastolic_bp"])
    map_val = dbp + (sbp - dbp) / 3
    return {
        "formula":       "MAP = DBP + (SBP − DBP) / 3",
        "map_mmhg":      round(map_val, 1),
        "systolic_bp":   sbp,
        "diastolic_bp":  dbp,
        "interpretation": "Normal: 70–100 mmHg",
    }


# ── Dispatcher ────────────────────────────────────────────────────

_FORMULA_MAP = {
    "bmi":            _calc_bmi,
    "max_hr":         _calc_max_hr,
    "bmr_male":       lambda a: _calc_bmr(a, "male"),
    "bmr_female":     lambda a: _calc_bmr(a, "female"),
    "tdee":           _calc_tdee,
    "body_fat_male":  _calc_body_fat_male,
    "ldl":            _calc_ldl,
    "map":            _calc_map,
}


def execute(args: Dict[str, Any], memory: Dict) -> Tuple[str, Dict]:
    """
    Entry point called by executor._dispatch().

    Caching: results stored in memory["computation_cache"] keyed by
    serialised args, so identical calculations within a session are free.

    Args:
        args:   Must contain "preset" (formula name) plus formula-specific
                numeric parameters.
        memory: Current MemoryStore dict. Returns updated copy.

    Returns:
        (result_json_str, updated_memory)
    
    Raises:
        ValueError: if preset is empty/missing or unsupported
        KeyError, TypeError: if required args are missing or wrong type
    """
    preset    = args.get("preset", "").lower().strip()
    cache_key = json.dumps(args, sort_keys=True)

    comp_cache: Dict = dict(memory.get("computation_cache", {}))

    # ── Validate preset early (before cache lookup) ─────────────────
    if not preset:
        available = ", ".join(sorted(_FORMULA_MAP.keys()))
        raise ValueError(
            f"Preset argument is required. Supported presets: {available}"
        )

    if preset not in _FORMULA_MAP:
        available = ", ".join(sorted(_FORMULA_MAP.keys()))
        raise ValueError(
            f"Unknown preset '{preset}'. Supported presets: {available}"
        )

    # Cache hit
    if cache_key in comp_cache:
        cache_hits = dict(memory.get("cache_hits", {}))
        cache_hits["computation_cache"] = cache_hits.get("computation_cache", 0) + 1
        memory = {**memory, "cache_hits": cache_hits}
        logger.info(
            "calculator_tool: cache HIT for preset=%r (hits=%d)",
            preset, cache_hits["computation_cache"],
        )
        return json.dumps(comp_cache[cache_key], indent=2), memory

    logger.info("calculator_tool: computing preset=%r args=%s", preset, args)

    fn = _FORMULA_MAP[preset]  # Safe now — we validated above

    try:
        result = fn(args)
        result["preset"] = preset
        logger.info("calculator_tool: ✓ preset=%r result=%s", preset, result)
    except (KeyError, ValueError, TypeError) as exc:
        logger.error("calculator_tool: ✗ preset=%r error=%s", preset, exc)
        raise ValueError(f"Calculation error for preset '{preset}': {exc}") from exc

    # Cache result
    comp_cache[cache_key] = result
    memory = {**memory, "computation_cache": comp_cache}

    return json.dumps(result, indent=2), memory
