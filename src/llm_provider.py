"""
llm_provider.py
---------------
Unified LLM provider: Gemini-first, Ollama-fallback.

PRIORITY
========
1. Gemini  — if USE_GEMINI_API=true AND GEMINI_API_KEY is non-empty
2. Ollama  — always available as fallback

USAGE
=====
    from src.llm_provider import get_planner_llm, get_responder_llm, invoke_with_fallback
    llm, provider = get_planner_llm()
    text, used    = invoke_with_fallback(llm, provider, prompt)

CONFIGURATION (.env)
====================
    USE_GEMINI_API=true
    GEMINI_API_KEY=AIza...
    GEMINI_PLANNER_MODEL=gemini-2.0-flash
    GEMINI_RESPONDER_MODEL=gemini-2.0-flash
    OLLAMA_BASE_URL=http://localhost:11434
    PLANNER_MODEL=qwen2.5:1.5b
    RESPONDER_MODEL=qwen2.5:3b
    PLANNER_NUM_PREDICT=512
    RESPONDER_NUM_PREDICT=512
"""
from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────
_USE_GEMINI        = os.getenv("USE_GEMINI_API", "false").lower() == "true"
_GEMINI_API_KEY    = os.getenv("GEMINI_API_KEY", "").strip()
_GEMINI_PLANNER    = os.getenv("GEMINI_PLANNER_MODEL",  "gemini-2.0-flash")
_GEMINI_RESPONDER  = os.getenv("GEMINI_RESPONDER_MODEL","gemini-2.0-flash")

_OLLAMA_URL        = os.getenv("OLLAMA_BASE_URL",    "http://localhost:11434")
_OLLAMA_PLANNER    = os.getenv("PLANNER_MODEL",      "qwen2.5:1.5b")
_OLLAMA_RESPONDER  = os.getenv("RESPONDER_MODEL",    "qwen2.5:3b")
_PLANNER_TOKENS    = int(os.getenv("PLANNER_NUM_PREDICT",   "512"))
_RESPONDER_TOKENS  = int(os.getenv("RESPONDER_NUM_PREDICT", "512"))

# ── Singletons ────────────────────────────────────────────────────
_gem_planner:   Any = None
_gem_responder: Any = None
_oll_planner:   Any = None
_oll_responder: Any = None


def _gemini_available() -> bool:
    return _USE_GEMINI and bool(_GEMINI_API_KEY)


def _init_gemini(model_name: str) -> Any:
    import google.generativeai as genai  # type: ignore
    genai.configure(api_key=_GEMINI_API_KEY)
    return genai.GenerativeModel(model_name)


def _init_ollama(model: str, tokens: int, json_mode: bool = False) -> Any:
    from langchain_ollama import OllamaLLM
    kwargs: dict = dict(model=model, base_url=_OLLAMA_URL, temperature=0, num_predict=tokens)
    if json_mode:
        kwargs["format"] = "json"
    return OllamaLLM(**kwargs)


def get_planner_llm() -> tuple[Any, str]:
    """Return (llm, provider_label) for the planner. Gemini-first."""
    global _gem_planner, _oll_planner
    if _gemini_available():
        if _gem_planner is None:
            try:
                _gem_planner = _init_gemini(_GEMINI_PLANNER)
                logger.info("LLMProvider: planner → Gemini %s", _GEMINI_PLANNER)
            except Exception as e:
                logger.warning("LLMProvider: Gemini planner init failed (%s) → Ollama", e)
        if _gem_planner is not None:
            return _gem_planner, f"gemini/{_GEMINI_PLANNER}"
    if _oll_planner is None:
        _oll_planner = _init_ollama(_OLLAMA_PLANNER, _PLANNER_TOKENS, json_mode=True)
        logger.info("LLMProvider: planner → Ollama %s tokens=%d", _OLLAMA_PLANNER, _PLANNER_TOKENS)
    return _oll_planner, f"ollama/{_OLLAMA_PLANNER}"


def get_responder_llm() -> tuple[Any, str]:
    """Return (llm, provider_label) for the responder. Gemini-first."""
    global _gem_responder, _oll_responder
    if _gemini_available():
        if _gem_responder is None:
            try:
                _gem_responder = _init_gemini(_GEMINI_RESPONDER)
                logger.info("LLMProvider: responder → Gemini %s", _GEMINI_RESPONDER)
            except Exception as e:
                logger.warning("LLMProvider: Gemini responder init failed (%s) → Ollama", e)
        if _gem_responder is not None:
            return _gem_responder, f"gemini/{_GEMINI_RESPONDER}"
    if _oll_responder is None:
        _oll_responder = _init_ollama(_OLLAMA_RESPONDER, _RESPONDER_TOKENS)
        logger.info("LLMProvider: responder → Ollama %s tokens=%d", _OLLAMA_RESPONDER, _RESPONDER_TOKENS)
    return _oll_responder, f"ollama/{_OLLAMA_RESPONDER}"


def invoke_llm(llm: Any, prompt: str, provider: str = "") -> str:
    """Invoke LLM — handles Gemini and Ollama API differences transparently."""
    if "gemini" in provider:
        return llm.generate_content(prompt).text
    return llm.invoke(prompt)


def invoke_with_fallback(llm: Any, provider: str, prompt: str) -> tuple[str, str]:
    """
    Try primary LLM; if it fails, fall back to Ollama.
    Returns (response_text, provider_actually_used).
    """
    try:
        return invoke_llm(llm, prompt, provider), provider
    except Exception as exc:
        logger.warning("invoke_with_fallback: %s failed (%s) — trying Ollama", provider, exc)

    # Determine fallback model by checking if this looks like a planner call
    is_json_call = "json" in prompt[:200].lower() or "{" in prompt[:500]
    fb_llm = _init_ollama(
        _OLLAMA_PLANNER if is_json_call else _OLLAMA_RESPONDER,
        _PLANNER_TOKENS if is_json_call else _RESPONDER_TOKENS,
        json_mode=is_json_call,
    )
    fb_label = f"ollama/{_OLLAMA_PLANNER if is_json_call else _OLLAMA_RESPONDER} (fallback)"
    return invoke_llm(fb_llm, prompt, fb_label), fb_label


def provider_status() -> dict:
    """Status dict for sidebar display."""
    return {
        "gemini_enabled":   _USE_GEMINI,
        "gemini_key_set":   bool(_GEMINI_API_KEY),
        "gemini_model":     _GEMINI_PLANNER,
        "ollama_planner":   _OLLAMA_PLANNER,
        "ollama_responder": _OLLAMA_RESPONDER,
        "active_provider":  "gemini" if _gemini_available() else "ollama",
    }
