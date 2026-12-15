"""Picks the LLM provider: Claude or Gemini, by LLM_PROVIDER or by whichever key is set."""
from __future__ import annotations

import os

from . import agent as claude
from . import agent_gemini as gemini

PROVIDERS = {"anthropic": claude, "gemini": gemini}


def provider() -> str | None:
    wanted = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if wanted in PROVIDERS and PROVIDERS[wanted].available():
        return wanted
    for name in ("anthropic", "gemini"):
        if PROVIDERS[name].available():
            return name
    return None


def available() -> bool:
    return provider() is not None


def describe() -> dict:
    p = provider()
    if not p:
        return {"provider": None, "label": None, "model": None}
    mod = PROVIDERS[p]
    return {"provider": p, "label": mod.LABEL, "model": mod.MODEL}


def start(session, user_input):
    return PROVIDERS[session.provider].start(session, user_input)


def resume(session, answer: str):
    return PROVIDERS[session.provider].resume(session, answer)
