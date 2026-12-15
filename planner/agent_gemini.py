"""Gemini adapter: the same manual tool-use loop over the Google GenAI SDK.

Automatic function calling is disabled so we keep control of the loop (trace, clarify
pause, validation gate). The model's full content, thought signatures included, is
appended back to history unchanged, which Gemini needs for multi-turn function calling.
"""
from __future__ import annotations

import os
import time
from typing import Iterator

from google import genai
from google.genai import errors, types

from .agent_common import (MAX_TURNS, NUDGE, SYSTEM, TOOL_SPECS, AgentFailed, Call, finish_turn,
                           handle_calls, initial_message)

# gemini-2.5-flash: fastest and most reliable in live testing (Dec 2026). gemini-3.8-flash is left out of the
# fallback chain on purpose: at ~19 s per reply a 6-10 call plan blows the run budget anyway.
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
FALLBACK_MODELS = [m for m in ("gemini-3.5-flash", "gemini-2.5-flash") if m != MODEL]
RETRY_DELAYS = (2, 5)      # seconds; Google's 503 "high demand" spikes are usually brief, so wait before switching
CALL_TIMEOUT_MS = 45_000   # per model call; an overloaded model times out and we step down the chain
RUN_BUDGET_S = 120         # whole agent run; past this we hand over to the rule-based planner
LABEL = "Gemini"


def _key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def available() -> bool:
    return bool(_key())


_client: genai.Client | None = None


def client() -> genai.Client:
    global _client
    if _client is None:
        # The SDK retries 5xx on its own by default; we do our own retry + model fallback instead.
        _client = genai.Client(api_key=_key(), http_options=types.HttpOptions(
            timeout=CALL_TIMEOUT_MS, retry_options=types.HttpRetryOptions(attempts=1)))
    return _client


CONFIG = types.GenerateContentConfig(
    system_instruction=SYSTEM,
    tools=[types.Tool(function_declarations=[
        types.FunctionDeclaration(name=n, description=d, parameters_json_schema=s) for n, d, s in TOOL_SPECS])],
    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    thinking_config=types.ThinkingConfig(include_thoughts=True),
)


def _response_part(r) -> types.Part:
    payload = {"error": r.data} if r.is_error else {"result": r.data}
    return types.Part.from_function_response(name=r.call.name, response=payload, id=r.call.id or None)


def _stream_turn(session, contents) -> Iterator[dict]:
    """One model call. Yields thinking deltas; returns (parts, finish_reason, ms) via StopIteration value."""
    t0 = time.time()
    tried, retries = [], 0
    while True:
        model = session.model or MODEL
        parts, finish, streamed = [], None, False
        try:
            for chunk in client().models.generate_content_stream(model=model, contents=contents, config=CONFIG):
                cand = chunk.candidates[0] if chunk.candidates else None
                if cand is None:
                    continue
                if cand.finish_reason:
                    finish = getattr(cand.finish_reason, "name", str(cand.finish_reason))
                for part in (cand.content.parts if cand.content and cand.content.parts else []):
                    parts.append(part)
                    if part.thought and part.text:
                        yield {"type": "thinking_delta", "text": part.text}
                        streamed = True
            break
        except (errors.ClientError, errors.ServerError) as e:
            # 404: model not offered to this key. 5xx: Google overloaded ("high demand").
            # Retry a 5xx once on the same model, then step down the fallback chain.
            # Safe even mid-stream: nothing is added to history until a turn completes.
            if e.code == 404 or (e.code or 0) >= 500:
                if e.code != 404 and retries < len(RETRY_DELAYS):
                    delay = RETRY_DELAYS[retries]
                    retries += 1
                    yield {"type": "warning", "text": f"The AI agent is busy (HTTP {e.code}). "
                                                      f"Retrying in {delay}s ({retries}/{len(RETRY_DELAYS)})…"}
                    time.sleep(delay)
                    continue
                if len(tried) < len(FALLBACK_MODELS):
                    tried.append(model)
                    retries = 0
                    session.model = FALLBACK_MODELS[len(tried) - 1]
                    why = "isn't available for this key" if e.code == 404 else "is still busy"
                    yield {"type": "warning", "text": f"The AI model {why}; switching to a backup model."}
                    continue
            if e.code == 429:
                raise AgentFailed("AI rate limit / quota reached") from e
            if e.code in (400, 401, 403) and "key" in (e.message or "").lower():
                raise AgentFailed("invalid AI API key") from e
            raise AgentFailed(f"AI API error {e.code} {e.status or ''}".strip()) from e
        except errors.APIError as e:
            raise AgentFailed(f"AI API error {e.code}") from e
        except Exception as e:  # network errors (the SDK uses httpx2), timeouts, bad stream
            if len(tried) < len(FALLBACK_MODELS):
                tried.append(model)
                retries = 0
                session.model = FALLBACK_MODELS[len(tried) - 1]
                yield {"type": "warning", "text": f"The AI model didn't respond ({type(e).__name__}); switching to a backup model."}
                continue
            raise AgentFailed(f"could not reach the AI API ({type(e).__name__})") from e
    return parts, finish, int((time.time() - t0) * 1000), streamed


def run_agent(session) -> Iterator[dict]:
    contents: list[types.Content] = session.messages
    nudged = False

    t_start = time.time()
    for turn in range(MAX_TURNS):
        if time.time() - t_start > RUN_BUDGET_S:
            raise AgentFailed(f"AI agent took longer than {RUN_BUDGET_S}s")
        yield {"type": "status", "text": "Agent is thinking…" if turn else "Reading your request…"}
        parts, finish, llm_ms, streamed = yield from _stream_turn(session, contents)

        if finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII"):
            raise AgentFailed("the model declined this request")
        if finish == "MAX_TOKENS":
            raise AgentFailed("model response was truncated")

        if parts:
            contents.append(types.Content(role="model", parts=parts))  # unchanged: keeps thought signatures
        if streamed:
            yield {"type": "thinking_end", "ms": llm_ms}
        text = "".join(p.text for p in parts if p.text and not p.thought).strip()
        if text:
            yield {"type": "note", "text": text[:600]}

        calls = [Call(p.function_call.id or f"{p.function_call.name}-{turn}-{i}", p.function_call.name,
                      dict(p.function_call.args or {}))
                 for i, p in enumerate(parts) if p.function_call]
        if not calls:
            if nudged:
                raise AgentFailed("model ended without submitting a plan")
            nudged = True
            contents.append(types.Content(role="user", parts=[types.Part.from_text(text=NUDGE)]))
            continue

        outcome = yield from handle_calls(session, calls, f"{LABEL} ({session.model or MODEL})")
        if outcome.final:
            contents.append(types.Content(role="user", parts=[_response_part(r) for r in outcome.results]))
        if (yield from finish_turn(session, outcome)):
            return
        contents.append(types.Content(role="user", parts=[_response_part(r) for r in outcome.results]))

    raise AgentFailed(f"no plan after {MAX_TURNS} steps")


def start(session, user_input: dict | str) -> Iterator[dict]:
    session.messages.append(types.Content(role="user", parts=[types.Part.from_text(text=initial_message(user_input))]))
    yield from run_agent(session)


def resume(session, answer: str) -> Iterator[dict]:
    pending, session.pending = session.pending, None
    call = pending["call"]
    parts = [_response_part(r) for r in pending["results"]] + [types.Part.from_function_response(
        name=call.name, response={"result": f"The user answered: {answer}"}, id=call.id or None)]
    session.messages.append(types.Content(role="user", parts=parts))
    yield from run_agent(session)
