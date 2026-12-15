"""Claude adapter: a manual tool-use loop over the Anthropic Messages API, streamed to the trace.

Why a manual loop (not one giant prompt, not a hosted agent): we stream every step to
the UI, pause the loop for a clarifying question, and gate the final answer behind our
own validator. Those three are easiest when we own the loop.
"""
from __future__ import annotations

import os
import time
from typing import Iterator

import anthropic

from .agent_common import (MAX_TURNS, NUDGE, SYSTEM, TOOL_SPECS, AgentFailed, Call, finish_turn,
                           handle_calls, initial_message)

MODEL = os.environ.get("PLANNER_MODEL", "claude-opus-5-5")
EFFORT = os.environ.get("PLANNER_EFFORT", "medium")
LABEL = "Claude"


def available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
                or os.environ.get("PLANNER_USE_LLM") == "1")


_client: anthropic.Anthropic | None = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(timeout=90.0, max_retries=2)
    return _client


# strict: true -> the API guarantees schema-valid tool arguments
TOOLS = [{"name": n, "description": d, "strict": True, "input_schema": s} for n, d, s in TOOL_SPECS]


def _results_block(results) -> list[dict]:
    return [{"type": "tool_result", "tool_use_id": r.call.id, "content": r.as_text(),
             **({"is_error": True} if r.is_error else {})} for r in results]


def run_agent(session) -> Iterator[dict]:
    messages = session.messages
    nudged = False

    for turn in range(MAX_TURNS):
        yield {"type": "status", "text": "Agent is thinking…" if turn else "Reading your request…"}
        t0 = time.time()
        streamed_thinking = False
        try:
            # Streamed so the UI can show the agent's reasoning token by token.
            # eager_input_streaming is deliberately off: tool inputs here are tiny, and leaving it
            # off keeps strict server-side schema validation of every tool call.
            with client().beta.messages.stream(
                model=MODEL,
                max_tokens=16000,
                system=SYSTEM,
                tools=TOOLS,
                messages=messages,
                thinking={"type": "adaptive", "display": "summarized"},
                output_config={"effort": EFFORT},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
            ) as stream:
                buf, last = "", time.time()
                for event in stream:
                    if event.type == "content_block_delta" and event.delta.type == "thinking_delta":
                        buf += event.delta.thinking
                        if len(buf) >= 60 or time.time() - last > 0.25:
                            yield {"type": "thinking_delta", "text": buf}
                            streamed_thinking, buf, last = True, "", time.time()
                    elif event.type == "content_block_stop" and buf:
                        yield {"type": "thinking_delta", "text": buf}
                        streamed_thinking, buf = True, ""
                resp = stream.get_final_message()
        except anthropic.AuthenticationError as e:
            raise AgentFailed("invalid or missing API key") from e
        except anthropic.RateLimitError as e:
            raise AgentFailed("rate limited by the model API") from e
        except anthropic.APIStatusError as e:
            raise AgentFailed(f"model API error {e.status_code}") from e
        except anthropic.APIConnectionError as e:
            raise AgentFailed("could not reach the model API") from e
        except anthropic.APIError as e:  # e.g. an error event mid-stream
            raise AgentFailed(f"model API error ({type(e).__name__})") from e

        if resp.stop_reason == "refusal":
            raise AgentFailed("the model declined this request")
        if resp.stop_reason == "max_tokens":
            raise AgentFailed("model response was truncated")

        messages.append({"role": "assistant", "content": resp.content})
        llm_ms = int((time.time() - t0) * 1000)
        if streamed_thinking:
            yield {"type": "thinking_end", "ms": llm_ms}
        for b in resp.content:
            if b.type == "thinking" and b.thinking and not streamed_thinking:
                yield {"type": "thinking", "text": b.thinking[:600], "ms": llm_ms}
            elif b.type == "text" and b.text.strip():
                yield {"type": "note", "text": b.text.strip()[:600]}

        calls = [Call(b.id, b.name, b.input if isinstance(b.input, dict) else {})
                 for b in resp.content if b.type == "tool_use"]
        if not calls:
            if nudged:
                raise AgentFailed("model ended without submitting a plan")
            nudged = True
            messages.append({"role": "user", "content": NUDGE})
            continue

        outcome = yield from handle_calls(session, calls, f"{LABEL} ({MODEL})")
        if outcome.final:
            messages.append({"role": "user", "content": _results_block(outcome.results)})
        if (yield from finish_turn(session, outcome)):
            return
        messages.append({"role": "user", "content": _results_block(outcome.results)})

    raise AgentFailed(f"no plan after {MAX_TURNS} steps")


def start(session, user_input: dict | str) -> Iterator[dict]:
    session.messages.append({"role": "user", "content": initial_message(user_input)})
    yield from run_agent(session)


def resume(session, answer: str) -> Iterator[dict]:
    pending, session.pending = session.pending, None
    content = _results_block(pending["results"]) + [
        {"type": "tool_result", "tool_use_id": pending["call"].id, "content": f"The user answered: {answer}"}]
    session.messages.append({"role": "user", "content": content})
    yield from run_agent(session)
