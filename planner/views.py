"""HTTP layer: the page, a health check, and POST /api/plan which streams agent events (SSE)."""
from __future__ import annotations

import json
import logging
import time

from django.http import HttpResponseNotAllowed, JsonResponse, StreamingHttpResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from . import llm
from .agent_common import AgentFailed, summarize as _summarize
from .rule_agent import run_rule_agent
from .sessions import ai_limiter, get_session, new_session

log = logging.getLogger("planner")

MAX_TEXT = 1500
FORM_FIELDS = {"city": str, "budget": int, "available_time": str, "start_time": str, "mood": str,
               "interests": list, "constraints": list, "group_size": int, "notes": str}


def index(request):
    return render(request, "planner/index.html")


def health(request):
    return JsonResponse({"ok": True, "llm_enabled": llm.available(), **llm.describe()})


def _clean_input(body: dict):
    """Validate request input. Returns a str (free text) or a dict (form), or raises ValueError."""
    if isinstance(body.get("text"), str) and body["text"].strip():
        text = body["text"].strip()
        if len(text) > MAX_TEXT:
            raise ValueError(f"Please keep the request under {MAX_TEXT} characters.")
        return text
    form = body.get("input")
    if not isinstance(form, dict):
        raise ValueError("Send either 'text' or an 'input' object.")
    out = {}
    for k, typ in FORM_FIELDS.items():
        v = form.get(k)
        if v in (None, "", []):
            continue
        if typ is int:
            try:
                v = int(float(v))
            except (TypeError, ValueError):
                raise ValueError(f"'{k}' must be a number.")
            if v < 0 or v > 1_000_000:
                raise ValueError(f"'{k}' is out of range.")
        elif typ is list:
            if isinstance(v, str):
                v = [x.strip() for x in v.split(",")]
            v = [str(x)[:60] for x in v if str(x).strip()][:12]
        else:
            v = str(v)[:300]
        out[k] = v
    if not out:
        raise ValueError("Tell me at least something about your Saturday.")
    return out


def _to_parse_args(form: dict) -> dict:
    """Form field names -> parse_user_preferences argument names."""
    args = dict(form)
    if "budget" in args:
        args["budget_inr"] = args.pop("budget")
    return args


def _sse(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False, default=str)}\n\n"


def _client_ip(request) -> str:
    fwd = request.META.get("HTTP_X_FORWARDED_FOR", "")
    return fwd.split(",")[0].strip() if fwd else request.META.get("REMOTE_ADDR", "?")


@csrf_exempt  # JSON API with no cookies or auth, so there's nothing for CSRF to protect
def plan(request):
    if request.method != "POST":
        return HttpResponseNotAllowed(["POST"])
    try:
        body = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        return JsonResponse({"error": "Invalid JSON."}, status=400)

    answer = (body.get("answer") or "").strip()[:500]
    session = get_session(body["session_id"]) if body.get("session_id") else None
    if body.get("session_id") and not session:
        return JsonResponse({"error": "Session expired. Please start a new plan."}, status=410)
    if session and not (answer and session.pending):
        return JsonResponse({"error": "Nothing to answer in this session."}, status=400)

    if not session:
        try:
            user_input = _clean_input(body)
        except ValueError as e:
            return JsonResponse({"error": str(e)}, status=400)
        provider = llm.provider()
        mode = "rules" if body.get("mode") == "rules" or not provider else "ai"
        if mode == "ai" and not ai_limiter.allow(_client_ip(request)):
            mode = "rules"
            body["_rate_limited"] = True
        session = new_session(mode, user_input, provider)

    def stream():
        started = time.time()
        yield _sse({"type": "session", "session_id": session.id, "mode": session.mode})
        if body.get("_rate_limited"):
            yield _sse({"type": "warning", "text": "AI rate limit reached for your IP. Using the rule-based planner."})
        if session.mode == "rules" and not llm.available():
            yield _sse({"type": "warning", "text": "No LLM API key configured. Using the rule-based planner."})
        parse_input = session.original_input if isinstance(session.original_input, str) \
            else _to_parse_args(session.original_input)
        try:
            if session.mode == "ai":
                try:
                    gen = llm.resume(session, answer) if answer else llm.start(session, session.original_input)
                    for ev in gen:
                        yield _sse(ev)
                except Exception as e:  # AgentFailed, or anything unexpected on the AI path
                    if isinstance(e, AgentFailed):
                        log.warning("agent failed: %s", e)
                    else:
                        log.exception("AI path crashed")
                    why = str(e) if isinstance(e, AgentFailed) else "unexpected error"
                    yield _sse({"type": "warning", "text": f"AI agent unavailable ({why}). Falling back to the rule-based planner."})
                    session.mode = "rules"
                    session.pending = None
                    for ev in run_rule_agent(session, parse_input, answer or None, _summarize):
                        yield _sse(ev)
            else:
                session.pending = None
                for ev in run_rule_agent(session, parse_input, answer or None, _summarize):
                    yield _sse(ev)
        except Exception:  # last line of defence: never leave the UI hanging
            log.exception("plan stream crashed")
            yield _sse({"type": "error", "text": "Something went wrong on our side. Please try again."})
        yield _sse({"type": "done", "ms": int((time.time() - started) * 1000)})

    resp = StreamingHttpResponse(stream(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp
