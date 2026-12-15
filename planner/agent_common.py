"""Provider-neutral agent pieces: the prompt, tool specs, tool execution and the finalize gate.

The Claude adapter (agent.py) and the Gemini adapter (agent_gemini.py) only differ in
how they talk to their model API. Both send tool calls through `handle_calls`, so tools,
validation, the trace and clarify/resume behave the same whichever model is planning.
"""
from __future__ import annotations

import datetime as dt
import json
import time
from dataclasses import dataclass, field
from typing import Generator

from . import realdata
from .tools import TOOL_FUNCS, RunContext, build_final_plan, tool_validate_plan

MAX_TURNS = 12
MAX_FINALIZE_ATTEMPTS = 3


class AgentFailed(Exception):
    """The LLM path couldn't produce a plan; the caller falls back to the rule planner."""


# --------------------------------------------------------------- schemas ----
def _obj(props: dict, desc: str | None = None) -> dict:
    o = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    if desc:
        o["description"] = desc
    return o


STR = {"type": "string"}
INT = {"type": "integer"}
STRS = {"type": "array", "items": {"type": "string"}}
STOP_REF = _obj({"place_id": STR, "start_time": {"type": "string", "description": "HH:MM, 24h"},
                 "duration_min": INT})

# (name, description, JSON schema): converted to each provider's tool format by the adapters
TOOL_SPECS = [
    ("parse_user_preferences",
     "ALWAYS CALL FIRST. Normalizes the user's request: parses ₹ amounts and durations, maps mood to an energy "
     "level and synonyms to canonical interests, detects dietary/crowd constraints, and reports missing fields, "
     "assumptions and warnings. Pass what you extracted; use '' / 0 / [] for anything the user did not say, and "
     "always pass the full raw_text.",
     _obj({"raw_text": {"type": "string", "description": "The user's full request, verbatim (JSON is fine)."},
           "city": STR, "budget_inr": INT,
           "available_time": {"type": "string", "description": "e.g. '4 hours', 'evening'"},
           "start_time": {"type": "string", "description": "HH:MM if stated, else ''"},
           "mood": STR, "interests": STRS, "constraints": STRS,
           "group_size": {"type": "integer", "description": "0 if unknown"}})),
    ("ask_clarifying_questions",
     "Pause and ask the user 1-2 short questions. Use ONLY when parse_user_preferences reports is_vague=true or the "
     "city is missing, i.e. when a good plan is impossible without the answer. Never use it for details you can "
     "reasonably assume.",
     _obj({"questions": STRS, "reason": STR})),
    ("get_weather",
     "Real Saturday forecast for the city (Open-Meteo). Use it to decide indoor vs outdoor.",
     _obj({"city": STR})),
    ("get_activity_options",
     "Activity candidates for the city: a curated set of real places plus live map results (Google Places or "
     "OpenStreetMap), each pre-scored against the user's preferences, with match_reasons and warnings. Only these "
     "ids (or 'generic:<name>' fallbacks) may appear in a plan.",
     _obj({"city": STR, "interests": STRS, "limit": INT})),
    ("get_food_options",
     "Food candidates (curated + live map data) filtered by dietary needs and per-person cost.",
     _obj({"city": STR, "max_cost_per_person": INT,
           "dietary": {"type": "string", "enum": ["vegetarian", "vegan", "none"]}, "limit": INT})),
    ("estimate_cost",
     "Total cost for an ordered list of stops: entry/food per person × group, transport between stops, plus a "
     "travel allowance to and from home.",
     _obj({"stops": {"type": "array", "items": _obj({"place_id": STR})}, "group_size": INT})),
    ("validate_plan",
     "Checks a draft plan: travel time between stops, opening hours, start/end window, budget, dietary, crowds, "
     "weather and energy. Returns errors (must fix) and warnings.",
     _obj({"stops": {"type": "array", "items": STOP_REF}})),
    ("finalize_plan",
     "Submit the final plan. It is validated again server-side: if it has errors you'll get them back and must fix "
     "and resubmit. Every place_id must come from an options tool.",
     _obj({
         "title": {"type": "string", "description": "Short and warm, e.g. 'A slow, musical Saturday'"},
         "summary": {"type": "string", "description": "2-3 sentences on the shape of the day and why."},
         "stops": {"type": "array", "items": _obj({
             "place_id": STR,
             "start_time": {"type": "string", "description": "HH:MM, 24h"},
             "duration_min": INT,
             "what_to_do": {"type": "string", "description": "Concrete: what to order, see, or do."},
             "why_it_fits": {"type": "string", "description": "Tie to THIS user's mood, interests, constraints, budget."},
             "tip": {"type": "string", "description": "Practical tip: timing, booking, what to skip."},
         })},
         "trade_offs": {**STRS, "description": "Honest trade-offs, e.g. slightly over budget but fits mood."},
         "backup_plan": {"type": "string", "description": "What to do if rain/queue/closure breaks the plan."},
         "assumptions": STRS,
     })),
]

SYSTEM = """You are a friendly, practical planner that designs one great Saturday for a user in an Indian city (other cities work too).

How to work:
1. Call parse_user_preferences first with what you extracted plus the raw text.
2. If it says is_vague=true or the city is missing, call ask_clarifying_questions (max 2 questions, once). Otherwise go ahead and state your assumptions instead of asking.
3. Gather data: get_weather, get_activity_options, get_food_options. You may call them in parallel.
4. Draft a plan from those options only, then call validate_plan (and estimate_cost if helpful). Fix every error.
5. Call finalize_plan. The final answer is that tool call, not a text reply.

What makes a good plan:
- Realistic: fit the time window with travel between stops; respect opening hours; 2-4 stops; cluster stops geographically; don't schedule meals at odd hours.
- Personal: every why_it_fits names the user's actual mood, interests, constraints or budget. No generic filler.
- Mood-aware: a tired user gets fewer stops, short walks, seating, and a calm ending. An energetic user can do more.
- Honest: use trade_offs to explain choices, e.g. "slightly over budget but fits your mood better", or "famous but crowded, so go at 3 pm when the queue is short". If you pick something with a warning, explain why.
- Never invent places, prices or events. If the tools returned nothing usable, build a fallback plan with 'generic:<short name>' stops (e.g. 'generic:Neighbourhood evening walk') and say clearly that live data was unavailable.
- Prices are approximate, in ₹. Respect the total budget (it covers the whole group)."""

NUDGE = "Please submit the plan by calling finalize_plan."


# --------------------------------------------------------------- helpers ----
def summarize(name: str, result: dict) -> str:
    if name == "parse_user_preferences":
        r = result
        bits = [f"{r['city'] or '?city'}", f"₹{r['budget_inr']}", f"{r['start_time']}–{r['end_time']}",
                f"energy={r['energy']}", f"interests={','.join(r['interests'])}"]
        if r["dietary"]:
            bits.append(r["dietary"])
        if r["avoid_crowds"]:
            bits.append("avoid crowds")
        if r["missing"]:
            bits.append(f"missing={','.join(r['missing'])}")
        return " · ".join(bits)
    if name == "get_weather":
        return (f"{result['summary']}, {result['temp_min_c']}–{result['temp_max_c']}°C, "
                f"{result['rain_probability']}% rain") if result.get("available") else f"unavailable: {result.get('reason')}"
    if name in ("get_activity_options", "get_food_options"):
        if not result.get("options"):
            return f"{result.get('status')}: {result.get('message', '')}"
        src = result.get("sources", {})
        top = ", ".join(o["name"] for o in result["options"][:3])
        live = ", ".join(f"{label} {src[k]}" for k, label in (("google_places", "Google"), ("openstreetmap", "OSM"))
                         if src.get(k))
        return f"{len(result['options'])} options (curated {src.get('curated', 0)}{', ' + live if live else ''}). Top: {top}"
    if name == "estimate_cost":
        s = f"₹{result['total']}"
        if result.get("budget"):
            s += f" of ₹{result['budget']} ({result['percent_of_budget']}%)"
        return s
    if name == "validate_plan":
        return ("✓ valid" if result["valid"] else f"✗ {len(result['errors'])} error(s)") + \
               (f", {len(result['warnings'])} warning(s)" if result["warnings"] else "")
    return ""


def initial_message(user_input: dict | str) -> str:
    sat = realdata.next_saturday()
    header = f"Today is {dt.date.today():%A %d %b %Y}. Plan for Saturday {sat:%d %b %Y}.\n\n"
    if isinstance(user_input, str):
        return header + "User request:\n" + user_input
    return header + "User preferences (JSON):\n" + json.dumps(user_input, ensure_ascii=False)


# -------------------------------------------------------- tool execution ----
@dataclass
class Call:
    id: str
    name: str
    args: dict


@dataclass
class CallResult:
    call: Call
    data: object        # dict (tool output) or str (message)
    is_error: bool = False

    def as_text(self) -> str:
        return self.data if isinstance(self.data, str) else json.dumps(self.data, ensure_ascii=False, default=str)


@dataclass
class Outcome:
    results: list = field(default_factory=list)   # CallResult for every call except a pending clarification
    clarify: Call | None = None
    final: dict | None = None


def normalize_stops(args: dict) -> dict:
    """Models sometimes send `stops` as a JSON string or as bare place ids; coerce to a list of objects."""
    st = args.get("stops")
    if st is None:
        return args
    if isinstance(st, str):
        try:
            st = json.loads(st)
        except ValueError:
            st = [x.strip() for x in st.split(",") if x.strip()]
    if isinstance(st, dict):
        st = [st]
    norm = []
    for item in st if isinstance(st, list) else []:
        if isinstance(item, str):
            try:
                item = json.loads(item)
            except ValueError:
                item = {"place_id": item}
        if isinstance(item, dict):
            norm.append(item)
    return {**args, "stops": norm}


def handle_calls(session, calls: list[Call], model_label: str) -> Generator[dict, None, Outcome]:
    """Run one turn's tool calls; yields trace events and returns what the adapter must send back."""
    ctx: RunContext = session.ctx
    out = Outcome()
    for c in calls:
        args = normalize_stops(c.args if isinstance(c.args, dict) else {})
        if c.name == "ask_clarifying_questions":
            if session.clarify_rounds >= 1:
                out.results.append(CallResult(c, "You already asked once. Make reasonable assumptions, list them, and plan."))
            else:
                out.clarify = Call(c.id, c.name, args)
            continue

        if c.name == "finalize_plan":
            session.finalize_attempts += 1
            t1 = time.time()
            stops = [s for s in args.get("stops") or [] if isinstance(s, dict)]
            validation = tool_validate_plan(ctx, {"stops": stops})
            ok = validation["valid"] or session.finalize_attempts >= MAX_FINALIZE_ATTEMPTS
            yield {"type": "tool", "tool": "finalize_plan → validate_plan", "input": {"stops": stops},
                   "summary": summarize("validate_plan", validation) + ("" if validation["valid"] else
                              (" → accepted with issues" if ok else " → sent back to agent to fix")),
                   "ok": validation["valid"], "ms": int((time.time() - t1) * 1000), "result": validation}
            if ok:
                try:
                    out.final = build_final_plan(ctx, {**args, "stops": stops}, validation, mode="ai")
                    out.final["model"] = model_label
                    out.results.append(CallResult(c, "Plan accepted."))
                except (KeyError, TypeError, ValueError) as e:  # malformed stop: let the model fix it
                    out.final = None
                    out.results.append(CallResult(c, f"Malformed plan ({type(e).__name__}: {e}). Every stop needs "
                                                     "place_id, start_time (HH:MM) and duration_min.", True))
            else:
                out.results.append(CallResult(c, {"errors": validation["errors"],
                                                  "warnings": validation["warnings"]}, True))
            continue

        fn = TOOL_FUNCS.get(c.name)
        t1 = time.time()
        if not fn:
            result, ok = {"error": f"unknown tool {c.name}"}, False
        else:
            try:
                result, ok = fn(ctx, args), True
            except Exception as e:  # a tool bug must not kill the run; let the model see it
                result, ok = {"error": f"{type(e).__name__}: {e}"}, False
        yield {"type": "tool", "tool": c.name, "input": args, "ok": ok,
               "summary": summarize(c.name, result) if ok else result["error"],
               "ms": int((time.time() - t1) * 1000), "result": result}
        out.results.append(CallResult(c, result, not ok))

    for note in ctx.notes[session.notes_seen:]:
        yield {"type": "warning", "text": note}
    session.notes_seen = len(ctx.notes)
    return out


def finish_turn(session, outcome: Outcome) -> Generator[dict, None, bool]:
    """Emit the plan or clarification if this turn produced one. Returns True if the loop should stop."""
    if outcome.final:
        yield {"type": "plan", "plan": outcome.final}
        return True
    if outcome.clarify:
        session.pending = {"call": outcome.clarify, "results": outcome.results}
        session.clarify_rounds += 1
        yield {"type": "clarify", "questions": list(outcome.clarify.args.get("questions") or [])[:2],
               "reason": outcome.clarify.args.get("reason", "")}
        return True
    return False
