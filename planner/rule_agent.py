"""Deterministic planner: no LLM, same tools.

Runs when there's no API key, when the user picks "rule-based", or as an automatic
fallback when the Claude agent fails. It does the obvious greedy thing: pick the best
scored activity, a nearby meal, then another nearby activity, until time runs out.
"""
from __future__ import annotations

import time
from typing import Iterator

from .prefs import _fmt, find_city, to_minutes
from .tools import (RunContext, build_final_plan, is_open, tool_estimate_cost, tool_get_activity_options,
                    tool_get_food_options, tool_get_weather, tool_parse_preferences, tool_validate_plan)


def _call(ctx: RunContext, name: str, fn, args: dict, summarize) -> Iterator[dict]:
    t = time.time()
    result = fn(ctx, args)
    yield {"type": "tool", "tool": name, "input": args, "ok": True, "summary": summarize(name, result),
           "ms": int((time.time() - t) * 1000), "result": result}
    return result


def _slots(minutes: int, energy: str, wants_food: bool) -> list[str]:
    if minutes < 100:
        return ["food"] if wants_food else ["activity"]
    if minutes < 180:
        return ["activity", "food"]
    if minutes < 330 or energy == "low":
        return ["activity", "food", "activity"]
    return ["activity", "food", "activity", "activity"]


def _pick(ctx: RunContext, cands: list[dict], prev: dict | None, start: int, used: set, spent: int, budget: int,
          prefer_new_tags: set | None = None) -> dict | None:
    best, best_s = None, -1e9
    for p in cands:
        if p["id"] in used or p["cost"] > max(0, budget - spent):
            continue
        dur = p.get("duration", 60)
        leg = ctx.leg(prev, p) if prev else None
        arrive = start + (leg["minutes"] if leg else 0)
        if is_open(p, arrive, dur) is False:
            continue
        s = p["score"]
        if prev:
            s -= leg["km"] * 0.4  # stay clustered
        if prefer_new_tags and set(p.get("tags", [])) & prefer_new_tags:
            s -= 1.5  # variety
        if s > best_s:
            best, best_s = p, s
    return best


def _why(p: dict, prefs: dict) -> str:
    reasons = list(p.get("match_reasons", [])) or ["a solid option nearby that fits the time window"]
    text = "; ".join(reasons)
    return text[0].upper() + text[1:] + "."


def _skipped_tradeoffs(pool: list[dict], used: set, prefs: dict, limit: int = 3) -> list[str]:
    """Explain well-known or interest-matching options we passed over, and why."""
    out = []
    for p in sorted(pool, key=lambda p: (p.get("source") == "curated", len(p.get("match_reasons", []))), reverse=True):
        reasons = [w for w in p.get("warnings", []) if "unknown" not in w]
        if p["id"] in used or not reasons:
            continue
        hook = next((r for r in p.get("match_reasons", []) if r.startswith("matches")), "")
        out.append(f"Skipped {p['name']}" + (f" although it {hook}" if hook else "") + f": {reasons[0]}.")
        if len(out) >= limit:
            break
    return out


def run_rule_agent(session, user_input: dict | str | None, answer: str | None, summarize) -> Iterator[dict]:
    ctx: RunContext = session.ctx
    yield {"type": "status", "text": "Rule-based planner running (no LLM)…"}

    # 1. parse (merge a clarification answer into the original text)
    if isinstance(user_input, dict):
        args = {**user_input, "raw_text": " ".join(filter(None, [user_input.get("notes", ""), answer or ""]))}
        args.pop("notes", None)
    else:
        args = {"raw_text": " ".join(filter(None, [user_input or session.original_text, answer or ""]))}
    if answer and not args.get("city") and not find_city(args["raw_text"]):
        first = answer.split(",")[0].strip()  # "Pune, about ₹1000..." -> "Pune"
        if 0 < len(first.split()) <= 3 and first[:1].isalpha():
            args["city"] = first
    prefs = yield from _call(ctx, "parse_user_preferences", tool_parse_preferences, args, summarize)

    if not prefs["city"] and session.clarify_rounds == 0:
        session.clarify_rounds += 1
        session.pending = {"rule": True}
        yield {"type": "clarify", "questions": prefs["suggested_questions"] or ["Which city are you in?"],
               "reason": "I need at least your city to suggest real places."}
        return

    # 2. gather
    yield from _call(ctx, "get_weather", tool_get_weather, {"city": prefs["city"]}, summarize)
    acts = yield from _call(ctx, "get_activity_options", tool_get_activity_options,
                            {"city": prefs["city"], "interests": prefs["interests"], "limit": 10}, summarize)
    food_budget = max(150, int(prefs["budget_per_person"] * 0.45))
    foods = yield from _call(ctx, "get_food_options", tool_get_food_options,
                             {"city": prefs["city"], "max_cost_per_person": food_budget, "limit": 8}, summarize)
    for note in ctx.notes[session.notes_seen:]:
        yield {"type": "warning", "text": note}
    session.notes_seen = len(ctx.notes)

    act_opts = [ctx.places[o["id"]] for o in acts.get("options", [])]
    food_opts = [ctx.places[o["id"]] for o in foods.get("options", [])]

    # 3. compose greedily
    start, end = to_minutes(prefs["start_time"]), to_minutes(prefs["end_time"])
    headroom = 60 if ctx.cheap else 150 + 150 * (prefs["total_minutes"] > 300)  # travel money
    budget_pp = prefs["budget_per_person"] - headroom
    stops, used, prev, t, spent, tags_seen = [], set(), None, start, 0, set()
    for slot in _slots(prefs["total_minutes"], prefs["energy"], "food" in prefs["interests"] or prefs["total_minutes"] >= 180):
        pool = food_opts if slot == "food" else act_opts
        p = _pick(ctx, pool, prev, t, used, spent, budget_pp, tags_seen if slot == "activity" else None)
        if not p:
            continue
        leg = ctx.leg(prev, p) if prev else {"minutes": 0}
        st = t + leg["minutes"]
        st = (st + 4) // 5 * 5
        dur = min(p.get("duration", 60), end - st)
        if prefs["energy"] == "low" and slot == "activity":
            dur = min(dur, 75)
        if dur < 30:
            break
        stops.append({"place_id": p["id"], "start_time": _fmt(st), "duration_min": dur, "_p": p})
        used.add(p["id"])
        tags_seen |= set(p.get("tags", []))
        spent += p["cost"]
        prev, t = p, st + dur

    generic = False
    if not stops:  # nothing usable: honest generic fallback
        generic = True
        yield {"type": "warning", "text": "No real options matched. Building a generic fallback plan."}
        names = ["generic:Easy walk around your neighbourhood", "generic:Local vegetarian tiffin / café nearby"
                 if prefs["dietary"] else "generic:Favourite local café nearby", "generic:Music + slow evening at home"]
        t = start
        for n in names[: max(1, min(3, prefs["total_minutes"] // 60))]:
            stops.append({"place_id": n, "start_time": _fmt(t), "duration_min": 60, "_p": None})
            t += 75

    # 4. validate & repair once (drop the stop that breaks things)
    check = {"stops": [{k: s[k] for k in ("place_id", "start_time", "duration_min")} for s in stops]}
    validation = yield from _call(ctx, "validate_plan", tool_validate_plan, check, summarize)
    trade_offs = []
    if not validation["valid"] and len(stops) > 1:
        dropped = stops.pop()
        if dropped["_p"]:
            trade_offs.append(f"Dropped {dropped['_p']['name']} to keep the plan realistic: {validation['errors'][0]}")
        check = {"stops": [{k: s[k] for k in ("place_id", "start_time", "duration_min")} for s in stops]}
        validation = yield from _call(ctx, "validate_plan", tool_validate_plan, check, summarize)
    cost = yield from _call(ctx, "estimate_cost", tool_estimate_cost,
                            {"stops": [{"place_id": s["place_id"]} for s in stops]}, summarize)

    # 5. explain
    out_stops = []
    for s in stops:
        p = s["_p"]
        if p is None:
            out_stops.append({**{k: s[k] for k in ("place_id", "start_time", "duration_min")},
                              "what_to_do": "Keep it simple and low-cost.",
                              "why_it_fits": "Live place data wasn't available, so this is a safe, flexible idea.",
                              "tip": "Swap in any spot you already like nearby."})
            continue
        what = p.get("desc", "")
        if p["kind"] == "food" and p.get("signature"):
            what = f"Order: {p['signature']}. {p.get('desc', '')}"
        tip = ""
        if p.get("crowd") == "high":
            tip = "Popular spot: arrive a little early to beat the queue."
        elif p.get("source") == "openstreetmap":
            tip = "Found via OpenStreetMap: check hours on Maps before heading out."
        out_stops.append({**{k: s[k] for k in ("place_id", "start_time", "duration_min")},
                          "what_to_do": what.strip(), "why_it_fits": _why(p, prefs), "tip": tip})
        for w in p.get("warnings", []):
            if "unknown" in w:
                continue
            trade_offs.append(f"Kept {p['name']} despite a catch ({w}): it still fits best on "
                              f"{', '.join(p.get('match_reasons', [])[:2]) or 'timing and distance'}.")
    if not generic:
        trade_offs += _skipped_tradeoffs(act_opts + food_opts, used, prefs)
        if cost.get("budget"):
            left = cost["budget"] - cost["total"]
            if left < 0:
                trade_offs.append(f"About ₹{-left} over budget ({cost['percent_of_budget']}%), mostly travel. "
                                  f"Skip the cab between stops to bring it under.")
            elif cost["percent_of_budget"] < 50:
                trade_offs.append(f"Uses only ₹{cost['total']} of ₹{cost['budget']}. I kept it cheap rather than "
                                  f"padding it, so there's room for a cab home if you're tired, or dessert.")

    backup = ""
    if not generic:
        spare = [p for p in act_opts if p["id"] not in used and p.get("indoor")]
        if spare:
            backup = f"If it rains or a place is packed, swap in {spare[0]['name']} ({spare[0].get('area', '')}), which is indoors."
    plan = {
        "title": f"A {'gentle' if prefs['energy'] == 'low' else 'fun'} Saturday in {prefs['city'] or 'your city'}",
        "summary": (f"{len(out_stops)} stops between {prefs['start_time']} and {prefs['end_time']}, kept close together"
                    f"{' and low-effort' if prefs['energy'] == 'low' else ''}. Built by the rule-based planner from scored options."),
        "stops": out_stops, "trade_offs": trade_offs, "backup_plan": backup,
        "assumptions": ["Rule-based mode: explanations are templated, not written by the AI."],
    }
    yield {"type": "plan", "plan": build_final_plan(ctx, plan, validation, mode="rules")}
