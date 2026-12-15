"""The agent's tools. Each one is a plain function over a shared RunContext.

Both the Claude agent (agent.py) and the no-LLM rule planner (rule_agent.py) use
exactly these functions, so behaviour is identical apart from who decides the plan.

Key guard rail: every place in a plan must come from a tool result (the context
keeps a registry of them). validate_plan rejects unknown place_ids, which is how
the agent is kept from inventing places.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from urllib.parse import quote

from . import google_places, realdata
from .data.places import ACTIVITIES, CITY_CENTERS, FOOD
from .prefs import parse_preferences, to_minutes, _fmt

TRAVEL_ALLOWANCE_INR = 300       # two auto/cab rides: home -> first stop, last stop -> home
CHEAP_TRAVEL_ALLOWANCE_INR = 40  # two bus/metro rides, used when the budget is tight
CHEAP_PER_PERSON = 600           # below this per-person budget, plan on bus/metro


@dataclass
class RunContext:
    prefs: dict | None = None
    geo: dict | None = None
    weather: dict | None = None
    places: dict = field(default_factory=dict)  # place_id -> normalized place
    notes: list = field(default_factory=list)   # degradations, shown in the trace

    @property
    def cheap(self) -> bool:
        return bool(self.prefs) and self.prefs["budget_per_person"] < CHEAP_PER_PERSON

    def leg(self, a: dict, b: dict) -> dict:
        return travel(a, b, cheap=self.cheap)

    def city_center(self) -> tuple[float, float] | None:
        if self.geo:
            return self.geo["lat"], self.geo["lon"]
        key = (self.prefs or {}).get("city_key")
        pts = ACTIVITIES.get(key or "", [])
        if pts:
            return sum(p["lat"] for p in pts) / len(pts), sum(p["lon"] for p in pts) / len(pts)
        return None


# ------------------------------------------------------------------ helpers --
def _maps_url(p: dict, city: str) -> str:
    return "https://www.google.com/maps/search/?api=1&query=" + quote(f"{p['name']}, {p.get('area', '')}, {city}")


def _windows(hours: str) -> list[tuple[int, int]] | None:
    """'10:00-18:00,19:00-22:00' -> [(600,1080),(1140,1320)]. None if unparseable (e.g. raw OSM)."""
    out = []
    for part in (hours or "").split(","):
        bits = part.strip().split("-")
        if len(bits) != 2:
            return None
        a, b = to_minutes(bits[0]), to_minutes(bits[1])
        if a is None or b is None:
            return None
        out.append((a, b))
    return out or None


def is_open(place: dict, start: int, duration: int) -> bool | None:
    win = _windows(place.get("hours", ""))
    if win is None:
        return None
    # a meal/visit must start in an open window and mostly fit (allow 15 min overhang)
    return any(a <= start and start + duration <= b + 15 for a, b in win)


def travel(a: dict, b: dict, cheap: bool = False) -> dict:
    """Leg between two places: walk if < 1 km, else auto/cab (or bus/metro on a tight budget)."""
    if a.get("kind") == "generic" or b.get("kind") == "generic" or a.get("lat") is None or b.get("lat") is None:
        return {"mode": "walk", "km": 0, "minutes": 10, "cost": 0}
    km = realdata.haversine_km(a["lat"], a["lon"], b["lat"], b["lon"])
    if km < 1.0:
        return {"mode": "walk", "km": round(km, 1), "minutes": max(5, round(km * 15)), "cost": 0}
    if cheap:
        return {"mode": "bus/metro", "km": round(km, 1), "minutes": round(15 + km * 4), "cost": 20}
    return {"mode": "auto/cab", "km": round(km, 1), "minutes": round(10 + km * 3.5), "cost": round(40 + km * 18)}


def _brief(p: dict) -> dict:
    """Compact view of a place for the LLM (keeps token use down)."""
    keys = ["id", "name", "area", "cost", "duration", "crowd", "energy", "indoor", "hours", "tags", "rating",
            "cuisine", "veg", "signature", "desc", "source", "score", "match_reasons", "warnings"]
    return {k: p[k] for k in keys if k in p and p[k] not in (None, "", [])}


def _register(ctx: RunContext, p: dict) -> dict:
    p["maps_url"] = p.get("maps_url") or _maps_url(p, (ctx.prefs or {}).get("city", ""))
    ctx.places[p["id"]] = p
    return p


def _ensure_geo(ctx: RunContext, city: str) -> None:
    if ctx.geo or not city:
        return
    key = (ctx.prefs or {}).get("city_key")
    if key in CITY_CENTERS:
        ctx.geo = dict(CITY_CENTERS[key])
        return
    try:
        ctx.geo = realdata.geocode(city)
    except realdata.RealDataError as e:
        ctx.notes.append(f"Geocoding failed ({e}); live map data unavailable.")


# ---------------------------------------------------------------- tool 1 ----
def tool_parse_preferences(ctx: RunContext, args: dict) -> dict:
    prefs = parse_preferences(**{k: args.get(k) for k in (
        "raw_text", "city", "budget_inr", "available_time", "start_time", "mood",
        "interests", "constraints", "group_size") if args.get(k) not in (None, "")})
    ctx.prefs = prefs
    return prefs


# ---------------------------------------------------------------- tool 2 ----
def tool_get_weather(ctx: RunContext, args: dict) -> dict:
    city = args.get("city") or (ctx.prefs or {}).get("city", "")
    _ensure_geo(ctx, city)
    if not ctx.geo:
        ctx.weather = None
        return {"available": False, "reason": "could not locate city",
                "advice": "Weather unknown: include at least one indoor option as backup."}
    try:
        ctx.weather = realdata.saturday_weather(ctx.geo["lat"], ctx.geo["lon"])
        return {"available": True, "location": f"{ctx.geo['name']}, {ctx.geo['country']}", **ctx.weather}
    except realdata.RealDataError as e:
        ctx.weather = None
        return {"available": False, "reason": str(e),
                "advice": "Weather unknown: include at least one indoor option as backup."}


# ------------------------------------------------------- live place lookup --
def _live(ctx: RunContext, kind: str, city: str, vegetarian: bool = False) -> tuple[list[dict], str]:
    """Live places of one kind: Google Places if a key is configured, else OpenStreetMap.

    Returns (places, source). Raises realdata.RealDataError only if every provider fails.
    """
    lat, lon = ctx.geo["lat"], ctx.geo["lon"]
    if google_places.enabled() and kind in google_places.KIND_QUERY:
        try:
            return google_places.search(lat, lon, kind, ctx.geo.get("name") or city, vegetarian), "google_places"
        except google_places.GooglePlacesError as e:
            ctx.notes.append(f"Google Places failed for '{kind}' ({e}); using OpenStreetMap instead.")
    return realdata.osm_places(lat, lon, kind, limit=60 if kind == "food" else 25), "openstreetmap"


def _not_curated(o: dict, curated_names: set) -> bool:
    name = o["name"].lower()
    return not any(name in n or n in name for n in curated_names)


def _live_desc(o: dict) -> str:
    if o["provider"] == "google_places":
        bits = [o.get("summary") or o["category"]]
        if o.get("rating"):
            bits.append(f"★ {o['rating']} ({o.get('rating_count') or 0:,} reviews on Google)")
        return " · ".join(bits)
    return f"{o['category'].replace('_', ' ')} (OpenStreetMap via {o['provider']})"


KIND_ACTIVITY = {  # kind -> (duration, energy, indoor), used when the category isn't recognised
    "walks": (45, "low", False), "museums": (75, "low", True), "art": (45, "low", True),
    "music": (120, "medium", True), "theatre": (120, "low", True), "books": (40, "low", True),
    "nightlife": (120, "medium", True), "shopping": (60, "medium", False), "culture": (75, "low", True),
    "adventure": (90, "high", False),
}


# ---------------------------------------------------------------- tool 3 ----
OSM_ACTIVITY = {  # category -> (duration, energy, indoor)
    "park": (45, "low", False), "garden": (45, "low", False), "nature_reserve": (75, "medium", False),
    "museum": (75, "low", True), "gallery": (45, "low", True), "theatre": (120, "low", True),
    "music_venue": (120, "medium", True), "nightclub": (120, "high", True), "arts_centre": (75, "low", True),
    "books": (40, "low", True),
}


def _score_activity(p: dict, prefs: dict, weather: dict | None) -> dict:
    s, why, warn = 0.0, [], []
    interests = set(prefs["interests"])
    hits = interests & (set(p["tags"]) | ({"walks"} if "nature" in p["tags"] else set()))
    if hits:
        s += 3 * len(hits)
        why.append(f"matches your interest in {', '.join(sorted(hits))}")
    e = prefs["energy"]
    if e == "low":
        s += {"low": 2, "medium": 0, "high": -3}.get(p["energy"], 0)
        if p["energy"] == "low":
            why.append("low effort, good when you're tired")
        elif p["energy"] == "high":
            warn.append("physically demanding for a tired day")
    elif e == "high" and p["energy"] == "high":
        s += 2
        why.append("high energy, matches your mood")
    if prefs["avoid_crowds"]:
        if p["crowd"] == "low":
            s += 2
            why.append("usually quiet")
        elif p["crowd"] == "high":
            s -= 4
            warn.append("often crowded on Saturdays")
        elif p["crowd"] == "unknown":
            warn.append("crowd level unknown (live map data)")
    if weather and not weather["outdoor_friendly"] and not p["indoor"]:
        s -= 3
        warn.append(f"outdoors, and Saturday looks like {weather['summary']} ({weather['rain_probability']}% rain)")
    elif weather and not weather["outdoor_friendly"] and p["indoor"]:
        s += 1
        why.append("indoors, safe if it rains")
    if "indoor_only" in prefs["flags"] and not p["indoor"]:
        s -= 5
        warn.append("outdoors, but you asked for indoor only")
    if "low_walking" in prefs["flags"] and p["energy"] != "low":
        s -= 3
        warn.append("involves a lot of walking")
    if "no_alcohol" in prefs["flags"] and "nightlife" in p["tags"]:
        s -= 4
        warn.append("bar/brewery setting")
    bpp = prefs["budget_per_person"]
    if p["cost"] > bpp:
        s -= 3
        warn.append(f"costs ~₹{p['cost']}/person, above your per-person budget")
    elif p["cost"] == 0:
        s += 0.5
        why.append("free")
    if p["source"] == "curated":
        s += 1
    _rating_bonus(p, why, s_box := [s])
    p.update(score=round(s_box[0], 1), match_reasons=why, warnings=warn)
    return p


def _rating_bonus(p: dict, why: list, s_box: list) -> None:
    r = p.get("rating")
    if r:
        s_box[0] += (r - 4.0) * 2  # 4.5★ -> +1, 3.8★ -> -0.4
        if r >= 4.4:
            why.append(f"rated {r}★ on Google")


def tool_get_activity_options(ctx: RunContext, args: dict) -> dict:
    prefs = ctx.prefs or parse_preferences(city=args.get("city", ""))
    ctx.prefs = prefs
    city = args.get("city") or prefs["city"]
    interests = [i for i in (args.get("interests") or prefs["interests"]) if i != "food"] or ["walks"]
    limit = int(args.get("limit") or 8)
    sources = {"curated": 0, "openstreetmap": 0, "google_places": 0}
    cands = []

    for raw in ACTIVITIES.get(prefs.get("city_key") or "", []):
        p = dict(raw, kind="activity", source="curated")
        cands.append(p)
        sources["curated"] += 1

    # live OpenStreetMap places: the only source for non-curated cities, extras for curated ones
    _ensure_geo(ctx, city)
    if ctx.geo:
        live_kinds = [k for k in interests if k in realdata.OSM_KINDS | set(google_places.KIND_QUERY)
                      and k != "food"][:3] or ["walks"]
        per_kind = 6 if not prefs.get("city_key") else 2
        for kind in live_kinds:
            try:
                curated_names = {c["name"].lower().split(" (")[0] for c in cands}
                found, source = _live(ctx, kind, city)
                for o in [o for o in found if _not_curated(o, curated_names)][:per_kind]:
                    dur, energy, indoor = OSM_ACTIVITY.get(o["category"], KIND_ACTIVITY.get(kind, (60, "low", True)))
                    cands.append(dict(
                        id=o["osm_id"], kind="activity", name=o["name"], area=o["area"] or f"{o['distance_km']} km from centre",
                        lat=o["lat"], lon=o["lon"], tags=[kind], cost=o["est_cost"],
                        cost_is_estimate=o.get("cost_is_estimate", True), duration=dur,
                        crowd=o.get("crowd", "unknown"), energy=energy, indoor=indoor, hours=o["opening_hours"],
                        rating=o.get("rating"), maps_url=o.get("maps_url"), desc=_live_desc(o), source=source))
                    sources[source] += 1
            except realdata.RealDataError as e:
                ctx.notes.append(f"Live map lookup for '{kind}' failed: {e}")
                break

    if not cands:
        return {"status": "no_data", "options": [], "sources": sources,
                "message": f"No activity data for '{city}' (not in the curated set and live map data unavailable).",
                "suggestion": "Build a fallback plan around generic options (place_id 'generic:<name>'), e.g. a "
                              "neighbourhood walk or a home-based activity, and say so honestly."}

    for p in cands:
        _score_activity(p, prefs, ctx.weather)
    cands.sort(key=lambda p: p["score"], reverse=True)
    picked = cands[:limit]
    for p in picked:
        _register(ctx, p)
    interest_hit = any(p["match_reasons"] and p["score"] > 0 for p in picked)
    return {
        "status": "ok" if interest_hit else "weak_match",
        "city": city, "sources": sources,
        "options": [_brief(p) for p in picked],
        **({} if interest_hit else {"message": "Nothing matches the interests well; these are the closest options."}),
    }


# ---------------------------------------------------------------- tool 4 ----
def _score_food(p: dict, prefs: dict, max_cost: int) -> dict | None:
    s, why, warn = 0.0, [], []
    diet = prefs["dietary"]
    if diet == "vegetarian":
        if p["veg"] == "limited_veg":
            return None
        if p["veg"] == "pure_veg":
            s += 3
            why.append("pure vegetarian kitchen")
        elif p["veg"] == "veg_friendly":
            s += 1
            why.append("good vegetarian options")
        else:
            return None
    elif diet == "vegan":
        if p.get("vegan"):
            s += 3
            why.append("proper vegan options")
        elif p["veg"] == "pure_veg":
            warn.append("vegetarian but not vegan-focused: ask for no ghee/dairy")
        else:
            return None
    if p["cost"] > max_cost * 1.3:
        return None
    if p["cost"] > max_cost:
        s -= 2
        warn.append(f"~₹{p['cost']} for one, slightly over the food budget of ₹{max_cost}")
    elif p["cost"] <= max_cost * 0.5:
        s += 1
        why.append("easy on the budget")
    if prefs["avoid_crowds"]:
        if p["crowd"] == "low":
            s += 2
            why.append("calm, rarely crowded")
        elif p["crowd"] == "high":
            s -= 3
            warn.append("queues likely at peak hours")
        elif p["crowd"] == "unknown":
            warn.append("crowd level unknown (live map data)")
    if prefs["energy"] == "low" and p["crowd"] == "high":
        s -= 1
    if "no_alcohol" in prefs["flags"] and "brew" in p.get("cuisine", "").lower():
        s -= 4
        warn.append("brewpub")
    if p["source"] == "curated":
        s += 1
    _rating_bonus(p, why, s_box := [s])
    p.update(score=round(s_box[0], 1), match_reasons=why, warnings=warn)
    return p


def tool_get_food_options(ctx: RunContext, args: dict) -> dict:
    prefs = ctx.prefs or parse_preferences(city=args.get("city", ""))
    ctx.prefs = prefs
    if args.get("dietary") in ("vegetarian", "vegan"):
        prefs = dict(prefs, dietary=args["dietary"])
    city = args.get("city") or prefs["city"]
    max_cost = int(args.get("max_cost_per_person") or max(150, prefs["budget_per_person"] // 2))
    sources = {"curated": 0, "openstreetmap": 0, "google_places": 0}
    cands = [dict(raw, kind="food", source="curated", duration=60) for raw in FOOD.get(prefs.get("city_key") or "", [])]
    sources["curated"] = len(cands)

    _ensure_geo(ctx, city)
    if ctx.geo:
        try:
            limit = 8 if not prefs.get("city_key") else 3
            added = 0
            curated_names = {c["name"].lower().split(" (")[0] for c in cands}
            found, source = _live(ctx, "food", city, vegetarian=bool(prefs["dietary"]))
            for o in found:
                if not _not_curated(o, curated_names):
                    continue
                dv, cu = o["diet_vegetarian"], o["cuisine"].lower()
                veg = ("pure_veg" if dv == "only" or "vegetarian" in cu else
                       "veg_friendly" if dv == "yes" or o["category"] == "cafe" else "unknown")
                if prefs["dietary"] and veg == "unknown":
                    continue  # don't guess about dietary needs
                cands.append(dict(
                    id=o["osm_id"], kind="food", name=o["name"], area=o["area"] or f"{o['distance_km']} km from centre",
                    lat=o["lat"], lon=o["lon"], cuisine=o["cuisine"] or o["category"], veg=veg,
                    vegan=o["diet_vegan"] in ("yes", "only"), cost=o["est_cost"],
                    cost_is_estimate=o.get("cost_is_estimate", True), crowd=o.get("crowd", "unknown"),
                    hours=o["opening_hours"], duration=60, rating=o.get("rating"), maps_url=o.get("maps_url"),
                    desc=_live_desc(o), source=source))
                added += 1
                if added >= limit:
                    break
            sources[source] = added
        except realdata.RealDataError as e:
            ctx.notes.append(f"Live map food lookup failed: {e}")

    scored = [p for p in (_score_food(c, prefs, max_cost) for c in cands) if p]
    scored.sort(key=lambda p: p["score"], reverse=True)
    picked = scored[: int(args.get("limit") or 8)]
    for p in picked:
        _register(ctx, p)
    if not picked:
        return {"status": "no_match", "options": [], "sources": sources,
                "message": f"No food options in {city} fit dietary='{prefs['dietary']}' and ≤₹{max_cost}/person.",
                "suggestion": "Relax the food budget or use a generic option such as 'generic:Local veg tiffin place'."}
    return {"status": "ok", "city": city, "max_cost_per_person": max_cost, "sources": sources,
            "options": [_brief(p) for p in picked]}


# ---------------------------------------------------------------- tool 5 ----
def _resolve(ctx: RunContext, pid: str) -> dict | None:
    if pid in ctx.places:
        return ctx.places[pid]
    if pid.startswith("generic:"):
        name = pid.split(":", 1)[1].strip() or "Flexible time"
        return {"id": pid, "name": name, "kind": "generic", "cost": 0, "lat": None, "lon": None,
                "hours": "", "crowd": "unknown", "energy": "low", "indoor": True, "source": "generic", "area": ""}
    return None


def tool_estimate_cost(ctx: RunContext, args: dict) -> dict:
    prefs = ctx.prefs or {}
    group = int(args.get("group_size") or prefs.get("group_size", 1))
    items, unknown, prev = [], [], None
    travel_cost = 0
    rides_per_leg = 1 if ctx.cheap else math.ceil(group / 3)  # an auto/cab seats ~3
    for s in args.get("stops", []):
        p = _resolve(ctx, s.get("place_id", ""))
        if not p:
            unknown.append(s.get("place_id"))
            continue
        if prev:
            leg = ctx.leg(prev, p)
            travel_cost += leg["cost"] * (group if leg["mode"] == "bus/metro" else rides_per_leg)
        items.append({"place": p["name"], "per_person": p["cost"], "subtotal": p["cost"] * group,
                      "estimate": bool(p.get("cost_is_estimate") or p["kind"] == "generic")})
        prev = p
    allowance = (CHEAP_TRAVEL_ALLOWANCE_INR * group if ctx.cheap else TRAVEL_ALLOWANCE_INR * rides_per_leg) if items else 0
    total = sum(i["subtotal"] for i in items) + travel_cost + allowance
    budget = prefs.get("budget_inr")
    out = {"items": items, "travel_between_stops": travel_cost, "travel_to_and_from_home": allowance,
           "total": total, "group_size": group}
    if budget:
        out.update(budget=budget, remaining=budget - total, within_budget=total <= budget,
                   percent_of_budget=round(100 * total / budget))
    if unknown:
        out["error"] = f"Unknown place_ids {unknown}: only use ids returned by the option tools."
    return out


# ---------------------------------------------------------------- tool 6 ----
def tool_validate_plan(ctx: RunContext, args: dict) -> dict:
    prefs = ctx.prefs
    if not prefs:
        return {"valid": False, "errors": ["Call parse_user_preferences first."], "warnings": []}
    errors, warnings, timeline = [], [], []
    stops = []
    for s in args.get("stops", []):
        p = _resolve(ctx, s.get("place_id", ""))
        st = to_minutes(s.get("start_time", ""))
        if not p:
            errors.append(f"Unknown place_id '{s.get('place_id')}': only use places returned by the option tools.")
            continue
        if st is None:
            errors.append(f"{p['name']}: start_time must be HH:MM.")
            continue
        stops.append((st, int(s.get("duration_min") or p.get("duration", 60)), p))
    stops.sort(key=lambda x: x[0])
    if not stops and not errors:
        errors.append("Plan has no stops.")

    day_start, day_end = to_minutes(prefs["start_time"]), to_minutes(prefs["end_time"])
    prev_end, prev_p = None, None
    for st, dur, p in stops:
        leg = ctx.leg(prev_p, p) if prev_p else None
        if prev_end is not None:
            need = leg["minutes"] if leg else 0
            if st < prev_end + need - 5:
                errors.append(f"Not enough time to get from {prev_p['name']} to {p['name']}: needs ~{need} min "
                              f"({leg['mode']}, {leg['km']} km) but only {max(0, st - prev_end)} min is planned.")
        if st < day_start - 15:
            errors.append(f"{p['name']} starts at {_fmt(st)}, before your start time {prefs['start_time']}.")
        if st + dur > day_end + 15:
            errors.append(f"{p['name']} ends at {_fmt(st + dur)}, after your end time {prefs['end_time']}.")
        if p["kind"] != "generic":
            open_ = is_open(p, st, dur)
            if open_ is False:
                errors.append(f"{p['name']} is closed or closes during {_fmt(st)}–{_fmt(st + dur)} (hours {p['hours']}).")
            elif open_ is None:
                warnings.append(f"{p['name']}: opening hours unverified" +
                                (f" (OSM says '{p['hours']}')" if p.get("hours") else "") + ". Check before going.")
        else:
            warnings.append(f"'{p['name']}' is a generic suggestion, not a verified place.")
        if p["kind"] == "food" and prefs["dietary"] == "vegetarian" and p.get("veg") == "limited_veg":
            errors.append(f"{p['name']} is not suitable for a vegetarian.")
        if p["kind"] == "food" and prefs["dietary"] == "vegan" and not p.get("vegan"):
            warnings.append(f"{p['name']} is not vegan-focused: ask about dairy/ghee.")
        if prefs["avoid_crowds"] and p.get("crowd") == "high":
            warnings.append(f"{p['name']} is often crowded: you asked to avoid crowds.")
        if ctx.weather and not ctx.weather["outdoor_friendly"] and p.get("indoor") is False:
            warnings.append(f"{p['name']} is outdoors and rain is likely ({ctx.weather['rain_probability']}%).")
        if prefs["energy"] == "low" and p.get("energy") == "high":
            warnings.append(f"{p['name']} is physically demanding for a low-energy day.")
        timeline.append({"place": p["name"], "start": _fmt(st), "end": _fmt(st + dur),
                         "travel_before": leg})
        prev_end, prev_p = st + dur, p

    if stops:
        used = (stops[-1][0] + stops[-1][1]) - stops[0][0]
        if used < prefs["total_minutes"] * 0.5:
            warnings.append(f"Plan uses only {used} of {prefs['total_minutes']} available minutes. Fine if intentional.")
        if prefs["energy"] == "low" and len(stops) > 4:
            warnings.append("More than 4 stops is a lot for a tired day; consider dropping one.")
        if "food" in prefs["interests"] and not any(p["kind"] in ("food", "generic") for _, _, p in stops):
            warnings.append("You listed food as an interest but the plan has no food stop.")

    cost = tool_estimate_cost(ctx, {"stops": [{"place_id": p["id"]} for _, _, p in stops]})
    if prefs.get("budget_inr"):
        over = cost["total"] - prefs["budget_inr"]
        if over > prefs["budget_inr"] * 0.15:
            errors.append(f"Estimated ₹{cost['total']} is {cost['percent_of_budget']}% of the ₹{prefs['budget_inr']} budget.")
        elif over > 0:
            warnings.append(f"Slightly over budget by ~₹{over} ({cost['percent_of_budget']}%).")
    return {"valid": not errors, "errors": errors, "warnings": warnings, "timeline": timeline,
            "estimated_total": cost["total"], "budget": prefs.get("budget_inr")}


# ----------------------------------------------------- final plan assembly --
def build_final_plan(ctx: RunContext, plan: dict, validation: dict, mode: str) -> dict:
    prefs = ctx.prefs or {}
    stops, prev = [], None
    for s in sorted(plan.get("stops", []), key=lambda s: s.get("start_time", "")):
        p = _resolve(ctx, s["place_id"])
        if not p:
            continue
        leg = ctx.leg(prev, p) if prev and p["kind"] != "generic" and prev["kind"] != "generic" else None
        st = to_minutes(s["start_time"]) or 0
        dur = int(s.get("duration_min") or p.get("duration", 60))
        stops.append({
            "place_id": p["id"], "name": p["name"], "area": p.get("area", ""), "kind": p["kind"],
            "start_time": s["start_time"], "end_time": _fmt(st + dur), "duration_min": dur,
            "cost_per_person": p["cost"], "cost_is_estimate": bool(p.get("cost_is_estimate")),
            "crowd": p.get("crowd"), "indoor": p.get("indoor"), "source": p["source"], "rating": p.get("rating"),
            "maps_url": p.get("maps_url"), "what_to_do": s.get("what_to_do", ""),
            "why_it_fits": s.get("why_it_fits", ""), "tip": s.get("tip", ""), "travel_from_previous": leg,
        })
        prev = p
    cost = tool_estimate_cost(ctx, {"stops": [{"place_id": s["place_id"]} for s in stops]})
    return {
        "title": plan.get("title", "Your Saturday"),
        "summary": plan.get("summary", ""),
        "stops": stops,
        "trade_offs": plan.get("trade_offs", []),
        "backup_plan": plan.get("backup_plan", ""),
        "assumptions": list(dict.fromkeys(plan.get("assumptions", []) + prefs.get("assumptions", []))),
        "cost": cost,
        "validation": {"warnings": validation.get("warnings", []), "errors": validation.get("errors", [])},
        "weather": ctx.weather,
        "preferences": {k: prefs.get(k) for k in ("city", "budget_inr", "group_size", "start_time", "end_time",
                                                  "energy", "interests", "dietary", "avoid_crowds")},
        "data_notes": ctx.notes,
        "mode": mode,
    }


# ---------------------------------------------------------- dispatch table --
TOOL_FUNCS = {
    "parse_user_preferences": tool_parse_preferences,
    "get_weather": tool_get_weather,
    "get_activity_options": tool_get_activity_options,
    "get_food_options": tool_get_food_options,
    "estimate_cost": tool_estimate_cost,
    "validate_plan": tool_validate_plan,
}
