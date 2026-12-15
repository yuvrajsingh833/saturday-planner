"""parse_user_preferences: turn structured fields and/or free text into normalized preferences.

Deterministic on purpose: the LLM extracts what it can, and this tool normalizes it
(₹ amounts, durations, mood -> energy, synonyms -> canonical interests). It also
flags what's missing or unrealistic, so the agent knows when to ask a question.
"""
from __future__ import annotations

import re

from .data.places import CITY_ALIASES, KNOWN_CITIES, canonical_city

INTEREST_SYNONYMS = {
    "food": ["food", "eat", "eating", "foodie", "dosa", "cafe", "café", "coffee", "restaurant",
             "brunch", "dinner", "lunch", "snack", "street food", "dessert"],
    "music": ["music", "gig", "concert", "jazz", "live music", "band", "songs", "singing"],
    "walks": ["walk", "walks", "walking", "stroll", "park", "nature", "outdoor", "outdoors",
              "lake", "garden", "green", "fresh air"],
    "art": ["art", "gallery", "galleries", "painting", "photography", "design", "exhibition"],
    "museums": ["museum", "museums", "history", "heritage", "historic"],
    "books": ["book", "books", "reading", "library", "bookstore", "bookshop"],
    "theatre": ["theatre", "theater", "play", "plays", "drama", "comedy", "standup", "stand-up", "improv"],
    "nightlife": ["pub", "bar", "beer", "brewery", "drinks", "nightlife", "club", "cocktail"],
    "shopping": ["shopping", "market", "markets", "flea", "thrift", "crafts"],
    "culture": ["culture", "cultural", "local experience"],
    "adventure": ["adventure", "trek", "hike", "hiking", "climb", "cycling"],
}

LOW_ENERGY = ["tired", "exhausted", "sleepy", "lazy", "chill", "relax", "relaxed", "relaxing", "low energy", "drained",
              "burnt out", "burned out", "slow", "calm", "rest", "unwind", "sore", "hungover"]
HIGH_ENERGY = ["energetic", "adventurous", "excited", "hyped", "active", "pumped", "party", "restless"]

CONSTRAINT_RULES = [
    ("vegan", ["vegan", "plant-based", "plant based", "no dairy"]),
    ("vegetarian", ["vegetarian", "veg only", "pure veg", "no meat", "jain", "veggie", r"\bveg\b"]),
    ("avoid_crowds", ["crowd", "crowded", "quiet", "peaceful", "no rush", "not busy", "calm places",
                      "too loud", "not loud", "noisy", "no noise", "hate crowds"]),
    ("no_alcohol", ["no alcohol", "sober", "don't drink", "dont drink", "no drinking", "teetotal"]),
    ("minimize_travel", ["nearby", "close by", "short travel", "no long commute", "less travel",
                         "close to home", "minimal travel"]),
    ("kid_friendly", ["kid", "kids", "child", "children", "family", "toddler"]),
    ("low_walking", ["wheelchair", "accessible", "knee", "can't walk", "cant walk", "limited walking"]),
    ("indoor_only", ["indoor only", "indoors only", "stay indoors", "no outdoor"]),
]


def _contains(text: str, needle: str) -> bool:
    if needle.startswith("\\b"):
        return re.search(needle, text) is not None
    # whole-word match, tolerating simple plurals ("walk" ~ "walks", "crowd" ~ "crowds")
    return re.search(r"(?<![a-z])" + re.escape(needle) + r"(?:s|es)?(?![a-z])", text) is not None


def _fmt(minutes: int) -> str:
    minutes = max(0, min(minutes, 23 * 60 + 59))
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def to_minutes(hhmm: str) -> int | None:
    m = re.fullmatch(r"\s*(\d{1,2}):(\d{2})\s*", hhmm or "")
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    return h * 60 + mi if h < 24 and mi < 60 else None


def parse_budget(text: str) -> int | None:
    t = text.lower().replace(",", "")
    patterns = [
        r"(?:₹|rs\.?|inr|rupees)\s*(\d+(?:\.\d+)?)\s*(k)?",
        r"(\d+(?:\.\d+)?)\s*(k)?\s*(?:₹|rs\b|rupees|inr)",
        r"budget(?:\s+(?:of|is|around|about|under|max))?\s*(?:₹|rs\.?)?\s*(\d+(?:\.\d+)?)\s*(k)?",
        r"(?:under|within|max|upto|up to)\s*(?:₹|rs\.?)?\s*(\d+(?:\.\d+)?)\s*(k)?\b",
        r"\b(\d+(?:\.\d+)?)\s*(k)\b",
    ]
    for p in patterns:
        m = re.search(p, t)
        if m:
            val = float(m.group(1)) * (1000 if m.group(2) else 1)
            if val >= 50:
                return int(val)
    return None


def parse_duration(text: str) -> int | None:
    t = text.lower()
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:-\s*\d+(?:\.\d+)?\s*)?(hours?|hrs?|h)\b", t)
    if m:
        return int(float(m.group(1)) * 60)
    m = re.search(r"(\d+)\s*(?:minutes?|mins?)\b", t)
    if m:
        return int(m.group(1))
    if re.search(r"full day|whole day|all day|entire day", t):
        return 9 * 60
    if "half day" in t or "half a day" in t:
        return 4 * 60
    if "couple of hours" in t or "few hours" in t:
        return 3 * 60
    for word in ("evening", "afternoon", "morning"):
        if word in t:
            return 4 * 60
    return None


def parse_start(text: str) -> int | None:
    t = text.lower()
    m = re.search(r"(?:from|at|after|starting|start at|around)\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", t)
    if not m:
        m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm)\b", t)
    if m:
        h, mi, ap = int(m.group(1)), int(m.group(2) or 0), m.group(3)
        if ap == "pm" and h < 12:
            h += 12
        if ap is None and 1 <= h <= 7:  # "from 4" almost always means 4 pm
            h += 12
        if h < 24:
            return h * 60 + mi
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", t)
    if m:
        return to_minutes(m.group(0))
    if "evening" in t:
        return 17 * 60
    if "afternoon" in t:
        return 14 * 60
    if "morning" in t:
        return 9 * 60
    return None


def find_city(text: str) -> str:
    t = text.lower()
    for alias in sorted(list(CITY_ALIASES) + KNOWN_CITIES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(alias) + r"\b", t):
            return alias.title()
    m = re.search(r"\b(?:in|at|around|near)\s+([A-Z][a-zA-Z]+(?:\s[A-Z][a-zA-Z]+)?)", text)
    if m and m.group(1).lower() not in {"the", "a", "my", "saturday", "sunday"}:
        return m.group(1)
    return ""


def canonical_interests(items: list[str], text: str = "") -> tuple[list[str], list[str]]:
    found, unknown = [], []
    blob = " ".join(items).lower() + " " + text.lower()
    for key, words in INTEREST_SYNONYMS.items():
        if any(_contains(blob, w) for w in words):
            found.append(key)
    for it in items:
        low = it.lower().strip()
        if low and not any(_contains(low, w) for ws in INTEREST_SYNONYMS.values() for w in ws):
            unknown.append(it)
    return found, unknown


def parse_preferences(raw_text: str = "", city: str = "", budget_inr: int = 0, available_time: str = "",
                      start_time: str = "", mood: str = "", interests: list | None = None,
                      constraints: list | None = None, group_size: int = 0) -> dict:
    raw_text = (raw_text or "").strip()
    interests = [str(i) for i in (interests or []) if str(i).strip()]
    constraints = [str(c) for c in (constraints or []) if str(c).strip()]
    missing, warnings, assumptions, questions = [], [], [], []

    # city
    city = (city or "").strip() or find_city(raw_text)
    city_key = canonical_city(city)
    if not city:
        missing.append("city")
        questions.append("Which city (and roughly which area) will you be in?")

    # group
    group = int(group_size or 0)
    if group <= 0:
        m = re.search(r"(\d+)\s*(?:people|persons|friends|of us)", raw_text.lower())
        group = int(m.group(1)) if m else (2 if re.search(r"\b(date|partner|wife|husband|girlfriend|boyfriend)\b", raw_text.lower()) else 1)
        if not m and group == 1:
            assumptions.append("Planning for 1 person (no group size given).")
    group = max(1, min(group, 20))

    # budget
    budget = int(budget_inr or 0) or parse_budget(raw_text)
    if not budget:
        missing.append("budget")
        budget = 1500 * group
        assumptions.append(f"No budget given: assuming about ₹{budget}.")
        questions.append("Roughly how much do you want to spend in total (₹)?")
    per_person = budget // group
    if per_person < 300:
        warnings.append(f"Very tight budget (₹{per_person}/person): free walks, street food and public spaces only.")
    elif per_person > 20000:
        warnings.append("Very large budget; the plan won't try to spend all of it.")

    # time
    text_for_time = f"{available_time} {raw_text}"
    total = parse_duration(available_time) or parse_duration(raw_text)
    if not total:
        missing.append("available_time")
        total = 4 * 60
        assumptions.append("No duration given: assuming about 4 hours.")
        questions.append("How many hours do you have, and roughly when do you want to start?")
    if total < 60:
        warnings.append("Less than an hour available: the plan will be a single stop.")
    if total > 12 * 60:
        warnings.append("More than 12 hours requested: capped at 12 so the plan stays realistic.")
        total = 12 * 60

    start = to_minutes(start_time) or parse_start(start_time) or parse_start(text_for_time)
    if start is None:
        start = 15 * 60 if total <= 5 * 60 else 10 * 60
        assumptions.append(f"No start time given: starting at {_fmt(start)}.")
    if start + total > 23 * 60 + 30:
        warnings.append("The plan would run past 11:30 pm; trimmed to end by 11:30 pm.")
        total = max(60, 23 * 60 + 30 - start)

    # mood -> energy
    mood_blob = f"{mood} {raw_text}".lower()
    energy = "medium"
    if any(_contains(mood_blob, w) for w in LOW_ENERGY):
        energy = "low"
    elif any(_contains(mood_blob, w) for w in HIGH_ENERGY):
        energy = "high"
    if not mood and not any(_contains(raw_text.lower(), w) for w in LOW_ENERGY + HIGH_ENERGY):
        assumptions.append("No mood given: assuming medium energy.")

    # interests
    canon, unknown = canonical_interests(interests, raw_text)
    if unknown:
        warnings.append(f"Couldn't map interests {unknown} to known categories; they're treated as hints only.")
    if not canon:
        missing.append("interests")
        canon = ["food", "walks"]
        assumptions.append("No interests given: defaulting to food + a walk.")
        questions.append("What sounds fun: food, music, walks, art, books, theatre...?")

    # constraints
    cblob = (" ".join(constraints) + " " + raw_text).lower()
    flags = [name for name, words in CONSTRAINT_RULES if any(_contains(cblob, w) for w in words)]
    dietary = "vegan" if "vegan" in flags else ("vegetarian" if "vegetarian" in flags else None)
    if "no_alcohol" in flags and "nightlife" in canon:
        warnings.append("'Nightlife' conflicts with 'no alcohol': pubs will be avoided.")
        canon.remove("nightlife")

    vague = "city" in missing or len([m for m in missing if m != "city"]) >= 2
    return {
        "city": city.title() if city else "",
        "city_key": city_key,
        "curated_city": city_key is not None,
        "group_size": group,
        "budget_inr": budget,
        "budget_per_person": per_person,
        "total_minutes": total,
        "start_time": _fmt(start),
        "end_time": _fmt(start + total),
        "mood": mood or "",
        "energy": energy,
        "interests": canon,
        "dietary": dietary,
        "avoid_crowds": "avoid_crowds" in flags,
        "flags": flags,
        "missing": missing,
        "warnings": warnings,
        "assumptions": assumptions,
        "is_vague": vague,
        "suggested_questions": questions[:2],
    }
