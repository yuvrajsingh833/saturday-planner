"""Unit tests for parsing and the planning tools (offline)."""
import pytest

from planner import realdata
from planner.prefs import parse_budget, parse_duration, parse_preferences
from planner.tools import (RunContext, tool_estimate_cost, tool_get_activity_options, tool_get_food_options,
                           tool_parse_preferences, tool_validate_plan)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_net(*a, **k):
        raise realdata.RealDataError("offline in tests")
    monkeypatch.setattr(realdata, "osm_places", no_net)
    monkeypatch.setattr(realdata, "geocode", no_net)


def test_parse_free_text():
    p = parse_preferences(raw_text="In Bengaluru with 2k for about 4 hrs from 3pm. Tired, love dosa and jazz, "
                                   "vegetarian, hate crowds")
    assert p["city_key"] == "bangalore" and p["budget_inr"] == 2000
    assert p["total_minutes"] == 240 and p["start_time"] == "15:00"
    assert p["energy"] == "low" and p["dietary"] == "vegetarian" and p["avoid_crowds"]
    assert {"food", "music"} <= set(p["interests"]) and not p["is_vague"]


def test_vague_input_flags_questions():
    p = parse_preferences(raw_text="plan my saturday")
    assert p["is_vague"] and "city" in p["missing"] and p["suggested_questions"]


def test_word_boundaries():
    # "restaurant" must not trigger the low-energy word "rest"
    assert parse_preferences(raw_text="Pune, energetic, restaurant hopping")["energy"] == "high"


@pytest.mark.parametrize("text,val", [("₹2,000", 2000), ("Rs 1500", 1500), ("budget of 3k", 3000), ("800 rupees", 800)])
def test_budget(text, val):
    assert parse_budget(text) == val


@pytest.mark.parametrize("text,mins", [("4 hours", 240), ("2.5 hrs", 150), ("half day", 240), ("90 min", 90)])
def test_duration(text, mins):
    assert parse_duration(text) == mins


def _ctx(**kw):
    ctx = RunContext()
    tool_parse_preferences(ctx, {"city": "Bangalore", "budget_inr": 2000, "available_time": "4 hours",
                                 "mood": "tired", "interests": ["food", "music", "walks"],
                                 "constraints": ["vegetarian", "avoid crowded places"], **kw})
    return ctx


def test_food_respects_vegetarian():
    ctx = _ctx()
    r = tool_get_food_options(ctx, {"city": "Bangalore", "max_cost_per_person": 800})
    names = [o["name"] for o in r["options"]]
    assert "Meghana Foods" not in names and names[0] in ("Green Theory", "Carrots")


def test_activities_prefer_quiet_low_energy():
    ctx = _ctx()
    r = tool_get_activity_options(ctx, {"city": "Bangalore", "interests": ["music", "walks"]})
    top = r["options"][0]
    assert top["crowd"] == "low" and top["energy"] == "low"


def test_validate_catches_invented_place_closed_hours_and_travel():
    ctx = _ctx()
    tool_get_activity_options(ctx, {"city": "Bangalore", "interests": ["music", "walks"]})
    tool_get_food_options(ctx, {"city": "Bangalore", "max_cost_per_person": 800})
    v = tool_validate_plan(ctx, {"stops": [
        {"place_id": "blr-fake", "start_time": "15:00", "duration_min": 60},
        {"place_id": "blr-ime", "start_time": "17:30", "duration_min": 60},        # closes 18:00
        {"place_id": "blr-greentheory", "start_time": "18:35", "duration_min": 60},  # JP Nagar -> centre in 5 min
    ]})
    joined = " ".join(v["errors"])
    assert not v["valid"]
    assert "Unknown place_id" in joined and "closed" in joined and "Not enough time" in joined


def test_cost_and_tight_budget_uses_bus():
    ctx = _ctx(budget_inr=200)
    tool_get_activity_options(ctx, {"city": "Bangalore", "interests": ["walks"]})
    c = tool_estimate_cost(ctx, {"stops": [{"place_id": "blr-cubbon"}, {"place_id": "blr-ulsoor"}]})
    assert c["total"] <= 200 and c["travel_to_and_from_home"] == 40


def test_unknown_city_without_live_data_returns_no_data():
    ctx = RunContext()
    tool_parse_preferences(ctx, {"city": "Atlantis", "budget_inr": 1000, "available_time": "3 hours"})
    r = tool_get_activity_options(ctx, {"city": "Atlantis"})
    assert r["status"] == "no_data" and "generic" in r["suggestion"]


# ---------------------------------------------------------------- Google Places ----
from planner import google_places  # noqa: E402

GP_SAMPLE = {
    "id": "abc", "displayName": {"text": "Hole in the Wall Veg Cafe"}, "shortFormattedAddress": "Koramangala",
    "location": {"latitude": 12.93, "longitude": 77.62}, "rating": 4.6, "userRatingCount": 18000,
    "priceLevel": "PRICE_LEVEL_INEXPENSIVE", "servesVegetarianFood": True, "primaryType": "cafe",
    "googleMapsUri": "https://maps.google.com/?cid=1",
    "regularOpeningHours": {"periods": [
        {"open": {"day": 6, "hour": 8, "minute": 0}, "close": {"day": 6, "hour": 15, "minute": 30}},
        {"open": {"day": 6, "hour": 18, "minute": 0}, "close": {"day": 0, "hour": 1, "minute": 0}},
        {"open": {"day": 1, "hour": 8, "minute": 0}, "close": {"day": 1, "hour": 22, "minute": 0}},
    ]},
}


def test_google_places_normalize():
    p = google_places.normalize(GP_SAMPLE, "food", 12.97, 77.59)
    assert p["opening_hours"] == "08:00-15:30,18:00-23:59"   # Saturday only, past-midnight clamped
    assert p["crowd"] == "high" and p["est_cost"] == 250 and p["diet_vegetarian"] == "only"
    assert p["maps_url"].startswith("https://maps.google.com") and p["provider"] == "google_places"


def test_google_places_used_when_key_set_and_falls_back_on_error(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test")
    monkeypatch.setattr(google_places, "search", lambda *a, **k: [google_places.normalize(GP_SAMPLE, "food", 12.97, 77.59)])
    ctx = _ctx()
    r = tool_get_food_options(ctx, {"city": "Bangalore", "max_cost_per_person": 800})
    assert r["sources"]["google_places"] == 1
    gp = next(o for o in r["options"] if o["source"] == "google_places")
    assert gp["rating"] == 4.6 and "often" not in " ".join(gp.get("match_reasons", []))

    def boom(*a, **k):
        raise google_places.GooglePlacesError("HTTP 403 PERMISSION_DENIED")
    monkeypatch.setattr(google_places, "search", boom)
    ctx = _ctx()
    r = tool_get_food_options(ctx, {"city": "Bangalore", "max_cost_per_person": 800})
    assert r["status"] == "ok" and any("Google Places failed" in n for n in ctx.notes)
