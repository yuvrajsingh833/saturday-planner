"""Optional Google Places (New) provider: richer live data when GOOGLE_PLACES_API_KEY is set.

Adds what OpenStreetMap lacks: rating, review count (used as a crowd signal),
price level, real Saturday opening hours and a vegetarian flag. If the key is
missing or a call fails, the tools fall back to OpenStreetMap automatically.
"""
from __future__ import annotations

import os
import re

import httpx

from . import realdata

URL = "https://places.googleapis.com/v1/places:searchText"
FIELDS = ",".join([
    "places.id", "places.displayName", "places.shortFormattedAddress", "places.location", "places.rating",
    "places.userRatingCount", "places.priceLevel", "places.regularOpeningHours", "places.servesVegetarianFood",
    "places.primaryType", "places.googleMapsUri", "places.editorialSummary",
])
PRICE_INR = {"PRICE_LEVEL_FREE": 0, "PRICE_LEVEL_INEXPENSIVE": 250, "PRICE_LEVEL_MODERATE": 600,
             "PRICE_LEVEL_EXPENSIVE": 1200, "PRICE_LEVEL_VERY_EXPENSIVE": 2500}
KIND_QUERY = {
    "food": "restaurants and cafes", "walks": "parks lakes and gardens", "music": "live music venues",
    "art": "art galleries", "museums": "museums", "books": "bookstores", "theatre": "theatres",
    "nightlife": "pubs and bars", "shopping": "markets and flea markets", "culture": "cultural centres",
    "adventure": "hiking trails",
}
DEFAULT_COST = {"food": 450, "walks": 0, "books": 0, "museums": 100, "art": 50, "music": 600, "theatre": 400,
                "nightlife": 1200, "shopping": 0, "culture": 150, "adventure": 0}


class GooglePlacesError(Exception):
    pass


def enabled() -> bool:
    return bool(os.environ.get("GOOGLE_PLACES_API_KEY"))


def saturday_hours(opening: dict | None) -> str:
    """regularOpeningHours.periods -> 'HH:MM-HH:MM,...' for Saturday (Google day 6). '' if unknown."""
    if not opening or not opening.get("periods"):
        return ""
    wins = []
    for p in opening["periods"]:
        o, c = p.get("open", {}), p.get("close")
        if o.get("day") != 6:
            continue
        if c is None:  # open 24 hours
            return "00:00-23:59"
        start = f"{o.get('hour', 0):02d}:{o.get('minute', 0):02d}"
        end = "23:59" if c.get("day") != 6 else f"{c.get('hour', 0):02d}:{c.get('minute', 0):02d}"
        wins.append(f"{start}-{end}")
    return ",".join(wins) if wins else "closed"


def crowd_from_reviews(count: int | None) -> str:
    if count is None:
        return "unknown"
    return "high" if count >= 15000 else "medium" if count >= 3000 else "low"


def normalize(place: dict, kind: str, lat: float, lon: float) -> dict:
    loc = place.get("location", {})
    name = place.get("displayName", {}).get("text", "")
    plat, plon = loc.get("latitude"), loc.get("longitude")
    price = PRICE_INR.get(place.get("priceLevel", ""), DEFAULT_COST.get(kind, 300))
    veg = place.get("servesVegetarianFood")
    return {
        "osm_id": f"gp-{place.get('id', '')}",
        "name": name, "lat": plat, "lon": plon,
        "category": (place.get("primaryType") or kind).replace("_", " "),
        "area": place.get("shortFormattedAddress", ""),
        "cuisine": (place.get("primaryType") or "").replace("_", " "),
        "diet_vegetarian": "only" if re.search(r"\b(pure )?veg(etarian)?\b", name, re.I) else ("yes" if veg else ""),
        "diet_vegan": "yes" if re.search(r"\bvegan\b", name, re.I) else "",
        "opening_hours": saturday_hours(place.get("regularOpeningHours")),
        "est_cost": price, "cost_is_estimate": "priceLevel" not in place,
        "distance_km": round(realdata.haversine_km(lat, lon, plat, plon), 1) if plat is not None else None,
        "rating": place.get("rating"), "rating_count": place.get("userRatingCount"),
        "crowd": crowd_from_reviews(place.get("userRatingCount")),
        "maps_url": place.get("googleMapsUri"),
        "summary": (place.get("editorialSummary") or {}).get("text", ""),
        "provider": "google_places",
    }


def search(lat: float, lon: float, kind: str, city: str, vegetarian: bool = False, limit: int = 10) -> list[dict]:
    query = KIND_QUERY.get(kind, kind)
    if kind == "food" and vegetarian:
        query = "vegetarian restaurants and cafes"
    body = {"textQuery": f"{query} in {city}", "maxResultCount": limit, "languageCode": "en",
            "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lon}, "radius": 10000.0}}}

    def fetch():
        try:
            r = httpx.post(URL, json=body, timeout=httpx.Timeout(8.0, connect=4.0), headers={
                "X-Goog-Api-Key": os.environ["GOOGLE_PLACES_API_KEY"], "X-Goog-FieldMask": FIELDS})
        except httpx.HTTPError as e:
            raise GooglePlacesError(f"network error ({type(e).__name__})") from e
        if r.status_code != 200:
            msg = r.json().get("error", {}).get("status", "") if "json" in r.headers.get("content-type", "") else ""
            raise GooglePlacesError(f"HTTP {r.status_code} {msg}".strip())
        return r.json().get("places", [])

    raw = realdata._cached(f"gp:{kind}:{vegetarian}:{city.lower()}:{lat:.2f},{lon:.2f}", fetch)
    return [p for p in (normalize(x, kind, lat, lon) for x in raw) if p["name"] and p["lat"] is not None]
