"""Real-world data from free, keyless APIs.

- Open-Meteo geocoding + forecast -> city coordinates, Saturday weather
- OpenStreetMap places, from two providers:
    1. Overpass API (rich tags: diet:vegetarian, opening_hours, cuisine)
    2. Photon by komoot (fallback; same OSM data, fewer tags), used when Overpass is
       overloaded, which happens often on the public instances.

Every function fails soft: errors raise RealDataError and callers degrade gracefully.
Results and provider outages are cached so a slow upstream costs one timeout, not ten.
"""
from __future__ import annotations

import datetime as dt
import math
import re
import threading
import time

import httpx

USER_AGENT = "saturday-planner-demo/1.0 (educational project)"
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
PHOTON_URL = "https://photon.komoot.io/api/"
GEOCODE_ALIASES = {"bangalore": "Bengaluru", "bombay": "Mumbai", "mysore": "Mysuru", "calcutta": "Kolkata",
                   "madras": "Chennai", "gurgaon": "Gurugram", "trivandrum": "Thiruvananthapuram",
                   "cochin": "Kochi", "poona": "Pune", "new delhi": "New Delhi"}

_cache: dict[str, tuple[float, object]] = {}
_down_until: dict[str, float] = {}
_lock = threading.Lock()
CACHE_TTL = 6 * 3600
OUTAGE_BACKOFF = 600


class RealDataError(Exception):
    pass


def _cached(key: str, fn):
    now = time.time()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < CACHE_TTL:
            return hit[1]
    value = fn()
    with _lock:
        _cache[key] = (now, value)
    return value


def _is_down(provider: str) -> bool:
    return _down_until.get(provider, 0) > time.time()


def _mark_down(provider: str) -> None:
    _down_until[provider] = time.time() + OUTAGE_BACKOFF


def _get_json(url: str, params: dict, timeout: float = 8.0) -> dict:
    try:
        r = httpx.get(url, params=params, timeout=httpx.Timeout(timeout, connect=4.0),
                      headers={"User-Agent": USER_AGENT})
        r.raise_for_status()
        return r.json()
    except (httpx.HTTPError, ValueError) as e:
        raise RealDataError(f"{url.split('/')[2]}: {e.__class__.__name__}") from e


# ---------------------------------------------------------------- geocoding --
def geocode(city: str) -> dict:
    """Return {name, country, lat, lon}. Prefers Indian, populous matches (the app's audience)."""
    name = GEOCODE_ALIASES.get(city.strip().lower(), city.strip())

    def fetch():
        data = _get_json("https://geocoding-api.open-meteo.com/v1/search",
                         {"name": name, "count": 10, "language": "en", "format": "json"})
        results = [r for r in data.get("results") or [] if r.get("feature_code", "").startswith("PPL")]
        if not results:
            raise RealDataError(f"city '{city}' not found")
        results.sort(key=lambda r: (r.get("country_code") == "IN", r.get("population") or 0), reverse=True)
        r = results[0]
        return {"name": r["name"], "country": r.get("country", ""), "lat": r["latitude"], "lon": r["longitude"]}
    return _cached(f"geo:{name.lower()}", fetch)


# ------------------------------------------------------------------ weather --
WMO = {
    0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "fog",
    51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
    65: "heavy rain", 71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
    81: "rain showers", 82: "violent rain showers", 95: "thunderstorm", 96: "thunderstorm with hail",
    99: "thunderstorm with hail",
}


def next_saturday(today: dt.date | None = None) -> dt.date:
    today = today or dt.date.today()
    return today + dt.timedelta(days=(5 - today.weekday()) % 7)


def saturday_weather(lat: float, lon: float) -> dict:
    sat = next_saturday()

    def fetch():
        data = _get_json("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto", "forecast_days": 8,
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
        })
        try:
            d = data["daily"]
            i = d["time"].index(sat.isoformat())
            code, rain = d["weather_code"][i], d["precipitation_probability_max"][i] or 0
            return {"date": sat.isoformat(), "summary": WMO.get(code, "mixed"),
                    "temp_min_c": round(d["temperature_2m_min"][i]), "temp_max_c": round(d["temperature_2m_max"][i]),
                    "rain_probability": rain, "outdoor_friendly": rain < 50 and code < 61}
        except (KeyError, ValueError, IndexError, TypeError) as e:
            raise RealDataError(f"unexpected forecast format: {e}") from e
    return _cached(f"wx:{lat:.2f},{lon:.2f}:{sat}", fetch)


# ------------------------------------------------------------ OSM: kinds ----
# kind -> list of (osm_key, osm_value)
KIND_TAGS = {
    "food": [("amenity", "restaurant"), ("amenity", "cafe")],
    "walks": [("leisure", "park"), ("leisure", "garden"), ("leisure", "nature_reserve")],
    "museums": [("tourism", "museum")],
    "art": [("tourism", "gallery"), ("tourism", "museum"), ("amenity", "arts_centre")],
    "music": [("amenity", "music_venue"), ("amenity", "arts_centre"), ("amenity", "nightclub")],
    "theatre": [("amenity", "theatre")],
    "books": [("shop", "books")],
    "culture": [("amenity", "arts_centre"), ("amenity", "theatre"), ("tourism", "museum")],
    "shopping": [("shop", "mall"), ("amenity", "marketplace")],
}
OSM_KINDS = set(KIND_TAGS)
OSM_COST = {"cafe": 300, "restaurant": 450, "park": 0, "garden": 0, "nature_reserve": 0, "museum": 100,
            "gallery": 50, "music_venue": 600, "nightclub": 1200, "arts_centre": 200, "theatre": 400,
            "books": 0, "mall": 0, "marketplace": 0}
GENERIC_NAME = re.compile(r"^(park|garden|cafe|cafeteria|canteen|restaurant|museum|theatre|books?|gallery|hotel)\s*\d*$", re.I)


def _norm(name, tags, plat, plon, lat, lon, provider, osm_id) -> dict:
    cat = tags.get("amenity") or tags.get("tourism") or tags.get("leisure") or \
        ("books" if tags.get("shop") == "books" else tags.get("shop") or "place")
    return {
        "osm_id": osm_id, "name": name, "lat": plat, "lon": plon, "category": cat,
        "area": tags.get("addr:suburb") or tags.get("district") or tags.get("addr:street") or tags.get("street") or "",
        "cuisine": tags.get("cuisine", "").replace(";", ", ").replace("_", " "),
        "diet_vegetarian": tags.get("diet:vegetarian", "only" if re.search(r"\b(pure )?veg(etarian)?\b", name, re.I) else ""),
        "diet_vegan": tags.get("diet:vegan", ""),
        "opening_hours": tags.get("opening_hours", ""),
        "est_cost": OSM_COST.get(cat, 300),
        "distance_km": round(haversine_km(lat, lon, plat, plon), 1),
        "provider": provider,
    }


def _overpass_all(lat: float, lon: float, radius_m: int) -> list[dict]:
    """One union query for every kind; cached per location."""
    pairs = sorted({p for tags in KIND_TAGS.values() for p in tags})
    sel = "".join(f'nwr["{k}"="{v}"]["name"](around:{radius_m},{lat},{lon});' for k, v in pairs)
    query = f"[out:json][timeout:8];({sel});out center tags 600;"

    def fetch():
        if _is_down("overpass"):
            raise RealDataError("Overpass recently unavailable (backing off)")
        deadline = time.time() + 9.0  # total budget across mirrors; Photon is the fallback
        for url in OVERPASS_URLS:
            remaining = deadline - time.time()
            if remaining < 1.5:
                break
            try:
                r = httpx.post(url, data={"data": query}, timeout=httpx.Timeout(remaining, connect=3.0),
                               headers={"User-Agent": USER_AGENT})
                if r.status_code == 200 and "json" in r.headers.get("content-type", ""):
                    return r.json().get("elements", [])
            except httpx.HTTPError:
                continue
        _mark_down("overpass")
        raise RealDataError("Overpass API overloaded")
    els = _cached(f"ovp:{lat:.3f},{lon:.3f}:{radius_m}", fetch)
    out = []
    for el in els:
        tags = el.get("tags", {})
        name = tags.get("name:en") or tags.get("name")
        plat = el.get("lat") or el.get("center", {}).get("lat")
        plon = el.get("lon") or el.get("center", {}).get("lon")
        if name and plat is not None:
            out.append(_norm(name, tags, plat, plon, lat, lon, "overpass", f"osm-{el['type']}-{el['id']}"))
    return out


def _photon(lat: float, lon: float, kind: str, radius_m: int) -> list[dict]:
    """Fallback: Photon search restricted to a bounding box around the city, one call per tag."""
    if _is_down("photon"):
        raise RealDataError("Photon recently unavailable (backing off)")
    d = radius_m / 111_000
    bbox = f"{lon - d},{lat - d},{lon + d},{lat + d}"
    out, errors = [], 0
    for key, value in KIND_TAGS.get(kind, [])[:2]:
        word = {"nature_reserve": "forest", "arts_centre": "arts", "music_venue": "music"}.get(value, value)
        try:
            data = _cached(f"pht:{bbox}:{key}:{value}", lambda: _get_json(
                PHOTON_URL, {"q": word, "bbox": bbox, "osm_tag": f"{key}:{value}", "limit": 15, "lang": "en"}))
        except RealDataError:
            errors += 1
            continue
        for f in data.get("features", []):
            p, (plon, plat) = f.get("properties", {}), f["geometry"]["coordinates"]
            tags = {p.get("osm_key", key): p.get("osm_value", value), "district": p.get("district", ""),
                    "street": p.get("street", "")}
            out.append(_norm(p.get("name", ""), tags, plat, plon, lat, lon, "photon",
                             f"osm-{p.get('osm_type', 'X').lower()}-{p.get('osm_id', 0)}"))
    if errors and not out:
        _mark_down("photon")
        raise RealDataError("Photon unavailable")
    return out


def osm_places(lat: float, lon: float, kind: str, radius_m: int = 5000, limit: int = 25) -> list[dict]:
    """Real OSM places of one kind near (lat, lon), nearest first. Raises RealDataError if all providers fail."""
    if kind not in KIND_TAGS:
        return []
    wanted = set(KIND_TAGS[kind])
    try:
        allp = _overpass_all(lat, lon, radius_m)
        items = [p for p in allp if any(p["category"] == v for _, v in wanted)]
    except RealDataError as first:
        try:
            items = _photon(lat, lon, kind, radius_m)
        except RealDataError as second:
            raise RealDataError(f"{first}; {second}") from second
    seen, out = set(), []
    for p in sorted(items, key=lambda p: p["distance_km"]):
        key = p["name"].lower()
        if not p["name"] or key in seen or GENERIC_NAME.match(p["name"].strip()):
            continue
        seen.add(key)
        out.append(p)
        if len(out) >= limit:
            break
    return out


def haversine_km(lat1, lon1, lat2, lon2) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
