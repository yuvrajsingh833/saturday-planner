"""Agent-loop tests against a mock Anthropic HTTP transport (no API key, no network to Anthropic).

The real SDK serializes our request and parses the canned responses, so this
checks request shape, tool dispatch, the clarify pause/resume, the finalize
validation gate, and fallback to the rule planner when the API fails.
Real-data calls are stubbed so the tests are fast and deterministic.
"""
import json
import os

import httpx2
import pytest

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
import django  # noqa: E402
import django.test  # noqa: E402

django.setup()

import anthropic  # noqa: E402

from planner import agent, realdata, views  # noqa: E402
from planner.sessions import new_session  # noqa: E402


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_net(*a, **k):
        raise realdata.RealDataError("offline in tests")
    monkeypatch.setattr(realdata, "osm_places", no_net)
    monkeypatch.setattr(realdata, "saturday_weather", lambda lat, lon: {
        "date": "2026-12-19", "summary": "clear sky", "temp_min_c": 17, "temp_max_c": 28,
        "rain_probability": 5, "outdoor_friendly": True})
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")


def msg(content, stop="tool_use"):
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 10}}


def tool(id_, name, inp):
    return {"type": "tool_use", "id": id_, "name": name, "input": inp}


SAMPLE = {"city": "Bangalore", "budget": 2000, "available_time": "4 hours",
          "mood": "tired but wants to do something fun", "interests": ["food", "music", "walks"],
          "constraints": ["vegetarian", "avoid crowded places"]}
PARSE = {"raw_text": json.dumps(SAMPLE), "city": "Bangalore", "budget_inr": 2000, "available_time": "4 hours",
         "start_time": "", "mood": SAMPLE["mood"], "interests": SAMPLE["interests"],
         "constraints": SAMPLE["constraints"], "group_size": 0}
GOOD_STOPS = [
    {"place_id": "blr-ime", "start_time": "15:00", "duration_min": 75, "what_to_do": "Listening booths",
     "why_it_fits": "Music, seated, quiet", "tip": "Start upstairs"},
    {"place_id": "blr-greentheory", "start_time": "16:45", "duration_min": 60, "what_to_do": "Pizza",
     "why_it_fits": "Pure veg, calm", "tip": "Garden seating"},
    {"place_id": "blr-cubbon", "start_time": "18:05", "duration_min": 0, "what_to_do": "", "why_it_fits": "", "tip": ""},
]
GOOD_STOPS[2].update(place_id="blr-ulsoor", duration_min=40, what_to_do="Sunset stroll",
                     why_it_fits="Short, flat, quiet walk", tip="Go before 7pm")
FINAL = {"title": "A slow, musical Saturday", "summary": "Three calm stops.", "stops": GOOD_STOPS,
         "trade_offs": ["IME is far south but worth it for music"], "backup_plan": "MAP museum if it rains",
         "assumptions": []}


def to_sse(m: dict) -> bytes:
    """Render a full message as the Anthropic streaming event sequence."""
    def ev(name, data):
        return f"event: {name}\ndata: {json.dumps(data)}\n\n"
    out = [ev("message_start", {"type": "message_start", "message": {**m, "content": [], "stop_reason": None}})]
    for i, b in enumerate(m["content"]):
        if b["type"] == "thinking":
            out.append(ev("content_block_start", {"type": "content_block_start", "index": i,
                                                  "content_block": {"type": "thinking", "thinking": "", "signature": ""}}))
            out.append(ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                  "delta": {"type": "thinking_delta", "thinking": b["thinking"]}}))
            out.append(ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                  "delta": {"type": "signature_delta", "signature": b["signature"]}}))
        elif b["type"] == "tool_use":
            out.append(ev("content_block_start", {"type": "content_block_start", "index": i,
                                                  "content_block": {**b, "input": {}}}))
            out.append(ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                  "delta": {"type": "input_json_delta", "partial_json": json.dumps(b["input"])}}))
        out.append(ev("content_block_stop", {"type": "content_block_stop", "index": i}))
    out.append(ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": m["stop_reason"], "stop_sequence": None},
                                    "usage": {"output_tokens": 10}}))
    out.append(ev("message_stop", {"type": "message_stop"}))
    return "".join(out).encode()


def scripted(responses, captured):
    it = iter(responses)

    def handler(request: httpx2.Request):
        captured.append(json.loads(request.content))
        nxt = next(it)
        if isinstance(nxt, int):
            return httpx2.Response(nxt, json={"type": "error", "error": {"type": "api_error", "message": "boom"}})
        return httpx2.Response(200, content=to_sse(nxt), headers={"content-type": "text/event-stream"})
    return handler


def install(monkeypatch, responses):
    captured = []
    client = anthropic.Anthropic(api_key="test", max_retries=0,
                                 http_client=httpx2.Client(transport=httpx2.MockTransport(scripted(responses, captured))))
    monkeypatch.setattr(agent, "_client", client)
    return captured


def run(gen):
    return list(gen)


def test_happy_path_with_validation_retry(monkeypatch):
    bad = dict(FINAL, stops=[dict(GOOD_STOPS[0], place_id="blr-made-up-cafe")])
    captured = install(monkeypatch, [
        msg([{"type": "thinking", "thinking": "User is tired; keep it calm.", "signature": "sig"},
             tool("t1", "parse_user_preferences", PARSE)]),
        msg([tool("t2", "get_weather", {"city": "Bangalore"}),
             tool("t3", "get_activity_options", {"city": "Bangalore", "interests": ["music", "walks"], "limit": 8}),
             tool("t4", "get_food_options", {"city": "Bangalore", "max_cost_per_person": 900,
                                              "dietary": "vegetarian", "limit": 6})]),
        msg([tool("t5", "finalize_plan", bad)]),  # invented place -> must be rejected
        msg([tool("t6", "finalize_plan", FINAL)]),
    ])
    s = new_session("ai", SAMPLE)
    events = run(agent.start(s, SAMPLE))

    req = captured[0]
    assert req["model"] == agent.MODEL
    assert req["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert req["fallbacks"] == "default"
    assert {t["name"] for t in req["tools"]} >= {"parse_user_preferences", "get_activity_options",
                                                  "get_food_options", "validate_plan", "finalize_plan"}
    assert all(t["strict"] for t in req["tools"])

    tools_run = [e["tool"] for e in events if e["type"] == "tool"]
    assert tools_run[:4] == ["parse_user_preferences", "get_weather", "get_activity_options", "get_food_options"]
    assert any(e["type"] == "thinking_delta" for e in events) and any(e["type"] == "thinking_end" for e in events)
    assert req["stream"] is True
    # the invented place was bounced back to the model as an error
    bounced = captured[3]["messages"][-1]["content"][0]
    assert bounced["is_error"] is True and "Unknown place_id" in bounced["content"]
    plan = next(e["plan"] for e in events if e["type"] == "plan")
    assert [st["name"] for st in plan["stops"]] == ["Indian Music Experience Museum", "Green Theory",
                                                     "Ulsoor Lake promenade"]
    assert plan["cost"]["within_budget"] and plan["mode"] == "ai"


def test_clarify_then_resume(monkeypatch):
    vague_parse = dict(PARSE, raw_text="plan my saturday", city="", budget_inr=0, available_time="", mood="",
                       interests=[], constraints=[])
    captured = install(monkeypatch, [
        msg([tool("c1", "parse_user_preferences", vague_parse)]),
        msg([tool("c2", "ask_clarifying_questions", {"questions": ["Which city?", "Budget and hours?"],
                                                     "reason": "too vague"})]),
        msg([tool("c3", "parse_user_preferences", PARSE)]),
        msg([tool("c4", "get_activity_options", {"city": "Bangalore", "interests": ["music"], "limit": 8}),
             tool("c5", "get_food_options", {"city": "Bangalore", "max_cost_per_person": 900,
                                              "dietary": "vegetarian", "limit": 6})]),
        msg([tool("c6", "finalize_plan", FINAL)]),
    ])
    s = new_session("ai", "plan my saturday")
    first = run(agent.start(s, "plan my saturday"))
    clarify = [e for e in first if e["type"] == "clarify"]
    assert clarify and clarify[0]["questions"] == ["Which city?", "Budget and hours?"]
    assert s.pending and not any(e["type"] == "plan" for e in first)

    second = run(agent.resume(s, "Bangalore, 2000, 4 hours, tired, veg, music"))
    answer_msg = captured[2]["messages"][-1]["content"]
    assert answer_msg[-1]["tool_use_id"] == "c2" and "Bangalore" in answer_msg[-1]["content"]
    assert any(e["type"] == "plan" for e in second)


def test_api_failure_falls_back_to_rules(monkeypatch):
    install(monkeypatch, [500])
    factory = django.test.RequestFactory()
    req = factory.post("/api/plan", json.dumps({"input": SAMPLE, "mode": "ai"}), content_type="application/json")
    resp = views.plan(req)
    body = b"".join(resp.streaming_content).decode()
    events = [json.loads(line[6:]) for line in body.split("\n\n") if line.startswith("data: ")]
    assert any(e["type"] == "warning" and "Falling back" in e["text"] for e in events)
    plan = next(e["plan"] for e in events if e["type"] == "plan")
    assert plan["mode"] == "rules" and plan["stops"]
    assert events[-1]["type"] == "done"


def test_bad_input_is_rejected():
    factory = django.test.RequestFactory()
    resp = views.plan(factory.post("/api/plan", json.dumps({"input": {"budget": "lots"}}),
                                   content_type="application/json"))
    assert resp.status_code == 400 and b"must be a number" in resp.content
