"""Gemini adapter tests with a fake client that streams real google.genai response objects."""
import json

import django.test
import pytest
from google.genai import errors, types

from planner import agent_gemini, llm, realdata, views
from planner.sessions import new_session
from tests.test_agent_loop import FINAL, PARSE, SAMPLE


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def no_net(*a, **k):
        raise realdata.RealDataError("offline in tests")
    monkeypatch.setattr(realdata, "osm_places", no_net)
    monkeypatch.setattr(realdata, "saturday_weather", lambda lat, lon: {
        "date": "2026-12-19", "summary": "clear sky", "temp_min_c": 17, "temp_max_c": 28,
        "rain_probability": 5, "outdoor_friendly": True})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")


def chunk(*parts, finish=None):
    return types.GenerateContentResponse(candidates=[types.Candidate(
        content=types.Content(role="model", parts=list(parts)), finish_reason=finish)])


def call(name, args, id_=None):
    return types.Part(function_call=types.FunctionCall(name=name, args=args, id=id_))


def thought(text):
    return types.Part(text=text, thought=True)


class FakeModels:
    def __init__(self, turns):
        self.turns, self.requests = list(turns), []

    def generate_content_stream(self, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        nxt = self.turns.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return iter(nxt)


class FakeClient:
    def __init__(self, turns):
        self.models = FakeModels(turns)


def install(monkeypatch, turns):
    fake = FakeClient(turns)
    monkeypatch.setattr(agent_gemini, "_client", fake)
    return fake.models


def test_provider_selection(monkeypatch):
    assert llm.provider() == "gemini" and llm.describe()["label"] == "Gemini"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    assert llm.provider() == "anthropic"
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert llm.provider() == "gemini"


def test_config_declares_all_tools():
    names = {f.name for f in agent_gemini.CONFIG.tools[0].function_declarations}
    assert {"parse_user_preferences", "get_activity_options", "validate_plan", "finalize_plan"} <= names
    assert agent_gemini.CONFIG.automatic_function_calling.disable is True


def test_gemini_happy_path_streams_thoughts_and_bounces_invented_place(monkeypatch):
    bad = dict(FINAL, stops=[dict(FINAL["stops"][0], place_id="blr-imaginary")])
    models = install(monkeypatch, [
        [chunk(thought("Tired user, keep it calm. ")), chunk(thought("Check prefs first.")),
         chunk(call("parse_user_preferences", PARSE, "c1"))],
        [chunk(call("get_weather", {"city": "Bangalore"}),
               call("get_activity_options", {"city": "Bangalore", "interests": ["music", "walks"], "limit": 8.0}),
               call("get_food_options", {"city": "Bangalore", "max_cost_per_person": 900.0, "dietary": "vegetarian",
                                         "limit": 6.0}))],
        [chunk(call("finalize_plan", bad))],
        [chunk(call("finalize_plan", FINAL), finish="STOP")],
    ])
    s = new_session("ai", SAMPLE, "gemini")
    events = list(agent_gemini.start(s, SAMPLE))

    deltas = "".join(e["text"] for e in events if e["type"] == "thinking_delta")
    assert "Tired user" in deltas and any(e["type"] == "thinking_end" for e in events)
    assert [e["tool"] for e in events if e["type"] == "tool"][:4] == [
        "parse_user_preferences", "get_weather", "get_activity_options", "get_food_options"]
    # the invented place came back to Gemini as a function_response error
    bounced = models.requests[3]["contents"][-1].parts[0].function_response
    assert bounced.name == "finalize_plan" and "Unknown place_id" in json.dumps(bounced.response)
    # history keeps the model's own content (thought parts included) for thought signatures
    assert models.requests[1]["contents"][1].role == "model" and models.requests[1]["contents"][1].parts[0].thought
    plan = next(e["plan"] for e in events if e["type"] == "plan")
    assert plan["mode"] == "ai" and plan["model"].startswith("Gemini") and len(plan["stops"]) == 3


def test_gemini_clarify_resume_and_model_fallback(monkeypatch):
    not_found = errors.ClientError(404, {"error": {"code": 404, "message": "model not found", "status": "NOT_FOUND"}})
    vague = dict(PARSE, raw_text="plan my saturday", city="", budget_inr=0)
    models = install(monkeypatch, [
        not_found,
        [chunk(call("parse_user_preferences", vague))],
        [chunk(call("ask_clarifying_questions", {"questions": ["Which city?"], "reason": "vague"}))],
        [chunk(call("parse_user_preferences", PARSE))],
        [chunk(call("get_activity_options", {"city": "Bangalore", "interests": ["music"], "limit": 8}),
               call("get_food_options", {"city": "Bangalore", "max_cost_per_person": 900, "dietary": "vegetarian",
                                         "limit": 6}))],
        [chunk(call("finalize_plan", FINAL))],
    ])
    s = new_session("ai", "plan my saturday", "gemini")
    first = list(agent_gemini.start(s, "plan my saturday"))
    assert any(e["type"] == "warning" and "isn't available" in e["text"] for e in first)
    assert models.requests[1]["model"] == agent_gemini.FALLBACK_MODELS[0]
    assert [e for e in first if e["type"] == "clarify"][0]["questions"] == ["Which city?"]

    second = list(agent_gemini.resume(s, "Bangalore, ₹2000, 4 hours"))
    answer = models.requests[3]["contents"][-1].parts[-1].function_response
    assert answer.name == "ask_clarifying_questions" and "Bangalore" in answer.response["result"]
    assert any(e["type"] == "plan" for e in second)


def test_gemini_quota_error_falls_back_to_rules(monkeypatch):
    install(monkeypatch, [errors.ClientError(429, {"error": {"code": 429, "message": "quota",
                                                             "status": "RESOURCE_EXHAUSTED"}})])
    req = django.test.RequestFactory().post("/api/plan", json.dumps({"input": SAMPLE, "mode": "ai"}),
                                            content_type="application/json")
    events = [json.loads(line[6:]) for line in b"".join(views.plan(req).streaming_content).decode().split("\n\n")
              if line.startswith("data: ")]
    assert events[0]["mode"] == "ai"
    assert any(e["type"] == "warning" and "quota" in e["text"] for e in events)
    assert next(e["plan"] for e in events if e["type"] == "plan")["mode"] == "rules"


def _broken_stream(first_chunk, exc):
    def gen():
        yield first_chunk
        raise exc
    return gen()


def test_mid_stream_503_is_retried_and_timeouts_switch_model(monkeypatch):
    """Regressions from live testing: a 503 arriving mid-stream, and a network timeout from the
    SDK's own HTTP client (httpx2, not httpx), must not knock the run over to the rule planner."""
    monkeypatch.setattr(agent_gemini.time, "sleep", lambda s: None)
    busy = errors.ServerError(503, {"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})

    class ReadTimeout(Exception):  # stands in for httpx2.ReadTimeout
        pass

    models = install(monkeypatch, [
        _broken_stream(chunk(thought("Starting… ")), busy),        # 503 after a chunk arrived
        [chunk(call("parse_user_preferences", PARSE))],           # same-model retry succeeds
        ReadTimeout("The read operation timed out"),              # next turn: timeout
        [chunk(call("get_activity_options", {"city": "Bangalore", "interests": ["music"], "limit": 8}),
               call("get_food_options", {"city": "Bangalore", "max_cost_per_person": 900, "dietary": "vegetarian",
                                         "limit": 6}))],
        # stops arrives as a JSON string: normalized before the tools run
        [chunk(call("finalize_plan", dict(FINAL, stops=json.dumps(FINAL["stops"]))))],
    ])
    s = new_session("ai", SAMPLE, "gemini")
    events = list(agent_gemini.start(s, SAMPLE))
    warnings = [e["text"] for e in events if e["type"] == "warning"]
    assert any("busy (HTTP 503" in w and "Retrying in" in w for w in warnings)
    assert any("ReadTimeout" in w and "switching to" in w for w in warnings)
    assert models.requests[1]["model"] == agent_gemini.MODEL                 # retried on the same model
    assert models.requests[3]["model"] == agent_gemini.FALLBACK_MODELS[0]    # then stepped down
    plan = next(e["plan"] for e in events if e["type"] == "plan")
    assert plan["mode"] == "ai" and len(plan["stops"]) == 3


def test_unexpected_crash_on_ai_path_falls_back_to_rules(monkeypatch):
    def boom(session, user_input):
        raise RuntimeError("something nobody expected")
        yield  # pragma: no cover
    monkeypatch.setattr(llm, "start", boom)
    req = django.test.RequestFactory().post("/api/plan", json.dumps({"input": SAMPLE, "mode": "ai"}),
                                            content_type="application/json")
    events = [json.loads(line[6:]) for line in b"".join(views.plan(req).streaming_content).decode().split("\n\n")
              if line.startswith("data: ")]
    assert any(e["type"] == "warning" and "unexpected error" in e["text"] for e in events)
    assert next(e["plan"] for e in events if e["type"] == "plan")["mode"] == "rules"
    assert not any(e["type"] == "error" for e in events)
