# ☀️ Perfect Saturday Planner

**An AI agent that turns your city, budget, time and mood into a realistic Saturday plan, with real places, live weather, a budget check, and an explanation for every stop.**

It doesn't use one giant prompt. The agent calls **8 tools**, streams every step live, asks a question when your request is too vague, and can't finish until a validator approves the plan. If the AI is down, a rule-based planner using the same tools takes over, so you always get a plan.

| | |
|---|---|
| 🌐 **Live app** | `https://<your-app>.onrender.com` ← *add after deploying* |
| 🎬 **Demo video** | `<link>` ← *add after recording* |
| 🧰 **Stack** | Django 6 · Server-Sent Events · Gemini tool calling (or Claude) · Open-Meteo · OpenStreetMap · vanilla JS |

![Hero](docs/hero.png)

![A finished plan with the live progress bar, budget ring, timeline and "why it fits" notes](docs/screenshot.png)

---

## Contents

- [What it does](#what-it-does)
- [Quick start (2 minutes)](#quick-start-2-minutes)
- [How the agent works](#how-the-agent-works)
- [Using it](#using-it): web UI, input formats, HTTP API
- [Assignment checklist](#assignment-checklist)
- [Failure handling](#failure-handling)
- [Configuration](#configuration)
- [Deploy your own](#deploy-your-own)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Design decisions](#design-decisions)
- [Limitations and next steps](#limitations-and-next-steps)
- [How I used AI tools](#how-i-used-ai-tools)

---

## What it does

You say something like *"I'm in Bangalore with ₹2000 and 4 hours, tired but want to do something fun. Vegetarian, and I hate crowds."* You get back:

- 🗓 **A timeline** of real, named places, scheduled inside their **Saturday opening hours** and your time window.
- 🛺 **Travel between stops**: walk, auto/cab, or bus/metro on tight budgets, with minutes and ₹.
- 💰 **A cost estimate** against your budget (per person × group size, including getting there and home).
- 🌦 **Saturday's actual forecast**, and indoor stops are preferred when rain is likely.
- 💚 **"Why it fits"** for every stop, tied to *your* mood, interests and constraints.
- ⚖️ **Trade-offs** it made, and a ☔ **backup plan** if it rains or a place is packed.
- 🔍 **A live trace** of every tool call (input, output, timing) and the model's reasoning as it streams.

---

## Quick start (2 minutes)

You need **Python 3.12+**. An API key is optional: without one, the app runs the rule-based planner.

```bash
git clone https://github.com/<you>/saturday-planner.git
cd saturday-planner

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

export GEMINI_API_KEY="your-key"     # optional; free key at https://aistudio.google.com/apikey
python manage.py runserver
```

Open **http://localhost:8000** and click any example under the form.

> 💡 **Demo links:** `http://localhost:8000/?example=sample` runs an example as soon as the page loads.
> Other values: `vague`, `tight`, `live`, `date`.

---

## How the agent works

```mermaid
flowchart LR
    U[Browser<br/>form or free text] -- "POST /api/plan" --> V[Django view]
    V -- "text/event-stream<br/>live trace" --> U
    V --> A{AI key set<br/>and healthy?}
    A -- yes --> L[LLM tool-use loop<br/>Gemini or Claude]
    A -- "no / fails" --> R[Rule-based planner]
    L <--> T[(8 tools)]
    R <--> T
    T --> D1[Curated real places]
    T --> D2[OpenStreetMap<br/>Overpass → Photon]
    T --> D3[Open-Meteo forecast]
    T --> D4[Google Places<br/>optional]
```

A typical run, all of it streamed to the UI:

```mermaid
sequenceDiagram
    participant User
    participant Agent as LLM agent
    participant Tools
    User->>Agent: "Bangalore, ₹2000, 4 hours, tired, veg, no crowds"
    Agent->>Tools: parse_user_preferences
    Tools-->>Agent: budget ₹2000 · 15:00–19:00 · energy=low · missing=[]
    Agent->>Tools: get_weather · get_activity_options · get_food_options
    Tools-->>Agent: fog 17–29°C · ranked places with match_reasons
    Agent->>Tools: estimate_cost · validate_plan (draft)
    Tools-->>Agent: ✗ "not enough time to get from A to B"
    Agent->>Tools: validate_plan (fixed draft)
    Tools-->>Agent: ✓ valid
    Agent->>Tools: finalize_plan
    Note over Tools: re-validated on the server.<br/>Invented places are rejected.
    Tools-->>User: plan + why it fits + trade-offs + backup
```

### The tools

| Tool | What it does | Data |
|---|---|---|
| `parse_user_preferences` | Parses ₹ amounts ("2k", "Rs 1500"), durations ("half day", "2.5 hrs"), start times, mood → energy level, interest synonyms, dietary / crowd / alcohol / travel constraints. Reports missing fields. | Rules |
| `ask_clarifying_questions` | Pauses the run and asks 1–2 questions in the UI. The same session resumes with your answer. Asks at most once. | — |
| `get_weather` | Saturday's forecast: conditions, min/max °C, rain probability, outdoor-friendly or not. | Open-Meteo |
| `get_activity_options` | Ranked activities that are open on Saturday, with `match_reasons` (interest, energy, crowd, weather, budget). | Curated + OSM / Google |
| `get_food_options` | Ranked food stops filtered by diet and per-person budget. | Curated + OSM / Google |
| `estimate_cost` | Stop costs × group size, plus travel between stops and getting there and home. | Rules |
| `validate_plan` | Checks a draft. **Rejects:** places no tool returned, impossible travel gaps, closed venues, stops outside your window, non-veg food for vegetarians, more than 15% over budget. **Warns:** crowds, rain on outdoor stops, unverified hours. | Rules |
| `finalize_plan` | Submits the plan. The server re-runs validation and sends errors back to the agent (up to 3 attempts). | — |

The **tools do the deterministic work** (parsing, scoring, travel, cost, validation) in plain, tested Python. The **LLM makes the judgment calls**: which combination, what order, and how to explain it.

---

## Using it

### Web UI

| Feature | How |
|---|---|
| Guided form | City, budget slider, time presets, mood buttons, people counter, interest and constraint chips |
| "Just tell me" | Describe your day in plain English (up to 1,500 characters) |
| Planner toggle | **AI agent** (needs a key) or **Rule-based** (no AI, instant) |
| Examples | The assignment sample · a vague request · ₹150 for 9 hours · Mysuru (live map data) · Mumbai date night |
| Plan actions | Copy as text · Print (print-friendly layout) · Plan another |
| Extras | Light and dark mode follow your system · works on phones |

### Input formats

**Structured JSON**, the assignment's format:

```json
{
  "city": "Bangalore",
  "budget": 2000,
  "available_time": "4 hours",
  "mood": "tired but wants to do something fun",
  "interests": ["food", "music", "walks"],
  "constraints": ["vegetarian", "avoid crowded places"]
}
```

Optional fields: `start_time` (`"15:00"`), `group_size` (number), `notes` (free text).

**Free text** works too:

> *"Date night in Mumbai this Saturday, 2 of us, around ₹4000, from 5pm for 5 hours. We like theatre and good food, and she's vegetarian. Nothing too loud."*

### HTTP API

| Endpoint | Purpose |
|---|---|
| `GET /` | The web app |
| `GET /api/health` | `{"ok": true, "llm_enabled": true, "provider": "gemini", ...}` |
| `POST /api/plan` | Plans a day and streams events (`text/event-stream`) |

```bash
# Structured input
curl -N http://localhost:8000/api/plan -H "Content-Type: application/json" -d '{
  "mode": "ai",
  "input": {"city": "Bangalore", "budget": 2000, "available_time": "4 hours",
            "mood": "tired but wants to do something fun",
            "interests": ["food", "music", "walks"],
            "constraints": ["vegetarian", "avoid crowded places"]}
}'

# Free text
curl -N http://localhost:8000/api/plan -H "Content-Type: application/json" \
  -d '{"mode": "ai", "text": "plan my saturday"}'

# Answer a clarifying question, using the session_id from the first event
curl -N http://localhost:8000/api/plan -H "Content-Type: application/json" \
  -d '{"session_id": "<id>", "answer": "Pune, around ₹1500, 4 hours in the evening"}'
```

`mode` is `"ai"` or `"rules"`. Each event is one line, `data: {json}`:

| `type` | Meaning |
|---|---|
| `session` | First event: `session_id` and the mode in use |
| `status` | What the agent is doing now |
| `tool` | A tool call: `tool`, `input`, `result`, `summary`, `ok`, `ms` |
| `thinking_delta` / `thinking_end` | The model's reasoning, streamed as it's written |
| `note` | Text the model wrote between tool calls |
| `warning` | Retries, fallbacks, rate limits |
| `clarify` | `questions`: the run is paused for your answer |
| `plan` | The final plan: stops, cost, weather, trade-offs, backup, checks, assumptions |
| `error` | Something went wrong (shown in the UI) |
| `done` | Total time in ms |

Bad input returns **400**, and an expired session returns **410**, each with a readable `{"error": "..."}`.

---

## Assignment checklist

| Requirement | Where |
|---|---|
| Hosted web app with a public URL | Django on Render ([Deploy](#deploy-your-own)) |
| Input as JSON or free text | Both: [Input formats](#input-formats) |
| Understands preferences | `parse_user_preferences` in [planner/prefs.py](planner/prefs.py) |
| At least 3 tools, not one giant prompt | 8 tools in [planner/agent_common.py](planner/agent_common.py) and [planner/tools.py](planner/tools.py) |
| Realistic, specific plan | Real named places, Saturday hours, travel time and cost, per-person × group pricing |
| Explains why each part fits | `why_it_fits` on every stop, built on the tools' `match_reasons` |
| Handles failure | 12 cases: [Failure handling](#failure-handling) |
| Shows a simple trace | Live trace panel; every step expands to show its raw input and output |

**Bonus**

| Bonus | How |
|---|---|
| Real data | Curated real places (Bangalore, Mumbai, Delhi, Hyderabad) plus **live OpenStreetMap for any city**, **real weather** from Open-Meteo, and optional Google Places (ratings, review counts, price levels, real hours) |
| Streaming "thinking" trace | Server-Sent Events: reasoning streams as it's written, and tool calls appear as they run |
| Fallback plan | Rule-based planner if the AI fails; an honest generic plan, clearly labelled, if nothing matches |
| Clarifying questions | Pauses mid-run, asks in the UI, resumes the same session |
| Trade-offs | A required field in every plan, plus "what I skipped and why" |
| Avoids unrealistic suggestions | The validator gate: no invented places, closed venues, impossible travel or blown budgets |

---

## Failure handling

| What goes wrong | What happens |
|---|---|
| Vague request, or no city | The agent asks 1–2 clarifying questions, then resumes |
| No API key | Rule-based planner, with a note in the trace |
| AI overloaded (HTTP 5xx) or timing out | Retries after 2 s and 5 s, switches to a backup model, then falls back to the rule-based planner. 45 s limit per call, 120 s per run. |
| Model not available to the key (404) | Switches to the next model straight away |
| Rate limit / quota, invalid key, refusal, agent stuck | A visible warning, then the rule-based planner |
| Any unexpected error on the AI path | Rule-based planner. The user still gets a plan, never a blank screen. |
| Model sends tool arguments in the wrong shape | Arguments are normalized before the tool runs |
| Invalid plan (invented place, closed venue, travel gap, over budget) | Errors go back to the agent to fix, up to 3 attempts |
| OpenStreetMap Overpass overloaded | Falls back to Photon. The outage is remembered for 10 minutes, so later requests don't wait. |
| Weather service down | Plans without it and includes an indoor backup |
| Nothing matches (unknown city, diet and budget too tight) | An honest generic plan, clearly labelled |
| Abuse of the public URL | Per-IP limit of 12 AI runs per 10 minutes, then rule-based mode |

---

## Configuration

All settings are environment variables. None are required to run locally.

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | — | Turns on the AI agent with Gemini (`GOOGLE_API_KEY` also works) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Main Gemini model; `gemini-3.5-flash` is the backup |
| `ANTHROPIC_API_KEY` | — | Use Claude as the agent instead |
| `PLANNER_MODEL` / `PLANNER_EFFORT` | `claude-opus-5-5` / `medium` | Claude model and reasoning effort |
| `LLM_PROVIDER` | auto | `gemini` or `anthropic` when both keys are set |
| `GOOGLE_PLACES_API_KEY` | — | Optional richer live data. Enable "Places API (New)". |
| `DJANGO_SECRET_KEY` | dev value | **Set in production** (Render generates one) |
| `ALLOWED_HOSTS` | `*` | Comma-separated hostnames |
| `DJANGO_DEBUG` | `0` | `1` for debug pages |

With no AI key the app still works fully, in rule-based mode.

---

## Deploy your own

### Render (free tier, recommended)

1. Push this folder to its **own** GitHub repository, so the files are at the repo root.
2. On [render.com](https://render.com), go to **New → Blueprint** and select the repo. [`render.yaml`](render.yaml) configures everything.
3. When asked for secrets, paste your **`GEMINI_API_KEY`** and leave the others empty.
4. Click **Apply**. The build takes about 2–3 minutes.
5. Check `https://<your-app>.onrender.com/api/health` shows `"llm_enabled": true`.

> The free tier sleeps after 15 minutes idle, so the first visit afterwards takes 30–60 s. Open the site a minute before a demo.

### Docker (any host: Railway, Fly.io, Cloud Run, a VPS)

```bash
docker build -t saturday-planner .
docker run -p 8000:8000 -e GEMINI_API_KEY="your-key" -e DJANGO_SECRET_KEY="change-me" saturday-planner
```

On Railway, the included `Procfile` works too.

> Streaming needs a server that doesn't buffer responses. gunicorn runs one `gthread` worker with 16 threads, and the API sends `X-Accel-Buffering: no` for reverse proxies.

---

## Tests

```bash
pytest -q        # 29 tests, all offline, about 1 second, no API calls
```

- **Tools:** preference parsing, scoring, cost, travel, validator rules, Google Places normalization and fallback.
- **Claude loop:** the real Anthropic SDK against a mocked streaming HTTP transport.
- **Gemini loop:** a fake client that streams real `google.genai` response objects. Covers tool dispatch, an invented place being rejected, clarify → resume, model fallback, a mid-stream 503 retry, network timeouts, malformed tool arguments, quota errors, and an unexpected crash that still produces a plan. Several of these came from live testing against the real API.

---

## Project structure

```
saturday-planner/
├── config/                    Django settings, URLs, WSGI
├── planner/
│   ├── views.py               Page, health check, streaming /api/plan, input validation
│   ├── llm.py                 Picks the AI provider from the configured keys
│   ├── agent_common.py        Shared: system prompt, tool specs, tool execution, finalize gate
│   ├── agent_gemini.py        Gemini adapter: streaming, retries, model fallback
│   ├── agent.py               Claude adapter: streaming thinking, refusal fallback
│   ├── rule_agent.py          Rule-based planner (no-key mode and fallback)
│   ├── tools.py               The tools: options, scoring, travel, cost, validation
│   ├── prefs.py               Preference parsing
│   ├── realdata.py            Open-Meteo, OSM Overpass and Photon (cached, fail-soft)
│   ├── google_places.py       Optional Google Places provider
│   ├── data/places.py         Curated real places for 4 cities
│   ├── sessions.py            In-memory sessions (for clarify → resume) and rate limit
│   └── templates/planner/index.html   The whole UI (HTML, CSS, JS)
├── tests/                     Offline test suite
├── demo/                      Scripts that record a narrated demo video
├── docs/                      README images
├── render.yaml · Dockerfile · Procfile · gunicorn.conf.py
└── requirements.txt · requirements-dev.txt
```

---

## Design decisions

- **I own the agent loop instead of using a framework.** Three features need it: streaming every step to the UI, pausing mid-run for a clarifying question, and gating the final answer behind my own validator.
- **"Only places from tools."** The run keeps a registry of every place a tool returned. Any other place fails validation, so the agent can't invent a café.
- **One loop, two providers.** The prompt, tools, validation and trace are shared. Gemini and Claude each have a thin adapter for their own API, and the provider follows whichever key is set.
- **The same tools in both modes.** The rule-based planner makes the app work with no key, acts as the automatic fallback, and shows by comparison what the LLM adds.
- **No database.** Sessions only need to last through one clarifying question, so they're kept in memory with a time limit. One worker with threads keeps that consistent. Redis would be the next step to scale out.
- **Defensive by default.** Every external call has a timeout and a fallback, and tool inputs from the model are normalized and validated before use.

---

## Limitations and next steps

- Curated prices, crowd levels and hours are hand estimates. Live OpenStreetMap places have estimated prices and unknown crowd levels, and the UI labels them. Google Places fills most of that in.
- Travel time uses straight-line distance and a city-traffic model, not live routing. Next step: a routing API.
- Sessions live in memory: fine on one instance, Redis for more.
- Next ideas: booking links, saving and sharing plans, multi-day trips, and learning from feedback on past plans.

---

## How I used AI tools

<!-- ✏️ Rewrite this in your own words before submitting. -->
I used Claude Code as a pair programmer. I made the product and architecture decisions: a tool-based agent instead of one prompt, a validator gate, a rule-based fallback, and Django with streaming. Claude Code helped scaffold the modules, the curated dataset, the UI and the tests. Testing against live APIs caught real bugs, which I then fixed: "Bangalore" geocoding to a town in Pakistan, overloaded map servers, a budget field that rejected ₹150, and Gemini overload errors that needed retries and fallbacks.
