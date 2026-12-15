"""In-memory session store and a tiny per-IP rate limiter.

Fine for a demo on a single worker process (run gunicorn with 1 worker + threads).
For multiple workers you'd move both to Redis.
"""
from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field

from .tools import RunContext

SESSION_TTL = 30 * 60
MAX_SESSIONS = 500


@dataclass
class Session:
    id: str = field(default_factory=lambda: uuid.uuid4().hex)
    mode: str = "ai"                  # "ai" | "rules"
    provider: str | None = None       # "anthropic" | "gemini"
    model: str | None = None          # set if the provider fell back to another model
    original_input: object = None     # dict (form) or str (free text)
    original_text: str = ""
    messages: list = field(default_factory=list)
    ctx: RunContext = field(default_factory=RunContext)
    pending: dict | None = None       # waiting on a clarifying answer
    clarify_rounds: int = 0
    finalize_attempts: int = 0
    notes_seen: int = 0
    touched: float = field(default_factory=time.time)


_sessions: dict[str, Session] = {}
_lock = threading.Lock()


def new_session(mode: str, user_input, provider: str | None = None) -> Session:
    s = Session(mode=mode, provider=provider, original_input=user_input,
                original_text=user_input if isinstance(user_input, str) else "")
    with _lock:
        _gc()
        _sessions[s.id] = s
    return s


def get_session(sid: str) -> Session | None:
    with _lock:
        s = _sessions.get(sid)
        if s and time.time() - s.touched < SESSION_TTL:
            s.touched = time.time()
            return s
        return None


def _gc() -> None:
    now = time.time()
    for k in [k for k, v in _sessions.items() if now - v.touched > SESSION_TTL]:
        del _sessions[k]
    while len(_sessions) >= MAX_SESSIONS:
        del _sessions[min(_sessions, key=lambda k: _sessions[k].touched)]


class RateLimiter:
    def __init__(self, limit: int, window_s: int):
        self.limit, self.window = limit, window_s
        self.hits: dict[str, deque] = {}
        self.lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.time()
        with self.lock:
            q = self.hits.setdefault(key, deque())
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


ai_limiter = RateLimiter(limit=12, window_s=600)  # protects the API key on a public URL
