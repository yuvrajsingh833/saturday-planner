"""Gunicorn settings.

One worker process (sessions live in memory) with threads, so several people can
stream plans at once. gthread lets a long streaming response hold a thread
without blocking the others.
"""
import os

bind = f"0.0.0.0:{os.environ.get('PORT', '8000')}"
workers = 1
worker_class = "gthread"
threads = int(os.environ.get("GUNICORN_THREADS", "16"))
timeout = 180
graceful_timeout = 30
accesslog = "-"
