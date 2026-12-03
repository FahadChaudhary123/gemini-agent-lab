"""Vercel entry point: Vercel runs files in api/ as serverless functions and serves the
ASGI `app` found here. All URLs are routed to it by vercel.json. The real app is server.py."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # import modules from the repo root

from server import app  # noqa: E402,F401
