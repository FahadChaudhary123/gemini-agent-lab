"""
paths.py — where the app may write files.

On your computer: data/ next to the code. On Vercel the code folder is READ-ONLY and only
/tmp is writable (and it is wiped whenever the instance goes away), so anything written
there is a cache, never the only copy. Real state (logins, limits, chats, notes) goes to
the shared store instead: see store.py.
"""

import os
from pathlib import Path

ROOT = Path(__file__).parent
ON_VERCEL = bool(os.getenv("VERCEL"))          # Vercel sets VERCEL=1 in every function
DATA_DIR = Path(os.getenv("DATA_DIR") or ("/tmp/data" if ON_VERCEL else ROOT / "data"))
