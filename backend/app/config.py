"""Server settings. Every value can be overridden with an environment variable."""

import os
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent       # .../Glass-GPT/backend
PROJECT_DIR = BACKEND_DIR.parent                            # .../Glass-GPT
FRONTEND_DIR = PROJECT_DIR / "frontend"                     # served at http://HOST:PORT/

HOST = os.environ.get("GLASS_HOST", "127.0.0.1")            # local only by default
PORT = int(os.environ.get("GLASS_PORT", "8000"))
MODEL_DIR = os.environ.get("GLASS_MODEL_DIR")               # None -> backend/models/gpt2-124m

# Request limits (protect the CPU from huge jobs)
MAX_PROMPT_CHARS = 4000
MAX_NEW_TOKENS = 300
MAX_TOP_K = 200
MAX_EXPLAIN_TOKENS = 64    # Architecture page: attention grids get unreadable beyond this

# Browsers may call the API from another local port (e.g. a Live Server preview).
CORS_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"
