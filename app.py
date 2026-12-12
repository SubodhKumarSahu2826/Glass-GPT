"""Hugging Face Spaces entrypoint serving Glass-GPT on 0.0.0.0:7860."""

import importlib.util
import os
import sys
from pathlib import Path

os.environ.setdefault("GLASS_HOST", "0.0.0.0")
os.environ.setdefault("GLASS_PORT", "7860")
os.environ.setdefault("GLASS_DEVICE", "cpu")

BACKEND = Path(__file__).resolve().parent / "backend"
sys.path.insert(0, str(BACKEND))

# Load backend/app as "backend_app" so root app.py never shadows the backend package.
spec = importlib.util.spec_from_file_location(
    "backend_app",
    BACKEND / "app" / "__init__.py",
    submodule_search_locations=[str(BACKEND / "app")],
)
backend_app = importlib.util.module_from_spec(spec)
sys.modules["backend_app"] = backend_app
spec.loader.exec_module(backend_app)

import uvicorn
from backend_app import config
from backend_app.main import app

if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT)
