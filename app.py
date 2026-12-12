"""Hugging Face Spaces entrypoint using gradio.Server (FastAPI + ZeroGPU)."""

try:
    import spaces  # Must be imported before torch on ZeroGPU Spaces
except ImportError:
    spaces = None

import importlib.util
import os
import sys
import threading
from pathlib import Path

os.environ.setdefault("GLASS_HOST", "0.0.0.0")
os.environ.setdefault("GLASS_PORT", "7860")
os.environ.setdefault("GLASS_DEVICE", "cpu")
os.environ["GRADIO_SSR_MODE"] = "false"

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

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend_app import config
from backend_app.model_service import service
from backend_app.routes import router
from backend_app.schemas import GenerateRequest

if spaces is not None:
    import gradio as gr

    app = gr.Server(title="Glass-GPT")
else:
    app = FastAPI(title="Glass-GPT", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router)

if spaces is not None:

    @app.api(name="gpu_generate")
    @spaces.GPU
    def gpu_generate(prompt: str, max_new_tokens: int = 60, temperature: float = 0.8) -> str:
        if not service.loaded:
            return "Model is still loading, try again shortly."
        req = GenerateRequest(
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )
        return req.prompt + service.generate(req).completion

# Mount asset folders and explicit HTML routes (never catch-all "/", which blocks /gradio_api/*).
for folder in ("css", "js", "img"):
    app.mount(f"/{folder}", StaticFiles(directory=config.FRONTEND_DIR / folder), name=folder)

for route, filename in (
    ("/", "index.html"),
    ("/index.html", "index.html"),
    ("/architecture.html", "architecture.html"),
    ("/learn.html", "learn.html"),
):
    app.add_api_route(
        route,
        lambda f=filename: FileResponse(config.FRONTEND_DIR / f),
        methods=["GET"],
        include_in_schema=False,
    )

if __name__ == "__main__":
    threading.Thread(target=service.load, daemon=True).start()
    if spaces is not None:
        app.launch(ssr_mode=False)
    else:
        import uvicorn

        uvicorn.run(app, host=config.HOST, port=config.PORT)
