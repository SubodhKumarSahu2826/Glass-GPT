"""Hugging Face Spaces entrypoint serving Glass-GPT on 0.0.0.0:7860."""

try:
    import spaces  # Must be imported before torch on ZeroGPU Spaces
except ImportError:
    spaces = None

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
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend_app import config
from backend_app.main import lifespan
from backend_app.model_service import service
from backend_app.routes import router
from backend_app.schemas import GenerateRequest

app = FastAPI(title="Glass-GPT", version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)
app.include_router(router)

if spaces is not None:
    import gradio as gr

    @spaces.GPU
    def _gradio_generate(prompt: str, max_new_tokens: int, temperature: float) -> str:
        if not service.loaded:
            return "Model is still loading, try again shortly."
        req = GenerateRequest(
            prompt=prompt,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
        )
        return req.prompt + service.generate(req).completion

    demo = gr.Interface(
        fn=_gradio_generate,
        inputs=[
            gr.Textbox(label="Prompt", value="The future of AI is"),
            gr.Slider(1, 200, value=60, step=1, label="Length"),
            gr.Slider(0, 2, value=0.8, step=0.05, label="Temperature"),
        ],
        outputs=gr.Textbox(label="Completion"),
        title="Glass-GPT (ZeroGPU)",
    )
    app = gr.mount_gradio_app(app, demo, path="/gradio")

app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")

if __name__ == "__main__":
    uvicorn.run(app, host=config.HOST, port=config.PORT)
