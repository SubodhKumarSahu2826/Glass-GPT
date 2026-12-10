"""Creates the FastAPI app: loads the model, adds the /api routes, serves the frontend."""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from . import config
from .model_service import service
from .routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Loading Glass-GPT model ...", flush=True)
    await run_in_threadpool(service.load)      # ~2-5 s on CPU (first run also downloads ~550 MB)
    print(f"Model ready on {service.device} in {service.load_seconds:.1f}s", flush=True)
    print(f"Open http://{config.HOST}:{config.PORT}", flush=True)
    yield


app = FastAPI(title="Glass-GPT API", version="2.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=config.CORS_ORIGIN_REGEX,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router)                     # /api/...  (must come before the "/" mount)

# Everything else (/, /css/style.css, /js/app.js, ...) is the frontend folder.
app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
