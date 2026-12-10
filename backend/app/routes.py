"""HTTP endpoints. All live under /api; the frontend calls them with fetch()."""

import asyncio
import json
import threading

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from .model_service import service
from .schemas import (
    ExplainRequest,
    ExplainResponse,
    GenerateRequest,
    GenerateResponse,
    Health,
    ModelInfo,
    NextTokenRequest,
    NextTokenResponse,
)

router = APIRouter(prefix="/api")


def _require_model() -> None:
    if not service.loaded:
        raise HTTPException(status_code=503, detail="Model is still loading, try again shortly.")


@router.get("/health", response_model=Health)
def health() -> Health:
    return Health(status="ok", model_loaded=service.loaded)


@router.get("/model", response_model=ModelInfo)
def model_info() -> ModelInfo:
    _require_model()
    return service.info()


# Plain `def` endpoints run in FastAPI's thread pool, so slow model work
# does not block the server from answering other requests.
@router.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest) -> GenerateResponse:
    _require_model()
    return service.generate(req)


@router.post("/next-token", response_model=NextTokenResponse)
def next_token(req: NextTokenRequest) -> NextTokenResponse:
    _require_model()
    return service.next_token(req)


@router.post("/explain", response_model=ExplainResponse)
def explain(req: ExplainRequest) -> ExplainResponse:
    """Every step of predicting the next token: tokens, embeddings, 12 layers, probabilities."""
    _require_model()
    try:
        return service.explain(req)
    except ValueError as exc:                  # prompt too long for the view
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/generate/stream")
async def generate_stream(req: GenerateRequest) -> StreamingResponse:
    """Stream tokens as Server-Sent Events: lines of `data: {json}` separated by a blank line.

    Generation runs in a background thread and hands events over through a queue.
    If the browser disconnects (Stop button), `stop` is set and the thread ends early.
    """
    _require_model()
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()

    def put(item) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:          # server shutting down, event loop already closed
            pass

    def worker() -> None:
        try:
            for event in service.stream_events(req, stop):
                put(event)
        except Exception as exc:      # report model errors to the browser instead of hanging
            put({"type": "error", "message": str(exc)})
        finally:
            put(None)                 # end-of-stream marker

    async def events():
        threading.Thread(target=worker, daemon=True).start()
        try:
            while (event := await queue.get()) is not None:
                yield f"data: {json.dumps(event)}\n\n"
        finally:
            stop.set()

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
