"""Integration tests for FastAPI endpoints and static frontend serving."""

import json
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.main import app
from app.model_service import service
from glass_gpt import GPT2Config, GlassGPT2


class _DummyTokenizer:
    eos_token_id = 60

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = [max(1, min(59, ord(c) % 50 + 1)) for c in text[:24]] or [1]
        return type("TokOut", (), {"input_ids": torch.tensor([ids])})()

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(65 + (i % 26)) for i in ids)


@pytest.fixture()
def client():
    prev_model, prev_tok, prev_sec = service.model, service.tokenizer, service.load_seconds
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=64, n_positions=32, n_embd=32, n_layer=2, n_head=4)
    service.model = GlassGPT2(cfg).to(service.device).eval()
    service.tokenizer = _DummyTokenizer()
    service.load_seconds = 0.01
    try:
        yield TestClient(app)
    finally:
        service.model, service.tokenizer, service.load_seconds = prev_model, prev_tok, prev_sec


def test_health_and_model_info(client: TestClient) -> None:
    assert client.get("/api/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/api/model").json()
    assert info["name"] == "Glass-GPT (GPT-2 Small)"
    assert info["layers"] == 2


def test_generate_and_stream(client: TestClient) -> None:
    req = {"prompt": "Hello", "max_new_tokens": 5, "temperature": 0, "top_p": 0.9, "repetition_penalty": 1.1}
    cached = client.post("/api/generate", json={**req, "use_cache": True}).json()
    uncached = client.post("/api/generate", json={**req, "use_cache": False}).json()
    assert cached["completion"] == uncached["completion"]

    with client.stream("POST", "/api/generate/stream", json=req) as resp:
        assert resp.status_code == 200
        events = [json.loads(line[6:]) for line in resp.iter_lines() if line.startswith("data: ")]
    tokens = [e for e in events if e["type"] == "token"]
    assert tokens and "prob" in tokens[0] and len(tokens[0]["alts"]) == 3
    assert events[-1]["type"] == "done"


def test_next_token_and_explain(client: TestClient) -> None:
    nt = client.post("/api/next-token", json={"prompt": "Hello", "k": 5}).json()
    assert len(nt["candidates"]) == 5

    exp = client.post("/api/explain", json={"prompt": "Hello", "top_k": 5}).json()
    assert len(exp["layers"]) == 2 and len(exp["layers"][0]["attention_heads"]) == 4

    bad = client.post("/api/generate", json={"prompt": ""})
    assert bad.status_code == 422


def test_static_frontend_routes(client: TestClient) -> None:
    for path in ["/", "/architecture.html", "/learn.html", "/css/style.css", "/img/logo.svg", "/img/favicon.svg"]:
        assert client.get(path).status_code == 200
