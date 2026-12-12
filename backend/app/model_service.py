"""Owns the loaded model + tokenizer and does all the ML work for the API routes.

The model is loaded once at server start. A lock makes requests take turns, because
generation keeps the CPU/GPU fully busy and uses a global random seed.
"""

import threading
import time
from collections.abc import Iterator

import torch
from transformers import GPT2TokenizerFast

from glass_gpt import GlassGPT2
from glass_gpt.download import get_model_dir
from glass_gpt.explain import explain

from . import config
from .schemas import (
    Candidate,
    ExplainRequest,
    ExplainResponse,
    GenerateRequest,
    GenerateResponse,
    LayerStep,
    ModelInfo,
    NextTokenRequest,
    NextTokenResponse,
    Token,
)


class ModelService:
    def __init__(self) -> None:
        self.model: GlassGPT2 | None = None
        self.tokenizer: GPT2TokenizerFast | None = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.load_seconds = 0.0
        self._lock = threading.Lock()

    # ---------- lifecycle ----------

    def load(self) -> None:
        start = time.perf_counter()
        model_dir = get_model_dir(config.MODEL_DIR)          # downloads on first run
        self.tokenizer = GPT2TokenizerFast.from_pretrained(model_dir)
        self.model = GlassGPT2.from_pretrained(model_dir, device=self.device)
        self.load_seconds = time.perf_counter() - start

    @property
    def loaded(self) -> bool:
        return self.model is not None

    # ---------- helpers ----------

    def _encode(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    @staticmethod
    def _seed(seed: int | None) -> None:
        if seed is None:
            torch.seed()             # fresh random state, so earlier seeds don't leak in
        else:
            torch.manual_seed(seed)

    # ---------- API operations ----------

    def info(self) -> ModelInfo:
        c = self.model.config
        return ModelInfo(
            name="Glass-GPT (GPT-2 Small)",
            parameters=self.model.num_parameters(),
            layers=c.n_layer,
            heads=c.n_head,
            embedding_dim=c.n_embd,
            vocab_size=c.vocab_size,
            context_length=c.n_positions,
            device=self.device,
            load_seconds=round(self.load_seconds, 2),
        )

    def stream_events(self, req: GenerateRequest, stop: threading.Event) -> Iterator[dict]:
        """Generate text, yielding {"type": "token"} events with confidence & alternatives."""
        with self._lock:
            self._seed(req.seed)
            ids = self._encode(req.prompt)
            new_ids: list[int] = []
            sent = ""
            start = time.perf_counter()
            decode = self.tokenizer.decode

            for next_id, prob, alts in self.model.generate_stream_detailed(
                ids,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
                repetition_penalty=req.repetition_penalty,
                eos_token_id=self.tokenizer.eos_token_id,
                use_cache=req.use_cache,
            ):
                tok_id = next_id.item()
                new_ids.append(tok_id)
                text = decode(new_ids, skip_special_tokens=True)
                if not text.endswith("\ufffd") and len(text) > len(sent):
                    yield {
                        "type": "token",
                        "text": text[len(sent):],
                        "id": tok_id,
                        "prob": round(prob, 4),
                        "alts": [
                            {"text": decode([aid]), "prob": round(aprob, 4)}
                            for aid, aprob in alts
                        ],
                    }
                    sent = text
                if stop.is_set():                 # browser pressed Stop / disconnected
                    break

            seconds = time.perf_counter() - start
            yield {
                "type": "done",
                "new_tokens": len(new_ids),
                "seconds": round(seconds, 2),
                "tokens_per_second": round(len(new_ids) / seconds, 2) if seconds else 0.0,
                "use_cache": req.use_cache,
            }

    def generate(self, req: GenerateRequest) -> GenerateResponse:
        completion = ""
        done: dict = {}
        for event in self.stream_events(req, threading.Event()):
            if event["type"] == "token":
                completion += event["text"]
            else:
                done = event
        return GenerateResponse(
            prompt=req.prompt,
            completion=completion,
            new_tokens=done["new_tokens"],
            seconds=done["seconds"],
            tokens_per_second=done["tokens_per_second"],
            use_cache=done.get("use_cache", req.use_cache),
        )

    def explain(self, req: ExplainRequest) -> ExplainResponse:
        """Record every stage of predicting the next token (for the Architecture page)."""
        with self._lock:
            ids = self._encode(req.prompt)
            if ids.shape[1] > config.MAX_EXPLAIN_TOKENS:
                raise ValueError(
                    f"Prompt is {ids.shape[1]} tokens; the Architecture view shows at most "
                    f"{config.MAX_EXPLAIN_TOKENS}. Use a shorter prompt."
                )
            record = explain(self.model, ids, top_k=req.top_k)

        decode = self.tokenizer.decode
        cand = lambda pairs: [Candidate(id=i, text=decode([i]), probability=round(p, 6)) for i, p in pairs]
        return ExplainResponse(
            tokens=[Token(id=i, text=decode([i])) for i in ids[0].tolist()],
            dims_shown=record["dims_shown"],
            token_embedding=record["token_embedding"],
            position_embedding=record["position_embedding"],
            combined_embedding=record["combined_embedding"],
            layers=[
                LayerStep(
                    index=l["index"],
                    attention=l["attention"],
                    attention_heads=l["attention_heads"],
                    hidden_norm=l["hidden_norm"],
                    last_hidden=l["last_hidden"],
                    top=cand(l["top"]),
                )
                for l in record["layers"]
            ],
            final_hidden=record["final_hidden"],
            logit_range=record["logit_range"],
            prediction=cand(record["prediction"]),
        )

    def next_token(self, req: NextTokenRequest) -> NextTokenResponse:
        with self._lock:
            ids = self._encode(req.prompt)
            probs, top_ids = self.model.next_token_probs(ids, k=req.k)
        decode = self.tokenizer.decode
        return NextTokenResponse(
            tokens=[Token(id=i, text=decode([i])) for i in ids[0].tolist()],
            candidates=[
                Candidate(id=i, text=decode([i]), probability=round(p, 6))
                for p, i in zip(probs.tolist(), top_ids.tolist())
            ],
        )


service = ModelService()     # the single shared instance used by the routes
