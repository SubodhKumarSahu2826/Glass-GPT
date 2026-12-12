"""Request and response shapes for the API (validated automatically by FastAPI)."""

from pydantic import BaseModel, ConfigDict, Field

from .config import MAX_NEW_TOKENS, MAX_PROMPT_CHARS, MAX_TOP_K


# ---------- requests ----------

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    max_new_tokens: int = Field(60, ge=1, le=MAX_NEW_TOKENS)
    temperature: float = Field(0.8, ge=0.0, le=2.0, description="0 = greedy")
    top_k: int | None = Field(50, ge=1, le=MAX_TOP_K, description="null = no top-k filter")
    top_p: float = Field(0.95, gt=0.0, le=1.0, description="nucleus sampling probability")
    repetition_penalty: float = Field(1.1, ge=1.0, le=2.0, description=">1 discourages loops")
    seed: int | None = Field(None, ge=0, le=2**32 - 1, description="fix for repeatable output")
    use_cache: bool = Field(True, description="enable KV cache for faster autoregressive decoding")


class ExplainRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=400)
    top_k: int = Field(10, ge=1, le=20)


class NextTokenRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=MAX_PROMPT_CHARS)
    k: int = Field(10, ge=1, le=50)


# ---------- responses ----------

class GenerateResponse(BaseModel):
    prompt: str
    completion: str
    new_tokens: int
    seconds: float
    tokens_per_second: float
    use_cache: bool = True


class Token(BaseModel):
    id: int
    text: str


class Candidate(BaseModel):
    id: int
    text: str
    probability: float


class NextTokenResponse(BaseModel):
    tokens: list[Token]            # how the prompt was split
    candidates: list[Candidate]    # most likely next tokens


class LayerStep(BaseModel):
    index: int                                 # 0..11
    attention: list[list[float]]               # (T, T) mean attention weights across heads
    attention_heads: list[list[list[float]]]   # (12, T, T) individual head weights
    hidden_norm: list[float]                   # size of each token's vector after this layer
    last_hidden: list[float]                   # last token's first numbers after this layer
    top: list[Candidate]                       # model's best guesses if it stopped here ("logit lens")


class ExplainResponse(BaseModel):
    """Every stage of one next-token prediction, for the Architecture page."""
    tokens: list[Token]                            # step 1: tokenization
    dims_shown: int                                # how many of the 768 numbers are included
    token_embedding: list[list[float]]             # step 2: (T, dims)
    position_embedding: list[list[float]]          # step 3: (T, dims)
    combined_embedding: list[list[float]]          # step 4: (T, dims)
    layers: list[LayerStep]                        # step 5: 12 transformer blocks
    final_hidden: list[float]                      # step 6: last token after final LayerNorm
    logit_range: list[float]                       # step 7: min / max raw score
    prediction: list[Candidate]                    # step 8: top next tokens


class ModelInfo(BaseModel):
    name: str
    parameters: int
    layers: int
    heads: int
    embedding_dim: int
    vocab_size: int
    context_length: int
    device: str
    load_seconds: float


class Health(BaseModel):
    model_config = ConfigDict(protected_namespaces=())   # allow a field named "model_..."

    status: str
    model_loaded: bool
