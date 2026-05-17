"""
app/main.py — FastAPI inference service for DistilBERT AG News classifier.

Endpoints:
    GET  /          — project info
    GET  /health    — liveness probe
    POST /predict   — single-text classification

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8080 --reload
"""

import os
import time
import logging
from pathlib import Path
from contextlib import asynccontextmanager
from typing import Dict

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch.nn.functional as F

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_DIR = os.getenv("MODEL_DIR", "best_model")   # override via env var
MODEL_NAME = "distilbert-ag-news"
MAX_LENGTH = 128

ID2LABEL = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}


# ── Global model state ─────────────────────────────────────────────────────────
class ModelState:
    tokenizer = None
    model = None
    device = None
    load_time_sec: float = 0.0


state = ModelState()


# ── Lifespan: load model once on startup ──────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    t0 = time.time()
    model_path = Path(MODEL_DIR)
    if not model_path.exists():
        raise RuntimeError(
            f"Model directory '{MODEL_DIR}' not found. "
            "Run train.py first, or set MODEL_DIR env var."
        )

    logger.info(f"Loading tokenizer from {model_path} …")
    state.tokenizer = AutoTokenizer.from_pretrained(str(model_path))

    logger.info(f"Loading model from {model_path} …")
    state.model = AutoModelForSequenceClassification.from_pretrained(str(model_path))

    # Force CPU — Cloud Run free tier has no GPU
    state.device = torch.device("cpu")
    state.model.to(state.device)
    state.model.eval()

    state.load_time_sec = round(time.time() - t0, 2)
    logger.info(f"Model loaded in {state.load_time_sec}s ✓")
    yield
    # shutdown: nothing to clean up for a stateless CPU model


# ── FastAPI app ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="AG News Text Classifier",
    description=(
        "REST API for 4-class news headline classification "
        "(World / Sports / Business / Sci/Tech) "
        "powered by fine-tuned DistilBERT."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Pydantic schemas ───────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2048, example="NASA launches new Mars rover.")

    @field_validator("text")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("text must not be empty or whitespace only")
        return v


class PredictResponse(BaseModel):
    label: str = Field(..., example="Sci/Tech")
    confidence: float = Field(..., ge=0.0, le=1.0, example=0.9732)
    all_scores: Dict[str, float] = Field(
        ...,
        example={"World": 0.01, "Sports": 0.003, "Business": 0.014, "Sci/Tech": 0.973},
    )
    inference_ms: float = Field(..., example=42.1)


class HealthResponse(BaseModel):
    status: str
    model: str
    device: str
    model_load_time_sec: float


class InfoResponse(BaseModel):
    name: str
    version: str
    description: str
    labels: list[str]
    endpoints: list[str]


# ── Inference helper ───────────────────────────────────────────────────────────
def run_inference(text: str) -> PredictResponse:
    t0 = time.perf_counter()

    inputs = state.tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
        padding=True,
    )
    inputs = {k: v.to(state.device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = state.model(**inputs).logits        # shape: (1, 4)

    probs = F.softmax(logits, dim=-1).squeeze(0)     # shape: (4,)
    pred_idx = int(probs.argmax())
    confidence = float(probs[pred_idx])

    all_scores = {ID2LABEL[i]: round(float(p), 6) for i, p in enumerate(probs)}
    inference_ms = round((time.perf_counter() - t0) * 1000, 2)

    return PredictResponse(
        label=ID2LABEL[pred_idx],
        confidence=round(confidence, 6),
        all_scores=all_scores,
        inference_ms=inference_ms,
    )


# ── Routes ─────────────────────────────────────────────────────────────────────
@app.get("/", response_model=InfoResponse, tags=["Info"])
def root():
    """Project metadata and available endpoints."""
    return InfoResponse(
        name="AG News Text Classifier",
        version="1.0.0",
        description="Fine-tuned DistilBERT for 4-class news categorisation.",
        labels=list(ID2LABEL.values()),
        endpoints=["GET /", "GET /health", "POST /predict"],
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    """Liveness / readiness probe for Cloud Run."""
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    return HealthResponse(
        status="ok",
        model=MODEL_NAME,
        device=str(state.device),
        model_load_time_sec=state.load_time_sec,
    )


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
def predict(request: PredictRequest):
    """
    Classify a news headline / article snippet.

    - **text**: the input string (3–2048 characters)

    Returns the predicted category label, confidence score, and full softmax distribution.
    """
    if state.model is None:
        raise HTTPException(status_code=503, detail="Model not ready")
    try:
        return run_inference(request.text)
    except Exception as exc:
        logger.error(f"Inference error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail="Inference failed. Check server logs.")
