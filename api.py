"""FastAPI service for the online sector classification pipeline.

Endpoints
---------
GET  /health
    Liveness check.

POST /classify
    Body: {"description": "<token description>"}
    Returns: {"sectors": ["Sector A", "Sector B"]}

POST /classify/batch
    Body: {"descriptions": ["desc1", "desc2", ...]}
    Returns: {"results": [{"sectors": [...]}, ...]}

Environment variables
---------------------
OPENAI_API_KEY   Required.
OPENAI_MODEL     Optional; defaults to gpt-4o-mini.
N_WORKERS        Optional; max concurrent OpenAI requests (default 5).
"""

import os

from fastapi import FastAPI, HTTPException

from sector_classifier.config import DEFAULT_MODEL, DEFAULT_N_WORKERS
from sector_classifier.data_models import (
    BatchClassifyRequest,
    BatchClassifyResponse,
    ClassifyRequest,
    ClassifyResponse,
)
from sector_classifier.pipelines import OnlineProcess

# ---------------------------------------------------------------------------
# App & process initialisation
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Nansen Sector Classifier",
    description=(
        "LLM-powered multi-label crypto sector classifier. "
        "Send a token description, receive one or more sector labels."
    ),
    version="0.1.0",
)

_process: OnlineProcess | None = None


def _get_process() -> OnlineProcess:
    global _process
    if _process is None:
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Pass it via docker-compose or export it before starting the server."
            )
        model = os.environ.get("OPENAI_MODEL", DEFAULT_MODEL)
        n_workers = int(os.environ.get("N_WORKERS", DEFAULT_N_WORKERS))
        # OnlineProcess reads artifacts/few_shot_examples.json automatically
        # if it exists (written by OfflineProcess / scripts/evaluate.py).
        _process = OnlineProcess(model=model, api_key=api_key, n_workers=n_workers)
    return _process


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/classify", response_model=ClassifyResponse)
async def classify(request: ClassifyRequest) -> ClassifyResponse:
    if not request.description.strip():
        raise HTTPException(status_code=400, detail="description must not be empty")
    try:
        result = await _get_process().classify_one(request.description)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return ClassifyResponse(sectors=result.sectors)


@app.post("/classify/batch", response_model=BatchClassifyResponse)
async def classify_batch(request: BatchClassifyRequest) -> BatchClassifyResponse:
    if not request.descriptions:
        raise HTTPException(
            status_code=400, detail="descriptions list must not be empty"
        )
    if any(not d.strip() for d in request.descriptions):
        raise HTTPException(
            status_code=400, detail="all descriptions must be non-empty strings"
        )
    try:
        results = await _get_process().classify_batch(request.descriptions)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return BatchClassifyResponse(
        results=[ClassifyResponse(sectors=r.sectors) for r in results]
    )
