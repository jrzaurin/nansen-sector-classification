# Nansen Sector Classifier

LLM-powered multi-label crypto sector classifier.  Given a token description,
the model returns one or more sector labels (e.g. `Memecoins`, `Yield Bearing`,
`DeFi Lending (Money Markets)`).

## Architecture

```
┌──────────────────────────────────────────────────────────┐
│  OFFLINE (one-shot)                                       │
│                                                           │
│  ground_truth.pq                                          │
│       │                                                   │
│       ├─ 90 % train ──► uniform 10 % sample              │
│       │                        │                          │
│       │                        ▼                          │
│       │               few_shot_examples.json              │
│       │                        │                          │
│       │                        ▼                          │
│       └─ 10 % test ──► ClassificationPipeline ──► macro F1
└──────────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────────┐
│  ONLINE (FastAPI)                                         │
│                                                           │
│  POST /classify                                           │
│  POST /classify/batch                                     │
│       │                                                   │
│       ▼                                                   │
│  ClassificationPipeline (async, bounded concurrency)      │
│       │                                                   │
│       ▼                                                   │
│  OpenAI chat completions (JSON mode)                      │
│       │                                                   │
│       ▼                                                   │
│  {"sectors": ["Sector A", "Sector B"]}                    │
└──────────────────────────────────────────────────────────┘
```

### Key design decisions

| Concern | Choice | Rationale |
|---------|--------|-----------|
| LLM | `gpt-4o-mini` (default) | Strong instruction-following, cheap, fast |
| Prompt | Few-shot in system prompt | 28 classes + definitions fit comfortably in 128 k context |
| Few-shot sampling | Uniform class coverage | Ensures rare classes are represented |
| Output format | `{"sectors": [...]}` JSON object | Deterministic parsing via `response_format=json_object` |
| Concurrency | `asyncio` + semaphore | Single pipeline, online and offline |
| Containerisation | Docker Compose (evaluate + api) | One command for each mode |

## Project layout

```
nansen-sector-classification/
├── data/
│   ├── ground_truth.pq       # labelled token descriptions
│   └── sectors.yaml          # sector definitions
├── sector_classifier/
│   ├── config.py             # paths + defaults
│   ├── data_models.py        # Pydantic models
│   ├── extractor.py          # async OpenAI extractor
│   ├── pipeline.py           # ClassificationPipeline + build_pipeline_from_data
│   └── prompts/
│       └── classify.py       # system / user prompt builders
├── scripts/
│   └── evaluate.py           # offline evaluation script
├── api.py                    # FastAPI app
├── pyproject.toml
├── Dockerfile
└── docker-compose.yml
```

## Quickstart

### 1. Install

```bash
pip install -e .
```

### 2. Run offline evaluation

```bash
export OPENAI_API_KEY=sk-...

python scripts/evaluate.py
# Options:
#   --model gpt-4o          use a different model
#   --n-workers 10          increase concurrency
#   --no-few-shot           zero-shot ablation
```

This prints a macro F1 score and a full classification report, and writes:
- `artifacts/few_shot_examples.json` — the sampled training examples
- `artifacts/test_predictions.json`  — per-token predictions vs. ground truth

### 3. Start the API

```bash
export OPENAI_API_KEY=sk-...
uvicorn api:app --reload
```

#### Single description

```bash
curl -X POST http://localhost:8000/classify \
     -H 'Content-Type: application/json' \
     -d '{"description": "A meme token on the Fantom network inspired by internet culture."}'
# {"sectors":["Memecoins"]}
```

#### Batch

```bash
curl -X POST http://localhost:8000/classify/batch \
     -H 'Content-Type: application/json' \
     -d '{"descriptions": ["A yield-bearing stablecoin …", "A DEX on Arbitrum …"]}'
```

### 4. Run with Docker Compose

```bash
export OPENAI_API_KEY=sk-...

# Offline evaluation
docker compose run --rm evaluate

# Online API
docker compose up api
```

## Using the pipeline in Python

```python
import asyncio
from sector_classifier import ClassificationPipeline

pipeline = ClassificationPipeline()   # reads OPENAI_API_KEY from env

# Single
result = asyncio.run(pipeline.classify_one("A liquid staking token on Ethereum."))
print(result.sectors)  # ['LSTs']

# Batch
results = asyncio.run(pipeline.classify_batch([
    "A meme token inspired by Shiba Inu.",
    "A cross-chain bridge protocol.",
]))
```

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required** |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `N_WORKERS` | `5` | Max concurrent requests |
