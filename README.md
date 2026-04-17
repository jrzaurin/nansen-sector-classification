# Nansen Sector Classifier

LLM-powered multi-label crypto sector classifier.  Given a token description,
the model returns one or more sector labels from a fixed taxonomy defined in
`data/sectors.yaml` (e.g. `Memecoins`, `Yield Bearing`, `DeFi Lending (Money Markets)`).

It can be done in other, more standard ways, but given the time constraints and
the data size.

## Approach

I use an LLM (OpenAI `gpt-4o-mini` by default) as a few-shot classifier:

1. **Sector definitions** from `sectors.yaml` are embedded verbatim in the system prompt.
2. A small set of **labelled examples** (sampled uniformly across all sectors from the
   training split) are appended as in-context demonstrations.
3. The LLM returns a JSON object `{"sectors": [...]}` which is validated and filtered
   against the known sector list.

This means there is no training step — the "offline" pipeline is purely evaluation and
prompt construction.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  OFFLINE (one-shot container)                            │
│                                                          │
│  ground_truth.pq                                         │
│       │                                                  │
│       ├─ 90 % train ──► uniform 10 % sample             │
│       │                        │                         │
│       │                        ▼                         │
│       │               artifacts/few_shot_examples.json   │
│       │                        │                         │
│       ├─ 10 % test  ──► ClassificationPipeline          │
│       │                        │                         │
│       │                        ▼                         │
│       │               results/metrics.json               │
│       └───────────────results/records.json               │
└─────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────┐
│  ONLINE (API container)                                  │
│                                                          │
│  artifacts/few_shot_examples.json ◄── written by offline │
│                    │                                     │
│                    ▼                                     │
│  POST /classify  ──► OnlineProcess                       │
│  POST /classify/batch              │                     │
│                                    ▼                     │
│                         OpenAI chat completions          │
│                         (json_object mode, temp=0)       │
│                                    │                     │
│                                    ▼                     │
│                    {"sectors": ["Sector A", "Sector B"]} │
└─────────────────────────────────────────────────────────┘
```

## Quickstart (local)

### Install

```bash
pip install -e ".[dev]"
```

### Run the offline pipeline

```bash
export OPENAI_API_KEY=sk-...

python sector_classifier/pipelines/offline_process.py
```

Options:

```bash
python sector_classifier/pipelines/offline_process.py --help

# Examples
python sector_classifier/pipelines/offline_process.py --model gpt-4o --n-workers 10
```

### Start the API

```bash
export OPENAI_API_KEY=sk-...
uvicorn api:app --reload
```

```bash
# Single description
curl -X POST http://localhost:8000/classify \
     -H 'Content-Type: application/json' \
     -d '{"description": "A yield-bearing stablecoin on Ethereum."}'
# {"sectors":["Stablecoin","Yield Bearing"]}

# Batch
curl -X POST http://localhost:8000/classify/batch \
     -H 'Content-Type: application/json' \
     -d '{"descriptions": ["A DEX on Arbitrum.", "A dog-themed meme token."]}'

# Health check
curl http://localhost:8000/health
```

if the description has characters that need to be escaped, is better if it is
saved to a json file and then read from it. E.g.

```bash
cat > /tmp/req.json <<'EOF'                                                                                        ─╯
{
  "description": "Fantom Bomb (fBOMB) is a token that embodies the characteristics of a meme token, designed to appeal to a community that enjoys playful and humorous digital assets. The name \"Fantom Bomb\" and its ticker \"fBOMB\" suggest an explosive impact, aligning with the lighthearted nature often found in meme culture."
}
EOF
```

```bash
curl -X POST http://localhost:8000/classify \
     -H 'Content-Type: application/json' \
     -d '@/tmp/req.json'
```

### Run the tests

```bash
pytest -q
```

## Docker

### Build

```bash
docker compose build
```

### Step 1 — offline evaluation

```bash
export OPENAI_API_KEY=sk-...

docker compose run --rm offline
```

Writes `artifacts/few_shot_examples.json` to `artifacts_vol` (shared with the API
container) and evaluation results to `./results/` on the host.

### Step 2 — API

```bash
docker compose up api          # foreground
```

## Configuration

| Environment variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required** |
| `OPENAI_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `N_WORKERS` | `5` | Max concurrent requests to OpenAI |

## Using the pipeline in Python

```python
import asyncio
from sector_classifier.pipelines import OnlineProcess

process = OnlineProcess()   # reads OPENAI_API_KEY from env

# Single token
result = asyncio.run(process.classify_one("A liquid staking token on Ethereum."))
print(result.sectors)  # ['LSTs']

# Batch
results = asyncio.run(process.classify_batch([
    "A meme token inspired by Shiba Inu.",
    "A cross-chain bridge protocol.",
]))
```
