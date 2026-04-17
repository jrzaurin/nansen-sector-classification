import json
from pathlib import Path
from typing import Sequence

from sector_classifier.config import (
    DEFAULT_MODEL,
    DEFAULT_N_WORKERS,
    FEW_SHOT_EXAMPLES_PATH,
    SECTORS_YAML,
)
from sector_classifier.data_models import ClassificationResult
from sector_classifier.pipelines.classification_pipeline import ClassificationPipeline


class OnlineProcess:
    """Online classification process — the backbone of the API.

    Reads the few-shot examples and valid-sector list produced by
    ``OfflineProcess`` from ``artifacts/``, then wraps a
    ``ClassificationPipeline`` for single and batch inference.

    There is no difference in the LLM call between classifying one token and
    classifying a thousand; the only distinction is concurrency.

    Parameters
    ----------
    model:
        OpenAI model name.
    api_key:
        OpenAI API key; falls back to ``OPENAI_API_KEY`` env var.
    n_workers:
        Maximum concurrent LLM requests.
    yaml_path:
        Path to ``sectors.yaml``.  Defaults to the value in ``config``.
    few_shot_path:
        Path to the few-shot JSON file written by ``OfflineProcess``.
        Defaults to ``artifacts/few_shot_examples.json``.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        n_workers: int = DEFAULT_N_WORKERS,
        yaml_path: str | Path | None = None,
        few_shot_path: str | Path | None = None,
    ) -> None:
        few_shot_path = Path(few_shot_path or FEW_SHOT_EXAMPLES_PATH)
        yaml_path = Path(yaml_path or SECTORS_YAML)

        few_shot_examples: list[dict] | None = None
        if few_shot_path.exists():
            few_shot_examples = json.loads(few_shot_path.read_text(encoding="utf-8"))
        else:
            print(
                f"[OnlineProcess] Warning: few-shot file not found at {few_shot_path}. "
                "Running zero-shot. Run OfflineProcess first to generate it."
            )

        self._pipeline = ClassificationPipeline(
            model=model,
            api_key=api_key,
            few_shot_examples=few_shot_examples,
            yaml_path=yaml_path,
            n_workers=n_workers,
        )

    async def classify_one(self, description: str) -> ClassificationResult:
        """Classify a single token description."""
        return await self._pipeline.classify_one(description)

    async def classify_batch(
        self, descriptions: Sequence[str]
    ) -> list[ClassificationResult]:
        """Classify a list of descriptions concurrently.

        Results are returned in the same order as the input.
        Progress bars are suppressed — no terminal in the API context.
        """
        return await self._pipeline.classify_batch(descriptions)


if __name__ == "__main__":
    import asyncio

    description = """Fantom Bomb (fBOMB) is a token that embodies the characteristics of a meme token, designed to appeal to a community that enjoys playful and humorous digital assets. The name "Fantom Bomb" and its ticker "fBOMB" suggest an explosive impact, aligning with the lighthearted nature often found in meme culture. The token operates on the Ethereum network and aims to create a fun and engaging community around it.

    The playful branding of fBOMB is intended to attract small investors who appreciate the speculative and entertaining aspects of cryptocurrency. The token has seen a modest level of activity, indicating some level of community engagement.

    For more information, you can visit the following references:
    - [Kavascan Token Tracker](https://kavascan.io/token/0x74ccbe53F77b08632ce0CB91D3A545bF6B8E0979?a=0x6e20aaC7E67cc9355EDE8bA6417Dc8FC61D47823)
    - [Moralismoney Token Metrics](https://moralismoney.com/chain/arbitrum/token/price/fantom-bomb)
    - [CoinMarketCap DEX Data](https://coinmarketcap.com/dexscan/fantom/0x5eb26b5206c2948e115ded46462d22bdf5d0547f/)
    - [Kava 10 BlockScout](https://explorer.kavalabs.io/token/0x74ccbe53f77b08632ce0cb91d3a545bf6b8e0979)
    """

    result = asyncio.run(OnlineProcess().classify_one(description))
    print(result)
