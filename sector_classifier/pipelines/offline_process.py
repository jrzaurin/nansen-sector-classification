"""Offline process: split → sample few-shots → save artifacts → classify → evaluate."""

import asyncio
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import typer

from sector_classifier.config import (
    ARTIFACTS_DIR,
    BATCH_SIZE,
    DEFAULT_MODEL,
    DEFAULT_N_WORKERS,
    FEW_SHOT_EXAMPLES_PATH,
    FEW_SHOT_FRACTION,
    GROUND_TRUTH_PQ,
    RESULTS_DIR,
    SECTORS_YAML,
    TEST_SIZE,
)
from sector_classifier.data_models import ClassificationResult
from sector_classifier.pipelines.classification_pipeline import ClassificationPipeline
from sector_classifier.pipelines.pipeline_utils.data_splitters import split_data
from sector_classifier.pipelines.pipeline_utils.model_eval import evaluate
from sector_classifier.pipelines.pipeline_utils.valid_sectors import load_valid_sectors


class OfflineProcess:
    """End-to-end offline pipeline.

    Orchestrates the full evaluation workflow:

    1. Load ground-truth data.
    2. Random train / test split.
    3. Sample few-shot examples from the training split with uniform sector
       coverage across all classes.
    4. Persist the few-shot examples to ``artifacts/`` so the online process
       can reuse them without touching the training data.
    5. Build a ``ClassificationPipeline`` with those examples in the system prompt.
    6. Classify the test split (batched, async).
    7. Print macro F1 + full classification report and save predictions to results

    Parameters
    ----------
    model:
        OpenAI model name.
    api_key:
        OpenAI API key; falls back to ``OPENAI_API_KEY`` env var.
    n_workers:
        Maximum concurrent LLM requests.
    batch_size:
        Batch size for LLM requests.
    ground_truth_path:
        Path to ``ground_truth.pq``.
    yaml_path:
        Path to ``sectors.yaml``.
    few_shot_fraction:
        Fraction of the training split to use as few-shot examples.
    test_size:
        Fraction of the full dataset held out for testing.
    seed:
        Random seed for reproducibility.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        n_workers: int = DEFAULT_N_WORKERS,
        batch_size: int = BATCH_SIZE,
        ground_truth_path: str | Path | None = None,
        yaml_path: str | Path | None = None,
        few_shot_fraction: float = FEW_SHOT_FRACTION,
        test_size: float = TEST_SIZE,
        seed: int = 42,
        verbose: bool = False,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._n_workers = n_workers
        self._batch_size = batch_size
        self._ground_truth_path = Path(ground_truth_path or GROUND_TRUTH_PQ)
        self._yaml_path = Path(yaml_path or SECTORS_YAML)
        self._test_size = test_size
        self._few_shot_fraction = few_shot_fraction
        self._seed = seed
        self._verbose = verbose

    async def run(
        self,
        save_predictions: bool = True,
    ) -> None:
        """Run the full offline pipeline.

        Parameters
        ----------
        save_predictions:
            Whether to write per-token true/predicted sectors to
            ``results/records.json``.  Metrics are always saved.
        """
        df = self._load_data()
        train_df, test_df = split_data(df, test_size=self._test_size, seed=self._seed)

        print(f"  Total samples : {len(df)}")
        print(f"  Train samples : {len(train_df)}")
        print(f"  Test samples  : {len(test_df)}")

        few_shot_examples = self._sample_few_shots(train_df)
        self._save_few_shots(few_shot_examples)
        print(
            f"\nRunning FEW-SHOT classification "
            f"({len(few_shot_examples)} examples in prompt) …"
        )

        pipeline = ClassificationPipeline(
            model=self._model,
            api_key=self._api_key,
            few_shot_examples=few_shot_examples,
            yaml_path=self._yaml_path,
            n_workers=self._n_workers,
            batch_size=self._batch_size,
            verbose=self._verbose,
        )

        descriptions = test_df["token_description"].tolist()
        y_true = [list(v) for v in test_df["sectors"]]

        print(f"Classifying {len(descriptions)} test tokens (model={self._model}) …")
        results: list[ClassificationResult] = await pipeline.classify_batch(
            descriptions
        )

        y_pred = [r.sectors for r in results]

        metrics = evaluate(
            y_true,
            y_pred,
            load_valid_sectors(self._yaml_path),
        )

        if save_predictions:
            self._save_predictions(test_df, results)
        self._save_metrics(metrics)

    def _load_data(self) -> pd.DataFrame:
        print(f"Loading data from {self._ground_truth_path} …")
        return pd.read_parquet(self._ground_truth_path)

    def _sample_few_shots(self, train_df: pd.DataFrame) -> list[dict]:
        """Sample ~``few_shot_fraction`` of training rows with uniform sector coverage.

        Strategy: round-robin over sectors, picking one uncovered example per
        sector until the budget is exhausted, then fill remaining slots randomly.
        """
        n_few_shot = int(len(train_df) * self._few_shot_fraction)

        sector_to_rows: dict[str, list[int]] = defaultdict[str, list[int]](list)
        for i, row in train_df.iterrows():
            for s in row["sectors"]:
                sector_to_rows[s].append(i)

        rng = random.Random(self._seed)
        sector_order = list[str](sector_to_rows.keys())
        rng.shuffle(sector_order)

        selected: set[int] = set[int]()
        for sector in sector_order:
            candidates = [i for i in sector_to_rows[sector] if i not in selected]
            if candidates:
                selected.add(rng.choice(candidates))
            if len(selected) >= n_few_shot:
                break

        remaining = [i for i in train_df.index if i not in selected]
        rng.shuffle(remaining)
        for i in remaining:
            if len(selected) >= n_few_shot:
                break
            selected.add(i)

        few_shot_rows = train_df.loc[sorted(selected)]
        return [
            {
                "description": row["token_description"],
                "sectors": list(row["sectors"]),
            }
            for _, row in few_shot_rows.iterrows()
        ]

    @staticmethod
    def _save_few_shots(few_shot_examples: list[dict[str, Any]]) -> None:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        FEW_SHOT_EXAMPLES_PATH.write_text(
            json.dumps(few_shot_examples, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(
            f"Saved {len(few_shot_examples)} few-shot examples "
            f"→ {FEW_SHOT_EXAMPLES_PATH}"
        )

    @staticmethod
    def _save_predictions(
        test_df: pd.DataFrame, results: list[ClassificationResult]
    ) -> None:
        out_path = RESULTS_DIR / "records.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        records = [
            {
                "token_id": int(row["token_id"]),
                "true_sectors": list(row["sectors"]),
                "pred_sectors": pred.sectors,
            }
            for (_, row), pred in zip(test_df.iterrows(), results)
        ]
        out_path.write_text(
            json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Predictions saved → {out_path}")

    @staticmethod
    def _save_metrics(metrics: dict) -> None:
        out_path = RESULTS_DIR / "metrics.json"
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Metrics saved     → {out_path}")


offline_process_app = typer.Typer(
    name="sector-classifier-offline-process", add_completion=False
)


@offline_process_app.command()
def run_offline_process(
    model: str = typer.Option(DEFAULT_MODEL, help="OpenAI model name."),
    api_key: Optional[str] = typer.Option(
        None,
        envvar="OPENAI_API_KEY",
        help="OpenAI API key (falls back to OPENAI_API_KEY env var).",
    ),
    n_workers: int = typer.Option(
        DEFAULT_N_WORKERS, help="Max concurrent LLM requests."
    ),
    batch_size: int = typer.Option(BATCH_SIZE, help="Batch size for LLM requests."),
    ground_truth_path: Optional[Path] = typer.Option(
        None, help="Path to ground_truth.pq (defaults to data/ground_truth.pq)."
    ),
    yaml_path: Optional[Path] = typer.Option(
        None, help="Path to sectors.yaml (defaults to data/sectors.yaml)."
    ),
    few_shot_fraction: float = typer.Option(
        FEW_SHOT_FRACTION,
        help="Fraction of the training split used as few-shot examples.",
    ),
    test_size: float = typer.Option(
        TEST_SIZE, help="Fraction of the full dataset held out for testing."
    ),
    seed: int = typer.Option(42, help="Random seed for the train/test split."),
    verbose: bool = typer.Option(False, help="Show verbose output."),
) -> None:
    if not api_key:
        typer.echo("Error: set OPENAI_API_KEY or pass --api-key", err=True)
        raise typer.Exit(code=1)

    offline_process = OfflineProcess(
        model=model,
        api_key=api_key,
        n_workers=n_workers,
        batch_size=batch_size,
        ground_truth_path=ground_truth_path,
        yaml_path=yaml_path,
        few_shot_fraction=few_shot_fraction,
        test_size=test_size,
        seed=seed,
        verbose=verbose,
    )
    asyncio.run(offline_process.run())


if __name__ == "__main__":
    offline_process_app()
