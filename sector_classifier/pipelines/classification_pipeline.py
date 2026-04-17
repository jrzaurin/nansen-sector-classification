"""Sector classification pipeline — works for both online and offline use."""

import asyncio
import json
from pathlib import Path
from typing import Any, Coroutine, Sequence

from tqdm import tqdm

from sector_classifier.classifiers.openai_classifier import OpenAIClassifier
from sector_classifier.config import (
    BATCH_SIZE,
    DEFAULT_MODEL,
    DEFAULT_N_WORKERS,
    FEW_SHOT_EXAMPLES_PATH,
    SECTORS_YAML,
)
from sector_classifier.data_models import ClassificationResult
from sector_classifier.pipelines.pipeline_utils.valid_sectors import load_valid_sectors
from sector_classifier.prompts.classify import build_system_prompt, build_user_prompt


class ClassificationPipeline:
    """End-to-end sector classifier.

    Can be used both online (one-at-a-time) and offline (batch) without any
    difference in the underlying logic — only concurrency changes.

    Parameters
    ----------
    model:
        OpenAI model name (e.g. ``"gpt-4o-mini"``).
    api_key:
        OpenAI API key.  Falls back to the ``OPENAI_API_KEY`` environment
        variable when omitted.
    few_shot_examples:
        Pre-sampled training examples used as in-context demonstrations.
        Pass ``None`` to build a zero-shot prompt.
    yaml_path:
        Path to ``sectors.yaml``.  Defaults to the value in ``config``.
    n_workers:
        Maximum number of simultaneous OpenAI requests.
    batch_size:
        When set, descriptions are processed in sequential waves of this size.
        Each wave must complete fully before the next one starts.  ``None``
        (default) submits all tasks at once, relying solely on the ``n_workers``
        semaphore to bound concurrency.
    verbose:
        Show a tqdm progress bar during ``classify_batch``.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        few_shot_examples: list[dict] | None = None,
        yaml_path: str | Path | None = None,
        n_workers: int = DEFAULT_N_WORKERS,
        batch_size: int = BATCH_SIZE,
        verbose: bool = False,
    ) -> None:
        yaml_path = Path(yaml_path) if yaml_path else SECTORS_YAML
        valid_sectors = load_valid_sectors(yaml_path)

        if few_shot_examples is None and FEW_SHOT_EXAMPLES_PATH.exists():
            few_shot_examples = json.loads(FEW_SHOT_EXAMPLES_PATH.read_text())

        self._valid_sectors = valid_sectors
        self._system = build_system_prompt(yaml_path, valid_sectors, few_shot_examples)
        self._extractor = OpenAIClassifier(
            model=model, api_key=api_key, n_workers=n_workers
        )
        self._batch_size = batch_size
        self._verbose = verbose

    async def classify_one(self, description: str) -> ClassificationResult:
        """Classify a single token description."""
        user = build_user_prompt(description)
        result = await self._extractor.classify_one(
            system=self._system, user=user, model_cls=ClassificationResult
        )
        return self._validate_sectors(result)

    async def classify_batch(
        self,
        descriptions: Sequence[str],
    ) -> list[ClassificationResult]:
        """Classify a list of descriptions, returning results in input order.

        Concurrency is always bounded by ``n_workers``.  When ``batch_size`` is
        also set, tasks are submitted in waves of that size — the next wave only
        starts once the current one has fully completed.

        A tqdm progress bar is shown when ``verbose=True``.
        """
        tasks = [
            self._extractor.classify_one(
                system=self._system,
                user=build_user_prompt(d),
                model_cls=ClassificationResult,
            )
            for d in descriptions
        ]

        raw = await self._gather_batched(tasks)

        return [self._validate_sectors(r) for r in raw]

    def classify_one_sync(self, description: str) -> ClassificationResult:
        return asyncio.run(self.classify_one(description))

    def classify_batch_sync(
        self, descriptions: Sequence[str]
    ) -> list[ClassificationResult]:
        return asyncio.run(self.classify_batch(descriptions))

    async def _gather_batched(
        self, tasks: list[Coroutine[Any, Any, ClassificationResult]]
    ) -> list[ClassificationResult]:
        """Submit tasks in waves of ``batch_size``, tracking overall progress."""
        assert self._batch_size is not None
        chunks = [
            tasks[i : i + self._batch_size]
            for i in range(0, len(tasks), self._batch_size)
        ]
        results: list[ClassificationResult] = []

        with tqdm(
            total=len(tasks),
            desc="Classifying",
            unit="token",
            disable=not self._verbose,
        ) as pbar:
            for chunk in chunks:
                chunk_results = list(
                    await asyncio.gather(*[_track(t, pbar) for t in chunk])
                )
                results.extend(chunk_results)

        return results

    def _validate_sectors(self, result: ClassificationResult) -> ClassificationResult:
        """Drop any sector names not in the valid list (hallucinations)."""
        valid = set(self._valid_sectors)
        cleaned = [s for s in result.sectors if s in valid]
        return ClassificationResult(sectors=cleaned)


async def _track(
    coro: Coroutine[Any, Any, ClassificationResult], pbar: tqdm
) -> ClassificationResult:
    result = await coro
    pbar.update(1)
    return result
