import asyncio
import json
import os
from typing import TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class OpenAIClassifier:

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        n_workers: int = 5,
        max_attempts: int = 3,
    ) -> None:
        self._model = model
        self._client = AsyncOpenAI(api_key=api_key or os.environ.get("OPENAI_API_KEY"))
        self._semaphore = asyncio.Semaphore(n_workers)
        self._max_attempts = max_attempts

    async def _complete_raw(self, *, system: str, user: str) -> str:
        resp = await self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        content = resp.choices[0].message.content
        if not content:
            raise RuntimeError("OpenAI returned empty content")
        return content

    async def classify_one(
        self,
        *,
        system: str,
        user: str,
        model_cls: type[T],
    ) -> T:
        async with self._semaphore:
            return await self._call_with_retry(
                system=system, user=user, model_cls=model_cls
            )

    async def classify_many(
        self,
        *,
        system: str,
        users: list[str],
        model_cls: type[T],
    ) -> list[T]:
        """Classify a list of inputs concurrently, respecting the semaphore."""
        tasks = [
            self.classify_one(system=system, user=u, model_cls=model_cls) for u in users
        ]
        return list(await asyncio.gather(*tasks))

    async def _call_with_retry(
        self,
        *,
        system: str,
        user: str,
        model_cls: type[T],
    ) -> T:
        suffix = ""
        last_err: Exception | None = None
        for _ in range(self._max_attempts):
            raw = await self._complete_raw(system=system, user=user + suffix)
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise TypeError("Expected a JSON object")
                return model_cls.model_validate(data)
            except (ValidationError, TypeError, ValueError, json.JSONDecodeError) as e:
                last_err = e
                suffix = (
                    "\n\nYour previous response was invalid. "
                    "Reply with ONE corrected JSON object only.\n"
                    f"Error: {e}\n"
                )
        assert last_err is not None
        raise last_err
