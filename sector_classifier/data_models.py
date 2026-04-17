from typing import Any

from pydantic import BaseModel, field_validator


class FewShotExample(BaseModel):
    description: str
    sectors: list[str]


class ClassificationResult(BaseModel):
    sectors: list[str]

    @field_validator("sectors", mode="before")
    @classmethod
    def coerce_to_list(cls, v: Any) -> list[str]:
        if isinstance(v, str):
            return [v.strip()]
        if v is None:
            return []
        return [str(s).strip() for s in v]


# API schemas
class ClassifyRequest(BaseModel):
    description: str


class ClassifyResponse(BaseModel):
    sectors: list[str]


class BatchClassifyRequest(BaseModel):
    descriptions: list[str]


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]
