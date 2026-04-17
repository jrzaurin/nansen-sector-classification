"""Tests for ClassificationResult and API schema models."""

import numpy as np

from sector_classifier.data_models import (
    ClassifyRequest,
    ClassifyResponse,
    BatchClassifyRequest,
    ClassificationResult,
    BatchClassifyResponse,
)


class TestClassificationResultCoercion:
    def test_list_of_strings_passes_through(self) -> None:
        result = ClassificationResult(sectors=["Memecoins", "NFTs"])
        assert result.sectors == ["Memecoins", "NFTs"]

    def test_single_string_becomes_single_item_list(self) -> None:
        result = ClassificationResult(sectors="Memecoins")  # type: ignore[arg-type]
        assert result.sectors == ["Memecoins"]

    def test_none_becomes_empty_list(self) -> None:
        result = ClassificationResult(sectors=None)  # type: ignore[arg-type]
        assert result.sectors == []

    def test_strips_whitespace_from_each_sector(self) -> None:
        result = ClassificationResult(sectors=["  Memecoins ", " NFTs"])
        assert result.sectors == ["Memecoins", "NFTs"]

    def test_numpy_array_is_coerced(self) -> None:
        """Parquet deserialisation returns numpy arrays, not plain lists."""
        result = ClassificationResult(sectors=np.array(["Memecoins", "NFTs"]))
        assert result.sectors == ["Memecoins", "NFTs"]

    def test_empty_list_is_accepted(self) -> None:
        result = ClassificationResult(sectors=[])
        assert result.sectors == []


class TestApiSchemas:
    def test_classify_request_holds_description(self) -> None:
        req = ClassifyRequest(description="A meme token.")
        assert req.description == "A meme token."

    def test_classify_response_holds_sectors(self) -> None:
        resp = ClassifyResponse(sectors=["Memecoins"])
        assert resp.sectors == ["Memecoins"]

    def test_batch_classify_request_holds_multiple_descriptions(self) -> None:
        req = BatchClassifyRequest(descriptions=["desc A", "desc B"])
        assert len(req.descriptions) == 2

    def test_batch_classify_response_wraps_classify_responses(self) -> None:
        resp = BatchClassifyResponse(
            results=[
                ClassifyResponse(sectors=["Memecoins"]),
                ClassifyResponse(sectors=["NFTs", "GameFi"]),
            ]
        )
        assert len(resp.results) == 2
        assert resp.results[1].sectors == ["NFTs", "GameFi"]
