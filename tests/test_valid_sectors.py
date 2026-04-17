"""Tests for load_valid_sectors."""

from pathlib import Path

import pytest

from tests.conftest import SECTORS
from sector_classifier.pipelines.pipeline_utils.valid_sectors import load_valid_sectors


class TestLoadValidSectors:
    def test_returns_a_list(self, sectors_yaml: str) -> None:
        result = load_valid_sectors(Path(sectors_yaml))
        assert isinstance(result, list)

    def test_list_is_sorted(self, sectors_yaml: str) -> None:
        result = load_valid_sectors(Path(sectors_yaml))
        assert result == sorted(result)

    def test_contains_all_sectors_from_yaml(self, sectors_yaml: str) -> None:
        result = load_valid_sectors(Path(sectors_yaml))
        assert set(result) == set(SECTORS)

    def test_no_duplicates(self, sectors_yaml: str) -> None:
        result = load_valid_sectors(Path(sectors_yaml))
        assert len(result) == len(set(result))

    def test_raises_on_missing_file(self, tmp_path) -> None:
        with pytest.raises(FileNotFoundError):
            load_valid_sectors(tmp_path / "nonexistent.yaml")
