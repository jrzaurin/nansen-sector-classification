"""Tests for split_data."""

import pandas as pd
import pytest

from sector_classifier.pipelines.pipeline_utils.data_splitters import split_data


class TestSplitData:
    def test_sizes_respect_test_fraction(self, sample_df: pd.DataFrame) -> None:
        train_df, test_df = split_data(sample_df, test_size=0.2)
        assert len(test_df) == 2
        assert len(train_df) == 8
        assert len(train_df) + len(test_df) == len(sample_df)

    def test_default_test_size_is_10_percent(self, sample_df: pd.DataFrame) -> None:
        train_df, test_df = split_data(sample_df)
        assert len(test_df) == pytest.approx(len(sample_df) * 0.1, abs=1)

    def test_train_and_test_indices_are_disjoint(self, sample_df: pd.DataFrame) -> None:
        train_df, test_df = split_data(sample_df, test_size=0.3)
        assert set(train_df.index).isdisjoint(set(test_df.index))

    def test_same_seed_produces_same_split(self, sample_df: pd.DataFrame) -> None:
        _, test_a = split_data(sample_df, seed=0)
        _, test_b = split_data(sample_df, seed=0)
        assert list(test_a.index) == list(test_b.index)

    def test_different_seeds_produce_different_splits(
        self, sample_df: pd.DataFrame
    ) -> None:
        _, test_a = split_data(sample_df, seed=0)
        _, test_b = split_data(sample_df, seed=99)
        assert list(test_a.index) != list(test_b.index)

    def test_columns_are_preserved(self, sample_df: pd.DataFrame) -> None:
        train_df, test_df = split_data(sample_df)
        assert list(train_df.columns) == list(sample_df.columns)
        assert list(test_df.columns) == list(sample_df.columns)
