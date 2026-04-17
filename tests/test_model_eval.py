"""Tests for the evaluate function."""

import pytest

from tests.conftest import SECTORS
from sector_classifier.pipelines.pipeline_utils.model_eval import evaluate


class TestEvaluate:
    def test_perfect_predictions_return_f1_of_one(self, capsys) -> None:
        # Macro F1 is computed only over classes present in y_true.
        # Using a subset of SECTORS here is intentional — absent classes
        # must not drag the score below 1.0 when every prediction is correct.
        y = [["Memecoins"], ["NFTs"], ["GameFi"]]
        metrics = evaluate(y, y, SECTORS)
        assert metrics["macro_f1"] == pytest.approx(1.0)

    def test_f1_not_penalised_for_sectors_absent_from_test_set(self, capsys) -> None:
        # Only 3 of 5 sectors appear in y_true.  Perfect predictions must still
        # score 1.0 — not 0.6 (which would happen if absent classes scored 0).
        y = [["Memecoins"], ["NFTs"], ["GameFi"]]
        metrics = evaluate(y, y, SECTORS)
        assert metrics["macro_f1"] == pytest.approx(1.0)

    def test_all_wrong_predictions_return_f1_of_zero(self, capsys) -> None:
        y_true = [["Memecoins"], ["NFTs"]]
        y_pred = [["GameFi"], ["Stablecoin"]]
        metrics = evaluate(y_true, y_pred, SECTORS)
        assert metrics["macro_f1"] == pytest.approx(0.0)

    def test_returns_dict_with_expected_keys(self, capsys) -> None:
        y = [["Memecoins"]]
        metrics = evaluate(y, y, SECTORS)
        assert "macro_f1" in metrics
        assert "classification_report" in metrics

    def test_classification_report_contains_each_sector(self, capsys) -> None:
        y = [["Memecoins"], ["NFTs"], ["GameFi"]]
        metrics = evaluate(y, y, SECTORS)
        report = metrics["classification_report"]
        for sector in ["Memecoins", "NFTs", "GameFi"]:
            assert sector in report

    def test_classification_report_has_per_class_keys(self, capsys) -> None:
        y = [["Memecoins"]]
        metrics = evaluate(y, y, SECTORS)
        memecoins_row = metrics["classification_report"]["Memecoins"]
        assert set(memecoins_row.keys()) >= {
            "precision",
            "recall",
            "f1-score",
            "support",
        }

    def test_macro_f1_is_between_zero_and_one(self, capsys) -> None:
        y_true = [["Memecoins"], ["NFTs"], ["Memecoins", "GameFi"]]
        y_pred = [["Memecoins"], ["Stablecoin"], ["GameFi"]]
        metrics = evaluate(y_true, y_pred, SECTORS)
        assert 0.0 <= metrics["macro_f1"] <= 1.0

    def test_prints_macro_f1_to_stdout(self, capsys) -> None:
        y = [["Memecoins"]]
        evaluate(y, y, SECTORS)
        captured = capsys.readouterr()
        assert "Macro F1" in captured.out
