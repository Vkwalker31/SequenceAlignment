"""Тесты метрик выравнивания."""

from __future__ import annotations

import pytest

from utils.metrics import alignment_accuracy, q_score, sp_score


def test_perfect_match_all_metrics_one() -> None:
    truth_a = truth_b = pred_a = pred_b = "ACGT"
    assert alignment_accuracy(pred_a, pred_b, truth_a, truth_b) == 1.0
    assert sp_score(pred_a, pred_b, truth_a, truth_b) == 1.0
    assert q_score(pred_a, pred_b, truth_a, truth_b) == 1.0


def test_with_gaps_equal_truth() -> None:
    t_a, t_b = "AC-GT", "AC-GT"
    assert alignment_accuracy(t_a, t_b, t_a, t_b) == 1.0


def test_mismatch_length_raises() -> None:
    with pytest.raises(ValueError):
        alignment_accuracy("A", "AB", "A", "A")


def test_sp_subset_precision() -> None:
    # Эталон: A с G; предсказание то же
    assert sp_score("AG", "AG", "AG", "AG") == 1.0


def test_q_score_partial() -> None:
    pred_a, pred_b = "AC", "AG"
    truth_a, truth_b = "AC", "AC"
    assert 0.0 <= q_score(pred_a, pred_b, truth_a, truth_b) <= 1.0
