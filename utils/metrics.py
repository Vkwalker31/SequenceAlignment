"""Alignment quality metrics for comparative evaluation."""

from __future__ import annotations

from itertools import zip_longest
from typing import List, Set, Tuple


def _alignment_pairs(aligned_a: str, aligned_b: str) -> List[Tuple[str, str]]:
    if len(aligned_a) != len(aligned_b):
        raise ValueError("Aligned strings must have equal length.")
    return list(zip(aligned_a, aligned_b))


def _residue_pair_set(aligned_a: str, aligned_b: str) -> Set[Tuple[int, int]]:
    """Return residue-residue correspondence as position index pairs.

    The tuple (i, j) means residue i in sequence A is aligned with residue j in
    sequence B in the provided gapped alignment.
    """
    if len(aligned_a) != len(aligned_b):
        raise ValueError("Aligned strings must have equal length.")

    pairs: Set[Tuple[int, int]] = set()
    idx_a = 0
    idx_b = 0
    for ca, cb in zip(aligned_a, aligned_b):
        a_is_gap = ca == "-"
        b_is_gap = cb == "-"
        if not a_is_gap and not b_is_gap:
            pairs.add((idx_a, idx_b))
        if not a_is_gap:
            idx_a += 1
        if not b_is_gap:
            idx_b += 1
    return pairs


def _q_columns(aligned_a: str, aligned_b: str) -> List[Tuple[str, str]]:
    cols = []
    for a, b in zip_longest(aligned_a, aligned_b, fillvalue="-"):
        cols.append((a, b))
    return cols


def alignment_accuracy(
    predicted_a: str,
    predicted_b: str,
    truth_a: str,
    truth_b: str,
) -> float:
    """Residue-pair accuracy against ground-truth pairwise alignment."""
    pred_pairs = _alignment_pairs(predicted_a, predicted_b)
    true_pairs = _alignment_pairs(truth_a, truth_b)
    n = min(len(pred_pairs), len(true_pairs))
    if n == 0:
        return 0.0
    correct = sum(1 for i in range(n) if pred_pairs[i] == true_pairs[i])
    return correct / n


def sp_score(predicted_a: str, predicted_b: str, truth_a: str, truth_b: str) -> float:
    """Strict Sum-of-Pairs score based on residue correspondence recovery.

    For the pairwise case, this is:
        |predicted residue-pair set ∩ true residue-pair set| / |true residue-pair set|
    """
    pred_pairs = _residue_pair_set(predicted_a, predicted_b)
    true_pairs = _residue_pair_set(truth_a, truth_b)
    if not true_pairs:
        return 0.0
    return len(pred_pairs.intersection(true_pairs)) / len(true_pairs)


def q_score(predicted_a: str, predicted_b: str, truth_a: str, truth_b: str) -> float:
    """Q-score: fraction of correctly reconstructed alignment columns."""
    pred_cols = _q_columns(predicted_a, predicted_b)
    true_cols = _q_columns(truth_a, truth_b)
    n = min(len(pred_cols), len(true_cols))
    if n == 0:
        return 0.0
    matches = sum(1 for i in range(n) if pred_cols[i] == true_cols[i])
    return matches / n
