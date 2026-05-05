"""Тесты SmithWatermanEngine."""

from __future__ import annotations

import numpy as np
import pytest

from engines.smith_waterman import SmithWatermanEngine


def test_identical_sequences_full_local_score() -> None:
    sw = SmithWatermanEngine(match_score=2, mismatch_penalty=-1, gap_open=3, gap_extend=1)
    s = "ACGT"
    r = sw.align(s, s)
    assert r.score == len(s) * 2
    assert r.aligned_query == s
    assert r.aligned_target == s
    assert r.matrix is not None
    assert r.matrix.shape == (len(s) + 1, len(s) + 1)


def test_simple_mismatch_and_gap() -> None:
    sw = SmithWatermanEngine(match_score=2, mismatch_penalty=-1, gap_open=2, gap_extend=1)
    r = sw.align("ACG", "ACG")
    assert r.score == 6
    r2 = sw.align("A", "G")
    assert r2.score == 0.0


def test_requires_target() -> None:
    sw = SmithWatermanEngine()
    with pytest.raises(ValueError, match="requires both"):
        sw.align("ACGT", None)


def test_traceback_respects_zero_reset() -> None:
    sw = SmithWatermanEngine(match_score=1, mismatch_penalty=-5, gap_open=10, gap_extend=5)
    r = sw.align("AAAA", "TTTT")
    assert r.score >= 0
    assert isinstance(r.metadata.get("best_position"), tuple)


def test_dp_matrix_finite() -> None:
    sw = SmithWatermanEngine()
    r = sw.align("ACGTACGT", "ACGTTTGT")
    assert np.all(np.isfinite(r.matrix))

