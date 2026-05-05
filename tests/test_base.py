"""Тесты базовых типов."""

from __future__ import annotations

from engines.base import AlignmentResult


def test_alignment_result_metadata() -> None:
    r = AlignmentResult(
        score=1.0,
        aligned_query="A",
        aligned_target="A",
        metadata={"k": 1},
    )
    assert r.score == 1.0
    assert r.metadata["k"] == 1
