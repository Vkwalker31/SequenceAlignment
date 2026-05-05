"""Тесты синтетического генератора."""

from __future__ import annotations

import pytest

from utils import synthetic_data as sd


def test_generate_consensus_length() -> None:
    assert len(sd.generate_consensus(20, seed=1)) == 20


def test_mutate_zero_rate_returns_identity() -> None:
    ref = "ACGTACGT"
    p = sd.mutate_sequence(ref, mutation_rate=0.0, seed=42)
    assert p.consensus == ref
    assert p.mutated == ref


def test_mutate_invalid_rates() -> None:
    with pytest.raises(ValueError):
        sd.mutate_sequence("A", mutation_rate=-0.1)
    with pytest.raises(ValueError):
        sd.mutate_sequence("A", mutation_rate=0.5, indel_rate=1.1)


def test_aligned_lengths_equal() -> None:
    p = sd.mutate_sequence("ACGTACGTACGT", mutation_rate=0.4, indel_rate=0.5, seed=123)
    assert len(p.aligned_consensus) == len(p.aligned_mutated)


def test_generate_dataset_size() -> None:
    ds = sd.generate_dataset(15, n_sequences=5, mutation_rate=0.2, seed=7)
    assert len(ds) == 5
    assert all(len(x.consensus) == 15 for x in ds)

