"""Тесты точки входа main.py (лёгкий бенчмарк)."""

from __future__ import annotations

from pathlib import Path

import pytest

from main import run_experiment


def test_run_experiment_writes_outputs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    run_experiment(
        sequence_lengths=[8],
        mutation_rates=[0.0],
        n_sequences=1,
        hmm_states=6,
        hmm_train_iter=1,
        output_prefix="test_out",
    )
    assert (tmp_path / "benchmark_summary.csv").exists()
    assert (tmp_path / "benchmark_raw.csv").exists()
    assert (tmp_path / "report.md").exists()
    assert (tmp_path / "test_out_time_vs_length.png").exists()
    assert (tmp_path / "test_out_accuracy_vs_mutation.png").exists()
