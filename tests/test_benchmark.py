"""Тесты BenchmarkRunner."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from benchmark import BenchmarkRunner
from engines.profile_hmm import ProfileHMMEngine
from engines.smith_waterman import SmithWatermanEngine


@pytest.fixture()
def runner() -> BenchmarkRunner:
    return BenchmarkRunner(
        sw_engine=SmithWatermanEngine(match_score=2, mismatch_penalty=-1, gap_open=3, gap_extend=1),
        hmm_engine=ProfileHMMEngine(num_match_states=6),
    )


def test_benchmark_run_small_dataframe(runner: BenchmarkRunner) -> None:
    df = runner.run(
        sequence_lengths=[10],
        mutation_rates=[0.0],
        n_sequences=2,
        hmm_train_iter=1,
        seed=99,
    )
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 4  # 2 sequences × 2 algorithms
    assert set(df["algorithm"].unique()) == {"Smith-Waterman", "Profile-HMM"}
    for col in ("time_ms", "accuracy", "sp", "q"):
        assert col in df.columns


def test_summarize(runner: BenchmarkRunner) -> None:
    df = runner.run(
        sequence_lengths=[8],
        mutation_rates=[0.1],
        n_sequences=1,
        hmm_train_iter=1,
        seed=1,
    )
    s = BenchmarkRunner.summarize(df)
    assert len(s) == 2
    assert "time_ms" in s.columns


def test_plot_results(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, runner: BenchmarkRunner) -> None:
    monkeypatch.chdir(tmp_path)
    df = runner.run(
        sequence_lengths=[10],
        mutation_rates=[0.0],
        n_sequences=1,
        hmm_train_iter=1,
        seed=2,
    )
    summary = BenchmarkRunner.summarize(df)
    paths = BenchmarkRunner.plot_results(summary, output_prefix="t")
    assert Path(paths["time_plot"]).exists()
    assert Path(paths["accuracy_plot"]).exists()
