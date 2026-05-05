"""Тесты ProfileHMMEngine."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from engines.profile_hmm import ProfileHMMEngine


@pytest.fixture()
def hmm_small() -> ProfileHMMEngine:
    return ProfileHMMEngine(num_match_states=8)


def test_invalid_num_states() -> None:
    with pytest.raises(ValueError):
        ProfileHMMEngine(num_match_states=0)


def test_train_requires_sequences(hmm_small: ProfileHMMEngine) -> None:
    with pytest.raises(ValueError):
        hmm_small.train([])


def test_train_and_align(hmm_small: ProfileHMMEngine) -> None:
    seqs = ["ACGTACGT", "ACGTACGG", "ACGTACGT"]
    info = hmm_small.train(seqs, max_iter=2)
    assert "log_likelihood" in info
    assert info["iterations"] >= 1
    hmm_small.consensus = seqs[0]
    r = hmm_small.align("ACGTACGT")
    assert r.aligned_query
    assert r.aligned_target
    assert isinstance(r.score, float)
    assert np.isfinite(r.score)
    assert r.state_path is not None
    assert len(r.state_path) > 0
    assert r.matrix is not None


def test_unsupported_symbol_in_align(hmm_small: ProfileHMMEngine) -> None:
    hmm_small.consensus = "ACGT"
    with pytest.raises(ValueError, match="Unsupported"):
        hmm_small.align("ACGN")


def test_save_load_pickle(tmp_path: Path, hmm_small: ProfileHMMEngine) -> None:
    hmm_small.train(["ACGT", "ACGG"], max_iter=1)
    pkl = tmp_path / "m.pkl"
    hmm_small.save_model(str(pkl))
    loaded = ProfileHMMEngine.load_model(str(pkl))
    assert loaded.num_match_states == hmm_small.num_match_states
    assert loaded.transition.shape == hmm_small.transition.shape
    loaded.consensus = "ACGT"
    r = loaded.align("ACGT")
    assert isinstance(r.score, float)


def test_save_load_json(tmp_path: Path, hmm_small: ProfileHMMEngine) -> None:
    hmm_small.train(["AAAA", "AAAT"], max_iter=1)
    jp = tmp_path / "m.json"
    hmm_small.save_model(str(jp))
    data = json.loads(jp.read_text(encoding="utf-8"))
    assert data["num_match_states"] == 8
    assert "transition" in data
    loaded = ProfileHMMEngine.load_model(str(jp))
    assert loaded.transition.shape == (loaded.n_states, loaded.n_states)


def test_export_heatmaps(tmp_path: Path, hmm_small: ProfileHMMEngine) -> None:
    hmm_small.train(["ACGT"], max_iter=1)
    paths = hmm_small.export_heatmaps(str(tmp_path), prefix="t")
    assert Path(paths["transition"]).exists()
    assert Path(paths["emission"]).exists()


def test_train_callback(hmm_small: ProfileHMMEngine) -> None:
    calls = []

    def cb(it: int, ll: float) -> None:
        calls.append((it, ll))

    hmm_small.train(["ACGT"], max_iter=2, on_iteration=cb)
    assert len(calls) >= 2
