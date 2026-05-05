"""Тесты ввода-вывода и ZIP."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

pytest.importorskip("Bio", reason="нужен пакет biopython из requirements.txt")

from utils.io_utils import create_result_bundle, read_fasta_sequences


def test_read_fasta_sequences(tmp_path: Path) -> None:
    p = tmp_path / "s.fasta"
    p.write_text(">a\nacgt\n>b\nGGCC\n", encoding="utf-8")
    seqs = read_fasta_sequences(str(p))
    assert seqs == ["ACGT", "GGCC"]


def test_create_result_bundle(tmp_path: Path) -> None:
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("one", encoding="utf-8")
    f2.write_text("two", encoding="utf-8")
    missing = tmp_path / "ghost.txt"
    zip_path = tmp_path / "out.zip"
    create_result_bundle([str(f1), str(f2), str(missing)], str(zip_path))
    assert zip_path.exists()
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
    assert names == {"a.txt", "b.txt"}
