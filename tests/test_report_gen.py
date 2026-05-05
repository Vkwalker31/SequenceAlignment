"""Тесты генерации отчёта."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from utils.report_gen import export_markdown_report


def test_export_markdown_report_creates_file(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "algorithm": ["Smith-Waterman"],
            "sequence_length": [10],
            "mutation_rate": [0.1],
            "time_ms": [1.0],
            "peak_memory_kb": [2.0],
            "accuracy": [0.9],
            "sp": [0.8],
            "q": [0.85],
        }
    )
    out = tmp_path / "rep.md"
    path = export_markdown_report(df, output_path=str(out), plot_paths={"t": "x.png"})
    text = Path(path).read_text(encoding="utf-8")
    assert "#" in text
    assert "Обзор" in text
    assert "LaTeX" in text or "latex" in text.lower()
    assert "x.png" in text
