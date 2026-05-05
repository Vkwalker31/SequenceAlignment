"""Markdown report generation for benchmark outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd


def export_markdown_report(
    summary_df: pd.DataFrame,
    output_path: str = "report.md",
    plot_paths: Optional[Dict[str, str]] = None,
    title: str = "Отчёт: Смита–Ватермана vs профильная HMM",
) -> str:
    """Экспорт сводки бенчмарка в Markdown и LaTeX-таблицу."""
    out = Path(output_path)
    plot_paths = plot_paths or {}

    latex_table = summary_df.to_latex(index=False, float_format="%.4f")
    markdown_table = summary_df.to_markdown(index=False)

    lines = [
        f"# {title}",
        "",
        "## Обзор",
        "Сравнение локального выравнивания Смита–Ватермана и профильной скрытой марковской модели.",
        "Ключевые формулы:",
        "- Обновление ячейки SW: $$H_{i,j} = \\max(0, H_{i-1,j-1} + s(a_i,b_j), H_{i-1,j} - d, H_{i,j-1} - d)$$",
        "- Сложность декодирования Витерби: $$O(L \\cdot S^2)$$",
        "",
        "## Результаты (таблица Markdown)",
        markdown_table,
        "",
        "## Результаты (таблица LaTeX)",
        "```latex",
        latex_table.strip(),
        "```",
        "",
    ]

    if plot_paths:
        lines.append("## Графики")
        for name, path in plot_paths.items():
            lines.append(f"- **{name}**: `{path}`")
        lines.append("")

    lines.extend(
        [
            "## Пояснения к столбцам",
            "- `time_ms`: среднее время выполнения в миллисекундах.",
            "- `accuracy`: совпадение с эталонным выравниванием по колонкам.",
            "- `sp`: SP-балл (восстановление пар позиций резидов).",
            "- `q`: Q-балл (доля корректных колонок выравнивания).",
            "",
        ]
    )

    out.write_text("\n".join(lines), encoding="utf-8")
    return str(out)
