"""Проверка что веб-приложение импортируется (зависимости из requirements)."""

from __future__ import annotations

import pytest


def test_app_module_imports() -> None:
    pytest.importorskip("streamlit")
    pytest.importorskip("plotly")
    import app  # noqa: F401
