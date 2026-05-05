"""Общие фикстуры pytest."""

from __future__ import annotations

import sys
from pathlib import Path

# Без GUI-бэкенда Matplotlib (Tk) тесты проходят в CI и на Windows Store Python
import matplotlib

matplotlib.use("Agg")

# Корень проекта в sys.path при запуске pytest из любой директории
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
