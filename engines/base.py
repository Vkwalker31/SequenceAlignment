"""Abstract interfaces and shared data structures for alignment engines."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class AlignmentResult:
    """Container for sequence alignment outputs.

    Attributes:
        score: Alignment score or log-probability score.
        aligned_query: Query sequence with gap characters ('-') inserted.
        aligned_target: Target/reference sequence with gap characters inserted.
        matrix: Optional scoring/probability matrix used by the algorithm.
        state_path: Optional decoded state path (used by HMM-based methods).
        metadata: Additional algorithm-specific outputs.
    """

    score: float
    aligned_query: str
    aligned_target: str
    matrix: Optional[Any] = None
    state_path: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class AlignmentEngine(ABC):
    """Abstract base class for sequence alignment algorithms."""

    @abstractmethod
    def align(self, query: str, target: Optional[str] = None) -> AlignmentResult:
        """Align sequence(s) and return a standardized result object."""
