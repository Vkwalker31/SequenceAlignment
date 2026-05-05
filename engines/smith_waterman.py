"""Smith-Waterman local alignment engine (Gotoh affine gaps)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from engines.base import AlignmentEngine, AlignmentResult


@dataclass
class SmithWatermanEngine(AlignmentEngine):
    """Local alignment using the Smith-Waterman dynamic programming algorithm.

    Biological meaning of parameters:
        match_score: Reward for aligning identical residues.
        mismatch_penalty: Penalty for substituting one residue by another.
        gap_open: Gap opening penalty (indel start).
        gap_extend: Gap extension penalty (indel continuation).
    """

    match_score: int = 2
    mismatch_penalty: int = -1
    gap_open: int = 3
    gap_extend: int = 1

    def _score(self, a: str, b: str) -> int:
        return self.match_score if a == b else self.mismatch_penalty

    def _traceback_affine(
        self,
        H: np.ndarray,
        E: np.ndarray,
        F: np.ndarray,
        tb: np.ndarray,
        query: str,
        target: str,
        start: Tuple[int, int],
    ) -> Tuple[str, str]:
        i, j = start
        aligned_q: list[str] = []
        aligned_t: list[str] = []

        # tb codes: 0=stop, 1=diag (match/mismatch), 2=up (gap in target), 3=left (gap in query)
        while i > 0 and j > 0 and H[i, j] > 0:
            move = int(tb[i, j])
            if move == 1:
                aligned_q.append(query[i - 1])
                aligned_t.append(target[j - 1])
                i -= 1
                j -= 1
            elif move == 2:
                aligned_q.append(query[i - 1])
                aligned_t.append("-")
                i -= 1
            elif move == 3:
                aligned_q.append("-")
                aligned_t.append(target[j - 1])
                j -= 1
            else:
                break

            # Optional: if the chosen move originated from E/F, tb already encodes the direction.
            # We don't need to explicitly follow E/F matrices because tb is stored at H-level.

        return "".join(reversed(aligned_q)), "".join(reversed(aligned_t))

    def align(self, query: str, target: Optional[str] = None) -> AlignmentResult:
        if target is None:
            raise ValueError("Smith-Waterman requires both query and target sequences.")

        n = len(query)
        m = len(target)

        H = np.zeros((n + 1, m + 1), dtype=float)  # best local
        E = np.full((n + 1, m + 1), -np.inf, dtype=float)  # gap in target (up)
        F = np.full((n + 1, m + 1), -np.inf, dtype=float)  # gap in query (left)
        tb = np.zeros((n + 1, m + 1), dtype=np.int8)

        best_score = 0.0
        best_pos = (0, 0)

        go = float(self.gap_open)
        ge = float(self.gap_extend)

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                s = float(self._score(query[i - 1], target[j - 1]))

                # Affine gaps (Gotoh):
                E[i, j] = max(H[i - 1, j] - go, E[i - 1, j] - ge)
                F[i, j] = max(H[i, j - 1] - go, F[i, j - 1] - ge)

                diag = H[i - 1, j - 1] + s
                value = max(0.0, diag, E[i, j], F[i, j])
                H[i, j] = value

                if value == 0.0:
                    tb[i, j] = 0
                elif value == diag:
                    tb[i, j] = 1
                elif value == E[i, j]:
                    tb[i, j] = 2
                else:
                    tb[i, j] = 3

                if value > best_score:
                    best_score = value
                    best_pos = (i, j)

        aligned_query, aligned_target = self._traceback_affine(H, E, F, tb, query, target, best_pos)

        return AlignmentResult(
            score=float(best_score),
            aligned_query=aligned_query,
            aligned_target=aligned_target,
            matrix=H,
            metadata={
                "algorithm": "Smith-Waterman",
                "gap_model": "affine",
                "gap_open": self.gap_open,
                "gap_extend": self.gap_extend,
                "best_position": best_pos,
            },
        )


SmithWaterman = SmithWatermanEngine
