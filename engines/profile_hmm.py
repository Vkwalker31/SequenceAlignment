"""Profile-HMM engine with Baum-Welch training and Viterbi decoding.

This implementation uses a left-to-right (Bakis-style) profile model over the
DNA alphabet and exposes Match/Insertion/Deletion state naming for biological
interpretability.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
try:
    import seaborn as sns
except ImportError:  # pragma: no cover - optional styling
    sns = None

from engines.base import AlignmentEngine, AlignmentResult

DNA_ALPHABET = ("A", "C", "G", "T")
EPS = 1e-12


@dataclass
class ProfileHMMEngine(AlignmentEngine):
    """Profile HMM for approximate sequence-to-profile alignment.

    Biological meaning of parameters:
        num_match_states: Number of consensus Match states M_k in the profile.
        alphabet: Valid emitted residue symbols.
        pseudocount: Small prior count that keeps probabilities non-zero.
    """

    num_match_states: int
    alphabet: Tuple[str, ...] = DNA_ALPHABET
    pseudocount: float = 1e-3
    state_names: List[str] = field(default_factory=list)
    consensus: str = ""

    def __post_init__(self) -> None:
        if self.num_match_states <= 0:
            raise ValueError("num_match_states must be positive.")
        self.alphabet_to_idx = {c: i for i, c in enumerate(self.alphabet)}
        self._build_states()
        self._initialize_parameters()

    def _build_states(self) -> None:
        # Order: S, (M1,I1,D1), ..., (MK,IK,DK), E
        names = ["S"]
        for k in range(1, self.num_match_states + 1):
            names.extend([f"M{k}", f"I{k}", f"D{k}"])
        names.append("E")
        self.state_names = names
        self.start_idx = 0
        self.end_idx = len(names) - 1
        self.n_states = len(names)
        self.emitting_mask = np.array([not (n.startswith("D") or n in {"S", "E"}) for n in names], dtype=bool)

    def _initialize_parameters(self) -> None:
        self.transition = np.zeros((self.n_states, self.n_states), dtype=float)
        self.emission = np.full((self.n_states, len(self.alphabet)), self.pseudocount, dtype=float)

        # Left-to-right transition topology.
        self.transition[self.start_idx, 1] = 0.9  # S -> M1
        self.transition[self.start_idx, 2] = 0.1  # S -> I1

        for k in range(1, self.num_match_states + 1):
            m = self._state_idx("M", k)
            i = self._state_idx("I", k)
            d = self._state_idx("D", k)

            if k < self.num_match_states:
                m_next = self._state_idx("M", k + 1)
                i_next = self._state_idx("I", k + 1)
                d_next = self._state_idx("D", k + 1)
                self.transition[m, m_next] = 0.8
                self.transition[m, i] = 0.1
                self.transition[m, d_next] = 0.1

                self.transition[d, m_next] = 0.8
                self.transition[d, i] = 0.1
                self.transition[d, d_next] = 0.1
            else:
                self.transition[m, self.end_idx] = 0.9
                self.transition[m, i] = 0.1
                self.transition[d, self.end_idx] = 1.0

            # Insertion state can self-loop and continue profile.
            if k < self.num_match_states:
                m_next = self._state_idx("M", k + 1)
                self.transition[i, i] = 0.5
                self.transition[i, m_next] = 0.5
            else:
                self.transition[i, i] = 0.5
                self.transition[i, self.end_idx] = 0.5

        self._normalize_rows(self.transition)
        self._normalize_rows(self.emission)

    def _state_idx(self, kind: str, k: int) -> int:
        return 1 + (k - 1) * 3 + {"M": 0, "I": 1, "D": 2}[kind]

    @staticmethod
    def _normalize_rows(matrix: np.ndarray) -> None:
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0.0] = 1.0
        matrix /= row_sums

    def _sequence_to_obs(self, sequence: str) -> np.ndarray:
        obs = []
        for ch in sequence:
            if ch not in self.alphabet_to_idx:
                raise ValueError(f"Unsupported symbol '{ch}'. Allowed alphabet: {self.alphabet}")
            obs.append(self.alphabet_to_idx[ch])
        return np.array(obs, dtype=int)

    def _emit_prob(self, state: int, symbol_idx: int) -> float:
        if self.emitting_mask[state]:
            return max(self.emission[state, symbol_idx], EPS)
        return 1.0

    def _forward_scaled(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_len = len(obs)
        alpha = np.zeros((t_len + 1, self.n_states), dtype=float)
        c = np.ones(t_len + 1, dtype=float)
        alpha[0, self.start_idx] = 1.0

        for t in range(1, t_len + 1):
            sym = obs[t - 1]
            for j in range(self.n_states):
                emission = self._emit_prob(j, sym)
                alpha[t, j] = emission * np.dot(alpha[t - 1], self.transition[:, j])
            c[t] = max(alpha[t].sum(), EPS)
            alpha[t] /= c[t]
        return alpha, c

    def _backward_scaled(self, obs: np.ndarray, c: np.ndarray) -> np.ndarray:
        t_len = len(obs)
        beta = np.zeros((t_len + 1, self.n_states), dtype=float)
        beta[t_len, :] = 1.0

        for t in range(t_len - 1, -1, -1):
            sym_next = obs[t]
            for i in range(self.n_states):
                beta[t, i] = np.sum(
                    self.transition[i, :]
                    * np.array([self._emit_prob(j, sym_next) for j in range(self.n_states)])
                    * beta[t + 1, :]
                )
            beta[t] /= max(c[t + 1], EPS)
        return beta

    def train(
        self,
        sequences: List[str],
        max_iter: int = 25,
        tol: float = 1e-3,
        on_iteration=None,
    ) -> Dict[str, float]:
        """Train model probabilities by Baum-Welch (EM) on unaligned sequences."""
        if not sequences:
            raise ValueError("At least one sequence is required for training.")

        self.consensus = self._estimate_consensus(sequences)
        prev_log_likelihood = -np.inf
        final_iter = 0

        for iteration in range(max_iter):
            a_num = np.zeros_like(self.transition)
            a_den = np.zeros(self.n_states, dtype=float)
            b_num = np.full_like(self.emission, self.pseudocount)
            b_den = np.full(self.n_states, self.pseudocount * len(self.alphabet), dtype=float)
            total_log_likelihood = 0.0

            for sequence in sequences:
                obs = self._sequence_to_obs(sequence)
                alpha, c = self._forward_scaled(obs)
                beta = self._backward_scaled(obs, c)
                total_log_likelihood += float(np.sum(np.log(np.maximum(c[1:], EPS))))

                t_len = len(obs)
                gamma = alpha * beta
                gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), EPS)

                for t in range(t_len):
                    sym_next = obs[t]
                    emit = np.array([self._emit_prob(j, sym_next) for j in range(self.n_states)])
                    xi = (
                        alpha[t][:, None]
                        * self.transition
                        * emit[None, :]
                        * beta[t + 1][None, :]
                    )
                    xi /= np.maximum(xi.sum(), EPS)
                    a_num += xi
                    a_den += gamma[t]

                for t in range(1, t_len + 1):
                    sym = obs[t - 1]
                    for s in range(self.n_states):
                        if self.emitting_mask[s]:
                            b_num[s, sym] += gamma[t, s]
                            b_den[s] += gamma[t, s]

            self.transition = a_num / np.maximum(a_den[:, None], EPS)
            self._normalize_rows(self.transition)

            for s in range(self.n_states):
                if self.emitting_mask[s]:
                    self.emission[s, :] = b_num[s, :] / np.maximum(b_den[s], EPS)
            self._normalize_rows(self.emission)

            final_iter = iteration + 1
            if on_iteration is not None:
                on_iteration(final_iter, total_log_likelihood)

            if abs(total_log_likelihood - prev_log_likelihood) < tol:
                prev_log_likelihood = total_log_likelihood
                break
            prev_log_likelihood = total_log_likelihood

        return {"log_likelihood": float(prev_log_likelihood), "iterations": final_iter}

    def _estimate_consensus(self, sequences: List[str]) -> str:
        max_len = max(len(s) for s in sequences)
        padded = [s.ljust(max_len, "-") for s in sequences]
        consensus = []
        for i in range(max_len):
            col = [seq[i] for seq in padded if seq[i] != "-"]
            if not col:
                continue
            counts = {a: col.count(a) for a in self.alphabet}
            consensus.append(max(counts, key=counts.get))
        return "".join(consensus) or "A" * self.num_match_states

    def align(self, query: str, target: Optional[str] = None) -> AlignmentResult:
        """Decode the most probable state path with Viterbi and build an alignment."""
        obs = self._sequence_to_obs(query)
        t_len = len(obs)

        log_a = np.log(np.maximum(self.transition, EPS))
        log_b = np.log(np.maximum(self.emission, EPS))
        dp = np.full((t_len + 1, self.n_states), -np.inf, dtype=float)
        back = np.full((t_len + 1, self.n_states), -1, dtype=int)
        dp[0, self.start_idx] = 0.0

        for t in range(1, t_len + 1):
            sym = obs[t - 1]
            for j in range(self.n_states):
                emit = log_b[j, sym] if self.emitting_mask[j] else 0.0
                prev_scores = dp[t - 1, :] + log_a[:, j]
                best_prev = int(np.argmax(prev_scores))
                dp[t, j] = prev_scores[best_prev] + emit
                back[t, j] = best_prev

        end_scores = dp[t_len, :] + log_a[:, self.end_idx]
        last_state = int(np.argmax(end_scores))
        best_score = float(end_scores[last_state])

        path_idx = [last_state]
        for t in range(t_len, 0, -1):
            path_idx.append(back[t, path_idx[-1]])
        path_idx = list(reversed(path_idx))
        state_path = [self.state_names[idx] for idx in path_idx if idx >= 0]

        aligned_query, aligned_target = self._states_to_alignment(query, state_path)
        return AlignmentResult(
            score=best_score,
            aligned_query=aligned_query,
            aligned_target=aligned_target,
            matrix=dp,
            state_path=state_path,
            metadata={"algorithm": "Profile-HMM", "num_states": self.n_states},
        )

    def _states_to_alignment(self, query: str, state_path: List[str]) -> Tuple[str, str]:
        q_idx = 0
        t_idx = 0
        ref = self.consensus or ("A" * self.num_match_states)
        aligned_q = []
        aligned_t = []

        for state in state_path:
            if state.startswith("M"):
                ref_symbol = ref[t_idx] if t_idx < len(ref) else "-"
                aligned_t.append(ref_symbol)
                aligned_q.append(query[q_idx] if q_idx < len(query) else "-")
                q_idx += 1
                t_idx += 1
            elif state.startswith("I"):
                aligned_t.append("-")
                aligned_q.append(query[q_idx] if q_idx < len(query) else "-")
                q_idx += 1
            elif state.startswith("D"):
                ref_symbol = ref[t_idx] if t_idx < len(ref) else "-"
                aligned_t.append(ref_symbol)
                aligned_q.append("-")
                t_idx += 1

        while q_idx < len(query):
            aligned_q.append(query[q_idx])
            aligned_t.append("-")
            q_idx += 1

        return "".join(aligned_q), "".join(aligned_t)

    def save_model(self, path: str) -> None:
        """Persist the trained HMM parameters.

        Supports:
            - .pkl/.pickle: binary pickle snapshot
            - .json: human-readable JSON
        """
        target = Path(path)
        payload = {
            "num_match_states": self.num_match_states,
            "alphabet": list(self.alphabet),
            "pseudocount": self.pseudocount,
            "state_names": self.state_names,
            "consensus": self.consensus,
            "transition": self.transition.tolist(),
            "emission": self.emission.tolist(),
        }

        if target.suffix.lower() in {".pkl", ".pickle"}:
            with target.open("wb") as fp:
                pickle.dump(payload, fp)
        else:
            with target.open("w", encoding="utf-8") as fp:
                json.dump(payload, fp, indent=2)

    @classmethod
    def load_model(cls, path: str) -> "ProfileHMMEngine":
        """Load an HMM model saved with `save_model`."""
        source = Path(path)
        if source.suffix.lower() in {".pkl", ".pickle"}:
            with source.open("rb") as fp:
                payload = pickle.load(fp)
        else:
            with source.open("r", encoding="utf-8") as fp:
                payload = json.load(fp)

        engine = cls(
            num_match_states=int(payload["num_match_states"]),
            alphabet=tuple(payload["alphabet"]),
            pseudocount=float(payload["pseudocount"]),
        )
        engine.state_names = list(payload["state_names"])
        engine.consensus = str(payload.get("consensus", ""))
        engine.transition = np.array(payload["transition"], dtype=float)
        engine.emission = np.array(payload["emission"], dtype=float)
        engine.n_states = len(engine.state_names)
        engine.start_idx = 0
        engine.end_idx = engine.n_states - 1
        engine.emitting_mask = np.array(
            [not (n.startswith("D") or n in {"S", "E"}) for n in engine.state_names], dtype=bool
        )
        engine.alphabet_to_idx = {c: i for i, c in enumerate(engine.alphabet)}
        return engine

    def export_heatmaps(self, output_dir: str, prefix: str = "hmm") -> Dict[str, str]:
        """Export transition and emission probability heatmaps as PNG files."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        transition_path = out / f"{prefix}_transition_heatmap.png"
        emission_path = out / f"{prefix}_emission_heatmap.png"

        if sns is not None:
            plt.figure(figsize=(10, 7))
            sns.heatmap(self.transition, cmap="viridis")
        else:
            plt.figure(figsize=(10, 7))
            plt.imshow(self.transition, aspect="auto", cmap="viridis")
            plt.colorbar()
        plt.title("HMM Transition Probabilities")
        plt.xlabel("To State")
        plt.ylabel("From State")
        plt.tight_layout()
        plt.savefig(transition_path, dpi=150)
        plt.close()

        if sns is not None:
            plt.figure(figsize=(8, 6))
            sns.heatmap(self.emission, cmap="magma")
        else:
            plt.figure(figsize=(8, 6))
            plt.imshow(self.emission, aspect="auto", cmap="magma")
            plt.colorbar()
        plt.title("HMM Emission Probabilities")
        plt.xlabel("Symbol Index")
        plt.ylabel("State")
        plt.tight_layout()
        plt.savefig(emission_path, dpi=150)
        plt.close()

        return {"transition": str(transition_path), "emission": str(emission_path)}


ProfileHMM = ProfileHMMEngine
