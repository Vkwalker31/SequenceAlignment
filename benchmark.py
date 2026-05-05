"""Benchmarking and visualization for Smith-Waterman vs Profile-HMM."""

from __future__ import annotations

import time
import tracemalloc
from dataclasses import dataclass
from typing import Dict, List, Sequence

import matplotlib.pyplot as plt
import pandas as pd
try:
    import seaborn as sns
except ImportError:  # pragma: no cover - optional style layer
    sns = None

from engines.profile_hmm import ProfileHMMEngine
from engines.smith_waterman import SmithWatermanEngine
from utils.metrics import alignment_accuracy, q_score, sp_score
from utils.synthetic_data import SyntheticPair, generate_dataset


@dataclass
class BenchmarkRecord:
    algorithm: str
    sequence_length: int
    mutation_rate: float
    time_ms: float
    peak_memory_kb: float
    accuracy: float
    sp: float
    q: float


class BenchmarkRunner:
    """Runs controlled experiments comparing alignment engines."""

    def __init__(self, sw_engine: SmithWatermanEngine, hmm_engine: ProfileHMMEngine) -> None:
        self.sw_engine = sw_engine
        self.hmm_engine = hmm_engine

    @staticmethod
    def _profile_call(func):
        tracemalloc.start()
        t0 = time.perf_counter()
        result = func()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return result, elapsed_ms, peak / 1024.0

    def _evaluate_single(self, pair: SyntheticPair, mutation_rate: float) -> List[BenchmarkRecord]:
        records: List[BenchmarkRecord] = []

        sw_result, sw_t, sw_mem = self._profile_call(lambda: self.sw_engine.align(pair.mutated, pair.consensus))
        sw_acc = alignment_accuracy(
            sw_result.aligned_target,
            sw_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        sw_sp = sp_score(
            sw_result.aligned_target,
            sw_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        sw_q = q_score(
            sw_result.aligned_target,
            sw_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        records.append(
            BenchmarkRecord(
                algorithm="Smith-Waterman",
                sequence_length=len(pair.consensus),
                mutation_rate=mutation_rate,
                time_ms=sw_t,
                peak_memory_kb=sw_mem,
                accuracy=sw_acc,
                sp=sw_sp,
                q=sw_q,
            )
        )

        hmm_result, hmm_t, hmm_mem = self._profile_call(lambda: self.hmm_engine.align(pair.mutated))
        hmm_acc = alignment_accuracy(
            hmm_result.aligned_target,
            hmm_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        hmm_sp = sp_score(
            hmm_result.aligned_target,
            hmm_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        hmm_q = q_score(
            hmm_result.aligned_target,
            hmm_result.aligned_query,
            pair.aligned_consensus,
            pair.aligned_mutated,
        )
        records.append(
            BenchmarkRecord(
                algorithm="Profile-HMM",
                sequence_length=len(pair.consensus),
                mutation_rate=mutation_rate,
                time_ms=hmm_t,
                peak_memory_kb=hmm_mem,
                accuracy=hmm_acc,
                sp=hmm_sp,
                q=hmm_q,
            )
        )
        return records

    def run(
        self,
        sequence_lengths: Sequence[int],
        mutation_rates: Sequence[float],
        n_sequences: int = 10,
        indel_rate: float = 0.2,
        seed: int = 42,
        hmm_train_iter: int = 8,
    ) -> pd.DataFrame:
        all_records: List[BenchmarkRecord] = []
        for length in sequence_lengths:
            for rate in mutation_rates:
                dataset = generate_dataset(
                    consensus_length=length,
                    n_sequences=n_sequences,
                    mutation_rate=rate,
                    indel_rate=indel_rate,
                    seed=seed + length + int(rate * 1000),
                )

                # Re-train HMM for current data regime.
                train_sequences = [p.mutated for p in dataset]
                self.hmm_engine.num_match_states = max(2, min(40, length // 2))
                self.hmm_engine.__post_init__()
                self.hmm_engine.train(train_sequences, max_iter=hmm_train_iter)

                for pair in dataset:
                    all_records.extend(self._evaluate_single(pair, mutation_rate=rate))

        return pd.DataFrame([r.__dict__ for r in all_records])

    @staticmethod
    def summarize(df: pd.DataFrame) -> pd.DataFrame:
        return (
            df.groupby(["algorithm", "sequence_length", "mutation_rate"], as_index=False)
            .agg(
                time_ms=("time_ms", "mean"),
                peak_memory_kb=("peak_memory_kb", "mean"),
                accuracy=("accuracy", "mean"),
                sp=("sp", "mean"),
                q=("q", "mean"),
            )
            .sort_values(["algorithm", "sequence_length", "mutation_rate"])
        )

    @staticmethod
    def plot_results(summary_df: pd.DataFrame, output_prefix: str = "comparison") -> Dict[str, str]:
        if sns is not None:
            sns.set_theme(style="whitegrid")
        else:
            plt.style.use("ggplot")

        time_plot_path = f"{output_prefix}_time_vs_length.png"
        acc_plot_path = f"{output_prefix}_accuracy_vs_mutation.png"

        plt.figure(figsize=(8, 5))
        if sns is not None:
            sns.lineplot(
                data=summary_df,
                x="sequence_length",
                y="time_ms",
                hue="algorithm",
                marker="o",
                errorbar=None,
            )
        else:
            for algorithm, frame in summary_df.groupby("algorithm"):
                grouped = frame.groupby("sequence_length", as_index=False)["time_ms"].mean()
                plt.plot(grouped["sequence_length"], grouped["time_ms"], marker="o", label=algorithm)
            plt.legend()
        plt.title("Execution Time vs Sequence Length")
        plt.xlabel("Sequence Length")
        plt.ylabel("Time (ms)")
        plt.tight_layout()
        plt.savefig(time_plot_path, dpi=150)
        plt.close()

        plt.figure(figsize=(8, 5))
        if sns is not None:
            sns.lineplot(
                data=summary_df,
                x="mutation_rate",
                y="accuracy",
                hue="algorithm",
                marker="o",
                errorbar=None,
            )
        else:
            for algorithm, frame in summary_df.groupby("algorithm"):
                grouped = frame.groupby("mutation_rate", as_index=False)["accuracy"].mean()
                plt.plot(grouped["mutation_rate"], grouped["accuracy"], marker="o", label=algorithm)
            plt.legend()
        plt.title("Accuracy vs Mutation Rate")
        plt.xlabel("Mutation Rate")
        plt.ylabel("Alignment Accuracy")
        plt.tight_layout()
        plt.savefig(acc_plot_path, dpi=150)
        plt.close()

        return {"time_plot": time_plot_path, "accuracy_plot": acc_plot_path}
