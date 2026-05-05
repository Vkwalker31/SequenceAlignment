"""Entry point for comparative Smith-Waterman vs Profile-HMM experiment."""

from __future__ import annotations

import argparse
import subprocess
import sys

import pandas as pd

from benchmark import BenchmarkRunner
from engines.profile_hmm import ProfileHMMEngine
from engines.smith_waterman import SmithWatermanEngine
from utils.report_gen import export_markdown_report


def run_experiment(
    sequence_lengths: list[int],
    mutation_rates: list[float],
    n_sequences: int,
    hmm_states: int,
    hmm_train_iter: int,
    output_prefix: str = "sw_vs_hmm",
) -> pd.DataFrame:
    sw_engine = SmithWatermanEngine(match_score=2, mismatch_penalty=-1, gap_open=3, gap_extend=1)
    hmm_engine = ProfileHMMEngine(num_match_states=hmm_states)
    runner = BenchmarkRunner(sw_engine=sw_engine, hmm_engine=hmm_engine)

    raw_df = runner.run(
        sequence_lengths=sequence_lengths,
        mutation_rates=mutation_rates,
        n_sequences=n_sequences,
        indel_rate=0.2,
        seed=2026,
        hmm_train_iter=hmm_train_iter,
    )
    summary_df = runner.summarize(raw_df)
    plots = runner.plot_results(summary_df, output_prefix=output_prefix)

    print("\n=== Сравнение: Смита–Ватермана vs профильная HMM ===")
    print(summary_df.to_string(index=False))
    print(f"\nГрафики:\n - {plots['time_plot']}\n - {plots['accuracy_plot']}")

    summary_df.to_csv("benchmark_summary.csv", index=False)
    raw_df.to_csv("benchmark_raw.csv", index=False)
    export_markdown_report(summary_df, output_path="report.md", plot_paths=plots)
    return summary_df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Выравнивание последовательностей: SW vs Profile-HMM")
    parser.add_argument("--mode", choices=["bench", "ui"], default="bench", help="bench — консольный бенчмарк; ui — веб-панель Streamlit")
    parser.add_argument("--lengths", default="30,60,90", help="Длины последовательностей через запятую")
    parser.add_argument("--mutation-rates", default="0.0,0.1,0.2,0.3,0.4,0.5", help="Доли мутаций через запятую")
    parser.add_argument("--n-sequences", type=int, default=4, help="Число синтетических последовательностей на каждую настройку")
    parser.add_argument("--hmm-states", type=int, default=32, help="Число match-состояний профильной HMM")
    parser.add_argument("--hmm-iters", type=int, default=6, help="Число итераций Баума–Велха")
    parser.add_argument("--output-prefix", default="sw_vs_hmm", help="Префикс имён файлов графиков")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "ui":
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
    else:
        run_experiment(
            sequence_lengths=[int(x.strip()) for x in args.lengths.split(",") if x.strip()],
            mutation_rates=[float(x.strip()) for x in args.mutation_rates.split(",") if x.strip()],
            n_sequences=args.n_sequences,
            hmm_states=args.hmm_states,
            hmm_train_iter=args.hmm_iters,
            output_prefix=args.output_prefix,
        )
