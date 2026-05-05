# SequenceAlignment

A toolkit comparing **Smith–Waterman** (deterministic DP) vs **Profile HMMs** (probabilistic) to detect homology in the **“twilight zone”** (low sequence identity, conserved patterns).

## Description

SequenceAlignment is a small research-grade project with a clean architecture:
- deterministic local alignment (Smith–Waterman with affine gaps)
- probabilistic alignment (Profile HMM trained with Baum–Welch; decoded with Viterbi in log-space)
- benchmarking + report generation
- Streamlit UI for interactive exploration

## Tech Stack

- Python
- NumPy
- Streamlit
- Matplotlib/Seaborn (static plots)
- Plotly (interactive UI)

## Key Features

- **Affine gap penalties (Gotoh)** for Smith–Waterman local alignment.
- **Viterbi in log-space** for stable HMM decoding.
- Visualization of:
  - Smith–Waterman DP matrix \(H\)
  - Viterbi state path
  - benchmark curves (time vs length, accuracy vs mutation)
- Model persistence:
  - save/load Profile HMM as `.pkl` or `.json`
  - export transition/emission heatmaps

## Installation

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# Windows PowerShell:
# .venv\\Scripts\\Activate.ps1

pip install -r requirements.txt
```

## Usage

### Web UI (Streamlit)

```bash
python main.py --mode ui
```

Or:

```bash
streamlit run app.py
```

### CLI Benchmark

```bash
python main.py --mode bench --lengths 30,60,90 --mutation-rates 0.0,0.2,0.4,0.5 --n-sequences 4 --hmm-states 32 --hmm-iters 6
```

Outputs:
- `benchmark_raw.csv`
- `benchmark_summary.csv`
- `report.md`
- `*_time_vs_length.png`, `*_accuracy_vs_mutation.png`

## How it works

### Smith–Waterman with affine gaps

Smith–Waterman finds an optimal **local alignment** with dynamic programming. We use the Gotoh affine-gap extension:

- \(H\): best local score ending with match/mismatch
- \(E\): best local score ending with a gap in the target (insertion in query)
- \(F\): best local score ending with a gap in the query (deletion in query)

This matches common biological assumptions: opening a gap is more costly than extending it.

Runtime: \(O(N \cdot M)\).

### Profile HMM (Baum–Welch + Viterbi)

- **Training**: Baum–Welch (EM) estimates transition/emission probabilities from unaligned sequences.
- **Decoding**: Viterbi in log-space returns the most probable state path; we convert it into a gapped alignment view.

Decoding runtime: \(O(L \cdot S^2)\).

## Testing

```bash
python -m pytest tests/
```

## Repository layout

- `engines/`: core algorithms (Smith–Waterman, Profile HMM)
- `utils/`: metrics, report generation, IO helpers, ZIP bundling
- `benchmark.py`: benchmark runner + static plots
- `app.py`: Streamlit UI
- `main.py`: CLI entry point
- `data/`: FASTA/text datasets for training and demos
