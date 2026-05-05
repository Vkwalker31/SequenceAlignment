"""Synthetic sequence generator for alignment benchmarking."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List, Sequence, Tuple

DNA_ALPHABET = ("A", "C", "G", "T")


@dataclass
class SyntheticPair:
    """Synthetic mutation output including ground-truth alignment.

    Attributes:
        consensus: Original reference DNA sequence.
        mutated: Mutated query sequence.
        aligned_consensus: Ground-truth consensus with gaps.
        aligned_mutated: Ground-truth mutated sequence with gaps.
    """

    consensus: str
    mutated: str
    aligned_consensus: str
    aligned_mutated: str


def generate_consensus(length: int, alphabet: Sequence[str] = DNA_ALPHABET, seed: int | None = None) -> str:
    """Generate a random consensus DNA sequence."""
    rng = random.Random(seed)
    return "".join(rng.choice(alphabet) for _ in range(length))


def mutate_sequence(
    consensus: str,
    mutation_rate: float,
    indel_rate: float = 0.1,
    alphabet: Sequence[str] = DNA_ALPHABET,
    seed: int | None = None,
) -> SyntheticPair:
    """Create point mutations and indels while preserving true alignment mapping.

    Args:
        consensus: Reference sequence acting as biological "ground truth".
        mutation_rate: Fraction of positions likely to be altered (0..1).
        indel_rate: Fraction of mutations that become insertion/deletion events.
    """
    if not (0.0 <= mutation_rate <= 1.0):
        raise ValueError("mutation_rate must be between 0 and 1.")
    if not (0.0 <= indel_rate <= 1.0):
        raise ValueError("indel_rate must be between 0 and 1.")

    rng = random.Random(seed)
    mut_chars: List[str] = []
    ali_ref: List[str] = []
    ali_mut: List[str] = []

    for symbol in consensus:
        if rng.random() > mutation_rate:
            mut_chars.append(symbol)
            ali_ref.append(symbol)
            ali_mut.append(symbol)
            continue

        # Mutation event: choose mismatch vs indel.
        if rng.random() < indel_rate:
            if rng.random() < 0.5:
                # Deletion in mutated sequence.
                ali_ref.append(symbol)
                ali_mut.append("-")
            else:
                # Insertion in mutated sequence before current symbol.
                ins = rng.choice(alphabet)
                mut_chars.append(ins)
                ali_ref.append("-")
                ali_mut.append(ins)
                mut_chars.append(symbol)
                ali_ref.append(symbol)
                ali_mut.append(symbol)
        else:
            # Point mutation (mismatch).
            choices = [a for a in alphabet if a != symbol]
            replacement = rng.choice(choices)
            mut_chars.append(replacement)
            ali_ref.append(symbol)
            ali_mut.append(replacement)

    mutated = "".join(mut_chars)
    return SyntheticPair(
        consensus=consensus,
        mutated=mutated,
        aligned_consensus="".join(ali_ref),
        aligned_mutated="".join(ali_mut),
    )


def generate_dataset(
    consensus_length: int,
    n_sequences: int,
    mutation_rate: float,
    indel_rate: float = 0.1,
    seed: int | None = None,
) -> List[SyntheticPair]:
    """Generate a cohort of mutated sequences from a shared consensus."""
    rng = random.Random(seed)
    consensus = generate_consensus(consensus_length, seed=rng.randint(0, 10_000_000))
    dataset = []
    for _ in range(n_sequences):
        pair = mutate_sequence(
            consensus=consensus,
            mutation_rate=mutation_rate,
            indel_rate=indel_rate,
            seed=rng.randint(0, 10_000_000),
        )
        dataset.append(pair)
    return dataset
