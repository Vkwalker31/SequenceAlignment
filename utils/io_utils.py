"""I/O helpers, including FASTA parsing via Biopython."""

from __future__ import annotations

from pathlib import Path
from typing import List
import zipfile

from Bio import SeqIO


def read_fasta_sequences(path: str) -> List[str]:
    """Read sequences from FASTA file as uppercase strings."""
    return [str(record.seq).upper() for record in SeqIO.parse(path, "fasta")]


def create_result_bundle(file_list: List[str], zip_name: str) -> str:
    """Pack a list of result files into a single ZIP archive.

    Args:
        file_list: Paths to files that should be included.
        zip_name: Target zip archive path.
    """
    zip_path = Path(zip_name)
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in file_list:
            p = Path(file_path)
            if p.exists() and p.is_file():
                zf.write(p, arcname=p.name)
    return str(zip_path)
