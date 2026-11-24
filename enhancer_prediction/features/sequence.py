"""Extract the 21 NB03 sequence features retained in the NB19 matrix."""

import argparse
from collections import Counter
from itertools import groupby
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import read_tsv_columns, unique_insert_ids, validate_output_path, write_tsv


INSERT_ID = "insert_name"
INSERT_LENGTH = 270
BASES = "ACGT"
DINUCLEOTIDES = tuple(
    (first, second)
    for first in BASES
    for second in BASES
    if (first, second) != ("T", "T")
)
FEATURE_COLUMNS = (
    "A_frac",
    "C_frac",
    "GC_content",
    "CpG_OE",
    "sequence_entropy",
    "max_homopolymer_run",
    *(f"dinuc_{first}{second}" for first, second in DINUCLEOTIDES),
)


def _features_for_sequence(sequence: str) -> tuple[float | int, ...]:
    counts = {base: sequence.count(base) for base in BASES}
    fractions = {base: count / INSERT_LENGTH for base, count in counts.items()}
    pairs = Counter(zip(sequence, sequence[1:]))
    c_g_product = counts["C"] * counts["G"]
    cpg_oe = pairs["C", "G"] * INSERT_LENGTH / c_g_product if c_g_product else np.nan
    entropy = -sum(fraction * np.log2(fraction) for fraction in fractions.values() if fraction > 0)
    longest_run = max(len(list(run)) for _, run in groupby(sequence))
    return (
        fractions["A"],
        fractions["C"],
        fractions["G"] + fractions["C"],
        cpg_oe,
        entropy,
        longest_run,
        *(pairs[pair] / (INSERT_LENGTH - 1) for pair in DINUCLEOTIDES),
    )


def extract_sequence_features(inserts: pd.DataFrame) -> pd.DataFrame:
    """Return retained features indexed by insert_name in the input row order."""
    ids = unique_insert_ids(inserts[INSERT_ID], "Insert table", name=INSERT_ID)
    sequences = inserts["sequence"].astype("string").str.upper()
    valid = sequences.str.fullmatch(f"[ACGTN]{{{INSERT_LENGTH}}}", na=False)
    if not valid.all():
        raise ValueError(
            f"{(~valid).sum()} inserts have missing or invalid sequences. "
            f"Expected {INSERT_LENGTH} bases in A, C, G, T, or N."
        )
    rows = [_features_for_sequence(sequence) for sequence in sequences]
    return pd.DataFrame(rows, index=ids, columns=FEATURE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert_name and sequence")
    parser.add_argument("--output", required=True, type=Path, help="New .tsv or .tsv.gz output path")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_tsv_columns(args.inserts, [INSERT_ID, "sequence"], "string")
        features = extract_sequence_features(inserts)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
