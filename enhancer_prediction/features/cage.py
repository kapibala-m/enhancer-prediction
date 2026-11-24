"""Extract the five FANTOM5 CAGE and enhancer features retained from NB10."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import (
    bed_overlap_flags,
    open_hg38_bigwig,
    read_insert_table,
    require_track_files,
    validate_output_path,
    write_tsv,
)


BRAIN_TRACKS = (
    "FANTOM5_fetal_brain_pool1_CNhs11797_hg38_tpm_fwd.bw",
    "FANTOM5_fetal_brain_pool1_CNhs11797_hg38_tpm_rev.bw",
)
PARIETAL_TRACKS = (
    "FANTOM5_fetal_parietal_CNhs11782_hg38_tpm_fwd.bw",
    "FANTOM5_fetal_parietal_CNhs11782_hg38_tpm_rev.bw",
)
FANTOM_BED = "FANTOM5_hg38_transcribed_enhancers.bed.gz"
FEATURE_COLUMNS = (
    "CAGE_fetal_brain_total_sum_pm250",
    "CAGE_fetal_parietal_total_sum_pm250",
    "FANTOM5_enhancer_overlap",
    "CAGE_fetal_brain_total_sum_exact",
    "CAGE_fetal_parietal_total_sum_exact",
)


def _strand_sum(track, chrom: str, start: int, end: int) -> float:
    values = np.asarray(track.values(chrom, start, end, fillna=None), dtype=np.float64)
    return np.nan_to_num(values, nan=0.0).sum()


def _sample_totals(inserts: pd.DataFrame, fwd_path: Path, rev_path: Path) -> np.ndarray:
    totals = np.full((len(inserts), 2), np.nan)
    with (
        open_hg38_bigwig(fwd_path, inserts, allow_missing_chromosomes=True) as fwd,
        open_hg38_bigwig(rev_path, inserts, allow_missing_chromosomes=True) as rev,
    ):
        fwd_sizes = fwd.chroms()
        rev_sizes = rev.chroms()
        shared_chromosomes = set(inserts["insert_chrom"]) & fwd_sizes.keys() & rev_sizes.keys()
        if any(fwd_sizes[chrom] != rev_sizes[chrom] for chrom in shared_chromosomes):
            raise ValueError(f"{fwd_path.name} and {rev_path.name} have inconsistent chromosome lengths")
        for i, (chrom, start, end) in enumerate(inserts.itertuples(index=False, name=None)):
            length = fwd_sizes.get(chrom, rev_sizes.get(chrom))
            if length is None:
                continue
            for j, flank in enumerate((250, 0)):
                left = max(0, int(start) - flank)
                right = min(length, int(end) + flank)
                fwd_sum = _strand_sum(fwd, chrom, left, right) if chrom in fwd_sizes else 0.0
                rev_sum = _strand_sum(rev, chrom, left, right) if chrom in rev_sizes else 0.0
                totals[i, j] = fwd_sum + rev_sum
    return totals


def extract_cage_features(inserts: pd.DataFrame, tracks_dir: Path) -> pd.DataFrame:
    """Return NB10 features for validated insert coordinates in input order."""
    filenames = (*BRAIN_TRACKS, *PARIETAL_TRACKS, FANTOM_BED)
    require_track_files(tracks_dir / name for name in filenames)

    brain_pm250, brain_exact = _sample_totals(inserts, *(tracks_dir / name for name in BRAIN_TRACKS)).T
    parietal_pm250, parietal_exact = _sample_totals(inserts, *(tracks_dir / name for name in PARIETAL_TRACKS)).T
    overlap = bed_overlap_flags(inserts, tracks_dir / FANTOM_BED).astype(np.uint8)
    values = (brain_pm250, parietal_pm250, overlap, brain_exact, parietal_exact)
    return pd.DataFrame(dict(zip(FEATURE_COLUMNS, values, strict=True)), index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the five NB10 tracks")
    parser.add_argument("--output", type=Path, required=True, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_cage_features(inserts, args.tracks_dir)
        # Keep the coordinate and ID columns in NB10's original order.
        table = inserts.join(features).reset_index().set_index([*inserts.columns, "insert_name"])
        write_tsv(table, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
