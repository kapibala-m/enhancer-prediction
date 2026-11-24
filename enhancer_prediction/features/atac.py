"""Extract the 15 Trevino ATAC features retained from NB06."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import open_hg38_bigwig, read_insert_table, require_track_files, validate_output_path, write_tsv


TRACKS = (
    ("c0", "GluN6"),
    ("c1", "GluN4"),
    ("c2", "GluN7"),
    ("c3", "IN2"),
    ("c4", "IN4"),
    ("c5", "GluN9"),
    ("c6", "GluN2"),
    ("c7", "GluN3"),
    ("c8", "nIPC"),
    ("c9", "Late_RG"),
    ("c10", "oIPC"),
    ("c11", "Early_RG"),
    ("c13", "GluN5"),
    ("c14", "GluN8"),
    ("c15", "OPC_Oligo"),
)
FEATURE_COLUMNS = tuple(f"ATAC_{cell_type}_library_normalized_sum" for _, cell_type in TRACKS)


def _track_values(track, inserts: pd.DataFrame, path: Path) -> np.ndarray:
    # NB06 read sumData as an integer from pyBigWig's header.
    total_signal = int(track.info()["summary"]["sum"])
    if total_signal <= 0:
        raise ValueError(f"{path.name} has no positive total signal in its header")

    sums = np.empty(len(inserts), dtype=np.float64)
    for i, (chrom, start, end) in enumerate(inserts.itertuples(index=False, name=None)):
        values = np.asarray(track.values(chrom, int(start), int(end), fillna=None), dtype=np.float64)
        sums[i] = np.nan_to_num(values, nan=0.0).sum()
    return sums / total_signal * 1_000_000


def extract_atac_features(inserts: pd.DataFrame, tracks_dir: Path) -> pd.DataFrame:
    """Read the NB06 BigWigs for validated insert coordinates indexed by insert_name."""
    paths = [tracks_dir / f"hft_{cluster}_{cell_type}.bw" for cluster, cell_type in TRACKS]
    require_track_files(paths)

    features = {}
    for column, path in zip(FEATURE_COLUMNS, paths, strict=True):
        with open_hg38_bigwig(path, inserts) as track:
            features[column] = _track_values(track, inserts, path)
    return pd.DataFrame(features, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the 15 NB06 BigWigs")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_atac_features(inserts, args.tracks_dir)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
