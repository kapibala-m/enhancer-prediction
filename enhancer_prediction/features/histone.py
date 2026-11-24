"""Extract the six developing-brain histone features retained from NB08."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import open_hg38_bigwig, read_insert_table, require_track_files, validate_output_path, write_tsv


TRACKS = (
    ("H3K27ac_15gw_mean", "GSM4495230_H3K27ac_15gw_PFC_hg38.bigWig"),
    ("H3K27ac_17gw_mean", "GSM4495233_H3K27ac_17gw_PFC_hg38.bigWig"),
    ("H3K27ac_18gw_mean", "GSM4495236_H3K27ac_18gw_PFC_hg38.bigWig"),
    ("H3K4me1_15gw_mean", "GSM4495231_H3K4me1_15gw_PFC_hg38.bigWig"),
    ("H3K4me1_17gw_mean", "GSM4495235_H3K4me1_17gw_PFC_hg38.bigWig"),
    ("H3K4me3_17w_mean", "ENCFF389LZZ_H3K4me3_17w_fetal_brain_GRCh38.bigWig"),
)
FEATURE_COLUMNS = tuple(column for column, _ in TRACKS)


def _zero_filled_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    return np.nan_to_num(values, nan=0.0).mean()


def extract_histone_features(inserts: pd.DataFrame, tracks_dir: Path) -> pd.DataFrame:
    """Average the NB08 tracks over validated insert coordinates in input order."""
    paths = [tracks_dir / filename for _, filename in TRACKS]
    require_track_files(paths)

    features = {}
    for column, path in zip(FEATURE_COLUMNS, paths, strict=True):
        with open_hg38_bigwig(path, inserts) as track:
            features[column] = [
                _zero_filled_mean(track.values(chrom, int(start), int(end), fillna=None))
                for chrom, start, end in inserts.itertuples(index=False, name=None)
            ]
    return pd.DataFrame(features, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the six NB08 BigWigs")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_histone_features(inserts, args.tracks_dir)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
