"""Extract the five cofactor and chromatin architecture features retained from NB09."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import (
    bed_overlap_flags,
    finite_signal_mean,
    open_hg38_bigwig,
    read_insert_table,
    require_track_files,
    validate_output_path,
    write_tsv,
)


PEAKS = (
    ("CBP_p300_20gw_peak_overlap", "GSM1052710_CBP_p300_20gw_hg38_peaks_merged.bed"),
    ("CTCF_30d_peak_overlap", "ENCFF116RHN_CTCF_brain_organoid_30d_IDR_peaks.bed.gz"),
    ("CTCF_90d_peak_overlap", "ENCFF799RCZ_CTCF_brain_organoid_90d_IDR_peaks.bed.gz"),
    ("CTCF_180d_peak_overlap", "ENCFF299IFD_CTCF_brain_organoid_180d_IDR_peaks.bed.gz"),
)
EP300_TRACK = "ENCFF379GZP_EP300_H1_neural_GRCh38.bigWig"
FEATURE_COLUMNS = (
    "CBP_p300_20gw_peak_overlap",
    "EP300_H1_neural_mean",
    "CTCF_30d_peak_overlap",
    "CTCF_90d_peak_overlap",
    "CTCF_180d_peak_overlap",
)


def extract_cofactor_features(inserts: pd.DataFrame, tracks_dir: Path) -> pd.DataFrame:
    """Return NB09 features for validated insert coordinates indexed by insert_name."""
    filenames = (EP300_TRACK, *(name for _, name in PEAKS))
    require_track_files(tracks_dir / name for name in filenames)

    features = {
        column: bed_overlap_flags(inserts, tracks_dir / name).astype(np.uint8)
        for column, name in PEAKS
    }
    with open_hg38_bigwig(tracks_dir / EP300_TRACK, inserts) as track:
        features["EP300_H1_neural_mean"] = [
            finite_signal_mean(track.values(chrom, int(start), int(end), fillna=None))
            for chrom, start, end in inserts.itertuples(index=False, name=None)
        ]
    return pd.DataFrame(features, index=inserts.index, columns=FEATURE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the five NB09 tracks")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_cofactor_features(inserts, args.tracks_dir)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
