"""Extract the four ENCODE fetal-brain DNase features retained from NB07."""

import argparse
from pathlib import Path

import pandas as pd

from enhancer_prediction.io import (
    finite_signal_mean,
    open_hg38_bigwig,
    read_insert_table,
    require_track_files,
    validate_output_path,
    write_tsv,
)


TRACKS = (
    ("112d", "ENCFF828DSX"),
    ("117d", "ENCFF109KHT"),
    ("122d", "ENCFF593ZPC"),
    ("142d", "ENCFF062GSU"),
)
FEATURE_COLUMNS = tuple(f"DNase_{age}_mean" for age, _ in TRACKS)


def extract_dnase_features(inserts: pd.DataFrame, tracks_dir: Path) -> pd.DataFrame:
    """Average the NB07 tracks over validated insert coordinates in input order."""
    paths = [
        tracks_dir / f"{accession}_{age}_fetal_brain_DNase.bigWig"
        for age, accession in TRACKS
    ]
    require_track_files(paths)

    features = {}
    for column, path in zip(FEATURE_COLUMNS, paths, strict=True):
        with open_hg38_bigwig(path, inserts) as track:
            features[column] = [
                finite_signal_mean(track.values(chrom, int(start), int(end), fillna=None))
                for chrom, start, end in inserts.itertuples(index=False, name=None)
            ]
    return pd.DataFrame(features, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the four NB07 BigWigs")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_dnase_features(inserts, args.tracks_dir)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
