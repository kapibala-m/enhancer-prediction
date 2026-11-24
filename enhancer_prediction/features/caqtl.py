"""Extract the two Vehicle hNPC caQTL overlap features retained from NB15."""

import argparse
from pathlib import Path

import pandas as pd

from enhancer_prediction.io import interval_overlap_flags, read_insert_table, validate_output_path, write_tsv


VEHICLE_SHEET = "A. Vehicle"


def read_vehicle_intervals(workbook: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read peak spans and REF-length variant spans from the Vehicle worksheet."""
    vehicle = pd.read_excel(
        workbook, sheet_name=VEHICLE_SHEET, usecols=["Feature", "rs.ID"], dtype="string",
    )

    peaks = vehicle["Feature"].drop_duplicates().str.extract(
        r"^(?P<chrom>chr[^_]+)_(?P<start>[1-9]\d*)-(?P<end>[1-9]\d*)$"
    )
    if peaks.isna().any().any():
        raise ValueError(f"{workbook.name} contains malformed Vehicle peak coordinates")
    peaks = peaks.astype({"start": "int64", "end": "int64"})
    # The published peak ends are inclusive and one-based.
    peaks["start"] -= 1
    if (peaks["start"] >= peaks["end"]).any():
        raise ValueError(f"{workbook.name} contains empty or reversed Vehicle peak intervals")

    alleles = vehicle["rs.ID"].drop_duplicates().str.extract(
        r"^(?P<chrom>chr[^:]+):(?P<pos>[1-9]\d*):(?P<ref>[ACGT]+):[^:]+$"
    )
    if alleles.isna().any().any():
        raise ValueError(f"{workbook.name} contains malformed Vehicle variant identifiers")
    start = alleles["pos"].astype("int64") - 1
    variants = pd.DataFrame({
        "chrom": alleles["chrom"],
        "start": start,
        "end": start + alleles["ref"].str.len(),
    })
    return peaks, variants


def extract_caqtl_features(inserts: pd.DataFrame, workbook: Path) -> pd.DataFrame:
    """Return the two NB15 flags for validated hg38 inserts indexed by insert_name."""
    peaks, variants = read_vehicle_intervals(workbook)
    return pd.DataFrame({
        "hnpc_vehicle_caqtl_peak_overlap": interval_overlap_flags(inserts, peaks),
        "hnpc_vehicle_caqtl_variant_overlap": interval_overlap_flags(inserts, variants),
    }, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--workbook", required=True, type=Path, help="Matoba et al. Supplementary Table 10")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_caqtl_features(inserts, args.workbook)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns)} features to {args.output}")


if __name__ == "__main__":
    main()
