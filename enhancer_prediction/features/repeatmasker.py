"""Extract the six NB18 RepeatMasker features retained in the NB19 matrix."""

import argparse
import csv
import gzip
from bisect import bisect_left, bisect_right
from collections.abc import Iterable, Iterator
from pathlib import Path

import pandas as pd

from enhancer_prediction.io import INSERT_LENGTH, read_insert_table, validate_output_path, write_tsv


STANDARD_CHROMS = {*(f"chr{i}" for i in range(1, 23)), "chrX", "chrY"}
REPEAT_CLASSES = ("SINE", "LINE", "LTR", "DNA")
FEATURE_COLUMNS = (
    "repeat_union_fraction",
    *(f"{repeat_class}_union_fraction" for repeat_class in REPEAT_CLASSES),
    "Alu_union_fraction",
)


def _repeat_intervals(path: Path) -> Iterator[tuple[str, int, int, str, str]]:
    open_table = gzip.open if path.suffix == ".gz" else open
    with open_table(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            # UCSC hg38 rmsk dump: genoName/Start/End and repClass/Family.
            if len(row) != 17:
                raise ValueError(f"{path.name} line {reader.line_num} must have 17 rmsk fields")
            chrom, start_text, end_text = row[5:8]
            repeat_class, family = row[11:13]
            try:
                start, end = int(start_text), int(end_text)
            except ValueError as error:
                raise ValueError(
                    f"{path.name} line {reader.line_num} has noninteger coordinates"
                ) from error
            if start < 0 or end <= start or not all((chrom, repeat_class, family)):
                raise ValueError(f"{path.name} line {reader.line_num} has an invalid repeat interval")
            yield chrom, start, end, repeat_class, family
        if reader.line_num == 0:
            raise ValueError(f"{path.name} is empty")


def _union_bp(intervals: Iterable[tuple[int, int]]) -> int:
    ordered = sorted(intervals)
    if not ordered:
        return 0

    left, right = ordered[0]
    total = 0
    for start, end in ordered[1:]:
        if start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    return total + right - left


def _coverage_fractions(overlaps: list[tuple[int, int, str, str]]) -> tuple[float, ...]:
    covered_bp = (
        _union_bp((start, end) for start, end, _, _ in overlaps),
        *(
            _union_bp((start, end) for start, end, cls, _ in overlaps if cls == repeat_class)
            for repeat_class in REPEAT_CLASSES
        ),
        _union_bp(
            (start, end) for start, end, cls, family in overlaps
            if cls == "SINE" and family == "Alu"
        ),
    )
    return tuple(bp / INSERT_LENGTH for bp in covered_bp)


def extract_repeatmasker_features(inserts: pd.DataFrame, rmsk_path: Path) -> pd.DataFrame:
    """Return union coverage fractions in input order for 270-bp hg38 inserts."""
    if not inserts["insert_chrom"].isin(STANDARD_CHROMS).all():
        raise ValueError("RepeatMasker input requires the standard hg38 chromosomes")
    ordered = inserts.reset_index(drop=True).sort_values("insert_start")
    by_chrom = {
        chrom: (group["insert_start"].tolist(), group["insert_end"].tolist(), group.index.tolist())
        for chrom, group in ordered.groupby("insert_chrom", sort=False)
    }
    overlaps = [[] for _ in inserts.index]
    for chrom, start, end, repeat_class, family in _repeat_intervals(rmsk_path):
        if chrom not in by_chrom:
            continue
        insert_starts, insert_ends, positions = by_chrom[chrom]
        # All inserts are 270 bp, so sorting by start also sorts their ends.
        first = bisect_right(insert_ends, start)
        stop = bisect_left(insert_starts, end, lo=first)
        for i in range(first, stop):
            left = max(start, insert_starts[i])
            right = min(end, insert_ends[i])
            overlaps[positions[i]].append((left, right, repeat_class, family))

    rows = [_coverage_fractions(hits) for hits in overlaps]
    return pd.DataFrame(rows, index=inserts.index.rename("enhancer_id"), columns=FEATURE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--rmsk", required=True, type=Path, help="Headerless UCSC hg38 rmsk.txt.gz")
    parser.add_argument("--output", required=True, type=Path, help="New .tsv or .tsv.gz output path")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_repeatmasker_features(inserts, args.rmsk)
        write_tsv(features, args.output)
    except (OSError, ValueError, EOFError) as error:
        parser.error(str(error))

    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
