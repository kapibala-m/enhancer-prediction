"""Extract the four GENCODE gene and promoter context features retained from NB11."""

import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.io import (
    interval_overlap_flags,
    read_insert_table,
    validate_output_path,
    write_tsv,
)


PROMOTER_WIDTH = 1000


def read_gene_reference(path: Path, chromosomes: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read canonical TSS positions and protein-coding gene bodies from a GENCODE GTF."""
    canonical = []
    bodies = []
    open_gtf = gzip.open if path.suffix == ".gz" else open
    with open_gtf(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or not line.strip():
                continue
            chrom, _, feature, start, end, _, strand, _, attrs = line.split("\t", 8)
            if chrom not in chromosomes or 'gene_type "protein_coding";' not in attrs:
                continue
            if feature == "gene":
                bodies.append((chrom, int(start) - 1, int(end)))
            elif feature == "transcript" and 'tag "Ensembl_canonical";' in attrs:
                tss = int(start if strand == "+" else end) - 1
                canonical.append((chrom, tss, strand))
    if not canonical or not bodies:
        raise ValueError(f"{path.name} has no canonical TSS or protein-coding gene bodies on insert chromosomes")
    return (
        pd.DataFrame(canonical, columns=["chrom", "tss", "strand"]),
        pd.DataFrame(bodies, columns=["chrom", "start", "end"]),
    )


def nearest_tss_distances(inserts: pd.DataFrame, canonical: pd.DataFrame) -> np.ndarray:
    """Measure distance from each insert to the closest canonical TSS on its chromosome."""
    distances = np.full(len(inserts), np.nan)
    insert_groups = inserts.groupby("insert_chrom", sort=False).indices
    for chrom, reference in canonical.groupby("chrom", sort=False):
        positions = insert_groups[chrom]
        queries = inserts.iloc[positions]
        start = queries["insert_start"].to_numpy(dtype=np.int64)
        end = queries["insert_end"].to_numpy(dtype=np.int64)
        tss = np.sort(reference["tss"].to_numpy())
        right = np.searchsorted(tss, start, side="left")
        left_distance = start - tss[np.maximum(right - 1, 0)]
        right_distance = np.maximum(tss[np.minimum(right, len(tss) - 1)] - (end - 1), 0)
        distances[positions] = np.minimum(
            np.where(right > 0, left_distance, np.inf),
            np.where(right < len(tss), right_distance, np.inf),
        )
    return distances


def extract_gene_context_features(inserts: pd.DataFrame, gtf: Path) -> pd.DataFrame:
    """Return the NB11 feature values for validated inserts indexed by insert_name."""
    canonical, gene_bodies = read_gene_reference(gtf, set(inserts["insert_chrom"]))
    tss = canonical["tss"]
    forward = canonical["strand"].eq("+")
    promoters = pd.DataFrame({
        "chrom": canonical["chrom"],
        "start": np.where(forward, (tss - PROMOTER_WIDTH).clip(lower=0), tss + 1),
        "end": np.where(forward, tss, tss + 1 + PROMOTER_WIDTH),
    })
    promoters = promoters.loc[promoters["start"] < promoters["end"]]
    distances = nearest_tss_distances(inserts, canonical)
    return pd.DataFrame({
        "nearest_canonical_TSS_log1p_distance": np.log1p(distances),
        "canonical_TSS_inside_element": (distances == 0).astype(np.int8),
        "canonical_promoter_overlap": interval_overlap_flags(inserts, promoters).astype(np.int8),
        "protein_coding_gene_body_overlap": interval_overlap_flags(inserts, gene_bodies).astype(np.int8),
    }, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--gtf", required=True, type=Path, help="GENCODE v50 primary assembly annotation GTF")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_gene_context_features(inserts, args.gtf)
        # Preserve NB11's coordinate columns and ID order.
        table = inserts.join(features).reset_index().set_index([*inserts.columns, "insert_name"])
        write_tsv(table, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
