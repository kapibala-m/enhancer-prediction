"""Extract the seven Jones et al. PLAC-seq features retained from NB16."""

import argparse
import gzip
from pathlib import Path
import re

import numpy as np
import pandas as pd

from enhancer_prediction.io import interval_overlap_flags, read_insert_table, require_track_files, validate_output_path, write_tsv


TRACK_STEMS = {"vrg": "vRG", "org": "oRG", "opc": "Oligo", "microglia": "Microglia"}
TRACK_SUFFIX = "_100bp.fastp.60mil.FRIP.2k.2.arcplot.gz"
ANCHOR_COLUMNS = ["chrom", "start", "end"]
PREFIX = "jones2026_placseq_"
PARTNER = re.compile(r"([^:]+):(\d+)-(\d+),[^,]+")
GENE_ID = re.compile(r'\bgene_id "([^"]+)"')
TRANSCRIPT_ID = re.compile(r'\btranscript_id "([^"]+)"')
Anchor = tuple[str, int, int]


def read_primary_tss(gtf: Path) -> pd.DataFrame:
    """Select NB16's primary protein-coding transcript TSS as one-base intervals."""
    rows = []
    open_gtf = gzip.open if gtf.suffix == ".gz" else open
    with open_gtf(gtf, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.startswith("#") or line == "\n":
                continue
            chrom, _, kind, start, end, _, strand, _, attrs = line.split("\t", 8)
            if (
                kind != "transcript" or strand not in ("+", "-")
                or 'gene_type "protein_coding";' not in attrs
                or 'transcript_type "protein_coding";' not in attrs
            ):
                continue
            gene = GENE_ID.search(attrs)
            transcript = TRANSCRIPT_ID.search(attrs)
            if gene is None or transcript is None:
                raise ValueError(f"{gtf.name} contains a transcript with a missing gene or transcript ID")
            priority = 2
            if 'tag "MANE_Select";' in attrs:
                priority = 0
            elif 'tag "Ensembl_canonical";' in attrs:
                priority = 1
            left, right = int(start), int(end)
            tss = left if strand == "+" else right
            rows.append((gene[1], transcript[1], chrom, strand, tss, right - left + 1, priority))
    if not rows:
        raise ValueError(f"{gtf.name} has no protein-coding transcripts")

    transcripts = pd.DataFrame(
        rows, columns=["gene", "transcript", "chrom", "strand", "tss", "span", "priority"],
    )
    priority = transcripts["priority"]
    eligible = transcripts.loc[priority.eq(transcripts.groupby("gene")["priority"].transform("min"))]
    fallback = (
        eligible.loc[eligible["priority"] == 2]
        .sort_values(["span", "transcript"], ascending=[False, True])
        .drop_duplicates("gene")
    )
    selected = pd.concat([eligible.loc[eligible["priority"] < 2], fallback])
    loci = selected.drop_duplicates(["gene", "chrom", "strand", "tss"])
    return pd.DataFrame({"chrom": loci["chrom"], "start": loci["tss"] - 1, "end": loci["tss"]})


def read_arcplot_pairs(path: Path) -> set[tuple[Anchor, Anchor]]:
    """Parse and globally deduplicate undirected contacts from a Jones arcplot track."""
    pairs: set[tuple[Anchor, Anchor]] = set()
    with gzip.open(path, "rt", encoding="ascii") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t", 4)
            partner = PARTNER.fullmatch(fields[3]) if len(fields) >= 4 else None
            if partner is None or not fields[0]:
                raise ValueError(f"{path.name} has a malformed contact on line {line_number}")
            left = (fields[0], int(fields[1]), int(fields[2]))
            right = (partner[1], int(partner[2]), int(partner[3]))
            if not (0 <= left[1] < left[2] and 0 <= right[1] < right[2]):
                raise ValueError(f"{path.name} has an invalid anchor span on line {line_number}")
            pairs.add((left, right) if left <= right else (right, left))
    if not pairs:
        raise ValueError(f"{path.name} contains no PLAC-seq contacts")
    return pairs


def overlap_features_for_track(
    inserts: pd.DataFrame, pairs: set[tuple[Anchor, Anchor]], tss: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray]:
    """Return all-anchor and strict distal-to-primary-promoter flags for one cell type."""
    unique_anchors = {anchor for pair in pairs for anchor in pair}
    anchors = pd.DataFrame(list(unique_anchors), columns=ANCHOR_COLUMNS)
    anchor_coordinates = anchors.rename(columns={
        "chrom": "insert_chrom", "start": "insert_start", "end": "insert_end",
    })
    has_tss = interval_overlap_flags(anchor_coordinates, tss)
    promoters = set(anchors.loc[has_tss].itertuples(index=False, name=None))
    distal = set()
    for left, right in pairs:
        left_has_tss = left in promoters
        right_has_tss = right in promoters
        if left_has_tss != right_has_tss:
            distal.add(right if left_has_tss else left)
    return (
        interval_overlap_flags(inserts, anchors),
        interval_overlap_flags(inserts, pd.DataFrame(list(distal), columns=ANCHOR_COLUMNS)),
    )


def extract_placseq_features(inserts: pd.DataFrame, tracks_dir: Path, gtf: Path) -> pd.DataFrame:
    """Return the seven manifest columns, keyed by the original NB16 enhancer_id."""
    paths = {cell: tracks_dir / (stem + TRACK_SUFFIX) for cell, stem in TRACK_STEMS.items()}
    require_track_files(paths.values())
    tss = read_primary_tss(gtf)
    anchor_count = np.zeros(len(inserts), dtype=np.int8)
    distal_links = {}
    for cell, path in paths.items():
        overlaps, strict_links = overlap_features_for_track(inserts, read_arcplot_pairs(path), tss)
        anchor_count += overlaps
        distal_links[f"{PREFIX}{cell}_distal_primary_promoter_link"] = strict_links.astype(np.int8)
    return pd.DataFrame({
        f"{PREFIX}any_anchor_overlap": (anchor_count > 0).astype(np.int8),
        f"{PREFIX}cell_type_count": anchor_count,
        **distal_links,
        f"{PREFIX}any_distal_primary_promoter_link": np.logical_or.reduce(
            list(distal_links.values()),
        ).astype(np.int8),
    }, index=inserts.index.rename("enhancer_id"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--tracks-dir", required=True, type=Path, help="Directory with the four Jones arcplots")
    parser.add_argument("--gtf", required=True, type=Path, help="GENCODE v50 primary assembly annotation GTF")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_placseq_features(inserts, args.tracks_dir, args.gtf)
        write_tsv(features, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns)} features to {args.output}")


if __name__ == "__main__":
    main()
