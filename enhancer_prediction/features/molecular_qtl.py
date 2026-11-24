"""Extract the four developing-brain molecular-QTL features retained from NB14."""

import argparse
from contextlib import closing
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from enhancer_prediction.io import (
    interval_overlap_flags,
    read_insert_table,
    read_tsv_columns,
    validate_output_path,
    write_tsv,
)


BED_COLUMNS = ["chrom", "start", "end", "variant_id", "score", "strand"]
COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def _index_variants(table: pd.DataFrame, source: str) -> pd.DataFrame:
    variants = table.set_index("variant_id")
    if not variants.index.is_unique:
        raise ValueError(f"{source} has duplicate variant IDs")
    return variants


def read_eqtl_variants(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Read fine-mapped variants and their maximum PIP across source associations."""
    dtypes = {
        "chr": "string", "variant_id": "string", "pos": "int64",
        "ref": "string", "alt": "string", "pip": "float64",
    }
    associations = read_tsv_columns(path, list(dtypes), dtypes)
    if not associations["pip"].between(0, 1).all():
        raise ValueError(f"{path.name} contains missing or invalid inclusion probabilities")
    variants = associations.drop(columns="pip").drop_duplicates().rename(columns={"chr": "chrom"})
    return _index_variants(variants, path.name), associations.groupby("variant_id")["pip"].max()


def read_primary_variants(
    workbook: Path, bim: Path
) -> tuple[pd.DataFrame, pd.Index, pd.Index]:
    """Resolve primary isoQTL and sQTL IDs to the official PLINK BIM variant records."""
    with pd.ExcelFile(workbook) as source:
        iso_ids, splice_ids = (
            pd.Index(pd.read_excel(
                source, sheet_name=sheet, usecols=["variant_id"], dtype="string",
            )["variant_id"].drop_duplicates())
            for sheet in ("ST1-3-isoGene", "ST1-4-sGene")
        )
    primary_ids = iso_ids.union(splice_ids)
    if primary_ids.hasnans:
        raise ValueError(f"{workbook.name} contains missing primary variant IDs")

    # The NB14 reference audit established BIM A2 as hg19 REF and A1 as ALT.
    dtypes = {
        "chrom": "string", "variant_id": "string", "pos": "int64",
        "alt": "string", "ref": "string",
    }
    with pd.read_csv(
        bim, sep=r"\s+", header=None, names=["chrom", "variant_id", "cm", "pos", "alt", "ref"],
        usecols=list(dtypes), dtype=dtypes, chunksize=1_000_000,
    ) as chunks:
        matched = [chunk.loc[chunk["variant_id"].isin(primary_ids)] for chunk in chunks]
    variants = _index_variants(pd.concat(matched), bim.name)
    missing = primary_ids.difference(variants.index)
    if len(missing):
        raise ValueError(f"{bim.name} is missing {len(missing):,} primary isoQTL or sQTL variants")
    return variants, iso_ids, splice_ids


def lift_variants(variants: pd.DataFrame, chain: Path, lift_over: str) -> pd.DataFrame:
    """Lift BED6 intervals spanning the full hg19 REF allele."""
    if variants.index.hasnans or not variants["pos"].gt(0).all():
        raise ValueError("Variant table contains a missing ID or invalid hg19 position")
    for allele in ("ref", "alt"):
        if not variants[allele].str.fullmatch(r"[ACGTN]+").fillna(False).all():
            raise ValueError(f"Variant table contains an invalid {allele.upper()} allele")
    start = variants["pos"] - 1
    bed = pd.DataFrame({
        "chrom": "chr" + variants["chrom"].str.removeprefix("chr"),
        "start": start,
        "end": start + variants["ref"].str.len(),
        "variant_id": variants.index,
        "score": 0,
        "strand": "+",
    }, index=variants.index)

    with TemporaryDirectory(prefix="molecular_qtl_") as scratch:
        original = Path(scratch) / "hg19.bed"
        mapped = Path(scratch) / "hg38.bed"
        unmapped = Path(scratch) / "unmapped.bed"
        bed.to_csv(original, sep="\t", header=False, index=False, lineterminator="\n")
        subprocess.run([lift_over, str(original), str(chain), str(mapped), str(unmapped)], check=True)
        lifted = pd.read_csv(
            mapped, sep="\t", header=None, names=BED_COLUMNS,
            dtype={"variant_id": "string", "chrom": "string", "start": "int64", "end": "int64"},
        )
    return _index_variants(lifted, "liftOver output")


def harmonize_variants(
    variants: pd.DataFrame, lifted: pd.DataFrame, genome, *, snv_swap_only: bool
) -> pd.DataFrame:
    """Keep lifted intervals with a confirmed hg38 REF or a supported REF/ALT swap."""
    lifted = lifted.join(variants[["ref", "alt"]], how="left", validate="one_to_one")
    if lifted[["ref", "alt"]].isna().any().any():
        raise ValueError("liftOver output contains an unknown variant ID")
    status = []
    for row in lifted.itertuples(index=False):
        ref, alt = row.ref, row.alt
        if row.strand == "-":
            ref = ref.translate(COMPLEMENT)[::-1]
            alt = alt.translate(COMPLEMENT)[::-1]
        actual = genome.sequence(row.chrom, row.start, row.end).upper()
        if actual == ref:
            status.append("direct")
        elif actual == alt and (not snv_swap_only or len(ref) == len(alt) == 1):
            status.append("ref_alt_swap")
        else:
            status.append("exclude")
    lifted["status"] = status
    return lifted.loc[lifted["status"] != "exclude", ["chrom", "start", "end", "status"]]


def eqtl_overlap_and_max_pip(
    inserts: pd.DataFrame, variants: pd.DataFrame, variant_pip: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    """Return overlap flags and the largest PIP among variants intersecting each insert."""
    overlap = np.zeros(len(inserts), dtype=np.int8)
    max_pip = np.zeros(len(inserts), dtype=np.float64)
    insert_groups = inserts.groupby("insert_chrom", sort=False).indices
    for chrom, regions in variants.sort_values("start").groupby("chrom", sort=False):
        positions = insert_groups.get(chrom)
        if positions is None:
            continue
        query = inserts.iloc[positions]
        query_starts = query["insert_start"].to_numpy(dtype=np.int64)
        query_ends = query["insert_end"].to_numpy(dtype=np.int64)
        region_ends = regions["end"].to_numpy()
        pips = variant_pip.loc[regions.index].to_numpy()
        right = np.searchsorted(regions["start"], query_ends, side="left")
        left = np.searchsorted(np.maximum.accumulate(region_ends), query_starts, side="right")
        for i in np.flatnonzero(left < right):
            candidates = slice(left[i], right[i])
            intersects = region_ends[candidates] > query_starts[i]
            overlap[positions[i]] = 1
            max_pip[positions[i]] = pips[candidates][intersects].max()
    return overlap, max_pip


def extract_molecular_qtl_features(
    inserts: pd.DataFrame, eqtl_table: Path, primary_workbook: Path, variant_bim: Path,
    chain: Path, hg38_2bit: Path, lift_over: str = "liftOver",
) -> pd.DataFrame:
    """Return the NB14 features for validated hg38 inserts indexed by insert_name."""
    import py2bit

    eqtl, variant_pip = read_eqtl_variants(eqtl_table)
    primary, iso_ids, splice_ids = read_primary_variants(primary_workbook, variant_bim)
    with closing(py2bit.open(str(hg38_2bit))) as genome:
        if genome.chroms("chr1") != 248_956_422:
            raise ValueError(f"{hg38_2bit.name} does not have the hg38 chr1 length")
        eqtl = harmonize_variants(eqtl, lift_variants(eqtl, chain, lift_over), genome, snv_swap_only=True)
        primary = harmonize_variants(
            primary, lift_variants(primary, chain, lift_over), genome, snv_swap_only=False,
        )

    overlap, max_pip = eqtl_overlap_and_max_pip(inserts, eqtl, variant_pip)
    return pd.DataFrame({
        "eqtl_overlap": overlap,
        "eqtl_max_pip": max_pip,
        "isoqtl_primary_overlap": interval_overlap_flags(
            inserts, primary.loc[primary.index.isin(iso_ids)],
        ),
        "sqtl_primary_overlap": interval_overlap_flags(
            inserts, primary.loc[primary.index.isin(splice_ids)],
        ),
    }, index=inserts.index)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    parser.add_argument("--eqtl-table", required=True, type=Path, help="devBrain mixed cis-eQTL fine-mapping table")
    parser.add_argument("--primary-workbook", required=True, type=Path, help="devBrain ST1.xlsx")
    parser.add_argument("--variant-bim", required=True, type=Path, help="devBrain hg19 PLINK variant reference")
    parser.add_argument("--chain", required=True, type=Path, help="UCSC hg19-to-hg38 liftOver chain")
    parser.add_argument("--hg38-2bit", required=True, type=Path, help="UCSC hg38 reference sequence")
    parser.add_argument("--lift-over", default="liftOver", help="Path to the UCSC liftOver program")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        inserts = read_insert_table(args.inserts)
        features = extract_molecular_qtl_features(
            inserts, args.eqtl_table, args.primary_workbook, args.variant_bim,
            args.chain, args.hg38_2bit, args.lift_over,
        )
        write_tsv(features, args.output)
    except (OSError, ValueError, ImportError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns)} features to {args.output}")


if __name__ == "__main__":
    main()
