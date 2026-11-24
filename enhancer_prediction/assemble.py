"""Assemble insert-level feature tables in the NB19 manifest order."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from enhancer_prediction.io import read_tsv_columns, unique_insert_ids, validate_output_path, write_tsv


DEFAULT_MANIFEST = Path(__file__).with_name("feature_manifest.tsv")
MATRIX_ID = "enhancer_id"
MOTIF_FAMILY = "motif_RMA"


def read_manifest(path: Path, *, include_motif: bool = True) -> pd.DataFrame:
    """Read the selected features from a portable or historical NB19 manifest."""
    manifest = read_tsv_columns(path, None, "string", keep_default_na=False)
    if "source_file" not in manifest and "source_path" in manifest:
        manifest["source_file"] = (
            manifest["source_path"].str.replace("\\", "/", regex=False).str.rsplit("/", n=1).str[-1]
        )
    fields = ["family", "source_file", "source_id_column", "source_column", "output_column"]
    missing = set([*fields, "default_candidate"]) - set(manifest.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns {sorted(missing)}")

    flags = manifest["default_candidate"].str.lower().map(
        {"true": True, "false": False, "1": True, "0": False}
    )
    if flags.isna().any():
        raise ValueError(f"{path.name} has invalid default_candidate values")
    selected = manifest.loc[flags.eq(True), fields]
    if not include_motif:
        selected = selected.loc[selected["family"].ne(MOTIF_FAMILY)]
    if selected.empty or selected.eq("").any().any():
        raise ValueError(f"{path.name} must specify at least one complete selected feature")
    if selected["source_file"].str.contains(r"[/\\:]|^\.\.?$", regex=True).any():
        raise ValueError(f"{path.name} must use local filenames in source_file")
    outputs = selected["output_column"]
    if outputs.duplicated().any() or outputs.eq(MATRIX_ID).any():
        raise ValueError(f"{path.name} has duplicate or reserved output columns")
    return selected


def read_insert_order(path: Path) -> pd.Index:
    """Read canonical row order from an insert TSV or a headerless BED4."""
    if path.name.endswith((".bed", ".bed.gz")):
        values = pd.read_csv(path, sep="\t", header=None, usecols=[3], dtype={3: "string"})[3]
    else:
        values = read_tsv_columns(path, ["insert_name"], {"insert_name": "string"})["insert_name"]
    return pd.Index(values, name=MATRIX_ID)


def assemble_features(
    inserts: pd.Index, features_dir: Path, manifest: pd.DataFrame
) -> pd.DataFrame:
    """Align each source to inserts, then concatenate the selected feature columns."""
    inserts = unique_insert_ids(inserts, "Canonical insert order", name=MATRIX_ID)
    blocks = []
    for (family, filename, id_column), rows in manifest.groupby(
        ["family", "source_file", "source_id_column"], sort=False
    ):
        path = features_dir / filename
        columns = rows["source_column"].tolist()
        dtypes = {id_column: "string"}
        if family == MOTIF_FAMILY:
            # NB19 reads the motif scores in single precision.
            dtypes.update(dict.fromkeys(columns, "float32"))
        table = read_tsv_columns(path, [id_column, *columns], dtypes)
        ids = unique_insert_ids(table[id_column], path.name, name=MATRIX_ID)
        if not ids.equals(inserts):
            missing = len(inserts.difference(ids))
            extra = len(ids.difference(inserts))
            if missing or extra:
                raise ValueError(f"{path.name} has {missing} missing and {extra} unexpected insert IDs")

        block = table[columns]
        block.index = ids
        block.columns = rows["output_column"].tolist()
        for column in block:
            values = block[column]
            if not is_numeric_dtype(values) or np.isinf(values).any():
                raise ValueError(f"{path.name} has nonnumeric or infinite values for {column}")
        if family == MOTIF_FAMILY and block.isna().any().any():
            raise ValueError(f"{path.name} has missing motif scores")
        blocks.append(block.reindex(inserts, copy=False))

    return pd.concat(blocks, axis=1, copy=False).reindex(
        columns=manifest["output_column"].tolist(), copy=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="Canonical insert TSV or BED4")
    parser.add_argument("--features-dir", required=True, type=Path, help="Folder of extracted feature tables")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path, help="Feature manifest TSV")
    parser.add_argument("--without-motif", action="store_true", help="Build the non-motif matrix")
    parser.add_argument("--output", required=True, type=Path, help="Output .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        manifest = read_manifest(args.manifest, include_motif=not args.without_motif)
        matrix = assemble_features(read_insert_order(args.inserts), args.features_dir, manifest)
        write_tsv(matrix, args.output)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(f"Wrote {len(matrix):,} inserts and {len(matrix.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
