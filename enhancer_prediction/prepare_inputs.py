"""Prepare insert sequences and primary cortical activity labels."""

import argparse
from contextlib import closing
from pathlib import Path

import pandas as pd

from enhancer_prediction.io import (
    COORDINATES,
    INSERT_DTYPES,
    INSERT_ID,
    INSERT_LENGTH,
    index_insert_table,
    new_result_directory,
    read_insert_table,
    write_tsv,
)


LABEL_FIELDS = ("rna_dna_ratio", "is_active", "is_silencer")


def load_primary_labels(path: Path) -> pd.DataFrame:
    if path.suffix == ".xlsx":
        fields = [INSERT_ID, *COORDINATES, *LABEL_FIELDS]
        table = pd.read_excel(path, usecols=fields, dtype=INSERT_DTYPES)
        return index_insert_table(table[fields], path.name)
    return read_insert_table(path, *LABEL_FIELDS)


def reference_sequences(inserts: pd.DataFrame, genome_path: Path) -> pd.DataFrame:
    import py2bit

    coordinates = inserts[list(COORDINATES)]
    with closing(py2bit.open(str(genome_path), True)) as genome:
        if genome.chroms("chr1") != 248_956_422:
            raise ValueError(f"{genome_path.name} does not have the hg38 chr1 length")
        raw = pd.Series(
            [
                genome.sequence(str(chrom), int(start), int(end))
                for chrom, start, end in coordinates.itertuples(index=False, name=None)
            ],
            index=inserts.index,
            dtype="string",
        )
    if not raw.str.len().eq(INSERT_LENGTH).fillna(False).all():
        raise ValueError("The reference must supply 270 bases for every insert")
    sequence = raw.str.upper()
    return coordinates.assign(
        sequence_raw=raw, sequence=sequence, sequence_length=sequence.str.len(), n_count=sequence.str.count("N"),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Published Data S1 workbook or primary label TSV")
    parser.add_argument("--reference", type=Path, required=True, help="UCSC hg38.2bit with soft masking")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the prepared tables")
    args = parser.parse_args()
    try:
        labels = load_primary_labels(args.primary)
        sequences = reference_sequences(labels, args.reference)
        tables = {"primary_y.tsv.gz": labels, "mpra_sequence_master.tsv.gz": sequences}
        with new_result_directory(args.output_dir, tables):
            for name, table in tables.items():
                write_tsv(table, args.output_dir / name)
    except (ImportError, OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Wrote {len(labels):,} inserts and labels to {args.output_dir}")


if __name__ == "__main__":
    main()
