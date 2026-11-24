"""Extract the JASPAR motif RMA features retained from NB04."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from enhancer_prediction.io import INSERT_LENGTH, read_tsv_columns, unique_insert_ids, validate_output_path, write_tsv


MOTIFS_PER_BATCH = 25
MPRA_BACKGROUND = "A 2.745e-01\nC 2.255e-01\nG 2.255e-01\nT 2.745e-01\n"


def read_insert_sequences(path: Path) -> pd.Series:
    """Read the original FASTA sequences and preserve the master insert order."""
    columns = ["insert_name", "sequence_raw"]
    table = read_tsv_columns(path, columns, "string", keep_default_na=False)
    ids = unique_insert_ids(table["insert_name"], path.name, name="insert_name")
    if ids.str.contains(r"\s").any():
        raise ValueError(f"{path.name} contains an insert ID with whitespace")
    sequences = table["sequence_raw"]
    valid = sequences.str.len().eq(INSERT_LENGTH) & sequences.str.fullmatch(r"[ACGTNacgtn]+")
    if not valid.all():
        raise ValueError(f"{path.name} contains invalid {INSERT_LENGTH}-bp insert sequences")
    return sequences.set_axis(ids)


def read_motif_ids(path: Path) -> list[str]:
    """Read motif IDs in the order in which they appear in the MEME library."""
    with path.open(encoding="utf-8") as stream:
        ids = [line.split()[1] for line in stream if line.startswith("MOTIF ")]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path.name} has no motif IDs or has duplicate motif IDs")
    return ids


def read_ama_batch(path: Path, insert_ids: pd.Index, motif_ids: list[str]) -> np.ndarray:
    """Align a complete GFF score batch to the requested insert and motif axes."""
    scores = pd.read_csv(
        path, sep="\t", header=None, usecols=[0, 5, 8], names=["insert_name", "score", "motif_id"],
        dtype={"insert_name": "string", "score": "float64", "motif_id": "string"},
        keep_default_na=False,
    )
    shape = (len(insert_ids), len(motif_ids))
    rows = insert_ids.get_indexer(scores["insert_name"])
    cols = pd.Index(motif_ids).get_indexer(scores["motif_id"])
    if len(scores) != shape[0] * shape[1] or (rows < 0).any() or (cols < 0).any():
        raise ValueError(f"{path.name} does not contain scores for the expected inserts and motifs")
    values = np.full(shape, np.nan)
    values[rows, cols] = scores["score"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError(f"{path.name} has missing, duplicate, or invalid RMA scores")

    # NB04 read each wide batch back from TSV before assembling the final matrix.
    # Repeat that decimal conversion in memory to preserve the saved float values.
    wide = pd.DataFrame(values, index=insert_ids, columns=motif_ids)
    return pd.read_csv(StringIO(wide.to_csv(sep="\t")), sep="\t", index_col=0).to_numpy()


def extract_motif_rma_features(
    sequences: pd.Series, library: Path, ama: str = "ama", jobs: int = 1
) -> pd.DataFrame:
    """Score the assay sequences with the NB04 AMA background and motif batches."""
    motif_ids = read_motif_ids(library)
    values = np.empty((len(sequences), len(motif_ids)), dtype=np.float64)
    with TemporaryDirectory(prefix="motif_rma_") as scratch:
        directory = Path(scratch)
        fasta = directory / "inserts.fa"
        background = directory / "background.txt"
        with fasta.open("w", encoding="ascii", newline="\n") as stream:
            for insert_id, sequence in sequences.items():
                stream.write(f">{insert_id}\n{sequence}\n")
        background.write_text(MPRA_BACKGROUND, encoding="ascii")

        def score_batch(start: int) -> tuple[int, np.ndarray]:
            batch = motif_ids[start:start + MOTIFS_PER_BATCH]
            long_scores = directory / f"batch_{start}.gff"
            command = [ama, "--o-format", "gff", "--scoring", "max-odds", "--rma"]
            for motif in batch:
                command.extend(["--motif", motif])
            command.extend([str(library), str(fasta), str(background)])
            with long_scores.open("wb") as stream:
                subprocess.run(command, stdout=stream, stderr=subprocess.PIPE, text=True, check=True)
            scores = read_ama_batch(long_scores, sequences.index, batch)
            long_scores.unlink()
            return start, scores

        starts = range(0, len(motif_ids), MOTIFS_PER_BATCH)
        with ThreadPoolExecutor(max_workers=jobs) as workers:
            for start, scores in workers.map(score_batch, starts):
                values[:, start:start + scores.shape[1]] = scores
    return pd.DataFrame(values, index=sequences.index, columns=motif_ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="MPRA master TSV with insert_name and sequence_raw")
    parser.add_argument("--motifs", required=True, type=Path, help="JASPAR MEME motif library")
    parser.add_argument("--ama", default="ama", help="Path to the MEME Suite AMA command")
    parser.add_argument("--jobs", type=int, default=1, help="Number of AMA batches to run concurrently")
    parser.add_argument("--output", required=True, type=Path, help="New feature table ending in .tsv or .tsv.gz")
    args = parser.parse_args()

    try:
        validate_output_path(args.output)
        sequences = read_insert_sequences(args.inserts)
        features = extract_motif_rma_features(sequences, args.motifs, args.ama, args.jobs)
        write_tsv(features, args.output)
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip() or str(error))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")


if __name__ == "__main__":
    main()
