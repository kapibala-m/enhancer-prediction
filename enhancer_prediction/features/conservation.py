"""Extract the five NB05 conservation features retained in the NB19 matrix."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from enhancer_prediction.io import (
    INSERT_LENGTH,
    read_insert_table,
    unique_insert_ids,
    validate_output_path,
    write_tsv,
)


INSERT_ID = "insert_name"
FEATURE_COLUMNS = ("phyloP_mean", "phyloP_std", "phyloP_q05", "phyloP_q95", "phastCons_mean")


def _read_bigwig(path: Path, inserts: pd.DataFrame) -> np.ndarray:
    try:
        import pyBigWig
    except ImportError as error:
        raise ValueError("Reading BigWig tracks requires pyBigWig in the current Python environment") from error

    # BigWig stores float32 scores. The archive keeps those values at their stored precision.
    values = np.empty((len(inserts), INSERT_LENGTH), dtype=np.float32)
    with pyBigWig.open(str(path)) as track:
        for i, (chrom, start, end) in enumerate(inserts.itertuples(index=False, name=None)):
            values[i] = track.values(chrom, int(start), int(end))
    return values


def _write_base_scores(path: Path, inserts: pd.DataFrame, phylop: np.ndarray, phastcons: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False) as f:
        temporary = Path(f.name)
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(
                stream, insert_name=inserts.index.to_numpy(dtype=str),
                coordinates=inserts.to_numpy(dtype=str), phyloP=phylop, phastCons=phastcons,
            )
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def _read_base_scores(path: Path, inserts: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        ids = unique_insert_ids(pd.Index(archive[INSERT_ID]), path.name, name=INSERT_ID)
        positions = ids.get_indexer(inserts.index)
        if len(ids) != len(inserts) or (positions < 0).any():
            raise ValueError(f"{path.name} and the insert table have different insert IDs")
        expected_shape = (len(ids), INSERT_LENGTH)
        phylop, phastcons = archive["phyloP"], archive["phastCons"]
        if phylop.shape != expected_shape or phastcons.shape != expected_shape:
            raise ValueError(f"{path.name} must contain {INSERT_LENGTH} scores per insert and track")
        coordinates = archive["coordinates"]
        if coordinates.shape != inserts.shape or not np.array_equal(
            coordinates[positions], inserts.to_numpy(dtype=str)
        ):
            raise ValueError(f"{path.name} and the insert table have different coordinates")
        return phylop[positions], phastcons[positions]


def _summarize(phylop: np.ndarray, phastcons: np.ndarray) -> tuple[float, ...]:
    # Match NB05's float64 reductions on finite values. Leave unobserved tracks missing.
    x = np.asarray(phylop, dtype=np.float64)
    y = np.asarray(phastcons, dtype=np.float64)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]

    if x.size:
        q05, q95 = np.quantile(x, [0.05, 0.95])
        phylop_features = (x.mean(), x.std(ddof=0), q05, q95)
    else:
        phylop_features = (np.nan, np.nan, np.nan, np.nan)
    return (*phylop_features, y.mean() if y.size else np.nan)


def extract_conservation_features(
    ids: pd.Index, phylop: np.ndarray, phastcons: np.ndarray
) -> pd.DataFrame:
    """Summarize two aligned insert-by-base score arrays in insert ID order."""
    rows = [_summarize(x, y) for x, y in zip(phylop, phastcons, strict=True)]
    return pd.DataFrame(rows, index=ids, columns=FEATURE_COLUMNS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inserts", required=True, type=Path, help="TSV with insert IDs and hg38 coordinates")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--tracks", nargs=2, type=Path, metavar=("PHYLOP_BW", "PHASTCONS_BW"))
    inputs.add_argument("--scores", type=Path, help="Insert-level base scores exported to .npz")
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument("--output", type=Path, help="New feature table ending in .tsv or .tsv.gz")
    outputs.add_argument("--export-scores", type=Path, help="Export an insert-only .npz from --tracks")
    args = parser.parse_args()

    try:
        if args.export_scores:
            if not args.tracks or args.export_scores.suffix != ".npz":
                raise ValueError("--export-scores requires --tracks and a new .npz output path")
            if args.export_scores.exists() or args.export_scores.is_symlink():
                raise FileExistsError(f"Output already exists at {args.export_scores}")
        else:
            validate_output_path(args.output)

        inserts = read_insert_table(args.inserts)
        if args.tracks:
            phylop = _read_bigwig(args.tracks[0], inserts)
            phastcons = _read_bigwig(args.tracks[1], inserts)
        else:
            phylop, phastcons = _read_base_scores(args.scores, inserts)

        if args.export_scores:
            _write_base_scores(args.export_scores, inserts, phylop, phastcons)
            print(f"Wrote base scores for {len(inserts):,} inserts to {args.export_scores}")
        else:
            features = extract_conservation_features(inserts.index, phylop, phastcons)
            write_tsv(features, args.output)
            print(f"Wrote {len(features):,} inserts and {len(features.columns):,} features to {args.output}")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
