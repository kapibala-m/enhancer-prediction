"""Read and publish insert-level feature tables."""

import csv
import gzip
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd


INSERT_LENGTH = 270
INSERT_ID = "insert_name"
ACTIVE_LABEL = "is_active"
COORDINATES = ("insert_chrom", "insert_start", "insert_end")
INSERT_DTYPES = {
    INSERT_ID: "string",
    "insert_chrom": "string",
    "insert_start": "Int64",
    "insert_end": "Int64",
}


def read_tsv_columns(
    path: Path,
    columns: list[str] | None,
    dtypes: dict[str, str] | str,
    *,
    keep_default_na: bool = True,
) -> pd.DataFrame:
    open_table = gzip.open if path.suffix == ".gz" else open
    with open_table(path, "rt", encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, delimiter="\t"), [])
        missing = set(columns or ()) - set(header)
        if len(set(header)) != len(header):
            raise ValueError(f"{path.name} has duplicate column names")
        if missing:
            raise ValueError(f"{path.name} is missing columns {sorted(missing)}")
        stream.seek(0)
        return pd.read_csv(
            stream, sep="\t", usecols=columns, dtype=dtypes, keep_default_na=keep_default_na
        )


def unique_insert_ids(values: pd.Series | pd.Index, source: str, *, name: str) -> pd.Index:
    ids = pd.Index(values, dtype="string", name=name)
    if ids.empty or ids.hasnans or (ids.str.strip() == "").any():
        raise ValueError(f"{source} has empty or missing insert IDs")
    if ids.has_duplicates:
        raise ValueError(f"{source} has duplicate insert IDs")
    return ids


def index_insert_table(table: pd.DataFrame, source: str) -> pd.DataFrame:
    ids = unique_insert_ids(table[INSERT_ID], source, name=INSERT_ID)
    chromosomes = table["insert_chrom"].str.strip()
    widths = table["insert_end"] - table["insert_start"]
    valid = (
        chromosomes.ne("")
        & table["insert_start"].ge(0)
        & widths.eq(INSERT_LENGTH)
    ).fillna(False)
    if not valid.all():
        raise ValueError(f"{source} has {(~valid).sum()} inserts with invalid 270-bp coordinates")
    return table.drop(columns=INSERT_ID).assign(insert_chrom=chromosomes).set_axis(ids)


def read_insert_table(path: Path, *extra_columns: str) -> pd.DataFrame:
    fields = [INSERT_ID, *COORDINATES, *extra_columns]
    dtypes = {**INSERT_DTYPES, **dict.fromkeys(extra_columns, "string")}
    table = read_tsv_columns(path, fields, dtypes, keep_default_na=False)
    return index_insert_table(table[fields], path.name)


def require_primary_chromosomes(chromosomes: pd.Series) -> None:
    """Check the chromosome names used to form the primary MPRA splits."""
    if not chromosomes.str.fullmatch(r"chr(?:[1-9]|1[0-9]|2[0-2]|X|Y)", na=False).all():
        raise ValueError("Primary MPRA models require hg38 names chr1 through chr22, chrX, or chrY")


def parse_active_labels(labels: pd.Series) -> pd.Series:
    """Read the published binary activity calls from numeric or Boolean fields."""
    text = labels.astype("string").str.strip().str.lower()
    values = pd.to_numeric(text.replace({"true": "1", "false": "0"}), errors="coerce")
    if not values.isin([0, 1]).all():
        raise ValueError(f"{ACTIVE_LABEL} must contain binary activity calls (0/1 or False/True)")
    return values.astype(bool)


def require_track_files(paths: Iterable[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing track files: {', '.join(missing)}")


@contextmanager
def open_hg38_bigwig(
    path: Path, inserts: pd.DataFrame, *, allow_missing_chromosomes: bool = False
):
    """Open a BigWig after checking that it covers the coordinate ranges."""
    try:
        import pybigtools
    except ImportError as error:
        raise ValueError("Reading BigWigs requires pybigtools 0.3 or later") from error

    try:
        with pybigtools.open(str(path)) as track:
            if not track.is_bigwig:
                raise ValueError(f"{path.name} is not a BigWig")
            chrom_sizes = track.chroms()
            if chrom_sizes.get("chr1") != 248_956_422:
                raise ValueError(f"{path.name} does not have the hg38 chr1 length")
            sizes = inserts["insert_chrom"].map(chrom_sizes)
            in_bounds = inserts["insert_end"].le(sizes).fillna(False)
            if allow_missing_chromosomes:
                in_bounds |= sizes.isna()
            if not in_bounds.all():
                raise ValueError(f"{path.name} cannot cover the coordinates of {(~in_bounds).sum()} inserts")
            yield track
    except pybigtools.BBIReadError as error:
        raise ValueError(f"{path.name}: {error}") from error


def finite_signal_mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return finite.mean() if finite.size else np.nan


def bed_overlap_flags(inserts: pd.DataFrame, path: Path) -> np.ndarray:
    """Flag inserts that intersect any outer BED interval by at least one base."""
    regions = pd.read_csv(
        path, sep="\t", header=None, names=["chrom", "start", "end"], usecols=[0, 1, 2],
        dtype={"chrom": "string", "start": "int64", "end": "int64"}, keep_default_na=False,
    )
    valid = regions["chrom"].str.strip().ne("") & regions["start"].ge(0) & regions["end"].gt(regions["start"])
    if not valid.all():
        raise ValueError(f"{path.name} contains invalid BED intervals")
    return interval_overlap_flags(inserts, regions)


def interval_overlap_flags(inserts: pd.DataFrame, regions: pd.DataFrame) -> np.ndarray:
    """Flag overlaps with half-open intervals in the chrom, start, and end columns."""
    flags = np.zeros(len(inserts), dtype=bool)
    insert_groups = inserts.groupby("insert_chrom", sort=False).indices
    for chrom, peaks in regions.sort_values("start").groupby("chrom", sort=False):
        positions = insert_groups.get(chrom)
        if positions is None:
            continue
        queries = inserts.iloc[positions]
        last = np.searchsorted(peaks["start"], queries["insert_end"].to_numpy(dtype=np.int64), side="left") - 1
        # A shorter nested peak can end earlier than the preceding outer peak.
        furthest_end = np.maximum.accumulate(peaks["end"].to_numpy())
        flags[positions] = (last >= 0) & (
            furthest_end[np.maximum(last, 0)] > queries["insert_start"].to_numpy(dtype=np.int64)
        )
    return flags


def validate_output_path(path: Path) -> None:
    if not path.name.endswith((".tsv", ".tsv.gz")):
        raise ValueError("--output must end in .tsv or .tsv.gz")
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Output already exists at {path}")


@contextmanager
def new_result_directory(path: Path, filenames: Iterable[str]):
    """Reserve a new run directory and remove its outputs if writing fails."""
    path.mkdir(parents=True)
    try:
        yield
    except BaseException:
        for filename in filenames:
            (path / filename).unlink(missing_ok=True)
        path.rmdir()
        raise


def write_tsv(table: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False) as f:
        temporary = Path(f.name)
    try:
        if path.suffix == ".gz":
            stream = gzip.open(temporary, "wt", encoding="utf-8", newline="", compresslevel=6)
        else:
            stream = temporary.open("w", encoding="utf-8", newline="")
        with stream:
            table.to_csv(stream, sep="\t", lineterminator="\n")
        # Publish the completed file without replacing an existing destination.
        path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
