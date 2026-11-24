"""Input tables and chromosome partitions shared by NB21 training and evaluation."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from enhancer_prediction.assemble import MATRIX_ID, read_manifest
from enhancer_prediction.io import (
    COORDINATES,
    INSERT_ID,
    index_insert_table,
    read_insert_table,
    read_tsv_columns,
    require_primary_chromosomes,
    unique_insert_ids,
)


CHROM, START, END = COORDINATES
TARGET = "rna_dna_ratio"
FOLDS = range(4)
SEED = 42
FOLD_SEED = 20261108
FIT = "A_sequence_fit"
STOP = "A_early_stop"
CORRECTION = "B_correction"
DEVELOPMENT = "chr3_development"
ROLES = (FIT, STOP, CORRECTION, DEVELOPMENT)
SHUFFLE_SEEDS = (314159, 271828, 161803)
SYNTHETIC_STRENGTHS = (0.0, 0.05, 0.15)
BLOCK_BP = 1_000_000
BOOTSTRAP_REPS = 2000
BOOTSTRAP_SEED = 8675309

PANEL_FAMILIES = {"ATAC": "ATAC_Trevino_NB06", "DNase": "DNase", "Histone": "histone"}


def seed_number(*parts: str | int) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def signal_panels(manifest_path: Path) -> dict[str, list[str]]:
    manifest = read_manifest(manifest_path)
    groups = {
        panel: manifest.loc[manifest["family"].eq(family), "output_column"].tolist()
        for panel, family in PANEL_FAMILIES.items()
    }
    if tuple(map(len, groups.values())) != (15, 4, 6):
        raise ValueError("NB21 requires 15 ATAC, 4 DNase and 6 histone signals in the manifest")
    return {"All25": [column for columns in groups.values() for column in columns], **groups}


def development_cohort(table: pd.DataFrame) -> pd.DataFrame:
    require_primary_chromosomes(table[CHROM])
    dev = table.loc[table[CHROM].ne("chr4")].copy()
    dev["split"] = np.where(dev[CHROM].eq("chr3"), "chr3", "train")
    if dev["split"].eq("chr3").sum() < 2 or not dev["split"].eq("train").any():
        raise ValueError("NB21 needs training chromosomes and at least two chr3 inserts")
    return dev


def numeric_inputs(frame: pd.DataFrame, source: str) -> pd.DataFrame:
    converted = frame.apply(pd.to_numeric, errors="raise")
    values = converted.to_numpy(float)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{source} has missing, nonfinite or negative development values")
    return converted


def load_evaluation_data(
    labels_path: Path, matrix_path: Path, columns: list[str],
) -> pd.DataFrame:
    labels = read_insert_table(labels_path, TARGET)
    dev = development_cohort(labels)
    dev[TARGET] = numeric_inputs(dev[[TARGET]], labels_path.name)[TARGET]
    matrix = read_tsv_columns(matrix_path, [MATRIX_ID, *columns], "string", keep_default_na=False)
    matrix.index = unique_insert_ids(matrix.pop(MATRIX_ID), matrix_path.name, name=INSERT_ID)
    if len(matrix) != len(labels) or not labels.index.isin(matrix.index).all():
        raise ValueError("The brain25 matrix and primary labels have different insert IDs")
    signals = numeric_inputs(matrix.loc[dev.index, columns], matrix_path.name)
    if signals.loc[dev["split"].eq("train")].nunique().le(1).any():
        raise ValueError("Every brain25 signal must vary on the training chromosomes")
    return pd.concat([dev, signals], axis=1)


def balanced_folds(train: pd.DataFrame) -> dict[str, int]:
    sizes = train.groupby(CHROM).size().to_dict()
    ordered = sorted(sizes, key=lambda chrom: (-sizes[chrom], seed_number(FOLD_SEED, chrom)))
    loads, numbers = [0] * len(FOLDS), [0] * len(FOLDS)
    mapping = {}
    for chrom in ordered:
        fold = min(FOLDS, key=lambda f: (loads[f], numbers[f], f))
        mapping[chrom] = fold
        loads[fold] += sizes[chrom]
        numbers[fold] += 1
    if min(numbers) < 3:
        raise ValueError("Each B correction fold needs at least three distinct chromosomes")
    return mapping


def stop_chromosomes(frame: pd.DataFrame, fold: int) -> list[str]:
    sizes = frame.groupby(CHROM).size().to_dict()
    target = 0.15 * len(frame)
    seed = seed_number(FOLD_SEED, fold)
    remaining, chosen, count = set(sizes), [], 0
    while count < target and len(remaining) > 1:
        chrom = min(remaining, key=lambda c: (abs(target - count - sizes[c]), seed_number(seed, c)))
        chosen.append(chrom)
        remaining.remove(chrom)
        count += sizes[chrom]
    return chosen


def make_fold_plan(dev: pd.DataFrame, sequences: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = dev["split"].eq("train")
    complement = str.maketrans("ACGT", "TGCA")
    sequence_groups = [
        hashlib.sha256(min(seq, seq.translate(complement)[::-1]).encode()).hexdigest() for seq in sequences
    ]
    outer = dev[[*COORDINATES, "split"]].assign(
        row_index=np.arange(len(dev)), sequence_group=sequence_groups,
        outer_fold=dev[CHROM].map(balanced_folds(dev.loc[train])).fillna(-1).astype(int),
    )
    roles = []
    for fold in FOLDS:
        b = outer["outer_fold"].eq(fold)
        stop = stop_chromosomes(outer.loc[train & ~b], fold)
        role = np.select([~train, b, outer[CHROM].isin(stop)], [DEVELOPMENT, CORRECTION, STOP], default=FIT)
        roles.append(outer[[CHROM, "row_index"]].assign(fold=fold, role=role))
    return outer, pd.concat(roles)


def verify_fold_plan(dev: pd.DataFrame, outer: pd.DataFrame, roles: pd.DataFrame) -> dict[int, pd.Series]:
    if len(outer) != len(dev) or not dev.index.isin(outer.index).all():
        raise ValueError("The sequence run and development inputs have different insert IDs")
    if not outer[[*COORDINATES, "split"]].equals(dev.loc[outer.index, [*COORDINATES, "split"]]):
        raise ValueError("The sequence run and development inputs disagree on coordinates or splits")
    train = outer["split"].eq("train")
    if (not outer.loc[train, "outer_fold"].isin(FOLDS).all()
            or not outer.loc[~train, "outer_fold"].eq(-1).all()
            or outer.groupby(CHROM)["outer_fold"].nunique().gt(1).any()):
        raise ValueError("A chromosome crosses outer folds or chr3 entered the training pool")
    if set(roles["fold"]) != set(FOLDS):
        raise ValueError("NB21 requires the four chromosome folds")

    aligned = {}
    for fold in FOLDS:
        part = roles.loc[roles["fold"].eq(fold)]
        unique_insert_ids(part.index, f"Fold {fold} roles", name=INSERT_ID)
        if len(part) != len(outer) or not outer.index.isin(part.index).all():
            raise ValueError(f"Fold {fold} roles have different insert IDs")
        part = part.loc[outer.index]
        role = part["role"]
        b = outer["outer_fold"].eq(fold)
        if (not part[[CHROM, "row_index"]].equals(outer[[CHROM, "row_index"]])
                or set(role) != set(ROLES)
                or not np.array_equal(role.eq(DEVELOPMENT), ~train)
                or not np.array_equal(role.eq(CORRECTION), b)
                or role.groupby(outer[CHROM]).nunique().gt(1).any()):
            raise ValueError(f"Fold {fold} has inconsistent coordinates or roles")
        if role.groupby(outer["sequence_group"]).nunique().gt(1).any():
            raise ValueError(f"Fold {fold} has identical or reverse-complement sequences in different roles")
        if part.loc[b, CHROM].nunique() < 3:
            raise ValueError(f"Fold {fold} B correction needs at least three chromosomes")
        aligned[fold] = role
    return aligned


def read_fold_plan(directory: Path, dev: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, pd.Series]]:
    path = directory / "outer_fold_manifest.tsv.gz"
    outer_types = {
        INSERT_ID: "string", CHROM: "string", START: "Int64", END: "Int64", "split": "string",
        "row_index": "int64", "sequence_group": "string", "outer_fold": "int64",
    }
    outer = index_insert_table(read_tsv_columns(path, list(outer_types), outer_types), path.name).sort_values("row_index")
    if not np.array_equal(outer["row_index"], np.arange(len(outer))) or not outer["sequence_group"].str.fullmatch("[0-9a-f]{64}", na=False).all():
        raise ValueError("Invalid row indexes or sequence groups in the saved NB21 fold plan")
    types = {INSERT_ID: "string", CHROM: "string", "row_index": "int64", "fold": "int64", "role": "string"}
    roles = read_tsv_columns(directory / "fold_roles.tsv.gz", list(types), types).set_index(INSERT_ID)
    outer["split"] = outer["split"].astype(dev["split"].dtype)
    return outer, verify_fold_plan(dev, outer, roles)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_sequence_predictions(directory: Path, fold: int, partition: str, ids: pd.Index) -> np.ndarray:
    root = (directory / f"seed_{SEED}" / f"fold_{fold}").resolve()
    receipt = json.loads((root / "complete.json").read_text(encoding="utf-8"))
    attempt = (root / receipt.get("attempt", ".")).resolve()
    path = (attempt / f"sequence_{partition}_predictions.tsv.gz").resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Fold {fold} receipt points outside its directory")
    if sha256_file(path) != receipt["artifacts"].get(path.name):
        raise ValueError(f"Fold {fold} {partition} predictions differ from the completion receipt")
    fields = {INSERT_ID: "string", "y_pred": "float64"}
    frame = read_tsv_columns(path, list(fields), fields)
    frame.index = unique_insert_ids(frame.pop(INSERT_ID), path.name, name=INSERT_ID)
    if len(frame) != len(ids) or not ids.isin(frame.index).all():
        raise ValueError(f"Fold {fold} {partition} predictions and roles have different insert IDs")
    values = frame.loc[ids, "y_pred"].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Fold {fold} has nonfinite {partition} predictions")
    return values
