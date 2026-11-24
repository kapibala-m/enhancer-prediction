"""Shared input, preprocessing, and results for the tabular MPRA models."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from enhancer_prediction.assemble import MATRIX_ID, read_manifest
from enhancer_prediction.io import (
    ACTIVE_LABEL,
    new_result_directory,
    parse_active_labels,
    read_tsv_columns,
    require_primary_chromosomes,
    unique_insert_ids,
    write_tsv,
)


REGRESSION_TARGET = "rna_dna_ratio"
SEQUENCE_FAMILY = "sequence"
HOLDOUT_CHROMOSOMES = ("chr3", "chr4")
N_FOLDS = 4
Z_CAP = 10.0

HGB_TREE_PARAMS = {
    "learning_rate": 0.05,
    "max_iter": 400,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "max_bins": 64,
    "early_stopping": False,
    "random_state": 42,
    "categorical_features": None,
}


def load_training_data(
    matrix_path: Path, labels_path: Path, manifest_path: Path, *,
    target: str = REGRESSION_TARGET, excluded_chromosomes: tuple[str, ...] = HOLDOUT_CHROMOSOMES,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Align features and labels, then select the development chromosomes in matrix order."""
    manifest = read_manifest(manifest_path)
    features = manifest["output_column"].tolist()
    groups = manifest["family"].to_numpy(dtype=str)
    is_sequence = groups == SEQUENCE_FAMILY
    if not is_sequence.any() or is_sequence.all():
        raise ValueError("The manifest must include sequence and other feature columns")

    matrix = read_tsv_columns(matrix_path, [MATRIX_ID, *features], {MATRIX_ID: "string"})
    matrix.index = unique_insert_ids(matrix[MATRIX_ID], matrix_path.name, name=MATRIX_ID)
    labels = read_tsv_columns(
        labels_path, ["insert_name", "insert_chrom", target], "string", keep_default_na=False,
    )
    labels.index = unique_insert_ids(labels["insert_name"], labels_path.name, name=MATRIX_ID)
    if len(matrix) != len(labels) or not matrix.index.isin(labels.index).all():
        raise ValueError("The feature matrix and primary labels have different insert IDs")
    labels = labels.reindex(matrix.index).rename(columns={"insert_chrom": "chrom"})
    labels["chrom"] = labels["chrom"].str.strip()
    require_primary_chromosomes(labels["chrom"])
    development = ~labels["chrom"].isin(excluded_chromosomes)
    train = labels.loc[development, ["chrom", target]].copy()
    if target == ACTIVE_LABEL:
        train[target] = parse_active_labels(train[target])
    else:
        # Python float conversion preserves the archived regression label values.
        train[target] = train[target].map(float)
    x = matrix.loc[train.index, features].to_numpy(dtype=np.float64)
    if np.isinf(x).any() or not np.isfinite(train[target]).all():
        raise ValueError("Development features contain infinity or targets contain nonfinite values")
    return train, x, groups


def preprocess_fold(
    x_train: np.ndarray, x_valid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation and scaling on the training side of a fold."""
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    scaler = StandardScaler()
    train = scaler.fit_transform(imputer.fit_transform(x_train))
    valid = scaler.transform(imputer.transform(x_valid))
    return np.clip(train, -Z_CAP, Z_CAP), np.clip(valid, -Z_CAP, Z_CAP), imputer.indicator_.features_


def write_tabular_results(
    output_dir: Path, scores: pd.DataFrame, oof: pd.DataFrame, summary: pd.DataFrame | None = None,
) -> None:
    tables = {"metrics.tsv": scores, "oof_predictions.tsv.gz": oof}
    if summary is not None:
        tables["ablation_summary.tsv"] = summary
    with new_result_directory(output_dir, tables):
        for filename, table in tables.items():
            write_tsv(table, output_dir / filename)
