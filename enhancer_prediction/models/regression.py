"""Reproduce the primary MPRA tabular baselines and feature ablations."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from enhancer_prediction.assemble import DEFAULT_MANIFEST
from enhancer_prediction.models._tabular import (
    HGB_TREE_PARAMS,
    N_FOLDS,
    REGRESSION_TARGET as TARGET,
    SEQUENCE_FAMILY,
    load_training_data,
    preprocess_fold,
    write_tabular_results as write_baseline_results,
)


RIDGE_PARAMS = {"alpha": 1000.0, "solver": "lsqr", "max_iter": 5000, "tol": 1e-5}
HGB_PARAMS = {"loss": "squared_error", **HGB_TREE_PARAMS}
ESTIMATORS = {"ridge": (Ridge, RIDGE_PARAMS), "hgb": (HistGradientBoostingRegressor, HGB_PARAMS)}


def feature_sets(groups: np.ndarray, ablation: bool) -> dict[str, tuple[str, ...]]:
    """Keep the original manifest order of the two baselines and the ablation arms."""
    families = tuple(dict.fromkeys(groups))
    inputs = {"sequence_only": (SEQUENCE_FAMILY,), "full": families}
    if ablation:
        for family in families:
            inputs[f"drop::{family}"] = tuple(group for group in families if group != family)
        for family in families:
            if family != SEQUENCE_FAMILY:
                inputs[f"add::{family}"] = (SEQUENCE_FAMILY, family)
    return inputs


def fit_fold(
    fold: int, x: np.ndarray, y: np.ndarray, groups: np.ndarray,
    tr: np.ndarray, va: np.ndarray, inputs: dict[str, tuple[str, ...]],
    model: str, threads: int,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Preprocess once per fold and refit the requested feature sets."""
    started = monotonic()
    estimator_class, parameters = ESTIMATORS[model]
    y_train = y[tr]
    predictions = np.empty((len(va), len(inputs) + 1))
    predictions[:, 0] = y_train.mean()
    print(f"Fold {fold}: {len(tr):,} train, {len(va):,} validation, {len(inputs)} fits", flush=True)
    with threadpool_limits(limits=threads):
        z_train, z_valid, indicators = preprocess_fold(x[tr], x[va])
        processed_groups = np.r_[groups, groups[indicators]]
        for column, (name, families) in enumerate(inputs.items(), 1):
            keep = np.isin(processed_groups, families)
            estimator = estimator_class(**parameters)
            estimator.fit(z_train[:, keep], y_train)
            if model == "ridge" and np.max(estimator.n_iter_) >= RIDGE_PARAMS["max_iter"]:
                raise ValueError(f"Ridge reached its iteration limit for {name} in fold {fold}")
            predictions[:, column] = estimator.predict(z_valid[:, keep])
            if column % 5 == 0:
                print(f"Fold {fold}: {column}/{len(inputs)} fits complete", flush=True)
    print(f"Fold {fold} finished in {monotonic() - started:.1f}s", flush=True)
    return fold, va, predictions


def fit_tabular_models(
    metadata: pd.DataFrame, x: np.ndarray, groups: np.ndarray, model: str, threads: int,
    *, ablation: bool = False, fold_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-fold and pooled MSE and predictions for every development insert."""
    inputs = feature_sets(groups, ablation)
    arms = ("train_mean", *inputs)
    y = metadata[TARGET].to_numpy(dtype=np.float64)
    folds = np.full(len(y), -1, dtype=int)
    predictions = np.full((len(y), len(arms)), np.nan)
    metrics = []
    splits = GroupKFold(N_FOLDS).split(x, groups=metadata["chrom"])
    results = Parallel(n_jobs=min(fold_jobs, N_FOLDS))(
        delayed(fit_fold)(fold, x, y, groups, tr, va, inputs, model, threads)
        for fold, (tr, va) in enumerate(splits)
    )
    for fold, va, values in results:
        folds[va] = fold
        predictions[va] = values
        mse = np.mean((y[va, None] - values) ** 2, axis=0)
        for arm, value in zip(arms, mse, strict=True):
            metrics.append((model, str(fold), arm, len(va), value))

    if (folds < 0).any() or not np.isfinite(predictions).all():
        raise ValueError("Cross-validation did not produce finite predictions for every development insert")
    pooled = np.mean((y[:, None] - predictions) ** 2, axis=0)
    for arm, value in zip(arms, pooled, strict=True):
        metrics.append((model, "OOF", arm, len(y), value))
        if arm in ("train_mean", "sequence_only", "full"):
            print(f"OOF {arm} MSE {value:.12f}", flush=True)
    scores = pd.DataFrame(metrics, columns=["model", "cv_fold", "input", "n", "MSE"])
    oof = pd.DataFrame(predictions, index=metadata.index, columns=arms)
    return scores.set_index(["model", "cv_fold", "input"]), metadata.assign(cv_fold=folds).join(oof)


def summarize_ablation(scores: pd.DataFrame, groups: np.ndarray) -> pd.DataFrame:
    """Measure removal loss against full X and addition gain against sequence-only X."""
    mse = scores.reset_index().pivot(index="cv_fold", columns="input", values="MSE")
    pooled = mse.loc["OOF"]
    folds = mse.drop(index="OOF")
    full, sequence = pooled["full"], pooled["sequence_only"]
    rows = []
    for group, count in pd.Series(groups).value_counts(sort=False).items():
        dropped_arm, added_arm = f"drop::{group}", f"add::{group}"
        removed = pooled[dropped_arm]
        added = pooled.get(added_arm, np.nan)
        backward, forward = removed - full, sequence - added
        rows.append({
            "group": group,
            "n_features": count,
            "full_MSE": full,
            "removed_MSE": removed,
            "backward_loss": backward,
            "backward_relative_loss": backward / full if full > 0 else np.nan,
            "backward_positive_folds": int((folds[dropped_arm] > folds["full"]).sum()),
            "sequence_MSE": sequence,
            "added_MSE": added,
            "forward_gain": forward,
            "forward_relative_gain": forward / sequence if sequence > 0 else np.nan,
            "forward_positive_folds": (
                int((folds[added_arm] < folds["sequence_only"]).sum())
                if added_arm in folds else np.nan
            ),
        })
    return pd.DataFrame(rows).set_index("group").sort_values("backward_loss", ascending=False, kind="stable")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="Assembled full feature matrix")
    parser.add_argument("--labels", required=True, type=Path, help="Primary MPRA label TSV")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path, help="NB19 feature manifest")
    parser.add_argument("--model", required=True, choices=tuple(ESTIMATORS))
    parser.add_argument("--threads", default=4, type=int, help="Training thread limit per fold")
    parser.add_argument("--fold-jobs", default=1, type=int, help="Number of chromosome folds to fit concurrently")
    parser.add_argument(
        "--ablation", action="store_true",
        help="Remove one group at a time from the full matrix and add each non-sequence group to sequence-only input",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for metrics and OOF predictions")
    args = parser.parse_args()

    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists at {args.output_dir}")
        if args.threads < 1 or args.fold_jobs < 1:
            raise ValueError("--threads and --fold-jobs must be positive")
        metadata, x, groups = load_training_data(args.matrix, args.labels, args.manifest)
        print(
            f"{args.model} with scikit-learn {sklearn.__version__}: {len(metadata):,} inserts, "
            f"{np.count_nonzero(groups == SEQUENCE_FAMILY)} sequence features, {x.shape[1]:,} full features",
            flush=True,
        )
        scores, oof = fit_tabular_models(
            metadata, x, groups, args.model, args.threads,
            ablation=args.ablation, fold_jobs=args.fold_jobs,
        )
        summary = summarize_ablation(scores, groups) if args.ablation else None
        write_baseline_results(args.output_dir, scores, oof, summary)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Wrote fold metrics and OOF predictions to {args.output_dir}")


if __name__ == "__main__":
    main()
