"""Train binary classifiers on the supplied primary MPRA activity labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from enhancer_prediction.assemble import DEFAULT_MANIFEST, MOTIF_FAMILY
from enhancer_prediction.io import ACTIVE_LABEL
from enhancer_prediction.models._tabular import (
    HGB_TREE_PARAMS,
    N_FOLDS,
    SEQUENCE_FAMILY,
    load_training_data,
    preprocess_fold,
    write_tabular_results,
)


ESTIMATORS = {
    "logistic": (LogisticRegression, {"C": 1.0, "solver": "lbfgs", "max_iter": 1000}),
    "hgb": (HistGradientBoostingClassifier, {"loss": "log_loss", **HGB_TREE_PARAMS}),
}


def input_columns(groups: np.ndarray) -> dict[str, np.ndarray | slice]:
    return {
        "sequence_only": groups == SEQUENCE_FAMILY,
        "nonmotif": groups != MOTIF_FAMILY,
        "full": slice(None),
    }


def fit_classifier_fold(
    fold: int, x: np.ndarray, y: np.ndarray, groups: np.ndarray, tr: np.ndarray, va: np.ndarray,
    model: str, threads: int,
) -> np.ndarray:
    estimator_class, parameters = ESTIMATORS[model]
    probabilities = []
    with threadpool_limits(limits=threads):
        z_train, z_valid, indicators = preprocess_fold(x[tr], x[va])
        inputs = input_columns(np.r_[groups, groups[indicators]])
        for name, keep in inputs.items():
            estimator = estimator_class(**parameters)
            estimator.fit(z_train[:, keep], y[tr])
            if model == "logistic" and estimator.n_iter_[0] >= estimator.max_iter:
                raise ValueError(f"Logistic regression reached its iteration limit for {name} in fold {fold}")
            probabilities.append(estimator.predict_proba(z_valid[:, keep])[:, 1])
    print(f"Fold {fold}: {len(va):,} validation predictions for each input", flush=True)
    return np.column_stack(probabilities)


def fit_classifier(
    metadata: pd.DataFrame, x: np.ndarray, groups: np.ndarray, model: str, threads: int,
    *, fold_jobs: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return binary ranking metrics and probabilities for each development insert."""
    target = metadata[ACTIVE_LABEL].to_numpy()
    if not np.isin(target, [0, 1]).all():
        raise ValueError(f"{ACTIVE_LABEL} must contain only 0 and 1")
    y = target.astype(np.uint8)
    splits = list(GroupKFold(N_FOLDS).split(x, groups=metadata["chrom"]))
    for fold, (tr, va) in enumerate(splits):
        if np.unique(y[tr]).size != 2 or np.unique(y[va]).size != 2:
            raise ValueError(f"Fold {fold} needs both {ACTIVE_LABEL} classes in training and validation")

    inputs = input_columns(groups)
    predictions = np.full((len(y), len(inputs)), np.nan)
    folds = np.empty(len(y), dtype=int)
    fold_results = Parallel(n_jobs=min(fold_jobs, N_FOLDS))(
        delayed(fit_classifier_fold)(fold, x, y, groups, tr, va, model, threads)
        for fold, (tr, va) in enumerate(splits)
    )
    for fold, ((_, va), values) in enumerate(zip(splits, fold_results, strict=True)):
        folds[va] = fold
        predictions[va] = values
    if not np.isfinite(predictions).all():
        raise ValueError("Cross-validation did not produce finite probabilities for every development insert")

    rows = []
    scopes = [(str(fold), va) for fold, (_, va) in enumerate(splits)]
    scopes.append(("OOF", slice(None)))
    for fold, selected in scopes:
        truth = y[selected]
        for column, (name, keep) in enumerate(inputs.items()):
            probability = predictions[selected, column]
            rows.append({
                "model": model,
                "cv_fold": fold,
                "input": name,
                "n_features": groups[keep].size,
                "n": truth.size,
                "positive_n": int(truth.sum()),
                "positive_fraction": float(truth.mean()),
                "AUROC": roc_auc_score(truth, probability),
                "AP": average_precision_score(truth, probability),
            })
    metrics = pd.DataFrame(rows).set_index(["model", "cv_fold", "input"])
    oof = pd.DataFrame(predictions, index=metadata.index, columns=list(inputs))
    return metrics, metadata.assign(is_active=y, cv_fold=folds).join(oof)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="Assembled full feature matrix")
    parser.add_argument("--labels", required=True, type=Path, help="Primary MPRA label TSV with is_active")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, type=Path, help="NB19 feature manifest")
    parser.add_argument("--model", required=True, choices=tuple(ESTIMATORS))
    parser.add_argument("--threads", default=4, type=int, help="Training thread limit per fold")
    parser.add_argument("--fold-jobs", default=1, type=int, help="Number of chromosome folds to fit concurrently")
    parser.add_argument("--output-dir", required=True, type=Path, help="New directory for metrics and OOF probabilities")
    args = parser.parse_args()

    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists at {args.output_dir}")
        if args.threads < 1 or args.fold_jobs < 1:
            raise ValueError("--threads and --fold-jobs must be positive")
        metadata, x, groups = load_training_data(args.matrix, args.labels, args.manifest, target=ACTIVE_LABEL)
        print(f"{args.model} with scikit-learn {sklearn.__version__}: {len(metadata):,} inserts", flush=True)
        metrics, oof = fit_classifier(metadata, x, groups, args.model, args.threads, fold_jobs=args.fold_jobs)
        write_tabular_results(args.output_dir, metrics, oof)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(metrics.xs("OOF", level="cv_fold")[["n_features", "AUROC", "AP"]].to_string())
    print(f"Wrote fold metrics and OOF probabilities to {args.output_dir}")


if __name__ == "__main__":
    main()
