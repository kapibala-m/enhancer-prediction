"""Reproduce the full-feature HGB benchmark on the fixed chr3 split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

from enhancer_prediction.assemble import DEFAULT_MANIFEST
from enhancer_prediction.io import new_result_directory, write_tsv
from enhancer_prediction.models._tabular import HGB_TREE_PARAMS, REGRESSION_TARGET, load_training_data


def evaluate_chr3(metadata: pd.DataFrame, x: np.ndarray, threads: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = metadata["chrom"].eq("chr3").to_numpy(dtype=bool)
    if not (~valid).any() or valid.sum() < 2:
        raise ValueError("The benchmark needs training rows and at least two chr3 validation rows")
    y = metadata[REGRESSION_TARGET].to_numpy(dtype=np.float64)
    # The fixed-split notebook used float32 features and HGB's native missing-value handling.
    with threadpool_limits(limits=threads):
        estimator = HistGradientBoostingRegressor(loss="squared_error", **HGB_TREE_PARAMS)
        estimator.fit(x[~valid].astype(np.float32), y[~valid])
        prediction = estimator.predict(x[valid].astype(np.float32))
    scores = pd.DataFrame([{
        "split": "validation_chr3",
        "n": len(prediction),
        "n_features": x.shape[1],
        "MSE": np.mean((y[valid] - prediction) ** 2),
        "Pearson_r": np.corrcoef(y[valid], prediction)[0, 1],
    }]).set_index("split")
    return scores, metadata.loc[valid].assign(prediction=prediction)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True, help="Assembled full feature matrix")
    parser.add_argument("--labels", type=Path, required=True, help="Primary MPRA label TSV")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for chr3 results")
    args = parser.parse_args()
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        metadata, x, _ = load_training_data(
            args.matrix, args.labels, args.manifest, excluded_chromosomes=("chr4",),
        )
        metrics, predictions = evaluate_chr3(metadata, x, args.threads)
        tables = {"metrics.tsv": metrics, "predictions.tsv.gz": predictions}
        with new_result_directory(args.output_dir, tables):
            for name, table in tables.items():
                write_tsv(table, args.output_dir / name)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(metrics.to_string())


if __name__ == "__main__":
    main()
