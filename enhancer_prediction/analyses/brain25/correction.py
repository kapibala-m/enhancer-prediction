"""Fit NB21 residual models with chromosome-held-out selection on B."""

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from enhancer_prediction.analyses.brain25.protocol import SEED, SYNTHETIC_STRENGTHS, seed_number


PARAMETERS = {"ridge": (0.1, 1.0, 10.0, 100.0, 1000.0), "hgb": (7, 15)}
SYNTHETIC_COLUMNS = ("ATAC_GluN6_library_normalized_sum", "DNase_112d_mean", "H3K27ac_15gw_mean")


def estimator(family: str, parameter: float, n_signals: int, centered: bool) -> Pipeline:
    signals = Pipeline([("log1p", FunctionTransformer(np.log1p, validate=True)), ("scale", StandardScaler())])
    if centered:
        transform = signals
    else:
        columns = [("prediction", StandardScaler(), [0])]
        if n_signals:
            columns.append(("signals", signals, list(range(1, n_signals + 1))))
        transform = ColumnTransformer(columns)
    if family == "ridge":
        model = Ridge(alpha=parameter, solver="svd")
    else:
        model = HistGradientBoostingRegressor(
            max_leaf_nodes=int(parameter), max_iter=100, learning_rate=0.05, l2_regularization=1.0,
            min_samples_leaf=50, early_stopping=False, random_state=17,
        )
    return Pipeline([("preprocess", transform), ("regressor", model)])


def fit_correction(
    p_b: np.ndarray, p_c: np.ndarray, e_b: np.ndarray, e_c: np.ndarray, y_b: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]], family: str, *, centered: bool = False,
) -> tuple[np.ndarray, dict]:
    """Select by pooled B loss. Return the correction alone for the fixed-M0 contrast."""
    residual = y_b - p_b
    x_b = e_b if centered else np.column_stack([p_b, e_b])
    x_c = e_c if centered else np.column_stack([p_c, e_c])
    n_signals = e_b.shape[1]
    zero_mse = float(np.mean(residual ** 2))
    best_mse, best_parameter = zero_mse, None

    for parameter in PARAMETERS[family]:
        sse = 0.0
        for tr, va in splits:
            model = estimator(family, parameter, n_signals, centered).fit(x_b[tr], residual[tr])
            delta = model.predict(x_b[va])
            if centered:
                delta -= model.predict(x_b[tr]).mean()
                error = residual[va] - delta
            else:
                error = y_b[va] - (p_b[va] + delta)
            sse += np.sum(error ** 2)
        mse = sse / len(y_b)
        if mse < best_mse:
            best_mse, best_parameter = float(mse), parameter

    if best_parameter is None:
        prediction = np.zeros(len(p_c)) if centered else p_c.copy()
    else:
        model = estimator(family, best_parameter, n_signals, centered).fit(x_b, residual)
        prediction = model.predict(x_c)
        if centered:
            prediction -= model.predict(x_b).mean()
        else:
            prediction = p_c + prediction
    return prediction, {
        "selected_parameter": best_parameter, "zero_correction_selected": best_parameter is None,
        "B_cv_mse": best_mse, "B_cv_gain": zero_mse - best_mse,
    }


def shuffle_order(chromosomes: np.ndarray, seed: int, partition: str) -> np.ndarray:
    """Permute donors within chromosome so all signals on a row stay together."""
    order = np.arange(len(chromosomes))
    for chrom in np.unique(chromosomes):
        positions = np.flatnonzero(chromosomes == chrom)
        order[positions] = np.random.default_rng(seed_number(seed, partition, chrom)).permutation(positions)
    return order


def synthetic_targets(
    p_b: np.ndarray, p_c: np.ndarray, e_b: np.ndarray, e_c: np.ndarray, fold: int, signal_columns: list[str],
) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    columns = [signal_columns.index(column) for column in SYNTHETIC_COLUMNS]
    scaler = StandardScaler().fit(np.log1p(e_b[:, columns]))
    weights = np.array([0.8, 0.6, -0.4])
    signal_b = scaler.transform(np.log1p(e_b[:, columns])) @ weights
    signal_c = scaler.transform(np.log1p(e_c[:, columns])) @ weights
    projection = LinearRegression().fit(p_b[:, None], signal_b)
    h_b = signal_b - projection.predict(p_b[:, None])
    h_c = signal_c - projection.predict(p_c[:, None])
    scale = h_b.std()
    if scale <= 1e-8:
        raise ValueError("The synthetic signal has no variation after projection on the sequence score")
    h_b, h_c = h_b / scale, h_c / scale
    seed = seed_number(112358, SEED, fold)
    noise_b = np.random.default_rng(seed_number(seed, "B_noise")).normal(0, 0.10, len(p_b))
    noise_c = np.random.default_rng(seed_number(seed, "C_noise")).normal(0, 0.10, len(p_c))
    return {
        strength: (p_b + strength * h_b + noise_b, p_c + strength * h_c + noise_c)
        for strength in SYNTHETIC_STRENGTHS
    }
