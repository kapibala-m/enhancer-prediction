"""Estimate chr3 reporter-activity differences for the frozen PRE03B groups."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import qr
from sklearn.preprocessing import SplineTransformer, StandardScaler

from enhancer_prediction.assemble import MATRIX_ID
from enhancer_prediction.io import INSERT_ID, read_tsv_columns, unique_insert_ids


def block_ols(
    y: np.ndarray, nuisance: np.ndarray, indicators: np.ndarray, blocks: np.ndarray, groups: list[str],
) -> tuple[pd.DataFrame, dict]:
    # Keep a full-rank basis for the nuisance terms before adding group indicators.
    _, r, pivots = qr(nuisance, mode="economic", pivoting=True)
    tol = np.finfo(float).eps * max(nuisance.shape) * abs(r[0, 0])
    rank = int((np.abs(np.diag(r)) > tol).sum())
    design = np.column_stack([nuisance[:, np.sort(pivots[:rank])], indicators])
    n, p = design.shape
    if np.linalg.matrix_rank(design) != p:
        raise ValueError("The chr3 group contrasts are collinear with the adjustment variables")

    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    residual = y - design @ coef
    labels, inverse = np.unique(blocks, return_inverse=True)
    g, q = len(labels), indicators.shape[1]
    if g <= q + 2 or n <= p:
        raise ValueError("Insufficient independent chr3 blocks or rows for the adjusted group contrasts")

    scores = np.zeros((g, p))
    np.add.at(scores, inverse, design * residual[:, None])
    inverse_design = np.linalg.pinv(design)
    bread = inverse_design @ inverse_design.T
    covariance = bread @ (scores.T @ scores) @ bread
    covariance *= g / (g - 1) * (n - 1) / (n - p)
    b, v = coef[-q:], covariance[-q:, -q:]
    if np.linalg.matrix_rank(v) != q:
        raise ValueError("The chr3 group-effect covariance is singular")

    se = np.sqrt(np.maximum(np.diag(v), 0))
    critical = stats.t.ppf(0.975, g - 1)
    pvalues = 2 * stats.t.sf(np.abs(b / np.maximum(se, 1e-15)), g - 1)
    order = np.argsort(pvalues)
    holm = np.empty(q)
    holm[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * (q - np.arange(q))))
    wald = float(b @ np.linalg.pinv(v) @ b / q)
    effects = pd.DataFrame({
        "group": groups[1:], "adjusted_difference_vs_C1": b,
        "ci95_low": b - critical * se, "ci95_high": b + critical * se, "p_Holm": holm,
    }).set_index("group")
    report = {
        "omnibus_F": wald, "omnibus_p_approx": float(stats.f.sf(wald, q, g - 1)),
        "n_blocks": g, "n": n, "design_rank": p,
        "condition_number": float(np.linalg.cond(design)),
        "source_control_included": False,
        "interpretation": "Exploratory adjusted association on chr3",
        "interval": "Pointwise CR1 genomic-block robust interval",
    }
    return effects, report


def chr3_association(
    frame: pd.DataFrame, membership: pd.DataFrame, labels_path: Path,
    access_columns: list[str], groups: list[str],
) -> tuple[dict[str, pd.DataFrame], dict]:
    chr3 = membership.loc[membership["split"].eq("chr3")].copy()
    train = membership["split"].eq("train").to_numpy()
    raw = read_tsv_columns(labels_path, [INSERT_ID, "rna_dna_ratio"], "string", keep_default_na=False)
    raw.index = unique_insert_ids(raw[INSERT_ID], labels_path.name, name=MATRIX_ID)
    # Parse the continuous response only after assignment, and only for active chr3 inserts.
    chr3["y"] = raw.loc[chr3.index, "rna_dna_ratio"].map(float)
    if not np.isfinite(chr3["y"]).all() or not chr3["y"].gt(0).all():
        raise ValueError("The active chr3 cohort requires finite, positive RNA/DNA ratios")

    logged = np.log1p(frame[access_columns].to_numpy(float))
    controls = np.column_stack([frame[["GC_content", "CpG_OE"]].to_numpy(float), logged])
    if not np.isfinite(controls).all():
        raise ValueError("The GC, CpG and accessibility controls must be finite")
    chr3["GC_content"] = frame.loc[chr3.index, "GC_content"]
    chr3["accessibility_index"] = StandardScaler().fit(logged[train]).transform(logged[~train]).mean(axis=1)
    varying = np.ptp(controls[train], axis=0) > 0
    spline = SplineTransformer(n_knots=4, degree=2, include_bias=False, extrapolation="constant")
    spline.fit(controls[train][:, varying])
    nuisance = np.column_stack([np.ones(len(chr3)), spline.transform(controls[~train][:, varying])])
    indicators = np.column_stack([chr3["group"].eq(group).to_numpy(float) for group in groups[1:]])
    effects, report = block_ols(chr3["y"].to_numpy(), nuisance, indicators, chr3["genomic_block"].to_numpy(), groups)

    activity = chr3.groupby("group")["y"].agg(
        n="size", mean_activity="mean", median_activity="median",
        q25=lambda values: values.quantile(0.25), q75=lambda values: values.quantile(0.75),
    )
    covariates = chr3.groupby("group")[["GC_content", "accessibility_index"]].agg(["mean", "median", "std"])
    covariates.columns = ["_".join(column) for column in covariates.columns]
    return {
        "chr3_active_group_activity.tsv": activity,
        "chr3_active_group_activity_per_insert.tsv.gz": chr3,
        "chr3_adjusted_group_association.tsv": effects,
        "chr3_group_covariates.tsv": covariates,
    }, report
