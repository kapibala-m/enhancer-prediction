"""Reproduce PRE03B's training diagnostics and chr3 association."""

import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import rankdata
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import adjusted_rand_score, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from enhancer_prediction.analyses.active_groups.association import chr3_association
from enhancer_prediction.analyses.active_groups.clustering import (
    PCA_FIT_MAX_ROWS, SEED, VIEW_FIT, assign_groups, feature_views, load_cohort, load_features,
    standardized_view, transform_views, validate_views,
)
from enhancer_prediction.assemble import MATRIX_ID, read_manifest
from enhancer_prediction.io import new_result_directory, read_tsv_columns, unique_insert_ids, write_tsv


RESOLUTIONS = (2, 3, 4)
CORRELATION_THRESHOLDS = (0.80, 0.90)
SIGNATURE = {
    "MA0654.2": "ISX", "MA0720.2": "Shox2", "MA0634.2": "ALX3",
    "MA0894.2": "HESX1", "MA0716.2": "PRRX1", "MA0721.2": "UNCX",
}
COMPOSITION_FIELDS = [
    "GC_content", "CpG_OE", "sequence_entropy", "max_homopolymer_run",
    "dinuc_AA", "dinuc_AT", "dinuc_TA",
]


def load_membership(fit_dir: Path, cohort: pd.DataFrame) -> pd.DataFrame:
    path = fit_dir / "group_membership.tsv.gz"
    dtypes = {
        MATRIX_ID: "string", "chrom": "string", "start": "Int64", "end": "Int64", "split": "string",
        "genomic_block": "string", "is_active": "boolean",
        "group": "string", "assignment_margin": "float64", "low_margin": "boolean",
    }
    saved = read_tsv_columns(path, list(dtypes), dtypes)
    saved.index = unique_insert_ids(saved.pop(MATRIX_ID), path.name, name=MATRIX_ID)
    if len(saved) != len(cohort) or not cohort.index.isin(saved.index).all():
        raise ValueError("The fitted membership and current active cohort have different insert IDs")
    saved = saved.loc[cohort.index]
    if not saved[cohort.columns].astype(cohort.dtypes.to_dict()).equals(cohort):
        raise ValueError("The fitted membership and current active cohort differ on coordinates or splits")
    return saved


def resolution_diagnostics(
    train: pd.DataFrame, embedding: np.ndarray, fitted: dict[str, VIEW_FIT], models: dict[int, KMeans],
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, np.ndarray]:
    labels, codes, sizes = pd.DataFrame(index=train.index), {}, []
    for k in RESOLUTIONS:
        model = models[k]
        rank = np.argsort(np.argsort(model.cluster_centers_[:, 0]))
        codes[k] = rank[model.predict(embedding)]
        labels[f"K{k}"] = np.asarray([f"C{i + 1}" for i in range(k)])[codes[k]]
        for name, count in labels[f"K{k}"].value_counts(sort=False).items():
            sizes.append({"k": k, "group": name, "n_train": count, "fraction": count / len(train)})
    tables = {
        "training_memberships.tsv.gz": labels,
        "training_group_sizes.tsv": pd.DataFrame(sizes).set_index(["k", "group"]).sort_index(),
    }
    for left, right in combinations(RESOLUTIONS, 2):
        tables[f"membership_K{left}_K{right}.tsv"] = pd.crosstab(labels[f"K{left}"], labels[f"K{right}"])

    separation, levels, displayed = [], [], []
    offset = 0
    for view, model in fitted.items():
        columns, _, pca, _ = model
        standardized = standardized_view(train, model)
        part = embedding[:, offset:offset + pca.n_components_]
        offset += pca.n_components_
        mean = part.mean(axis=0)
        total_ss = np.sum((part - mean) ** 2)
        absolute, relative = [], []
        for k in RESOLUTIONS:
            members = [codes[k] == i for i in range(k)]
            n = np.array([mask.sum() for mask in members])
            centroid = np.vstack([part[mask].mean(axis=0) for mask in members])
            between = np.sum(n[:, None] * (centroid - mean) ** 2)
            separation.append((k, view, between, between / total_ss))

            means = np.vstack([standardized[mask].mean(axis=0) for mask in members])
            relative_means = means - means.mean(axis=1, keepdims=True)
            absolute.append(means)
            relative.append(relative_means)
            names = [f"C{i + 1}" for i in range(k)]
            for mode, values in (("absolute", means), ("relative", relative_means)):
                tables[f"profiles_K{k}_{view}_{mode}.tsv"] = pd.DataFrame(values.T, index=columns, columns=names)

            weights = n / len(train)
            centered = means - np.sum(weights[:, None] * means, axis=0)
            energy = np.sum(weights[:, None] * centered ** 2)
            uniform = len(columns) * np.sum(weights * centered.mean(axis=1) ** 2)
            fraction = uniform / energy if energy > 1e-12 else np.nan
            levels.append((k, view, fraction, 1 - fraction))

        abs_score = np.mean([values.var(axis=0) for values in absolute], axis=0)
        rel_score = np.mean([values.var(axis=0) for values in relative], axis=0)
        picked = list(np.argsort(abs_score)[::-1][:3])
        picked += [i for i in np.argsort(rel_score)[::-1] if i not in picked][:6 - len(picked)]
        displayed.extend((view, columns[i]) for i in picked)

    separation = pd.DataFrame(separation, columns=["k", "view", "between_SS", "view_variance_explained_by_groups"])
    separation["share_of_group_separation"] = separation["between_SS"] / separation.groupby("k")["between_SS"].transform("sum")
    tables["view_separation.tsv"] = separation.set_index(["k", "view"])
    tables["profile_level_pattern_decomposition.tsv"] = pd.DataFrame(
        levels, columns=["k", "view", "common_level_fraction_of_profile_separation", "relative_pattern_fraction"],
    ).set_index(["k", "view"])
    tables["displayed_features.tsv"] = pd.DataFrame(displayed, columns=["view", "feature"]).set_index("view")
    return tables, labels, codes[3]


def composition_diagnostics(
    train: pd.DataFrame, chromosomes: pd.Series, groups: pd.Series,
    motif: np.ndarray, signature_positions: list[int], seq_columns: list[str],
) -> dict[str, pd.DataFrame]:
    signatures = pd.DataFrame(motif[:, signature_positions], index=train.index, columns=list(SIGNATURE.values()))
    composition = train[COMPOSITION_FIELDS].assign(homeodomain_like_score=signatures.to_numpy().mean(axis=1), group=groups)
    grouped = composition.groupby("group")
    summary = grouped[COMPOSITION_FIELDS + ["homeodomain_like_score"]].mean()
    summary.insert(0, "n", grouped.size())
    rho = composition.drop(columns="group").corr(method="spearman").loc[COMPOSITION_FIELDS, "homeodomain_like_score"]

    x, target = train[seq_columns].to_numpy(float), composition["homeodomain_like_score"].to_numpy(float)
    prediction, mean_prediction = np.empty_like(target), np.empty_like(target)
    folds = np.empty(len(train), dtype=int)
    fold_table = []
    for fold, (fit, test) in enumerate(GroupKFold(n_splits=4).split(x, groups=chromosomes)):
        model = HistGradientBoostingRegressor(
            learning_rate=0.05, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=1.0, max_bins=64, early_stopping=False,
            categorical_features=None, random_state=SEED + fold,
        ).fit(x[fit], target[fit])
        prediction[test] = model.predict(x[test])
        mean_prediction[test] = target[fit].mean()
        folds[test] = fold
        fold_table.append({
            "fold": fold, "n_fit": len(fit), "n_test": len(test),
            "test_chromosomes": ",".join(sorted(chromosomes.iloc[test].unique())),
            "MSE": mean_squared_error(target[test], prediction[test]),
            "R2": r2_score(target[test], prediction[test]),
        })
    mse, mean_mse = mean_squared_error(target, prediction), mean_squared_error(target, mean_prediction)
    regression = pd.DataFrame([{
        "target": "Homeodomain-like motif composite", "n": len(train), "n_sequence_features": len(seq_columns),
        "OOF_MSE": mse, "OOF_R2": r2_score(target, prediction), "OOF_train_mean_MSE": mean_mse,
        "relative_MSE_gain_vs_train_mean": 1 - mse / mean_mse,
    }]).set_index("target")
    audit = composition.assign(
        chrom=chromosomes, background_fold=folds, background_predicted_score=prediction, score_residual=target - prediction,
    )
    by_group = audit.groupby("group").agg(
        n=("score_residual", "size"), observed_score=("homeodomain_like_score", "mean"),
        predicted_from_Seq21=("background_predicted_score", "mean"),
        residual_mean=("score_residual", "mean"), residual_median=("score_residual", "median"),
    )
    return {
        "K3_composition_per_insert.tsv.gz": composition,
        "K3_composition_summary.tsv": summary,
        "K3_composition_correlations.tsv": rho.rename("Spearman_rho").rename_axis("composition_feature").to_frame(),
        "K3_representative_motif_correlations.tsv": signatures.corr(method="spearman"),
        "background_prediction_summary.tsv": regression, "background_prediction_by_group.tsv": by_group,
        "background_oof_predictions.tsv.gz": audit, "chromosome_folds.tsv": pd.DataFrame(fold_table).set_index("fold"),
    }


def motif_sensitivity(
    motif: np.ndarray, motif_model: VIEW_FIT, embedding: np.ndarray,
    labels: pd.Series, codes: np.ndarray, signature_positions: list[int],
) -> dict[str, pd.DataFrame]:
    columns, _, original_pca, _ = motif_model
    print("Computing training motif correlations", flush=True)
    corr = np.corrcoef(rankdata(motif, axis=0), rowvar=False)
    distance = np.clip(1 - corr, 0, 2)
    distance = (distance + distance.T) / 2
    np.fill_diagonal(distance, 0)
    tree = linkage(squareform(distance), method="complete")

    rows, tables = [], {}
    for threshold in CORRELATION_THRESHOLDS:
        groups = fcluster(tree, t=1 - threshold, criterion="distance")
        unique, sizes = np.unique(groups, return_counts=True)
        averaged = np.column_stack([motif[:, groups == group].mean(axis=1) for group in unique])
        averaged = np.clip(StandardScaler().fit_transform(averaged), -5, 5)
        sample = np.random.default_rng(SEED).choice(len(averaged), min(PCA_FIT_MAX_ROWS, len(averaged)), replace=False)
        n_pc = original_pca.n_components_
        pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=SEED).fit(averaged[sample])
        scores = pca.transform(averaged)
        scores /= np.sqrt(scores.var(axis=0).sum())
        balanced = np.column_stack([scores, embedding[:, n_pc:]])
        assigned = KMeans(n_clusters=3, n_init=20, random_state=SEED).fit_predict(balanced)

        counts = np.bincount(assigned, minlength=3)
        overlap = np.bincount(assigned[codes == 2], minlength=3)
        jaccard = overlap / (overlap.sum() + counts - overlap)
        best = int(jaccard.argmax())
        rows.append({
            "correlation_threshold": threshold, "original_motif_features": len(columns),
            "balanced_motif_features": len(unique), "largest_correlation_group": int(sizes.max()),
            "groups_containing_six_signature_motifs": len(np.unique(groups[signature_positions])),
            "ARI_vs_original_K3": adjusted_rand_score(codes, assigned), "C3_best_match": f"R{best + 1}",
            "C3_Jaccard": jaccard[best], "C3_coverage": overlap[best] / overlap.sum(),
            "C3_match_purity": overlap[best] / counts[best], "C3_matched_group_n": counts[best],
        })
        tag = f"rho_{threshold:.2f}"
        tables[f"motif_groups_{tag}.tsv"] = pd.DataFrame({"correlation_group": groups}, index=pd.Index(columns, name="feature"))
        tables[f"training_memberships_{tag}.tsv.gz"] = pd.DataFrame({
            "original_K3": labels, "reweighted_group": np.asarray(["R1", "R2", "R3"])[assigned],
        })
    tables["representation_sensitivity.tsv"] = pd.DataFrame(rows).set_index("correlation_threshold")
    return tables


def continuous_geometry(embedding: np.ndarray, k: int) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 8000)
    sample = embedding[rng.choice(len(embedding), min(2000, len(embedding)), replace=False)]
    mean, covariance = sample.mean(axis=0), np.cov(sample, rowvar=False)
    real = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(sample)
    real_silhouette = silhouette_score(sample, real)
    rows = []
    for repeat in range(10):
        null = rng.multivariate_normal(mean, covariance, size=len(sample))
        assigned = KMeans(n_clusters=k, n_init=20, random_state=SEED + repeat).fit_predict(null)
        rows.append({"repeat": repeat, "reference": "Matched-covariance Gaussian",
                     "silhouette": silhouette_score(null, assigned), "real_silhouette": real_silhouette})
    return pd.DataFrame(rows).set_index("repeat")


def run_diagnostics(
    matrix_path: Path, labels_path: Path, manifest_path: Path, fit_dir: Path, output: Path, threads: int,
) -> None:
    cohort, _, candidate_ids = load_cohort(labels_path)
    membership = load_membership(fit_dir, cohort)
    manifest = read_manifest(manifest_path)
    views = feature_views(manifest)
    frozen = joblib.load(fit_dir / "frozen_group_model.joblib")
    if frozen["views"] != views:
        raise ValueError("The current manifest differs from the fitted PRE03B feature views")
    seq_columns = manifest.loc[manifest["family"].eq("sequence"), "output_column"].tolist()
    if len(seq_columns) != 21 or not set(COMPOSITION_FIELDS).issubset(seq_columns):
        raise ValueError("The diagnostic requires the original 21 sequence summaries")
    columns = [column for part in views.values() for column in part] + seq_columns
    frame = load_features(matrix_path, candidate_ids, membership.index, columns)
    validate_views(frame, views)
    train = frame.loc[membership["split"].eq("train")]
    if not np.isfinite(train[seq_columns].to_numpy()).all() or not frame["GC_content"].between(0, 1).all():
        raise ValueError("The diagnostic requires finite training sequence summaries and GC fractions in [0, 1]")

    fitted, models, k, groups = (frozen[key] for key in ("view_models", "candidate_models", "selected_k", "group_names"))
    with threadpool_limits(limits=threads):
        assigned, margin = assign_groups(transform_views(frame, fitted), models[k], groups)
        low_margin = pd.Series(margin < 0.10, index=membership.index, dtype="boolean")
        if (not np.array_equal(assigned, membership["group"].to_numpy())
                or not np.allclose(margin, membership["assignment_margin"], rtol=0, atol=1e-9)
                or not low_margin.equals(membership["low_margin"])):
            raise ValueError("The matrix and frozen fit do not reproduce the saved assignments and margins")
        embedding = transform_views(train, fitted)
        tables, labels, codes = resolution_diagnostics(train, embedding, fitted, models)
        activity, adjustment = chr3_association(frame, membership, labels_path, views["Accessibility"], groups)
        tables.update(activity)
        tables["continuous_geometry_reference.tsv"] = continuous_geometry(embedding, k)
        motif = standardized_view(train, fitted["Motif"])
        motif_columns = fitted["Motif"][0]
        positions = [motif_columns.index(f"motif_rma__{name}") for name in SIGNATURE]
        tables.update(composition_diagnostics(train, membership.loc[train.index, "chrom"], labels["K3"], motif, positions, seq_columns))
        tables.update(motif_sensitivity(motif, fitted["Motif"], embedding, labels["K3"], codes, positions))

    with new_result_directory(output, [*tables, "adjustment_report.json", "diagnostic_protocol.json"]):
        for name, table in tables.items():
            write_tsv(table, output / name)
        (output / "adjustment_report.json").write_text(json.dumps(adjustment, indent=2) + "\n", encoding="utf-8")
        protocol = {
            "selected_K": k, "training_comparison_Ks": list(RESOLUTIONS),
            "n_training_active": len(train), "n_chr3_active": len(frame) - len(train),
            "composition_prediction_inputs": seq_columns, "motif_correlation_thresholds": list(CORRELATION_THRESHOLDS),
            "candidate_source_adjustment": False,
        }
        (output / "diagnostic_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote PRE03B diagnostics to {output}", flush=True)
