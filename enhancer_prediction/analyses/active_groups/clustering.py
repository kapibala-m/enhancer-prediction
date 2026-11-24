"""Fit active enhancer groups on training chromosomes."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from enhancer_prediction.assemble import MATRIX_ID, read_manifest
from enhancer_prediction.io import (
    ACTIVE_LABEL,
    new_result_directory,
    parse_active_labels,
    read_insert_table,
    read_tsv_columns,
    require_primary_chromosomes,
    unique_insert_ids,
    write_tsv,
)


SEED = 42
K_VALUES = (2, 3, 4, 5, 6)
N_RESAMPLES = 20
SUBSAMPLE_FRACTION = 0.80
PCA_COMPONENTS = 8
PCA_FIT_MAX_ROWS = 10000
PROBE_SIZE = 3000
BLOCK_BP = 1_000_000

VIEW_FAMILIES = {
    "Motif": ("motif_RMA",),
    "Accessibility": ("ATAC_Trevino_NB06", "DNase"),
    "Histone_cofactor": ("histone", "cofactor"),
}
VIEW_FIT = tuple[list[str], StandardScaler, PCA, float]


def feature_views(manifest: pd.DataFrame) -> dict[str, list[str]]:
    families = manifest.groupby("family", sort=False)["output_column"].apply(list).to_dict()
    if any(family not in families for members in VIEW_FAMILIES.values() for family in members):
        raise ValueError("The manifest must include motif, ATAC, DNase, histone and cofactor features")
    views = {
        name: [column for family in members for column in families[family]]
        for name, members in VIEW_FAMILIES.items()
    }
    if {"is_active", "rna_dna_ratio"}.intersection(column for columns in views.values() for column in columns):
        raise ValueError("Clustering features must exclude the MPRA labels")
    return views


def load_cohort(labels_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Index]:
    table = read_insert_table(labels_path, ACTIVE_LABEL)
    require_primary_chromosomes(table["insert_chrom"])
    table = table.rename(columns={"insert_chrom": "chrom", "insert_start": "start", "insert_end": "end"})
    table.index = table.index.rename(MATRIX_ID)
    candidates = table.loc[table["chrom"].ne("chr4")].copy()
    candidates["split"] = np.where(candidates["chrom"].eq("chr3"), "chr3", "train")
    candidates[ACTIVE_LABEL] = parse_active_labels(candidates[ACTIVE_LABEL])
    counts = candidates.groupby("split").agg(n_candidates=("chrom", "size"), n_active=("is_active", "sum"))
    counts["n_inactive"] = counts["n_candidates"] - counts["n_active"]
    counts["active_fraction"] = counts["n_active"] / counts["n_candidates"]

    active = candidates.loc[candidates["is_active"], ["chrom", "start", "end", "split", "is_active"]].copy()
    if set(active["split"]) != {"train", "chr3"}:
        raise ValueError("Active inserts are required on training chromosomes and chr3")
    active["genomic_block"] = active["chrom"] + ":" + (active["start"] // BLOCK_BP).astype(str)
    return active, counts, table.index


def load_features(
    matrix_path: Path, candidate_ids: pd.Index, active_ids: pd.Index, columns: list[str],
) -> pd.DataFrame:
    dtypes = {MATRIX_ID: "string", **dict.fromkeys(columns, "float32")}
    matrix = read_tsv_columns(matrix_path, [MATRIX_ID, *columns], dtypes)
    matrix.index = unique_insert_ids(matrix[MATRIX_ID], matrix_path.name, name=MATRIX_ID)
    if len(matrix) != len(candidate_ids) or not matrix.index.isin(candidate_ids).all():
        raise ValueError("The feature matrix and primary labels have different insert IDs")
    return matrix.loc[active_ids, columns]


def validate_views(frame: pd.DataFrame, views: dict[str, list[str]]) -> None:
    for name, columns in views.items():
        values = frame[columns].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"{name} requires finite, nonnegative features on active inserts")


def fit_views(
    frame: pd.DataFrame, views: dict[str, list[str]], seed: int = SEED,
) -> tuple[dict[str, VIEW_FIT], pd.DataFrame]:
    rng = np.random.default_rng(seed)
    fitted, info = {}, []
    for name, columns in views.items():
        a = frame[columns].to_numpy(float)
        keep = np.ptp(a, axis=0) > 0
        columns = list(np.asarray(columns)[keep])
        if not columns:
            raise ValueError(f"All features are constant in view {name}")

        a = np.log1p(a[:, keep])
        scaler = StandardScaler().fit(a)
        a = np.clip(scaler.transform(a), -5, 5)
        sample = rng.choice(len(a), min(PCA_FIT_MAX_ROWS, len(a)), replace=False)
        n_pc = min(PCA_COMPONENTS, a.shape[1], len(sample) - 1)
        pca = PCA(n_components=n_pc, svd_solver="randomized", random_state=seed).fit(a[sample])
        z = pca.transform(a)
        weight = np.sqrt(z.var(axis=0).sum())
        if weight <= 0:
            raise ValueError(f"No PCA variance in view {name}")

        fitted[name] = columns, scaler, pca, weight
        info.append({
            "view": name, "retained_features": len(columns), "PCs": n_pc,
            "PCA_variance_fraction": pca.explained_variance_ratio_.sum(),
        })
    return fitted, pd.DataFrame(info).set_index("view")


def standardized_view(frame: pd.DataFrame, model: VIEW_FIT) -> np.ndarray:
    columns, scaler, _, _ = model
    return np.clip(scaler.transform(np.log1p(frame[columns].to_numpy(float))), -5, 5)


def transform_views(frame: pd.DataFrame, fitted: dict[str, VIEW_FIT]) -> np.ndarray:
    return np.concatenate([
        model[2].transform(standardized_view(frame, model)) / model[3]
        for model in fitted.values()
    ], axis=1)


def match_jaccard(reference: np.ndarray, predicted: np.ndarray, k: int) -> np.ndarray:
    counts = np.zeros((k, k), dtype=int)
    np.add.at(counts, (reference, predicted), 1)
    left, right = linear_sum_assignment(-counts)
    overlap = counts[left, right]
    union = counts[left].sum(axis=1) + counts[:, right].sum(axis=0) - overlap
    result = np.zeros(k)
    result[left] = np.divide(overlap, union, where=union > 0, out=np.zeros(k))
    return result


def score_candidates(
    train_x: pd.DataFrame, z_train: np.ndarray, blocks: np.ndarray, views: dict[str, list[str]],
) -> tuple[dict[int, KMeans], pd.DataFrame, list[dict]]:
    rng = np.random.default_rng(SEED)
    probe = rng.choice(len(train_x), min(PROBE_SIZE, len(train_x)), replace=False)
    probe_x = train_x.iloc[probe]
    unique_blocks = np.unique(blocks)
    if len(unique_blocks) < 2:
        raise ValueError("Resampling needs at least two training genomic blocks")

    models, references, geometry = {}, {}, {}
    for k in K_VALUES:
        model = KMeans(n_clusters=k, n_init=20, random_state=SEED, algorithm="lloyd").fit(z_train)
        models[k] = model
        references[k] = model.predict(z_train[probe])
        geometry[k] = {
            "silhouette": silhouette_score(z_train[probe], references[k]),
            "minimum_train_fraction": np.bincount(model.labels_, minlength=k).min() / len(train_x),
        }

    stability = []
    for rep in range(N_RESAMPLES):
        seed = SEED + 1000 + rep
        sampled = np.random.default_rng(seed).choice(
            unique_blocks, max(2, int(len(unique_blocks) * SUBSAMPLE_FRACTION)), replace=False,
        )
        subset = train_x.iloc[np.flatnonzero(np.isin(blocks, sampled))]
        fitted, _ = fit_views(subset, views, seed)
        z_subset = transform_views(subset, fitted)
        z_probe = transform_views(probe_x, fitted)
        for k in K_VALUES:
            model = KMeans(n_clusters=k, n_init=10, random_state=seed, algorithm="lloyd").fit(z_subset)
            predicted = model.predict(z_probe)
            reference = references[k]
            stability.append({
                "repeat": rep, "k": k,
                "ARI": adjusted_rand_score(reference, predicted),
                "jaccard": match_jaccard(reference, predicted, k).tolist(),
            })
        print(f"Resampling {rep + 1}/{N_RESAMPLES} complete", flush=True)

    scores = []
    for k in K_VALUES:
        rows = [row for row in stability if row["k"] == k]
        jaccard = np.asarray([row["jaccard"] for row in rows]).mean(axis=0)
        scores.append({
            "k": k, **geometry[k],
            "median_ARI": np.median([row["ARI"] for row in rows]),
            "worst_cluster_mean_Jaccard": jaccard.min(),
        })
    summary = pd.DataFrame(scores).set_index("k")
    summary["passes_screen"] = (
        summary["minimum_train_fraction"].ge(0.05)
        & summary["median_ARI"].ge(0.75)
        & summary["worst_cluster_mean_Jaccard"].ge(0.60)
    )
    return models, summary, stability


def choose_k(summary: pd.DataFrame) -> int:
    eligible = summary.loc[summary["passes_screen"]]
    if eligible.empty:
        return int(summary.sort_values(["median_ARI", "silhouette"], ascending=False).index[0])
    return int(eligible.index[eligible["silhouette"].ge(eligible["silhouette"].max() - 0.02)].min())


def assign_groups(z: np.ndarray, model: KMeans, names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    assigned = np.asarray(names)[model.predict(z)]
    distances = np.sort(model.transform(z), axis=1)
    margin = (distances[:, 1] - distances[:, 0]) / np.maximum(distances[:, 1], 1e-12)
    return assigned, margin


def group_profiles(
    frame: pd.DataFrame, membership: pd.DataFrame, fitted: dict[str, VIEW_FIT], groups: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train = membership["split"].eq("train")
    chr3 = membership["split"].eq("chr3")
    profiles = {"train": [], "chr3": []}
    for view, model in fitted.items():
        columns = model[0]
        means = []
        for mask in (train, chr3):
            z = standardized_view(frame.loc[mask], model)
            assignments = membership.loc[mask, "group"]
            means.append(np.vstack([
                z[assignments.eq(group)].mean(axis=0) if assignments.eq(group).any()
                else np.full(len(columns), np.nan)
                for group in groups
            ]))
        chosen = np.argsort(means[0].var(axis=0))[-min(6, len(columns)):][::-1]
        labels = [f"{view}: {columns[i]}" for i in chosen]
        for split, values in zip(profiles, means, strict=True):
            profiles[split].append(pd.DataFrame(values[:, chosen].T, index=labels, columns=groups))
    return pd.concat(profiles["train"]), pd.concat(profiles["chr3"])


def run_fit(matrix_path: Path, labels_path: Path, manifest_path: Path, output: Path, threads: int) -> None:
    views = feature_views(read_manifest(manifest_path))
    columns = [column for part in views.values() for column in part]
    meta, counts, candidate_ids = load_cohort(labels_path)
    frame = load_features(matrix_path, candidate_ids, meta.index, columns)
    validate_views(frame, views)
    train = meta["split"].eq("train")
    train_x = frame.loc[train]
    blocks = meta.loc[train, "genomic_block"].to_numpy()

    with threadpool_limits(limits=threads):
        fitted, representation = fit_views(train_x, views)
        z_train = transform_views(train_x, fitted)
        models, summary, stability = score_candidates(train_x, z_train, blocks, views)
        k = choose_k(summary)
        model = models[k]
        order = np.argsort(model.cluster_centers_[:, 0])
        model.cluster_centers_ = model.cluster_centers_[order].copy()
        model.labels_ = model.predict(z_train)

        groups = [f"C{i + 1}" for i in range(k)]
        assigned, margin = assign_groups(transform_views(frame, fitted), model, groups)
        membership = meta.assign(group=assigned, assignment_margin=margin, low_margin=margin < 0.10)
        train_profile, chr3_profile = group_profiles(frame, membership, fitted, groups)

    tables = {
        "active_cohort_counts.tsv": counts,
        "view_representation.tsv": representation,
        "k_selection.tsv": summary,
        "group_membership.tsv.gz": membership,
        "group_profiles_train.tsv": train_profile,
        "group_profiles_chr3.tsv": chr3_profile,
    }
    frozen = {"view_models": fitted, "candidate_models": models, "selected_k": k, "group_names": groups, "views": views}
    protocol = {
        "selected_K": k,
        "stability_screen_passed": bool(summary.loc[k, "passes_screen"]),
        "n_train_active": int(train.sum()),
        "n_chr3_active": int((~train).sum()),
        "clustering_features": len(columns),
        "PCs_per_view": PCA_COMPONENTS,
        "genomic_block_bp": BLOCK_BP,
        "n_resamples": N_RESAMPLES,
        "subsample_fraction": SUBSAMPLE_FRACTION,
    }
    with new_result_directory(output, [*tables, "frozen_group_model.joblib", "protocol.json", "resampling_details.json"]):
        for name, table in tables.items():
            write_tsv(table, output / name)
        joblib.dump(frozen, output / "frozen_group_model.joblib")
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
        (output / "resampling_details.json").write_text(json.dumps(stability, indent=2) + "\n", encoding="utf-8")
    print(f"K={k}, {train.sum():,} training and {(~train).sum():,} chr3 active inserts. Wrote {output}", flush=True)
