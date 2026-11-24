"""Evaluate brain25 corrections from four sets of held-out sequence predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from enhancer_prediction.analyses.brain25.correction import PARAMETERS, fit_correction, shuffle_order, synthetic_targets
from enhancer_prediction.analyses.brain25.protocol import (
    BLOCK_BP, BOOTSTRAP_REPS, BOOTSTRAP_SEED, CHROM, CORRECTION, DEVELOPMENT, FOLDS, SEED,
    SHUFFLE_SEEDS, START, TARGET, load_evaluation_data, read_fold_plan, read_sequence_predictions, signal_panels,
)
from enhancer_prediction.io import INSERT_ID, new_result_directory, write_tsv


KEYS = ["family", "panel", "arm", "shuffle_seed"]
M0, M1, M2, M3 = "M0_sequence", "M1_calibration", "M2_real", "M3_shuffled"
FIXED_M0_PANELS = (("ridge", "All25"), ("hgb", "Histone"))
PRACTICAL_RELATIVE_GAIN = 0.01


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    mse = float(np.mean((y - pred) ** 2))
    variance = float(np.mean((y - y.mean()) ** 2))
    varying = variance > 0 and np.ptp(pred) > 0
    return {
        "MSE": mse, "MAE": float(np.mean(np.abs(y - pred))), "R2": 1 - mse / variance if variance else np.nan,
        "Pearson_r": pearsonr(y, pred).statistic if varying else np.nan,
        "Spearman_rho": spearmanr(y, pred).statistic if varying else np.nan,
    }


def paired_block_interval(y: np.ndarray, reference: np.ndarray, candidate: np.ndarray, blocks: np.ndarray) -> dict:
    reference_loss = (y - reference) ** 2
    delta = reference_loss - (y - candidate) ** 2
    grouped = pd.DataFrame({"block": blocks, "delta": delta}).groupby("block")["delta"].agg(["sum", "count"])
    n_blocks = len(grouped)
    if n_blocks < 2:
        raise ValueError("The paired bootstrap needs at least two chr3 blocks")
    sampled = np.random.default_rng(BOOTSTRAP_SEED).integers(n_blocks, size=(BOOTSTRAP_REPS, n_blocks))
    values = grouped["sum"].to_numpy()[sampled].sum(axis=1) / grouped["count"].to_numpy()[sampled].sum(axis=1)
    low, high = np.quantile(values, [0.025, 0.975])
    gain, reference_mse = float(delta.mean()), float(reference_loss.mean())
    return {
        "delta_MSE": gain, "ci95_low": float(low), "ci95_high": float(high), "reference_MSE": reference_mse,
        "relative_MSE_gain": gain / reference_mse if reference_mse else np.nan,
        "n_blocks": n_blocks, "n_inserts": len(y),
    }


def evaluate_arms(
    p_b: np.ndarray, p_c: np.ndarray, y_b: np.ndarray, y_c: np.ndarray,
    signals: dict[int, tuple[np.ndarray, np.ndarray]], panels: dict[str, list[int]],
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[dict[tuple, np.ndarray], pd.DataFrame]:
    real_b, real_c = signals[-1]
    specs = [("All25", M1, -1, [])]
    for panel, columns in panels.items():
        specs.append((panel, M2, -1, columns))
        specs.extend((panel, M3, seed, columns) for seed in SHUFFLE_SEEDS)

    predictions, scores = {}, []
    for family in PARAMETERS:
        predictions[family, "All25", M0, -1] = p_c
        scores.append({
            "family": family, "panel": "All25", "arm": M0, "shuffle_seed": -1,
            **metrics(y_c, p_c), "B_cv_mse": np.nan, "zero_correction_selected": True,
        })
        for panel, arm, seed, columns in specs:
            eb, ec = signals[seed] if arm == M3 else (real_b, real_c)
            pred, selection = fit_correction(p_b, p_c, eb[:, columns], ec[:, columns], y_b, splits, family)
            predictions[family, panel, arm, seed] = pred
            scores.append({
                "family": family, "panel": panel, "arm": arm, "shuffle_seed": seed,
                **metrics(y_c, pred), **selection,
            })
    return predictions, pd.DataFrame(scores)


def ensemble_results(
    components: list[dict], chr3: pd.DataFrame, panels: dict[str, list[int]], blocks: np.ndarray,
) -> dict[str, pd.DataFrame]:
    y = chr3[TARGET].to_numpy(float)
    ensemble = {key: np.mean([part[key] for part in components], axis=0) for key in components[0]}
    scores, predictions, contrasts = [], [], []
    for key, prediction in ensemble.items():
        info = dict(zip(KEYS, key, strict=True))
        scores.append({**info, **metrics(y, prediction)})
        predictions.append(pd.DataFrame({**info, "y_true": y, "y_pred": prediction}, index=chr3.index))
    for family in PARAMETERS:
        m0, m1 = ensemble[family, "All25", M0, -1], ensemble[family, "All25", M1, -1]
        specs = [("calibration_over_sequence", "All25", -1, m0, m1)]
        for panel in panels:
            real = ensemble[family, panel, M2, -1]
            specs.append(("real_over_calibration", panel, -1, m1, real))
            specs.extend(("real_over_shuffled", panel, seed, ensemble[family, panel, M3, seed], real) for seed in SHUFFLE_SEEDS)
        for contrast, panel, seed, reference, candidate in specs:
            result = paired_block_interval(y, reference, candidate, blocks)
            contrasts.append({
                "family": family, "panel": panel, "contrast": contrast, "shuffle_seed": seed,
                "primary": family == "ridge" and panel == "All25" and contrast == "real_over_calibration",
                "practical_delta": PRACTICAL_RELATIVE_GAIN * result["reference_MSE"], **result,
            })
    return {
        "ensemble_metrics.tsv": pd.DataFrame(scores).set_index(KEYS),
        "ensemble_chr3_predictions.tsv.gz": pd.concat(predictions).set_index(KEYS, append=True),
        "paired_block_bootstrap.tsv": pd.DataFrame(contrasts).set_index(["family", "panel", "contrast", "shuffle_seed"]),
    }


def fixed_baseline_results(
    correction_parts: dict[tuple, list[np.ndarray]], m0: np.ndarray, chr3: pd.DataFrame, blocks: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    y = chr3[TARGET].to_numpy(float)
    preds = {key: m0 + np.mean(part, axis=0) for key, part in correction_parts.items()}
    rows = []
    for family, panel in FIXED_M0_PANELS:
        real = preds[family, panel, -1]
        for seed in (-1, *SHUFFLE_SEEDS):
            reference = m0 if seed == -1 else preds[family, panel, seed]
            result = paired_block_interval(y, reference, real, blocks)
            rows.append({
                "family": family, "panel": panel, "reference": "M0" if seed == -1 else f"shuffled_{seed}",
                "primary": family == "ridge" and panel == "All25" and seed == -1,
                "practical_delta_vs_M0": PRACTICAL_RELATIVE_GAIN * result["reference_MSE"] if seed == -1 else np.nan,
                **result,
            })
    contrasts = pd.DataFrame(rows).set_index(["family", "panel", "reference"])
    keys = ["family", "panel", "shuffle_seed"]
    predictions = pd.concat([
        pd.DataFrame({"family": family, "panel": panel, "shuffle_seed": seed,
                      "y_true": y, "y_pred_M0": m0, "y_pred": pred}, index=chr3.index)
        for (family, panel, seed), pred in preds.items()
    ]).set_index(keys, append=True)
    return contrasts, predictions


def synthetic_summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (fold, family, strength), group in scores.groupby(["fold", "family", "injection_strength"]):
        m1 = group.loc[group["arm"].eq(M1), "MSE"].iloc[0]
        m2 = group.loc[group["arm"].eq(M2), "MSE"].iloc[0]
        shuffled = group.loc[group["arm"].eq(M3), "MSE"].to_numpy()
        rows.append({
            "seed": SEED, "fold": fold, "family": family, "injection_strength": strength,
            "delta_MSE_over_calibration": m1 - m2, "delta_MSE_over_mean_shuffled": shuffled.mean() - m2,
            "stronger_than_every_shuffle": bool(np.all(shuffled > m2)),
            "known_effect_detected": bool(m1 > m2 and shuffled.mean() > m2),
        })
    return pd.DataFrame(rows).set_index(["seed", "fold", "family", "injection_strength"])


def run_evaluation(
    matrix_path: Path, labels_path: Path, manifest_path: Path, sequence_dir: Path, output: Path, threads: int,
) -> None:
    columns = signal_panels(manifest_path)
    all_signals = columns["All25"]
    panels = {panel: [all_signals.index(c) for c in subset] for panel, subset in columns.items()}
    dev = load_evaluation_data(labels_path, matrix_path, all_signals)
    outer, roles = read_fold_plan(sequence_dir, dev)
    dev = dev.loc[outer.index]
    chr3 = dev.loc[outer["split"].eq("chr3")]
    e_c = chr3[all_signals].to_numpy(float)
    y_c = chr3[TARGET].to_numpy(float)
    blocks = (chr3[CHROM] + ":" + (chr3[START] // BLOCK_BP).astype(str)).to_numpy()
    sequence_parts, training_parts = [], []
    for fold in FOLDS:
        b = dev.loc[roles[fold].eq(CORRECTION)]
        training_parts.append((b, read_sequence_predictions(sequence_dir, fold, CORRECTION, b.index)))
        sequence_parts.append(read_sequence_predictions(sequence_dir, fold, DEVELOPMENT, chr3.index))
    components, scores, selections, cv_audit, shuffle_audit = [], [], [], [], []
    correction_parts = {(family, panel, seed): [] for family, panel in FIXED_M0_PANELS for seed in (-1, *SHUFFLE_SEEDS)}

    with threadpool_limits(limits=threads):
        for fold, ((b, p_b), p_c) in enumerate(zip(training_parts, sequence_parts, strict=True)):
            y_b, e_b = b[TARGET].to_numpy(float), b[all_signals].to_numpy(float)
            splits = list(GroupKFold(n_splits=3).split(e_b, groups=b[CHROM]))
            for cv_fold, (_, val) in enumerate(splits):
                cv_audit.append(b.iloc[val][[CHROM]].assign(fold=fold, correction_cv_fold=cv_fold))

            signals = {-1: (e_b, e_c)}
            for seed in SHUFFLE_SEEDS:
                b_order = shuffle_order(b[CHROM].to_numpy(), seed, CORRECTION)
                c_order = shuffle_order(chr3[CHROM].to_numpy(), seed, DEVELOPMENT)
                signals[seed] = e_b[b_order], e_c[c_order]
                for partition, part, donors in ((CORRECTION, b, b_order), (DEVELOPMENT, chr3, c_order)):
                    shuffle_audit.append(pd.DataFrame({
                        "donor_id": part.index[donors], "chrom": part[CHROM].to_numpy(),
                        "fold": fold, "partition": partition, "shuffle_seed": seed,
                    }, index=part.index.rename("receiver_id")))

            result, point_scores = evaluate_arms(p_b, p_c, y_b, y_c, signals, panels, splits)
            components.append(result)
            scores.append(point_scores.assign(fold=fold, target_kind="real", injection_strength=-1.0))
            for strength, (synthetic_b, synthetic_c) in synthetic_targets(p_b, p_c, e_b, e_c, fold, all_signals).items():
                _, control = evaluate_arms(p_b, p_c, synthetic_b, synthetic_c, signals, {"All25": panels["All25"]}, splits)
                scores.append(control.assign(fold=fold, target_kind="synthetic", injection_strength=strength))
            for (family, panel, seed), parts in correction_parts.items():
                columns_idx = panels[panel]
                e_fit, e_eval = signals[seed]
                correction, info = fit_correction(
                    p_b, p_c, e_fit[:, columns_idx], e_eval[:, columns_idx], y_b, splits, family, centered=True,
                )
                parts.append(correction)
                selections.append({"fold": fold, "family": family, "panel": panel, "shuffle_seed": seed, **info})
            print(f"NB21 correction fold {fold + 1}/{len(FOLDS)} complete", flush=True)

    m0 = np.mean(sequence_parts, axis=0)
    fixed, fixed_predictions = fixed_baseline_results(correction_parts, m0, chr3, blocks)
    tables = ensemble_results(components, chr3, panels, blocks)
    fold_metrics = pd.concat(scores).assign(seed=SEED)
    control = synthetic_summary(fold_metrics.loc[fold_metrics["target_kind"].eq("synthetic")])
    tables.update({
        "all_metrics.tsv": fold_metrics.set_index(["seed", "fold", "target_kind", "injection_strength", *KEYS]),
        "synthetic_control_summary.tsv": control,
        "fixed_M0_chr3_predictions.tsv.gz": fixed_predictions,
        "fixed_M0_paired_contrasts.tsv": fixed,
        "fixed_M0_fold_selection.tsv": pd.DataFrame(selections).set_index(["fold", "family", "panel", "shuffle_seed"]),
        "correction_cv_manifest.tsv.gz": pd.concat(cv_audit).set_index("fold", append=True),
        "shuffle_mappings.tsv.gz": pd.concat(shuffle_audit).set_index(["fold", "partition", "shuffle_seed"], append=True),
    })
    summary = {
        "seed": SEED, "n_components": len(FOLDS), "n_chr3": len(chr3), "panels": columns,
        "bootstrap_block_bp": BLOCK_BP, "bootstrap_reps": BOOTSTRAP_REPS, "shuffle_seeds": list(SHUFFLE_SEEDS),
        "calibration_comparison": tables["paired_block_bootstrap.tsv"].loc[("ridge", "All25", "real_over_calibration", -1)].to_dict(),
        "fixed_M0_comparison": fixed.loc[("ridge", "All25", "M0")].to_dict(),
        "chr4_evaluated": False,
    }
    with new_result_directory(output, [*tables, "analysis_summary.json"]):
        for name, table in tables.items():
            write_tsv(table, output / name)
        (output / "analysis_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote NB21 evaluation to {output}", flush=True)
