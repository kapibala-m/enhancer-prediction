"""Train a fresh sequence model in each NB21 outer fold."""

import json
import random
from pathlib import Path

# Load Torch's CUDA DLLs before importing the numerical stack on Windows.
import torch
import numpy as np
import pandas as pd
from torch import nn
from torch.utils.data import TensorDataset

from enhancer_prediction.analyses.brain25.protocol import (
    CORRECTION, DEVELOPMENT, FIT, FOLDS, FOLD_SEED, ROLES, SEED, STOP, TARGET,
    development_cohort, make_fold_plan, numeric_inputs, sha256_file, verify_fold_plan,
)
from enhancer_prediction.io import COORDINATES, new_result_directory, read_insert_table, write_tsv
from enhancer_prediction.models.cnn_gru import EARLY_STOP_PATIENCE, MIN_IMPROVEMENT, SequenceCNNGRU, encode_sequences, make_loader


BATCH_SIZE = 256
PREDICT_BATCH_SIZE = 512


@torch.inference_mode()
def predict_sequence(model: SequenceCNNGRU, sequences: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    loader = make_loader(TensorDataset(torch.from_numpy(sequences)), PREDICT_BATCH_SIZE, device)
    prediction = np.concatenate([model(batch.to(device)).cpu().numpy() for (batch,) in loader]).astype(float)
    if not np.isfinite(prediction).all():
        raise ValueError("The sequence model produced nonfinite predictions")
    return prediction


def fit_sequence(
    x_fit: np.ndarray, y_fit: np.ndarray, x_stop: np.ndarray, y_stop: np.ndarray,
    device: torch.device, epochs: int, fold: int,
) -> tuple[SequenceCNNGRU, pd.DataFrame, int]:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    generator = torch.Generator().manual_seed(SEED)
    dataset = TensorDataset(torch.from_numpy(x_fit), torch.as_tensor(y_fit, dtype=torch.float32))
    loader = make_loader(dataset, BATCH_SIZE, device, generator=generator)
    model = SequenceCNNGRU().to(device)
    with torch.no_grad():
        model.regression_head[-1].bias.fill_(float(y_fit.mean()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5)

    best_mse = progress_mse = float("inf")
    best_epoch, wait = 0, 0
    history = []
    for epoch in range(epochs + 1):
        train_mse = np.nan
        if epoch:
            model.train()
            squared_error = 0.0
            for x, y in loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                loss = nn.functional.mse_loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite training loss in fold {fold}, epoch {epoch}")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
                optimizer.step()
                squared_error += loss.item() * len(y)
            train_mse = squared_error / len(dataset)
        mse = float(np.mean((y_stop - predict_sequence(model, x_stop, device)) ** 2))
        if not np.isfinite(mse):
            raise ValueError(f"Nonfinite early-stop loss in fold {fold}, epoch {epoch}")
        if mse < best_mse:
            best_mse, best_epoch = mse, epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        if mse < progress_mse - MIN_IMPROVEMENT:
            progress_mse, wait = mse, 0
        elif epoch:
            wait += 1
        if epoch:
            scheduler.step(mse)
        history.append({
            "epoch": epoch, "train_optimization_mse": train_mse, "A_stop_mse": mse,
            "learning_rate": optimizer.param_groups[0]["lr"], "best_epoch_so_far": best_epoch,
        })
        print(f"Fold {fold + 1}/{len(FOLDS)}, epoch {epoch:02d}: A-stop MSE {mse:.6f}, best epoch {best_epoch}", flush=True)
        if wait >= EARLY_STOP_PATIENCE:
            break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history).set_index("epoch"), best_epoch


def run_crossfit(
    inserts_path: Path, labels_path: Path, output: Path, device_name: str, epochs: int, threads: int,
) -> None:
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch installation")
    torch.set_num_threads(threads)

    inserts = read_insert_table(inserts_path, "sequence")
    labels = read_insert_table(labels_path, TARGET)
    aligned = labels.reindex(inserts.index)
    if len(inserts) != len(labels) or not inserts[list(COORDINATES)].equals(aligned[list(COORDINATES)]):
        raise ValueError("Insert and label tables must agree on insert IDs and coordinates")
    dev = development_cohort(inserts)
    sequences = dev["sequence"].str.upper()
    x = encode_sequences(sequences)
    outer, roles = make_fold_plan(dev, sequences)
    fold_roles = verify_fold_plan(dev, outer, roles)
    train_ids = dev.index[dev["split"].eq("train")]
    # The sequence fit receives A-fit and A-stop outcomes exclusively.
    train_y = numeric_inputs(aligned.loc[train_ids, [TARGET]], labels_path.name)[TARGET]

    output.mkdir(parents=True)
    write_tsv(outer, output / "outer_fold_manifest.tsv.gz")
    write_tsv(roles, output / "fold_roles.tsv.gz")
    for fold, role in fold_roles.items():
        indices = {name: np.flatnonzero(role.eq(name)) for name in ROLES}
        fit, stop = indices[FIT], indices[STOP]
        fit_y = train_y.loc[dev.index[fit]].to_numpy(float)
        stop_y = train_y.loc[dev.index[stop]].to_numpy(float)
        model, history, best_epoch = fit_sequence(x[fit], fit_y, x[stop], stop_y, device, epochs, fold)
        fold_dir = output / f"seed_{SEED}" / f"fold_{fold}"
        prediction_files = {part: f"sequence_{part}_predictions.tsv.gz" for part in (CORRECTION, DEVELOPMENT)}
        artifacts = [*prediction_files.values(), "sequence_best.pt", "sequence_history.tsv"]
        with new_result_directory(fold_dir, [*artifacts, "complete.json"]):
            metadata = {
                "fold": fold, "seed": SEED, "best_epoch": best_epoch, "best_stop_mse": float(history.loc[best_epoch, "A_stop_mse"]),
                "rows_by_role": {name: len(positions) for name, positions in indices.items()},
            }
            state = {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()}
            torch.save({"state_dict": state, "metadata": metadata}, fold_dir / "sequence_best.pt")
            write_tsv(history, fold_dir / "sequence_history.tsv")
            for part, filename in prediction_files.items():
                positions = indices[part]
                prediction = pd.DataFrame({"y_pred": predict_sequence(model, x[positions], device)}, index=dev.index[positions])
                write_tsv(prediction, fold_dir / filename)
            receipt = {**metadata, "artifacts": {name: sha256_file(fold_dir / name) for name in artifacts}}
            (fold_dir / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        del model
    protocol = {
        "n_folds": len(FOLDS), "fold_seed": FOLD_SEED, "seed": SEED, "max_epochs": epochs, "batch_size": BATCH_SIZE,
        "early_stop_fraction": 0.15, "device": str(device), "torch_version": str(torch.__version__), "chr4_evaluated": False,
    }
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote held-out sequence predictions to {output}", flush=True)
