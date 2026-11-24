"""Train or evaluate the sequence-only CNN–GRU from train.ipynb."""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path

# Load Torch's CUDA DLLs before importing the numerical stack on Windows.
import torch
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from enhancer_prediction.io import (
    COORDINATES,
    INSERT_LENGTH,
    new_result_directory,
    read_insert_table,
    require_primary_chromosomes,
    write_tsv,
)


BASES = "ACGT"
TARGET = "rna_dna_ratio"
VALIDATION_CHROM = "chr3"
RESERVED_CHROM = "chr4"
VALIDATION_SPLIT = "validation_chr3"
SEED = 42
MIN_IMPROVEMENT = 1e-5
EARLY_STOP_PATIENCE = 8


class SequenceCNNGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.motif_conv = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=15, padding=7),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout1d(0.10),
        )
        self.sequence_gru = nn.GRU(
            input_size=64,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.20,
        )
        self.regression_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, onehot: torch.Tensor) -> torch.Tensor:
        x = self.motif_conv(onehot.float().transpose(1, 2)).transpose(1, 2)
        gru_backend = nullcontext()
        # On Windows this cuDNN release can abort at process exit after GRU backward.
        if sys.platform == "win32" and self.training and x.is_cuda and torch.backends.cudnn.version() == 91002:
            gru_backend = torch.backends.cudnn.flags(enabled=False)
        with gru_backend:
            x, _ = self.sequence_gru(x)
        pooled = torch.cat([x.mean(dim=1), x.amax(dim=1)], dim=1)
        return self.regression_head(pooled).squeeze(1)


def encode_sequences(sequences: pd.Series) -> np.ndarray:
    """Encode the 270 positions using the checkpoint's A, C, G, T channel order."""
    sequences = sequences.str.upper()
    valid = sequences.str.fullmatch(f"[{BASES}]{{{INSERT_LENGTH}}}", na=False)
    if not valid.all():
        raise ValueError(f"{(~valid).sum()} sequences must be corrected to {INSERT_LENGTH} A/C/G/T bases")
    raw = np.frombuffer("".join(sequences).encode("ascii"), dtype=np.uint8)
    raw = raw.reshape(len(sequences), INSERT_LENGTH)
    alphabet = np.frombuffer(BASES.encode("ascii"), dtype=np.uint8)
    return (raw[:, :, None] == alphabet).astype(np.uint8)


def load_examples(inserts_path: Path, labels_path: Path) -> tuple[pd.DataFrame, dict[str, TensorDataset]]:
    """Align the source tables by insert ID and retain training and chr3 rows."""
    inserts = read_insert_table(inserts_path, "sequence")
    labels = read_insert_table(labels_path, TARGET)
    aligned = labels.reindex(inserts.index)
    fields = list(COORDINATES)
    if len(inserts) != len(labels) or not inserts[fields].equals(aligned[fields]):
        raise ValueError("Insert and label tables must have the same insert IDs and coordinates")

    require_primary_chromosomes(inserts["insert_chrom"])
    chrom = inserts.loc[inserts["insert_chrom"].ne(RESERVED_CHROM), "insert_chrom"]
    is_validation = chrom.eq(VALIDATION_CHROM).to_numpy(dtype=bool)
    validation_n = int(is_validation.sum())
    if min(validation_n, len(chrom) - validation_n) < 2:
        raise ValueError("Training and chr3 validation must each have at least two inserts")
    target = aligned.loc[chrom.index, TARGET].to_numpy(dtype=np.float32, na_value=np.nan)
    if not np.isfinite(target).all():
        raise ValueError(f"{TARGET} must be finite for every training and chr3 validation insert")
    x = encode_sequences(inserts.loc[chrom.index, "sequence"])
    metadata = pd.DataFrame({
        "chrom": chrom,
        "split": np.where(is_validation, VALIDATION_SPLIT, "train"),
        TARGET: target,
    }, index=chrom.index)
    datasets = {
        "train": TensorDataset(torch.from_numpy(x[~is_validation]), torch.from_numpy(target[~is_validation])),
        VALIDATION_SPLIT: TensorDataset(torch.from_numpy(x[is_validation]), torch.from_numpy(target[is_validation])),
    }
    return metadata, datasets


def make_loader(
    dataset: TensorDataset, batch_size: int, device: torch.device, *, generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=generator is not None, generator=generator,
        pin_memory=device.type == "cuda",
    )


def fit_model(
    datasets: dict[str, TensorDataset], device: torch.device, batch_size: int, epochs: int,
) -> tuple[SequenceCNNGRU, pd.DataFrame, int]:
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)
    train = make_loader(datasets["train"], batch_size, device, generator=generator)
    valid = make_loader(datasets[VALIDATION_SPLIT], batch_size, device)

    model = SequenceCNNGRU().to(device)
    with torch.no_grad():
        model.regression_head[-1].bias.fill_(float(datasets["train"].tensors[1].numpy().mean()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-5,
    )

    best_state = None
    best_mse = float("inf")
    best_epoch = 0
    rows = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_sse = 0.0
        for x, y in train:
            x = x.to(device, dtype=torch.float32, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_sse += loss.item() * len(y)

        model.eval()
        valid_sse = 0.0
        with torch.inference_mode():
            for x, y in valid:
                x = x.to(device, dtype=torch.float32, non_blocking=True)
                y = y.to(device, non_blocking=True)
                valid_sse += F.mse_loss(model(x), y, reduction="sum").item()
        val_mse = valid_sse / len(valid.dataset)
        if not np.isfinite(val_mse):
            raise RuntimeError(f"Non-finite validation MSE at epoch {epoch}")
        if val_mse < best_mse - MIN_IMPROVEMENT:
            best_mse = val_mse
            best_epoch = epoch
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}

        scheduler.step(val_mse)
        train_mse = train_sse / len(train.dataset)
        lr = optimizer.param_groups[0]["lr"]
        rows.append((epoch, train_mse, val_mse, lr))
        print(f"Epoch {epoch:02d} | train MSE={train_mse:.6f} | chr3 MSE={val_mse:.6f} | lr={lr:.2e}", flush=True)
        if epoch - best_epoch >= EARLY_STOP_PATIENCE:
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)
    history = pd.DataFrame(rows, columns=["epoch", "train_optimization_mse", "validation_mse", "learning_rate"])
    return model, history.set_index("epoch"), best_epoch


@torch.inference_mode()
def evaluate_model(
    model: SequenceCNNGRU, metadata: pd.DataFrame, datasets: dict[str, TensorDataset],
    device: torch.device, batch_size: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    rows = []
    predictions = np.empty(len(metadata), dtype=np.float32)
    for split, dataset in datasets.items():
        size = 2 * batch_size if split == "train" else batch_size
        loader = make_loader(dataset, size, device)
        y_pred = np.concatenate([
            model(x.to(device, dtype=torch.float32, non_blocking=True)).cpu().numpy()
            for x, _ in loader
        ])
        if not np.isfinite(y_pred).all():
            raise RuntimeError(f"The checkpoint produced non-finite predictions for {split}")
        y = dataset.tensors[1].numpy()
        predictions[metadata["split"].eq(split).to_numpy(dtype=bool)] = y_pred
        rows.append({
            "split": split, "n": len(y),
            "MSE": mean_squared_error(y, y_pred),
            "MAE": mean_absolute_error(y, y_pred),
            "R2": r2_score(y, y_pred),
            "Pearson_r": float(pearsonr(y, y_pred).statistic),
            "Spearman_rho": float(spearmanr(y, y_pred).statistic),
            "prediction_min": float(y_pred.min()),
            "prediction_max": float(y_pred.max()),
        })
    return pd.DataFrame(rows).set_index("split"), metadata.assign(prediction=predictions)


def write_results(
    output: Path, metrics: pd.DataFrame, predictions: pd.DataFrame,
    *, history: pd.DataFrame | None = None, checkpoint: dict | None = None,
) -> None:
    tables = {"metrics.tsv": metrics, "predictions.tsv.gz": predictions}
    if history is not None:
        tables["training_history.tsv"] = history
    checkpoint_file = "sequence_best.pt"
    filenames = (*tables, checkpoint_file) if checkpoint is not None else tuple(tables)
    with new_result_directory(output, filenames):
        for name, table in tables.items():
            write_tsv(table, output / name)
        if checkpoint is not None:
            with (output / checkpoint_file).open("xb") as stream:
                torch.save(checkpoint, stream)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Fit on training chromosomes and select an epoch on chr3")
    evaluate = commands.add_parser("evaluate", help="Score a saved checkpoint")
    for command in (train, evaluate):
        command.add_argument("--inserts", type=Path, required=True, help="MPRA sequence master TSV")
        command.add_argument("--labels", type=Path, required=True, help="Primary MPRA label TSV")
        command.add_argument("--output-dir", type=Path, required=True, help="New output directory")
        command.add_argument("--device", default="auto", help="auto, cpu, or a CUDA device such as cuda:0")
        command.add_argument("--batch-size", type=int, default=256, help="Training and chr3 batch size")
        command.add_argument("--threads", type=int, default=4, help="PyTorch thread limit on CPU")
    train.add_argument("--epochs", type=int, default=50, help="Maximum training epochs")
    evaluate.add_argument("--checkpoint", type=Path, required=True, help="Saved SequenceCNNGRU checkpoint")
    args = parser.parse_args()

    try:
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists at {args.output_dir}")
        if args.batch_size < 1 or args.threads < 1:
            raise ValueError("--batch-size and --threads must be positive")
        if args.command == "train" and args.epochs < 1:
            raise ValueError("--epochs must be positive")
        device_name = args.device
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        device = torch.device(device_name)
        if device.type == "cpu":
            torch.set_num_threads(args.threads)
        metadata, datasets = load_examples(args.inserts, args.labels)
        print(
            f"PyTorch {torch.__version__} on {device} | {len(datasets['train']):,} train | "
            f"{len(datasets[VALIDATION_SPLIT]):,} chr3 validation", flush=True,
        )

        history = None
        checkpoint = None
        if args.command == "train":
            model, history, best_epoch = fit_model(datasets, device, args.batch_size, args.epochs)
        else:
            saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            model = SequenceCNNGRU()
            model.load_state_dict(saved["state_dict"])
            model = model.to(device)
            best_epoch = saved.get("metadata", {}).get("best_epoch")

        metrics, predictions = evaluate_model(model, metadata, datasets, device, args.batch_size)
        if history is not None:
            checkpoint = {
                "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "metadata": {
                    "model_class": type(model).__name__,
                    "torch_version": str(torch.__version__),
                    "device": str(device),
                    "sequence_length": INSERT_LENGTH,
                    "base_order": BASES,
                    "seed": SEED,
                    "batch_size": args.batch_size,
                    "best_epoch": best_epoch,
                    "train_metrics": metrics.loc["train"].to_dict(),
                    "validation_metrics": metrics.loc[VALIDATION_SPLIT].to_dict(),
                },
            }
        write_results(args.output_dir, metrics, predictions, history=history, checkpoint=checkpoint)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Best epoch: {best_epoch}")
    print(metrics.to_string())
    print(f"Wrote sequence model results to {args.output_dir}")


if __name__ == "__main__":
    main()
