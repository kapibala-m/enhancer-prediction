"""Run the NB21 cross-fitted brain25 analysis."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    evaluate = commands.add_parser("evaluate", help="Evaluate held-out sequence predictions without PyTorch")
    evaluate.add_argument("--sequence-dir", type=Path, required=True)
    evaluate.add_argument("--matrix", type=Path, required=True)
    evaluate.add_argument("--manifest", type=Path, help="Feature manifest TSV (defaults to the project manifest)")
    crossfit = commands.add_parser("crossfit", help="Train four new CNN-GRU components on the NB21 chromosome splits")
    crossfit.add_argument("--inserts", type=Path, required=True)
    crossfit.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    crossfit.add_argument("--epochs", type=int, default=50)
    for command in (evaluate, crossfit):
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists at {args.output_dir}")
        if args.mode == "evaluate":
            from enhancer_prediction.analyses.brain25.evaluation import run_evaluation
            from enhancer_prediction.assemble import DEFAULT_MANIFEST

            run_evaluation(args.matrix, args.labels, args.manifest or DEFAULT_MANIFEST, args.sequence_dir, args.output_dir, args.threads)
        else:
            if args.epochs < 1:
                raise ValueError("--epochs must be positive")
            try:
                from enhancer_prediction.analyses.brain25.crossfit import run_crossfit
            except ModuleNotFoundError as error:
                if error.name != "torch":
                    raise
                parser.error("crossfit requires a PyTorch build for the selected device")
            run_crossfit(args.inserts, args.labels, args.output_dir, args.device, args.epochs, args.threads)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
