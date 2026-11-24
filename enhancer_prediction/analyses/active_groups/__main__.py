"""Run the PRE03B active enhancer analyses."""

import argparse
from pathlib import Path

from enhancer_prediction.analyses.active_groups.clustering import run_fit
from enhancer_prediction.analyses.active_groups.diagnostics import run_diagnostics
from enhancer_prediction.assemble import DEFAULT_MANIFEST


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    fit = commands.add_parser("fit", help="Fit the groups and assign chr3 active inserts")
    diagnose = commands.add_parser("diagnose", help="Evaluate a completed PRE03B fit")
    diagnose.add_argument("--fit-dir", type=Path, required=True, help="Output of your local fit command")
    for command in (fit, diagnose):
        command.add_argument("--matrix", type=Path, required=True)
        command.add_argument("--labels", type=Path, required=True)
        command.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        if args.output_dir.exists() or args.output_dir.is_symlink():
            raise FileExistsError(f"Output already exists at {args.output_dir}")
        if args.mode == "fit":
            run_fit(args.matrix, args.labels, args.manifest, args.output_dir, args.threads)
        else:
            run_diagnostics(args.matrix, args.labels, args.manifest, args.fit_dir, args.output_dir, args.threads)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
