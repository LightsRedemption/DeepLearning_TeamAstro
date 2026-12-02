"""Run a short CPU training workflow with the committed sample data."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


DEFAULT_DATA = Path("data/sample_model_ready_splits.npz")
DEFAULT_OUTPUT_ROOT = Path("results/sample_run")


def build_training_command(
    data_path: Path,
    output_root: Path,
    device: str,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
) -> list[str]:
    """Build the baseline-MLP sample training command."""

    return [
        sys.executable,
        "src/train_model.py",
        "--model",
        "baseline_mlp",
        "--data",
        str(data_path),
        "--output-root",
        str(output_root),
        "--device",
        device,
        "--max-epochs",
        str(max_epochs),
        "--patience",
        str(patience),
        "--batch-size",
        str(batch_size),
        "--checkpoint-epochs",
        str(max_epochs),
        "--seed",
        str(seed),
    ]


def expected_artifacts(output_dir: Path) -> tuple[Path, ...]:
    """Return artifacts required from the demonstration run."""

    return (
        output_dir / "best_model.pt",
        output_dir / "feature_scaler.joblib",
        output_dir / "target_scaler.joblib",
        output_dir / "training_history.json",
        output_dir / "timing.json",
        output_dir / "config.json",
        output_dir / "validation" / "metrics.json",
        output_dir / "validation" / "predictions.csv",
        output_dir / "test" / "metrics.json",
        output_dir / "test" / "predictions.csv",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run a short baseline-MLP demonstration using the "
            "committed sample NPZ."
        )
    )

    parser.add_argument(
        "--data",
        type=Path,
        default=DEFAULT_DATA,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "mps", "cuda"],
        default="cpu",
    )

    parser.add_argument(
        "--max-epochs",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Sample data file does not exist: {args.data}"
        )

    if args.max_epochs <= 0:
        raise ValueError("--max-epochs must be positive")

    if args.patience <= 0:
        raise ValueError("--patience must be positive")

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    output_dir = args.output_root / "baseline_mlp"

    if output_dir.exists():
        raise FileExistsError(
            f"Sample output directory already exists: {output_dir}. "
            "Remove it or choose a different --output-root. "
            "This safeguard prevents accidental overwriting."
        )

    args.output_root.mkdir(parents=True, exist_ok=True)

    command = build_training_command(
        data_path=args.data,
        output_root=args.output_root,
        device=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    print("SAMPLE DEMONSTRATION RUN")
    print("This run verifies the training and evaluation workflow.")
    print("Its metrics are not the full 44,650-source research results.")
    print()
    print("Command:")
    print(" ".join(command))
    print()

    start_time = time.perf_counter()
    subprocess.run(command, check=True)
    workflow_seconds = time.perf_counter() - start_time

    missing = [
        path
        for path in expected_artifacts(output_dir)
        if not path.exists()
    ]

    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise RuntimeError(
            "The sample pipeline completed but expected artifacts "
            f"are missing:\n{formatted}"
        )

    summary = {
        "run_type": "sample_demonstration",
        "data": str(args.data),
        "output_directory": str(output_dir),
        "device_requested": args.device,
        "max_epochs": args.max_epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "workflow_seconds": workflow_seconds,
        "full_research_metrics": False,
        "command": command,
        "artifacts": [
            str(path)
            for path in expected_artifacts(output_dir)
        ],
    }

    summary_path = output_dir / "sample_run_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print()
    print("SAMPLE PIPELINE COMPLETED SUCCESSFULLY")
    print(f"Output directory: {output_dir}")
    print(f"Workflow time: {workflow_seconds:.2f} seconds")
    print(f"Summary: {summary_path}")
    print()
    print(
        "These outputs demonstrate reproducibility only and must not "
        "replace the full-data research results."
    )


if __name__ == "__main__":
    main()
