import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def write_tiny_sample(path: Path) -> None:
    """Create a tiny finite sample for a CPU pipeline smoke test."""

    rng = np.random.default_rng(42)

    np.savez_compressed(
        path,
        X_train=rng.normal(size=(32, 108)).astype(np.float32),
        y_train=rng.normal(size=(32, 5)).astype(np.float32),
        train_source_ids=np.arange(1000, 1032, dtype=np.int64),
        X_validation=rng.normal(size=(12, 108)).astype(np.float32),
        y_validation=rng.normal(size=(12, 5)).astype(np.float32),
        validation_source_ids=np.arange(2000, 2012, dtype=np.int64),
        X_test=rng.normal(size=(12, 108)).astype(np.float32),
        y_test=rng.normal(size=(12, 5)).astype(np.float32),
        test_source_ids=np.arange(3000, 3012, dtype=np.int64),
        target_names=np.array(
            ["TEFF", "LOGG", "FE_H", "N_O", "AL_FE"]
        ),
    )


def test_sample_pipeline_cpu_smoke(tmp_path):
    """The sample pipeline must train and write expected artifacts."""

    data_path = tmp_path / "tiny_sample.npz"
    output_root = tmp_path / "sample_results"

    write_tiny_sample(data_path)

    command = [
        sys.executable,
        "src/run_sample_pipeline.py",
        "--data",
        str(data_path),
        "--output-root",
        str(output_root),
        "--device",
        "cpu",
        "--max-epochs",
        "2",
        "--patience",
        "1",
        "--batch-size",
        "16",
        "--seed",
        "42",
    ]

    completed = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )

    output_dir = output_root / "baseline_mlp"

    expected = (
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
        output_dir / "sample_run_summary.json",
    )

    for path in expected:
        assert path.exists(), f"Missing sample artifact: {path}"

    summary = json.loads(
        (output_dir / "sample_run_summary.json").read_text(
            encoding="utf-8"
        )
    )

    assert summary["run_type"] == "sample_demonstration"
    assert summary["device_requested"] == "cpu"
    assert summary["max_epochs"] == 2
    assert summary["full_research_metrics"] is False

    assert "SAMPLE PIPELINE COMPLETED SUCCESSFULLY" in completed.stdout


def test_sample_pipeline_refuses_to_overwrite(tmp_path):
    """An existing sample output must not be overwritten."""

    data_path = tmp_path / "tiny_sample.npz"
    output_root = tmp_path / "sample_results"
    existing_output = output_root / "baseline_mlp"

    write_tiny_sample(data_path)
    existing_output.mkdir(parents=True)

    command = [
        sys.executable,
        "src/run_sample_pipeline.py",
        "--data",
        str(data_path),
        "--output-root",
        str(output_root),
        "--device",
        "cpu",
        "--max-epochs",
        "1",
    ]

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0

    combined_output = completed.stdout + completed.stderr
    assert "prevents accidental overwriting" in combined_output
