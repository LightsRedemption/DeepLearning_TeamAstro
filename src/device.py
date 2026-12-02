"""Portable PyTorch device selection."""

from __future__ import annotations

import torch


SUPPORTED_DEVICES = ("auto", "cpu", "mps", "cuda")


def resolve_device(requested: str) -> torch.device:
    """Resolve auto, CPU, MPS, or CUDA to an available device."""

    requested = requested.lower()

    if requested not in SUPPORTED_DEVICES:
        raise ValueError(
            f"Unsupported device {requested!r}. "
            f"Choose from: {', '.join(SUPPORTED_DEVICES)}."
        )

    if requested == "cpu":
        return torch.device("cpu")

    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but is not available. "
                "Use --device cpu or --device auto."
            )
        return torch.device("cuda")

    if requested == "mps":
        if not (
            hasattr(torch.backends, "mps")
            and torch.backends.mps.is_available()
        ):
            raise RuntimeError(
                "MPS was requested but is not available. "
                "Use --device cpu or --device auto."
            )
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    if (
        hasattr(torch.backends, "mps")
        and torch.backends.mps.is_available()
    ):
        return torch.device("mps")

    return torch.device("cpu")
