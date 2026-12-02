import pytest
import torch

from src.device import resolve_device


def test_cpu_resolves_successfully():
    device = resolve_device("cpu")
    assert device.type == "cpu"


def test_auto_returns_supported_device():
    device = resolve_device("auto")
    assert device.type in {"cpu", "mps", "cuda"}


def test_auto_prefers_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(
            torch.backends.mps,
            "is_available",
            lambda: True,
        )

    assert resolve_device("auto").type == "cuda"


def test_auto_uses_mps_when_cuda_is_unavailable(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    if not hasattr(torch.backends, "mps"):
        pytest.skip("This PyTorch build has no MPS backend")

    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: True,
    )

    assert resolve_device("auto").type == "mps"


def test_auto_falls_back_to_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    if hasattr(torch.backends, "mps"):
        monkeypatch.setattr(
            torch.backends.mps,
            "is_available",
            lambda: False,
        )

    assert resolve_device("auto").type == "cpu"


def test_unavailable_cuda_has_useful_error(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(
        RuntimeError,
        match=r"Use --device cpu or --device auto",
    ):
        resolve_device("cuda")


def test_unavailable_mps_has_useful_error(monkeypatch):
    if not hasattr(torch.backends, "mps"):
        pytest.skip("This PyTorch build has no MPS backend")

    monkeypatch.setattr(
        torch.backends.mps,
        "is_available",
        lambda: False,
    )

    with pytest.raises(
        RuntimeError,
        match=r"Use --device cpu or --device auto",
    ):
        resolve_device("mps")


def test_unknown_device_is_rejected():
    with pytest.raises(ValueError, match="Unsupported device"):
        resolve_device("tpu")
