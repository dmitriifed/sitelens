import pytest
import torch

from sitelens.device import resolve_device


def test_default_is_cpu_without_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")


def test_default_is_cuda_when_available(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device() == torch.device("cuda")


def test_cpu_by_name_even_with_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("cpu") == torch.device("cpu")


def test_accepts_a_torch_device():
    assert resolve_device(torch.device("cpu")) == torch.device("cpu")


def test_cuda_without_cuda_raises(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA was requested"):
        resolve_device("cuda")


def test_unsupported_device_raises():
    with pytest.raises(ValueError, match="unsupported device"):
        resolve_device("mps")


@pytest.mark.gpu
def test_cuda_runs_on_a_real_gpu():
    device = resolve_device("cuda")
    x = torch.ones(4, device=device)
    assert device.type == "cuda"
    assert x.device.type == "cuda"
    assert float(x.sum()) == 4.0
