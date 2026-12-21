"""Test rules for the whole suite: no network, and GPU tests only where a GPU exists."""

import socket

import pytest
import torch


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Fail any test that connects to the network or looks up a host name.

    This covers Python's socket module, not C libraries that open their own
    connections. Unix-domain sockets stay allowed: they are local, and Python
    3.14 starts worker processes through one.
    """
    real_connect = socket.socket.connect

    def refuse(*args, **kwargs):
        raise RuntimeError("tests must not use the network")

    def connect(self, address, *args, **kwargs):
        if self.family == socket.AF_UNIX:
            return real_connect(self, address, *args, **kwargs)
        refuse()

    monkeypatch.setattr(socket.socket, "connect", connect)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def pytest_collection_modifyitems(config, items):
    """Skip tests marked gpu when CUDA is not available."""
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
