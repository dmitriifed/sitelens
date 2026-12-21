"""The suite's own rules, from conftest.py."""

import socket

import pytest


def test_connection_is_refused():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        with pytest.raises(RuntimeError, match="must not use the network"):
            sock.connect(("192.0.2.1", 80))


def test_name_lookup_is_refused():
    with pytest.raises(RuntimeError, match="must not use the network"):
        socket.getaddrinfo("example.com", 80)


def test_worker_processes_still_start():
    import multiprocessing

    # forkserver, Python 3.14's default, starts workers through a Unix-domain
    # socket. Named here so 3.12 takes the same path and does not fork a process
    # in which torch has started threads.
    process = multiprocessing.get_context("forkserver").Process(target=int)
    process.start()
    process.join(30)
    assert process.exitcode == 0
