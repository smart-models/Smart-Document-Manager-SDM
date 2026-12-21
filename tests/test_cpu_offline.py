"""CPU qualification tests for offline."""

import socket

import pytest

from cpu.offline import offline_guard


def test_swallowed_attempt_still_fails():
    with pytest.raises(RuntimeError, match="offline"):
        with offline_guard():
            with pytest.raises(PermissionError):
                socket.getaddrinfo("blocked.invalid", 443)


def test_bytes_host_resolves_only_to_pinned_server():
    with offline_guard("192.0.2.1"):
        addresses = socket.getaddrinfo(b"ocr-cpu-vl", 8080)
        assert {info[-1][0] for info in addresses} == {"192.0.2.1"}


def test_block_numeric_ip_and_wrong_port():
    with pytest.raises(RuntimeError):
        with offline_guard("192.0.2.1"):
            with socket.socket() as sock:
                with pytest.raises(PermissionError):
                    sock.connect(("192.0.2.1", 443))
                with pytest.raises(PermissionError):
                    sock.connect_ex(("192.0.2.2", 8080))
            assert socket.getaddrinfo("127.0.0.1", 80)
