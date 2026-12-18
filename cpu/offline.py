"""Deny unexpected socket calls during isolated, single-process CPU trials."""

import socket
from contextlib import contextmanager
from ipaddress import ip_address
from unittest.mock import patch


@contextmanager
def offline_guard(server_ip: str | None = None):
    """Also fail if a dependency catches the original socket error."""
    violations = 0

    def check(host, port):
        """Restrict the trial to loopback and the pre-resolved model service."""
        nonlocal violations
        if host in ("localhost", "127.0.0.1", "::1"):
            return
        if server_ip and host in ("ocr-cpu-vl", server_ip) and str(port) == "8080":
            return
        violations += 1
        raise PermissionError("Blocked offline connection")

    lookup = socket.getaddrinfo

    def resolve(host, port, *args, **kwargs):
        if isinstance(host, bytes):
            host = host.decode("ascii")
        check(host, port)
        if host == "ocr-cpu-vl":
            host = str(ip_address(server_ip))
        return lookup(host, port, *args, **kwargs)

    def guard(original):
        def connect(sock, address):
            if sock.family in (socket.AF_INET, socket.AF_INET6):
                check(*address[:2])
            return original(sock, address)

        return connect

    with (
        patch.object(socket, "getaddrinfo", resolve),
        patch.object(socket.socket, "connect", guard(socket.socket.connect)),
        patch.object(socket.socket, "connect_ex", guard(socket.socket.connect_ex)),
    ):
        try:
            yield
        finally:
            if violations:
                raise RuntimeError(f"{violations} forbidden offline socket attempts")
