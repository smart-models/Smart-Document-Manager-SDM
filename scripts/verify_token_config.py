"""Validate OCR/MCP, storage and private inference credentials without logging them."""

from __future__ import annotations

import os
from pathlib import Path
import re
import stat
import subprocess
import sys
from typing import Mapping

if __package__:
    from .stack_core import ConfigurationError, boolean, parse_input
else:
    from stack_core import ConfigurationError, boolean, parse_input


def _token_entries(key: str, values: Mapping[str, str], errors: list[str]) -> set:
    """Return the tokens of a ``token:label`` list, reporting bad entries."""
    tokens, labels = set(), set()
    for position, entry in enumerate(values.get(key, "").split(","), 1):
        if not entry.strip():
            continue
        token, separator, label = entry.strip().partition(":")
        token, label = token.strip(), label.strip()
        if not separator or not token or not re.fullmatch(r"[A-Za-z0-9._-]+", label):
            errors.append(
                f"{key} entry #{position} must use token:label "
                "with a valid label; value withheld."
            )
            continue
        if token in tokens or label in labels:
            errors.append(
                f"{key} entry #{position} repeats a token or label; values withheld."
            )
        tokens.add(token)
        labels.add(label)
    return tokens


def _private_posix(mode: os.stat_result) -> bool:
    """Check both host privacy and the effective 1000:1000 bind-mount reader."""
    allowed = 0o640 if mode.st_gid == 1000 else 0o600
    readable = mode.st_mode & (0o400 if mode.st_uid == 1000 else 0o040)
    return bool(readable) and not (stat.S_IMODE(mode.st_mode) & ~allowed)


def _private_file(path: Path, mode: os.stat_result) -> bool:
    if os.name == "posix":
        return _private_posix(mode)
    if os.name == "nt":
        # Windows stat() does not reflect ACLs. Reject broad allow rules using
        # well-known SIDs, independently of the user's Windows display language.
        result = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "$ErrorActionPreference='Stop';"
                "$acl=[IO.File]::GetAccessControl($env:OCR_GPU_INTERNAL_SECRET_FILE);"
                "foreach($r in $acl.GetAccessRules($true,$true,"
                "[System.Security.Principal.SecurityIdentifier])){"
                "if($r.AccessControlType -eq 'Allow' -and "
                "$r.IdentityReference.Value -in "
                "'S-1-1-0','S-1-5-11','S-1-5-32-545'){exit 1}}",
            ],
            env={**os.environ, "OCR_GPU_INTERNAL_SECRET_FILE": str(path)},
            capture_output=True,
            timeout=10,
        )
        return result.returncode == 0
    return False


def validate_gpu_secret(values: Mapping[str, str]) -> list[str]:
    """Require a private file with one dedicated printable ASCII bearer token."""
    if not values.get("OCR_GPU_DEVICES"):
        return []
    try:
        if boolean(values.get("OCR_ARCHIVE_ONLY", ""), False, "OCR_ARCHIVE_ONLY"):
            return []
    except ConfigurationError as exc:
        return [str(exc)]
    key = "OCR_GPU_INTERNAL_SECRET_FILE"
    invalid = [f"{key} must name a protected, readable file with one private token."]
    try:
        root = Path(__file__).resolve().parents[1]
        path = root / values.get(key, "")
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= 4096:
            return invalid
        # A build context or shared bind could leak this key across images.
        if path.resolve().is_relative_to(root):
            return invalid
        with path.open("rb") as stream:
            token = (
                stream.read(4097).decode("ascii").removesuffix("\n").removesuffix("\r")
            )
        if not re.fullmatch(r"[!-~]{1,4096}", token):
            return invalid
        credentials = {
            value.strip()
            for name, value in values.items()
            if (
                name.startswith(("OCR_SEAWEED_", "OCR_S3_"))
                and name.endswith(("_KEY", "_PASSWORD"))
            )
            or name == "UPSTREAM_CLIENT_TOKEN"
        }
        for name in ("MCP_API_TOKENS", "OCR_SERVER_API_TOKENS"):
            credentials.update(_token_entries(name, values, []))
        if token in credentials:
            return [f"{key} must be distinct from API, MCP and storage credentials."]
        if not _private_file(path, info):
            return invalid
    except (OSError, ValueError, subprocess.SubprocessError):
        return invalid
    return []


def validate_config(values: Mapping[str, str]) -> list[str]:
    """Return variable names and failure reasons; never include secret values."""
    errors = []

    def enabled(key: str, default: bool = False) -> bool:
        try:
            return boolean(values.get(key, ""), default, key)
        except ConfigurationError as error:
            errors.append(str(error))
            return default

    if values.get("OCR_SERVER_API_TOKEN", "").strip():
        errors.append(
            "OCR_SERVER_API_TOKEN was replaced by OCR_SERVER_API_TOKENS: rewrite "
            "it as token:label; value withheld."
        )
    api = _token_entries("OCR_SERVER_API_TOKENS", values, errors)
    upstream = values.get("UPSTREAM_CLIENT_TOKEN", "")
    if not upstream.strip():
        upstream = ""
    if upstream in api:
        errors.append(
            "UPSTREAM_CLIENT_TOKEN is accepted by ocr-api automatically; do not "
            "also list it in OCR_SERVER_API_TOKENS."
        )
    if enabled("MCP_SERVER_ENABLED", True):
        if api and not upstream:
            errors.append(
                "UPSTREAM_CLIENT_TOKEN is required when OCR_SERVER_API_TOKENS "
                "enables API authentication: ocr-mcp presents it to ocr-api."
            )
        tokens = _token_entries("MCP_API_TOKENS", values, errors)
        if not tokens:
            errors.append(
                "MCP_API_TOKENS is empty: configure inbound tokens or start "
                "with --no-mcp / -NoMcp."
            )
        if tokens.intersection((api | {upstream}) - {""}):
            errors.append(
                "MCP_API_TOKENS must be distinct from OCR_SERVER_API_TOKENS and "
                "UPSTREAM_CLIENT_TOKEN; credentials must not open both services."
            )

    storage = "storage" in {
        item.strip() for item in values.get("COMPOSE_PROFILES", "").split(",")
    }
    required = set()
    if enabled("OCR_STORAGE_ENABLED"):
        required.update({"OCR_S3_ACCESS_KEY", "OCR_S3_SECRET_KEY"})
    if enabled("OCR_STORAGE_BROWSER_ENABLED"):
        required.update({"OCR_S3_BROWSER_ACCESS_KEY", "OCR_S3_BROWSER_SECRET_KEY"})
    if storage:
        required.update({"OCR_SEAWEED_ADMIN_PASSWORD", "OCR_SEAWEED_READER_PASSWORD"})
        for role in ("ADMIN_", "", "READER_", "BROWSER_"):
            required.update(
                f"OCR_S3_{role}{kind}" for kind in ("ACCESS_KEY", "SECRET_KEY")
            )
        retention = values.get("OCR_S3_RETENTION_DAYS", "") or "30"
        if not retention.isascii() or not retention.isdigit():
            errors.append("OCR_S3_RETENTION_DAYS must be an integer >= 0.")
        for kind in ("ACCESS_KEY", "SECRET_KEY"):
            credentials = [
                values.get(f"OCR_S3_{role}{kind}", "")
                for role in ("ADMIN_", "", "READER_", "BROWSER_")
            ]
            present = [value for value in credentials if value]
            if len(present) != len(set(present)):
                errors.append(
                    f"Storage {kind} credentials must be distinct for admin, "
                    "writer, reader and browser; values withheld."
                )
    missing = sorted(key for key in required if not values.get(key, "").strip())
    if missing:
        errors.append(
            "Missing storage credentials: "
            + ", ".join(missing)
            + ". Run python scripts/configure_storage.py --env-file <your-env-file>."
        )
    errors.extend(validate_gpu_secret(values))
    return errors


def main() -> int:
    """Validate token and storage settings from stdin and return a CLI exit code."""
    values, _ = parse_input(sys.stdin.read())
    errors = validate_config(values)
    for error in errors:
        print(f"[ERROR] {error}", file=sys.stderr)
    if not errors:
        print("Token and storage configuration: OK (credential values withheld).")
        if not values.get("OCR_SERVER_API_TOKENS", "").strip():
            print(
                "[WARN] OCR API authentication is disabled; "
                "keep the host loopback boundary.",
                file=sys.stderr,
            )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
