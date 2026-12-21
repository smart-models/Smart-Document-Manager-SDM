"""Prepare immutable HF snapshots at build time or verify them without networking."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen


def assets(target: str) -> dict[Path, dict]:
    """Resolve the pinned files needed by a single image."""
    directories = {"trial": {"layout", "native"}, "server": {"gguf"}, "api": {"layout"}}
    files = {}
    for group in json.loads(Path(__file__).with_name("models.json").read_bytes()):
        directory = group["directory"]
        repo = group["repository"]
        rev = group["revision"]
        for item in group["files"]:
            if not item["enabled"]:
                continue
            name = item["name"]
            paths = []
            if directory in directories[target]:
                paths.append(Path(directory, name))
            if (
                directory == "native"
                and name == "tokenizer.json"
                and target != "server"
            ):
                paths.append(
                    Path(
                        "hf/hub",
                        "models--" + repo.replace("/", "--"),
                        "snapshots",
                        rev,
                        name,
                    )
                )
            for path in paths:
                if path in files:
                    raise ValueError(f"Duplicate destination {path}")
                files[path] = {
                    **item,
                    "url": f"https://huggingface.co/{repo}/resolve/{rev}/{name}",
                }
    return files


def verify_file(path: Path, expected: str) -> None:
    """Stream a file through SHA-256 and reject unexpected bytes."""
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")


def destination(root: Path, relative: Path) -> Path:
    """Resolve a relative path inside the configured model root."""
    path = root / relative
    if (
        relative.anchor
        or ".." in relative.parts
        or not path.resolve().is_relative_to(root.resolve())
    ):
        raise ValueError("Invalid asset destination")
    return path


def check(path: Path, item: dict) -> None:
    """Reject wrong sizes before reading large files."""
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Unexpected size for {path.name}")
    verify_file(path, item["sha256"])


def verify(root: Path, files: dict[Path, dict]) -> None:
    """Verify the full target inventory offline."""
    for relative, item in files.items():
        check(destination(root, relative), item)


def fetch(root: Path, files: dict[Path, dict]) -> None:
    """Download to a sibling file and publish only verified bytes."""
    for relative, item in files.items():
        path = destination(root, relative)
        if path.is_file() and path.stat().st_size == item["size"]:
            try:
                verify_file(path, item["sha256"])
                continue
            except ValueError:
                pass
        path.parent.mkdir(parents=True, exist_ok=True)
        print("Preparing", relative, flush=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            staging = Path(tmp.name)
        try:
            with urlopen(item["url"], timeout=120) as source, staging.open("wb") as out:
                while data := source.read(1024 * 1024):
                    if out.tell() + len(data) > item["size"]:
                        raise ValueError(f"Unexpected size for {path.name}")
                    out.write(data)
            check(staging, item)
            staging.chmod(0o444)
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "verify"])
    parser.add_argument("--target", choices=["trial", "server", "api"], default="trial")
    parser.add_argument("--root", type=Path, default=Path("/models"))
    args = parser.parse_args()
    files = assets(args.target)
    if args.action == "fetch":
        fetch(args.root, files)
    verify(args.root, files)
