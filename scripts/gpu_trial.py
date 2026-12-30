"""Freeze and verify isolated SDM GPU benchmark variants, away from production."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

if __package__:
    from . import verify_compose_security, verify_token_config
else:
    import verify_compose_security
    import verify_token_config

ROOT = Path(__file__).resolve().parents[1]
BASE = "8e684ffd68fe3471882746979f180603da77f0c1"
OVERLAY = ROOT / "benchmarks/gpu/compose.trial.yml"
MODEL = "vllm-paddleocr"
API = "ocr-api"
BINDS = {
    MODEL: {"/app/launcher": "vllm", "/app/ocrserver": "ocrserver"},
    API: {"/app/calibration": "calibration", "/app/frontend/dist": "frontend/dist"},
}


def command(args, *, env=None, timeout=120):
    """Keep stderr, resolved configuration and environment out of trial records."""
    result = subprocess.run(
        args, cwd=ROOT, env=env, capture_output=True, timeout=timeout
    )
    if result.returncode:
        raise RuntimeError(f"{Path(args[0]).name} failed (exit {result.returncode})")
    return result.stdout.decode("utf-8").strip()


def check_identity(expected, observed):
    """Reject missing or different identity fields without printing values."""
    if not expected or any(v is None or v == "" for v in expected.values()):
        raise ValueError("Incomplete identity")
    wrong = sorted(k for k, v in expected.items() if observed.get(k) != v)
    if wrong:
        raise ValueError("Trial mismatch in " + ", ".join(wrong))


def digest(data):
    """Return a SHA-256 digest of a binary payload."""
    return hashlib.sha256(data).hexdigest()


def identity(data):
    """Hash a canonical JSON value."""
    return digest(json.dumps(data, sort_keys=True).encode())


def source_manifest(source):
    """Hash the snapshot and reject local environments and symlinks."""
    files = {}
    for path in sorted(source.rglob("*")):
        if path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            raise ValueError("Unexpected link in trial source")
        if path.is_dir():
            continue
        if (
            not path.is_file()
            or (path.name.startswith(".env") and path.name != ".env.example")
            or path.suffix == ".env"
        ):
            raise ValueError("Unexpected file in trial source")
        files[path.relative_to(source).as_posix()] = digest(path.read_bytes())
    return files


def verify_source(source, variant, allow=()):
    """Verify A against Git and bound candidate input to project files."""
    files = source_manifest(source)
    if variant == "A":
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "source.tar"
            command(["git", "archive", "--format=tar", "-o", str(archive), BASE])
            with tarfile.open(archive) as tar:
                reference = {
                    f.name: digest(tar.extractfile(f).read()) for f in tar if f.isfile()
                }
        if reference != files:
            raise ValueError("A must be the exact reference git archive")
    else:
        tracked = set(command(["git", "ls-files", "-z"]).split("\0"))
        for name in allow:
            if name in {
                "calibration/field_report.pdf",
                "calibration/operations_bulletin.pdf",
            }:
                manifest = "calibration/manifest.json"
                raw = (ROOT / manifest).read_bytes()
                if files.get(manifest) != digest(raw):
                    raise ValueError("Calibration manifest mismatch")
                fixtures = json.loads(raw)["fixtures"]["files"]
                hashes = [f["sha256"] for f in fixtures if f["path"] == Path(name).name]
                if name not in files or hashes != [files[name]]:
                    raise ValueError("Calibration fixture mismatch")
                continue
            if not re.fullmatch(
                r"(?:ocrserver|scripts|tests|vllm)/(?:[a-zA-Z0-9_]+/)*[a-zA-Z0-9_]+\.py",
                name,
            ):
                raise ValueError("Unexpected candidate source")
        extras = (
            set(files)
            - tracked
            - {
                "Dockerfile.vllm-033",
                "Dockerfile.vllm-036",
                "benchmarks/gpu/vllm-036.json",
                "benchmarks/gpu/compose.trial.yml",
                "benchmarks/gpu/vllm-033.json",
            }
            - set(allow)
        )
        if extras:
            raise ValueError(
                "Untracked candidate sources. Use an explicit snapshot list"
            )
    return files


def project_name(campaign, variant, device):
    """Create a distinct Compose namespace for each trial and GPU."""
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,40}", variant) or device < 0:
        raise ValueError("Invalid variant or device")
    return "sdm-trial-" + identity([str(campaign.resolve()), variant, device])[:16]


def check_owner(labels, project, service):
    """Verify project and service labels before touching a container."""
    check_identity(
        {"com.docker.compose.project": project, "com.docker.compose.service": service},
        labels,
    )


def check_mounts(mounts, source, targets):
    """Require the exact exported paths, mounted read-only."""
    binds = {m["Destination"]: m for m in mounts if m["Type"] == "bind"}
    if set(binds) != set(targets):
        raise ValueError("Unexpected bind targets")
    for dest, relative in targets.items():
        m = binds[dest]
        host = m["Source"]
        if os.name == "nt":
            host = re.sub(
                r"^/(?:run/desktop/mnt/host|host_mnt)/([a-zA-Z])/", r"\1:/", host
            )
        if m["RW"] or Path(host).resolve() != (source / relative).resolve():
            raise ValueError("Source mount mismatch")


def gpu_uuid(device):
    """Resolve a host index to a stable device identifier."""
    uuid = command(
        ["nvidia-smi", "-i", str(device), "--query-gpu=uuid", "--format=csv,noheader"]
    )
    if not re.fullmatch(r"GPU-[\da-fA-F-]+", uuid):
        raise ValueError("Missing or ambiguous device UUID")
    return uuid


def image_id(tag):
    """Read the Docker image ID behind a reference."""
    return command(["docker", "image", "inspect", "--format", "{{.Id}}", tag])


ENGINE_ONLY = {
    "Dockerfile.vllm",
    "Dockerfile.vllm-033",
    "Dockerfile.vllm-036",
    "requirements/vllm-security.txt",
    "ocrserver/autotune/tiers.py",
    "vllm/stage1_entrypoint.py",
}


def shared_api(campaign, variant, device, uuid, files):
    """Verify the sealed API image and reject changes outside the engine."""
    project = project_name(campaign, variant, device)
    folder = campaign.resolve() / variant
    if folder.resolve() != folder:
        raise ValueError("Invalid reference directory")
    seal = json.loads((folder / f"seal-{device}.json").read_text(encoding="utf-8"))
    reference = seal["files"]
    check_identity(
        {"project": project, "uuid": uuid, "source": identity(reference)}, seal
    )
    if any(
        reference.get(k) != files.get(k)
        for k in (reference.keys() | files.keys()) - ENGINE_ONLY
    ):
        raise ValueError("Non-engine source mismatch")
    api = seal["images"][API]
    try:
        check_identity({"id": api["id"]}, {"id": image_id(api["tag"])})
    except RuntimeError as exc:
        raise ValueError("Missing API image") from exc
    return api


def freeze(args, folder, project):
    """Build the exported sources and record immutable image identities."""
    source = args.source.resolve()
    if source != folder / "source" or not source.is_dir():
        raise ValueError("Use a clean export under CAMPAIGN/VARIANT/source")
    files = verify_source(source, args.variant, args.allow_source)
    signature = identity(files)
    seal = folder / f"seal-{args.device}.json"
    if seal.exists():
        raise ValueError("Variant already frozen")
    state = {
        "source": signature,
        "project": project,
        "uuid": gpu_uuid(args.device),
        "images": {},
    }
    for service, recipe, flags, python in (
        (API, "Dockerfile", ["--target", "ocr-api"], "python"),
        (MODEL, args.recipe, [], "python3"),
    ):
        if service == API and args.api_from:
            state["images"][API] = shared_api(
                args.campaign, args.api_from, args.device, state["uuid"], files
            )
            continue
        tag = f"{project}-{service}:{signature[:16]}"
        iid = folder / f"{service}-{args.device}.iid"
        command(
            [
                "docker",
                "build",
                *flags,
                "--iidfile",
                str(iid),
                "-t",
                tag,
                "-f",
                str(source / recipe),
                str(source),
            ],
            timeout=5400,
        )
        built = iid.read_text().strip()
        check_identity({"image": built}, {"image": image_id(tag)})
        packages = command(
            [
                "docker",
                "run",
                "--rm",
                "--pull=never",
                "--read-only",
                "--network=none",
                "--cap-drop=ALL",
                "--security-opt=no-new-privileges",
                "--entrypoint",
                python,
                built,
                "-m",
                "pip",
                "list",
                "--format=json",
            ]
        )
        state["images"][service] = {
            "tag": tag,
            "id": built,
            "recipe": recipe,
            "base": [
                s
                for s in (source / recipe).read_text().splitlines()
                if s.startswith("FROM ")
            ],
            "packages": json.loads(packages),
        }
    if files != source_manifest(source):
        raise ValueError("Sources changed during build")
    state["files"] = files
    with seal.open("x", encoding="utf-8") as handle:
        json.dump(state, handle, sort_keys=True, indent=2)
    return {
        "project": project,
        "source": signature,
        "images": {k: v["id"] for k, v in state["images"].items()},
    }


def containers(project):
    """Return only the expected pair belonging to this project."""
    ids = command(
        [
            "docker",
            "ps",
            "-aq",
            "--filter",
            f"label=com.docker.compose.project={project}",
        ]
    ).splitlines()
    result = {}
    if ids:
        for record in json.loads(command(["docker", "inspect", *ids])):
            labels = record["Config"]["Labels"]
            service = labels.get("com.docker.compose.service")
            if service not in BINDS or service in result:
                raise ValueError("Unexpected trial container")
            check_owner(labels, project, service)
            result[service] = record
    return result


def stop(project):
    """Stop and remove owned containers without deleting volumes."""
    owned = containers(project)
    for service in (API, MODEL):
        if service in owned:
            cid = owned[service]["Id"]
            command(["docker", "stop", cid], timeout=300)
            command(["docker", "rm", cid])


ALIAS = "PaddleOCR-VL-0.9B"
REVISION = "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5"


def workload(api):
    """Validate the OCR comparison contract without recording unrelated env."""
    expected = {
        "OCR_TABLE_REREAD": True,
        "OCR_LAYOUT_RECTIFY": "off",
        "OCR_VLLM_SERVED_MODEL": ALIAS,
        "OCR_VLLM_MODEL_REVISION": REVISION,
        "OCR_PAGE_PARALLELISM": 1,
        "OCR_PARSE_DPI": 250,
        "OCR_PDF_MAX_PAGE_PIXELS": 25_000_000,
        "OCR_PAGE_TIMEOUT": 120.0,
        "OCR_REQUEST_TIMEOUT": 600.0,
    }
    for key, default in expected.items():
        raw = api.get(key) or ""
        if not raw.strip():
            continue
        if isinstance(default, bool):
            value = raw.strip().lower() in {"1", "true", "yes", "on"}
        else:
            try:
                value = type(default)(raw)
            except ValueError:
                raise ValueError(f"Invalid trial setting {key}") from None
        if value != default:
            raise ValueError(f"Trial mismatch in {key}")
    return expected


def profile_identity(autotune):
    """Bind the host record to the public profile and actual serial predictor."""
    effective = autotune["effective"]
    if (
        type(effective.get("page_parallelism")) is not int
        or effective["page_parallelism"] != 1
    ):
        raise ValueError("Invalid trial page parallelism")
    keys = (
        "action",
        "mode",
        "objective",
        "decisions",
        "effective",
        "measured_candidates",
    )
    return identity({key: autotune.get(key) for key in keys})


def configuration(args, project, source, images):
    """Validate resolved Compose hardening, credentials and isolation."""
    env = {
        **os.environ,
        "TRIAL_NAME": project,
        "SDM_RUNTIME_ID": project,
        "TRIAL_API_IMAGE": images[API]["tag"],
        "TRIAL_MODEL_IMAGE": images[MODEL]["tag"],
        "OCR_GPU_DEVICE": str(args.device),
        "COMPOSE_PROFILES": "",
        "OCR_STORAGE_ENABLED": "false",
        "OCR_STORAGE_BROWSER_ENABLED": "false",
    }
    if args.lanes or args.slots:
        env["OCR_AUTOTUNE"] = "off"
    for value, name in (
        (args.lanes, "OCR_VL_LANES"),
        (args.slots, "OCR_VL_MAX_INFLIGHT"),
    ):
        if value is not None:
            if value < 1:
                raise ValueError("Concurrency must be positive")
            env[name] = str(value)
    cmd = [
        "docker",
        "compose",
        "-p",
        project,
        "--project-directory",
        str(source),
        "--env-file",
        str(args.env_file.resolve()),
        "-f",
        str(source / "compose.yml"),
        "-f",
        str(OVERLAY),
    ]
    cfg = json.loads(command([*cmd, "config", "--format", "json"], env=env))
    if verify_compose_security.validate_config(cfg):
        raise ValueError("Unsafe Compose configuration")
    services = cfg["services"]
    api = services[API]["environment"]
    workload(api)
    engine = services[MODEL]["environment"]
    check_identity(
        {"alias": ALIAS, "revision": REVISION},
        {
            "alias": engine.get("OCR_VLLM_SERVED_MODEL_NAME") or ALIAS,
            "revision": engine.get("OCR_VLLM_MODEL_REVISION") or REVISION,
        },
    )
    if verify_token_config.validate_config({**api, "MCP_SERVER_ENABLED": "false"}):
        raise ValueError("Invalid trial credentials")
    for group in ("volumes", "networks"):
        for key, value in cfg[group].items():
            if value.get("external") or value["name"] != f"{project}-{key}":
                raise ValueError("Non-isolated trial resources")
    for name in BINDS:
        service = services[name]
        check_composed_mounts(service.get("volumes", []), source, name)
        if service.get("build") or service["image"] != images[name]["tag"]:
            raise ValueError("Unexpected build or tag")
        devices = service["deploy"]["resources"]["reservations"]["devices"]
        if len(devices) != 1 or devices[0]["device_ids"] != [str(args.device)]:
            raise ValueError("GPU reservation mismatch")
    return cmd, env, cfg


def check_volumes(mounts, project, service):
    """Match the exact profile, model cache and runtime volumes by destination."""
    expected = {"/app/runtime": "ocr-runtime-profile"}
    if service == API:
        expected.update(
            {
                "/app/model_cache/autotune": "ocr-autotune-profile",
                "/app/model_cache/hf": "vllm-model-cache",
                "/home/appuser/.paddlex": "ocr-paddlex-cache",
            }
        )
    else:
        expected["/root/.cache/huggingface"] = "vllm-model-cache"
    volumes = {m["Destination"]: m["Name"] for m in mounts if m["Type"] == "volume"}
    if volumes != {key: f"{project}-{value}" for key, value in expected.items()}:
        raise ValueError("Trial volume mismatch")


def check_composed_mounts(mounts, source, service):
    """Validate bind and volume ownership before creating either service."""
    normalized = []
    for mount in mounts:
        kind = mount["type"]
        target = mount["target"]
        readonly = kind == "bind" or (
            service == API and target in {"/app/runtime", "/app/model_cache/hf"}
        )
        if kind not in {"bind", "volume"} or bool(mount.get("read_only")) != readonly:
            raise ValueError("Unexpected trial mount privileges")
        normalized.append(
            dict(
                Type=kind,
                Source=mount["source"],
                Name="test-" + mount["source"],
                Destination=target,
                RW=not readonly,
            )
        )
    if len({m["Destination"] for m in normalized}) != len(mounts):
        raise ValueError("Duplicate mount")
    check_mounts(normalized, source, BINDS[service])
    check_volumes(normalized, "test", service)


def check_runtime(manifest, uuid, project):
    """Match the observed device and, on managed engines, launch identity."""
    card = (manifest.get("gpu") or {}).get("uuid")
    if not card or card.removeprefix("GPU-") != uuid.removeprefix("GPU-"):
        raise ValueError("Trial GPU UUID mismatch")
    if manifest.get("schema_version") == 2:
        check_identity({"runtime_id": project}, manifest)
    elif manifest.get("schema_version") != 1:
        raise ValueError("Unknown runtime schema")


def effective_slots(live, engine):
    """Report the shared limit after the API and engine caps are applied."""
    api_cap = int(live.get("OCR_VLLM_MAX_NUM_SEQS") or engine)
    return min(int(live["OCR_VL_MAX_INFLIGHT"]), api_cap, engine)


def inspect_trial(project, source, state, device):
    """Verify observed mounts, runtime metadata, health and device identity."""
    owned = containers(project)
    if set(owned) != set(BINDS):
        raise ValueError("Incomplete trial")
    run = {"source": identity(source_manifest(source)), "uuid": gpu_uuid(device)}
    check_identity({"source": state["source"], "uuid": state["uuid"]}, run)
    for name, targets in BINDS.items():
        rec = owned[name]
        check_identity(
            {"image": state["images"][name]["id"], "ready": "healthy"},
            {"image": rec["Image"], "ready": rec["State"]["Health"]["Status"]},
        )
        check_mounts(rec["Mounts"], source, targets)
        check_volumes(rec["Mounts"], project, name)
        card = command(
            [
                "docker",
                "exec",
                rec["Id"],
                "nvidia-smi",
                "--query-gpu=uuid",
                "--format=csv,noheader",
            ]
        )
        check_identity({"uuid": run["uuid"]}, {"uuid": card})
        run[name] = [
            rec["Id"],
            rec["State"]["StartedAt"],
            rec["RestartCount"],
            rec["Image"],
        ]
    model = owned[MODEL]["Id"]
    model_port = int(
        owned[MODEL]["NetworkSettings"]["Ports"]["8080/tcp"][0]["HostPort"]
    )
    manifest = json.loads(
        command(["docker", "exec", model, "cat", "/app/runtime/vllm-hardware.json"])
    )
    check_runtime(manifest, run["uuid"], project)
    argv = manifest["command"]
    seq = int(argv[argv.index("--max-num-seqs") + 1])
    check_identity(
        {
            "model": "PaddlePaddle/PaddleOCR-VL-1.8",
            "seq": seq,
            "revision": REVISION,
            "alias": ALIAS,
        },
        {
            "model": manifest["model"],
            "seq": manifest["tier"]["max_num_seqs"],
            "revision": argv[argv.index("--revision") + 1],
            "alias": argv[argv.index("--served-model-name") + 1]
            if argv.count("--served-model-name") == 1
            else None,
        },
    )
    api = owned[API]
    live = dict(v.split("=", 1) for v in api["Config"]["Env"] if "=" in v)
    run["workload"] = workload(live)
    port = int(api["NetworkSettings"]["Ports"]["8020/tcp"][0]["HostPort"])
    with urllib.request.urlopen(
        f"http://127.0.0.1:{port}/health", timeout=10
    ) as response:
        health = json.load(response)
    if health["status"] != "healthy" or any(
        live[k] != "false"
        for k in ("OCR_STORAGE_ENABLED", "OCR_STORAGE_BROWSER_ENABLED")
    ):
        raise ValueError("Trial not ready or storage enabled")
    run["profile"] = profile_identity(health["autotune"])
    lanes = health["autotune"]["effective"]["vl_lanes"]
    slots = effective_slots(live, seq)
    if not 1 <= lanes <= seq:
        raise ValueError("Invalid lane count")
    run.update(
        port=port,
        model_port=model_port,
        slots=slots,
        manifest=identity(manifest),
        effective=health["autotune"]["effective"],
        harness=identity(
            {
                p.name: digest(p.read_bytes())
                for p in (
                    ROOT / "benchmark.py",
                    Path(__file__),
                    OVERLAY,
                    ROOT / "scripts/verify_gpu_profile.py",
                )
                if p.is_file()
            }
        ),
    )
    return dict(
        device=device,
        uuid=run["uuid"],
        api_id=owned[API]["Image"],
        model_id=owned[MODEL]["Image"],
        max_num_seqs=seq,
        port=port,
        model_port=model_port,
        vl_lanes=lanes,
        slots=slots,
        storage_disabled=True,
        identity_ok=True,
        run_identity=identity(run),
        **{k: run[k] for k in ("source", "manifest", "harness", "workload", "profile")},
    )


def trial_target(args):
    """Bind the host-side clients to the actual verified trial containers."""
    from dotenv import dotenv_values

    env = {**dotenv_values(args.env_file), **os.environ}
    port = int(env.get("OCR_SERVER_PORT") or 8020)
    state = main(
        [
            "inspect",
            "--campaign",
            str(args.campaign),
            "--variant",
            args.variant,
            "--device",
            str(args.device),
        ]
    )
    if not state["identity_ok"] or state["port"] != port:
        raise ValueError("Port or trial identity mismatch")
    return f"http://127.0.0.1:{port}", env.get("UPSTREAM_CLIENT_TOKEN"), state


def main(argv=None):
    """Run one isolated trial operation and return non-sensitive evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("freeze", "validate", "activate", "inspect", "stop")
    )
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--api-from")
    parser.add_argument("--allow-source", action="append", default=[])
    parser.add_argument(
        "--recipe",
        choices=("Dockerfile.vllm", "Dockerfile.vllm-033", "Dockerfile.vllm-036"),
        default="Dockerfile.vllm",
    )
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--lanes", type=int)
    parser.add_argument("--slots", type=int)
    args = parser.parse_args(argv)
    project = project_name(args.campaign, args.variant, args.device)
    folder = args.campaign.resolve() / args.variant
    if args.api_from is not None and (
        not args.api_from or args.action != "freeze" or args.variant == "A"
    ):
        parser.error("--api-from requires a candidate freeze")
    if args.variant == "A" and (
        args.recipe != "Dockerfile.vllm"
        or args.slots is not None
        or args.lanes is not None
    ):
        raise ValueError("Use a separate variant for overrides")
    if args.action == "stop":
        stop(project)
        return {"stopped": project}
    if args.action == "freeze":
        if not args.source:
            raise ValueError("Expected --source")
        return freeze(args, folder, project)
    source = folder / "source"
    state = json.loads(
        (folder / f"seal-{args.device}.json").read_text(encoding="utf-8")
    )
    check_identity({"project": project}, state)
    if args.action == "inspect":
        return inspect_trial(project, source, state, args.device)
    cmd, env, cfg = configuration(args, project, source, state["images"])
    check_identity(
        {"source": state["source"], "uuid": state["uuid"]},
        {"source": identity(source_manifest(source)), "uuid": gpu_uuid(args.device)},
    )
    for image in state["images"].values():
        check_identity({"image": image["id"]}, {"image": image_id(image["tag"])})
    if args.action == "validate":
        return {"validated": project}
    if containers(project):
        raise ValueError("Stop the trial before reactivation")
    try:
        for service in (MODEL, API):
            command(
                [
                    *cmd,
                    "up",
                    "--no-build",
                    "--pull",
                    "never",
                    "--wait",
                    "--wait-timeout",
                    "1200",
                    service,
                ],
                env=env,
                timeout=1250,
            )
        live = inspect_trial(project, source, state, args.device)
        check_identity(
            {
                k: v
                for k, v in (
                    ("vl_lanes", args.lanes),
                    ("slots", args.slots),
                    ("identity_ok", True),
                )
                if v is not None
            },
            live,
        )
        return live
    except BaseException:
        stop(project)
        raise


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (
        OSError,
        ValueError,
        RuntimeError,
        KeyError,
        IndexError,
        subprocess.TimeoutExpired,
    ) as exc:
        # Never echo the Docker command, resolved configuration or exception text.
        print(
            f"GPU trial failed ({type(exc).__name__}). Check variant and device.",
            file=sys.stderr,
        )
        sys.exit(1)
