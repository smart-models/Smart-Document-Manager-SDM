"""Host-side GPU discovery, Compose overlays and managed stack transitions."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

if __package__:
    from . import gpu_topology, stack_core as core
    from .verify_token_config import validate_gpu_secret
else:
    import gpu_topology
    import stack_core as core
    from verify_token_config import validate_gpu_secret

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / ".sdm-gpu"
DEFAULT_PROJECT = "smart-document-manager"
UUID = re.compile(r"GPU-[0-9a-fA-F]+(?:-[0-9a-fA-F]+)*")
API = "ocr-api"
MODEL = "vllm-paddleocr"


def command(*args: str, timeout: float = 30) -> str:
    """Resolve the host executable explicitly. Never forward diagnostic output."""
    executable = shutil.which(args[0])
    if not executable:
        raise core.ConfigurationError(f"{args[0]} is required for GPU startup.")
    try:
        result = subprocess.run(
            [executable, *args[1:]],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise core.ConfigurationError(
            f"{args[0]} {args[1]} failed. Check the stack before retrying."
        ) from exc
    return result.stdout.strip()


def discover(devices: list[int]) -> list[str]:
    """Check all requested host indices before building or changing containers."""
    if not devices:
        return []
    records = command(
        "nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader,nounits"
    )
    found = {}
    for row in records.splitlines():
        index, _, uuid = row.partition(",")
        uuid = uuid.strip()
        if not index.isdecimal() or not UUID.fullmatch(uuid) or int(index) in found:
            raise core.ConfigurationError("Invalid nvidia-smi device inventory.")
        found[int(index)] = uuid
    for device in devices:
        if device not in found:
            raise core.ConfigurationError(f"GPU {device} is absent from nvidia-smi.")
    if len(set(found.values())) != len(found):
        raise core.ConfigurationError("Duplicate GPU UUID in nvidia-smi inventory.")
    return [found[i] for i in devices]


def atomic_write(path: Path, text: str) -> None:
    """Keep the previous state intact when writing the new file fails."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False, newline="\n"
    ) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(text)
            stream.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def inference_services(mode: str, devices: list[int]) -> list[str]:
    """Return only the public API and its inference services in drain order."""
    if mode == "cpu":
        return [API, core.CPU_MODEL]
    if mode == "archive_only":
        return [API]
    if mode == "gpu":
        return [API, MODEL]
    return [
        API,
        *(f"ocr-worker-g{i}" for i in devices),
        *(f"{MODEL}-g{i}" for i in devices),
    ]


def checked_project(project: str) -> str:
    """Keep Compose project names within the local state directory."""
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", project):
        raise core.ConfigurationError("Invalid Compose project name.")
    return project


def check_state(state: dict) -> dict:
    """Normalize legacy state in memory and reject inconsistent identities."""
    if not isinstance(state, dict) or not all(
        isinstance(state.get(key), list) for key in ("devices", "uuids", "services")
    ):
        raise core.ConfigurationError("Invalid active SDM topology.")
    devices, uuids, services = state["devices"], state["uuids"], state["services"]
    version = state.get("version")
    if type(version) is not int or version not in (1, 2):
        raise core.ConfigurationError("Invalid active SDM topology version.")
    if version == 1:
        if "mode" in state:
            raise core.ConfigurationError("Unexpected mode in legacy SDM topology.")
        mode = (
            "archive_only"
            if not devices
            else "gpu"
            if len(devices) == 1
            else "gpu_group"
        )
        state = {**state, "mode": mode, "version": 2}
    mode = state.get("mode")
    if (
        mode not in ("cpu", "gpu", "gpu_group", "archive_only")
        or (mode in ("cpu", "archive_only") and devices)
        or (mode == "gpu" and len(devices) != 1)
        or (mode == "gpu_group" and len(devices) < 2)
        or any(type(i) is not int or i < 0 for i in devices)
        or len(set(devices)) != len(devices)
        or len(uuids) != len(devices)
        or any(
            not isinstance(value, str) or not UUID.fullmatch(value) for value in uuids
        )
        or len({value.lower() for value in uuids}) != len(devices)
        or any(not isinstance(service, str) for service in services)
        or len(set(services)) != len(services)
        or ("seaweedfs" in services) != ("storage-gateway" in services)
        or set(services) - {"ocr-mcp", "storage-gateway", "seaweedfs"}
        != set(inference_services(mode, devices))
    ):
        raise core.ConfigurationError("Invalid active SDM topology.")
    return state


def read_active(project: str) -> dict | None:
    """Return the last managed selection, if the project has one."""
    path = STATE / "projects" / f"{checked_project(project)}.json"
    return (
        check_state(json.loads(path.read_text(encoding="utf-8")))
        if path.exists()
        else None
    )


# The live API authenticates the probe with its own environment, even after
# operator credentials change. No credential passes through argv or host output.
IDLE_PROBE = """
import json, os, urllib.request as u
api_token = os.getenv('OCR_SERVER_API_TOKENS','').split(':')[0].strip()
token = os.getenv('UPSTREAM_CLIENT_TOKEN') or api_token
req = u.Request('http://127.0.0.1:8020/stats')
if token:
    req.add_header('Authorization', 'Bearer ' + token)
with u.build_opener(u.ProxyHandler({})).open(req, timeout=5) as reply:
    stats = json.load(reply)
busy = stats.get('gpu_workers_busy', 0)
print('idle' if stats['active'] == stats['queue_size'] == busy == 0 else 'busy')
"""


def drain(project: str, services: list[str], timeout: int) -> None:
    """Stop admission first. Never kill work or remove containers by name."""
    ids = command(
        "docker",
        "ps",
        "-aq",
        "--no-trunc",
        "--filter",
        f"label=com.docker.compose.project={project}",
    ).splitlines()
    if not ids:
        return
    owned = {}
    names = {API: "smart-document-manager", **{s: s for s in services if s != API}}
    for item in json.loads(command("docker", "inspect", *ids)):
        labels = item["Config"]["Labels"]
        service = labels.get("com.docker.compose.service")
        if (
            service not in names
            and item["Name"].removeprefix("/") not in names.values()
        ):
            continue
        if (
            labels.get("com.docker.compose.project") != project
            or service not in names
            or item["Name"] != "/" + names[service]
            or item["Id"] not in ids
            or service in owned
        ):
            raise core.ConfigurationError("Unexpected SDM container ownership.")
        owned[service] = item
    deadline = time.monotonic() + timeout
    for service in services:
        if service not in owned:
            continue
        item = owned[service]
        cid = item["Id"]
        if item["State"]["Running"]:
            if (
                service == API
                and command(
                    "docker",
                    "exec",
                    cid,
                    "python",
                    "-c",
                    IDLE_PROBE,
                    timeout=min(timeout, 10),
                )
                != "idle"
            ):
                raise core.ConfigurationError(
                    "OCR is busy. Drain active requests before switching modes or GPUs."
                )
            # SIGTERM closes the API listener and waits for admitted requests.
            # Bound our wait without asking the daemon to SIGKILL on expiry.
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise core.ConfigurationError("Inference drain deadline expired.")
            command("docker", "stop", "--time", "-1", cid, timeout=remaining)
        command("docker", "rm", cid)


def activate(project: str, state: dict, overlay: Path | None, timeout: int) -> None:
    """Install the recovery model before starting even the first new service."""
    old = read_active(project)
    state = check_state(state)
    mode = state["mode"]
    devices = state["devices"]
    if devices and discover(devices) != state["uuids"]:
        raise core.ConfigurationError("GPU identity changed during startup.")
    if len(devices) > 1:
        if overlay is None or overlay.parent != STATE / "overlays":
            raise core.ConfigurationError("Missing GPU overlay.")
        text = overlay.read_text(encoding="utf-8")
        if overlay.stem != hashlib.sha256(text.encode()).hexdigest():
            raise core.ConfigurationError("GPU overlay changed during startup.")
    elif mode == "cpu":
        text = (ROOT / core.CPU_OVERLAY).read_text(encoding="utf-8")
    elif mode == "archive_only":
        text = (ROOT / core.ARCHIVE_ONLY_OVERLAY).read_text(encoding="utf-8")
    else:
        text = "services: {}\n"
    if (
        old is None
        or mode == "gpu_group"
        or old["mode"] != mode
        or old["devices"] != devices
        or old["uuids"] != state["uuids"]
    ):
        previous = (
            inference_services(old["mode"], old["devices"])
            if old
            else [API, MODEL, core.CPU_MODEL]
        )
        drain(project, previous, timeout)
    atomic_write(STATE / "projects" / f"{project}.yml", text)
    atomic_write(
        STATE / "projects" / f"{project}.json", json.dumps(state, indent=2) + "\n"
    )


def _cpu_quotas(plan: core.Plan, environment: dict[str, str]) -> None:
    """Apply Docker's logical CPU ceiling before replacing a running stack."""
    try:
        count = int(command("docker", "info", "--format", "{{.NCPU}}"))
        if count < 1:
            raise ValueError
    except ValueError as exc:
        raise core.ConfigurationError("Invalid Docker CPU count.") from exc
    if count < 2 and plan.resolved["storage_enabled"] == "true":
        raise core.ConfigurationError("SeaweedFS needs at least two Docker CPUs.")
    for key, default in (("OCR_API_CPUS", 4), ("OCR_CPU_VL_CPUS", 8)):
        if not environment.get(key):
            plan.environment[key] = str(min(count, default))
        else:
            try:
                if not 0 < float(environment[key]) <= count:
                    raise ValueError
            except ValueError as exc:
                raise core.ConfigurationError(
                    f"{key} must be positive and within Docker's {count} CPUs."
                ) from exc


def prepare(environment: dict[str, str], cli: dict[str, str]) -> core.Plan:
    """Add host work around the pure planner and preserve source provenance."""
    project = checked_project(
        cli.get("project-name")
        or environment.get("COMPOSE_PROJECT_NAME")
        or DEFAULT_PROJECT
    )
    action = cli["command"]
    dry_run = cli.get("dry-run") == "true"
    active = read_active(project) if action == "restart" else None
    if active:
        devices = active["devices"]
        services = active["services"]
        archive_only = active["mode"] == "archive_only"
        environment.update(
            OCR_ARCHIVE_ONLY=str(archive_only).lower(),
            OCR_CPU_ONLY=str(active["mode"] == "cpu").lower(),
            OCR_GPU_DEVICE=str(devices[0]) if len(devices) == 1 else "",
            OCR_GPU_DEVICES=",".join(map(str, devices)) if len(devices) > 1 else "",
            MCP_SERVER_ENABLED=str("ocr-mcp" in services).lower(),
            COMPOSE_PROFILES="storage" if "seaweedfs" in services else "",
        )
        if archive_only:
            environment.update(
                OCR_STORAGE_ENABLED="true", OCR_STORAGE_BROWSER_ENABLED="true"
            )
        if not archive_only and cli.get("flag-archive-only") == "true":
            raise core.ConfigurationError(
                "Use up to switch an active stack to archive-only."
            )
        cli["active-overlay"] = str(STATE / "projects" / f"{project}.yml")
        cli["gpu-overlay"] = cli["active-overlay"]
    else:
        for key in ("OCR_CPU_ONLY", "OCR_ARCHIVE_ONLY"):
            if key in os.environ:
                environment[key] = os.environ[key]
        cli["process-gpu-device"] = os.environ.get("OCR_GPU_DEVICE", "")
        cli["process-gpu-devices"] = os.environ.get("OCR_GPU_DEVICES", "")
    selection = core.resolve_selection(environment, cli)
    single, group = selection.gpu, selection.group
    devices = [int(i) for i in (single or group).split(",") if i]
    uuids = discover(devices) if devices and action == "up" and not dry_run else []
    if action == "up" and group and not dry_run:
        errors = validate_gpu_secret({**environment, "OCR_GPU_DEVICES": group})
        if errors:
            raise core.ConfigurationError(errors[0])
    overlay = None
    if group and not active and action in {"up", "config", "verify", "restart"}:
        if dry_run:
            overlay = STATE / "overlays" / "compose.gpu.yml"
        else:
            text = gpu_topology.render_overlay(
                tuple(devices), dict(zip(devices, uuids)) or None
            )
            overlay = (
                STATE
                / "overlays"
                / (hashlib.sha256(text.encode()).hexdigest() + ".yml")
            )
            atomic_write(overlay, text)
        cli["gpu-overlay"] = str(overlay)
    plan = core.build_plan(environment, cli, selection=selection)
    plan.environment.update(OCR_GPU_DEVICE=single, OCR_GPU_DEVICES=group)
    if action == "up" and dry_run:
        plan.messages.append(
            "Startup checks GPU identity and drains replaced services after building."
            if devices
            else "Startup drains replaced inference services after building."
        )
    if action == "up" and not dry_run:
        if selection.mode == "cpu":
            _cpu_quotas(plan, environment)
        services = inference_services(selection.mode, devices)
        if plan.resolved["mcp_server_enabled"] == "true":
            services.append("ocr-mcp")
        if plan.resolved["storage_enabled"] == "true":
            services.extend(["seaweedfs", "storage-gateway"])
        state = dict(
            version=2,
            mode=selection.mode,
            devices=devices,
            uuids=uuids,
            services=services,
        )
        step = core.Step(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "activate",
                project,
                # Windows PowerShell 5.1 removes quotes embedded in native argv.
                json.dumps(state).encode().hex(),
                str(overlay or "-"),
                plan.resolved["wait_timeout"],
            ],
            "drain replaced services and record the recovery topology",
        )
        plan.steps.insert(int(cli.get("no-build") != "true"), step)
    return plan


def main() -> int:
    """Prepare a shell plan, or activate its topology after a successful build."""
    try:
        if sys.argv[1:2] == ["activate"]:
            project, state, overlay, timeout = sys.argv[2:]
            activate(
                project,
                json.loads(bytes.fromhex(state)),
                Path(overlay) if overlay != "-" else None,
                int(timeout),
            )
            return 0
        plan = prepare(*core.parse_input(sys.stdin.read()))
        shell = core.render_shell(plan)
        if "--format=sh" in sys.argv:
            sys.stdout.reconfigure(newline="\n")
            print(shell, end="")
        else:
            print(json.dumps(asdict(plan)))
        return 0
    except core.ConfigurationError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError):
        print(
            "[ERROR] Cannot prepare SDM topology. Check the project and state files.",
            file=sys.stderr,
        )
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
