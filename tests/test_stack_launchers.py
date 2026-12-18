"""Real launchers tested against isolated Docker fakes; no GPU or local .env."""

import json
import os
from pathlib import Path
import re
import shutil

import pytest

from tests import stack_support as support


@pytest.fixture(params=["bash", "powershell"])
def launcher(request):
    if request.param == "bash":
        if support.bash_executable() is None:
            pytest.skip("Bash unavailable")
        return support.run_bash_launcher
    if support.powershell_executable() is None:
        pytest.skip("PowerShell unavailable")
    return support.run_powershell_launcher


@pytest.fixture
def stub(tmp_path, monkeypatch):
    # Keep persistent project state and device discovery isolated from the host.
    for name in (
        "OCR_GPU_DEVICE",
        "OCR_GPU_DEVICES",
        "COMPOSE_PROJECT_NAME",
        "OCR_CPU_ONLY",
        "OCR_ARCHIVE_ONLY",
    ):
        monkeypatch.delenv(name, raising=False)
    repo = tmp_path / "test repo"
    repo.mkdir()
    for name in (
        "stack.ps1",
        "stack.sh",
        "compose.yml",
        "compose.archive-only.yml",
        "compose.cpu.yml",
        ".env.example",
    ):
        shutil.copyfile(support.REPOSITORY_ROOT / name, repo / name)
    (repo / "scripts").mkdir()
    for script in (support.REPOSITORY_ROOT / "scripts").glob("*.py"):
        shutil.copyfile(script, repo / "scripts" / script.name)
    monkeypatch.setattr(support, "STACK_SH", repo / "stack.sh")
    monkeypatch.setattr(support, "STACK_PS1", repo / "stack.ps1")
    stub_dir = support.write_docker_stub(tmp_path / "bin")
    response = (
        "0, GPU-00000000-0000-0000-0000-000000000000\n"
        "2, GPU-22222222-2222-2222-2222-222222222222\n"
    )
    sh = stub_dir / "nvidia-smi"
    sh.write_text("#!/bin/sh\ncat <<EOF\n" + response + "EOF\n", newline="\n")
    sh.chmod(0o755)
    (stub_dir / "nvidia-smi.cmd").write_text(
        "@echo off\n" + "".join(f"echo {line}\n" for line in response.splitlines())
    )
    return {
        "stub_dir": stub_dir,
        "log_path": tmp_path / "docker.log",
        "env": support.write_stub_answers(tmp_path / "answers with spaces"),
    }


def test_launcher_files_exist():
    assert support.STACK_PS1.is_file() and support.STACK_SH.is_file()


def test_verify_does_not_need_daemon_and_never_sends_tokens_on_argv(launcher, stub):
    stub["env"]["STACK_STUB_INFO_EXIT"] = "1"
    result = launcher(["verify"], **stub)
    assert result.returncode == 0, result.stderr
    assert not any(invocation == "info" for invocation in result.invocations)
    assert not any(
        "fake-api-secret" in invocation or "fake-mcp-secret" in invocation
        for invocation in result.invocations
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["up", "cpu"],
        ["up", "--mcp", "--no-mcp"],
        ["up", "--frontend", "--no-frontend"],
        ["build", "--wait"],
        ["status", "--no-build"],
        ["up", "--wait-timeout", "0"],
        ["up", "--gpu-device", "x"],
        ["up", "--gpu-devices", "1,1"],
        ["up", "--gpu-devices", "0,2", "--gpu-device", "1"],
        ["restart", "--gpu-devices", "0,2"],
        ["restart", "--cpu-only"],
        ["down", "--cpu-only"],
        ["up", "--cpu-only", "--archive-only"],
        ["build", "--gpu-device", "1"],
        ["up", "--archive-only", "--gpu-device", "1"],
        ["status", "--archive-only"],
        ["bogus"],
    ],
)
def test_invalid_options_fail_before_mutation(launcher, stub, arguments):
    result = launcher(arguments, **stub)
    assert result.returncode == 2, result.stderr
    assert not any(
        " up " in f" {line} " or " build " in f" {line} " for line in result.invocations
    )


def test_failed_preflight_prevents_build_and_up(launcher, stub):
    Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"]).write_text(
        "MCP_API_TOKENS=\n", encoding="utf-8"
    )
    result = launcher(["up"], **stub)
    assert result.returncode == 2, result.stderr
    assert "MCP_API_TOKENS" in result.stderr
    assert not any(
        " build " in f" {line} " or " up " in f" {line} " for line in result.invocations
    )


def test_gpu_group_dry_run_and_process_precedence(launcher, stub):
    env_file = Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"])
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("OCR_GPU_DEVICE=1\n")
    stub["env"]["OCR_GPU_DEVICES"] = "2,0"
    result = launcher(["up", "--dry-run"], **stub)
    assert result.returncode == 0, result.stderr
    assert "ocr-worker-g2" in result.stdout and "ocr-worker-g1" not in result.stdout
    result = launcher(["up", "--gpu-device", "1", "--dry-run"], **stub)
    assert result.returncode == 0 and "ocr-worker" not in result.stdout
    assert "NVIDIA GPU 1" in result.stderr
    result = launcher(["verify", "--gpu-devices=0,2", "--dry-run"], **stub)
    assert result.returncode == 0, result.stderr
    assert not (support.STACK_SH.parent / ".sdm-gpu").exists()


def test_gpu_missing_index_blocks_mutation(launcher, stub):
    result = launcher(["up", "--gpu-devices", "0,3", "--skip-verify"], **stub)
    assert result.returncode == 2, result.stderr
    assert "GPU 3" in result.stderr
    assert not any(
        any(f" {verb} " in f" {line} " for verb in ("up", "stop", "build", "rm"))
        for line in result.invocations
    )


def test_gpu_group_recovery_uses_the_active_selection(launcher, stub, tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("private-worker-secret\n", encoding="ascii")
    secret.chmod(0o600)
    if os.name == "posix" and secret.stat().st_uid != 1000:
        # CI runners need not own UID 1000. Simulate only the bind owner's
        # UID in this temporary launcher's copy, retaining permission checks.
        verifier = support.STACK_SH.parent / "scripts" / "verify_token_config.py"
        with verifier.open("a", encoding="utf-8") as handle:
            handle.write(
                """
import stat
check_permissions = _private_posix
def _private_posix(mode):
    fields = list(mode)
    fields[stat.ST_UID] = 1000
    return check_permissions(os.stat_result(fields))
"""
            )
    with Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"]).open("a") as handle:
        handle.write(f"OCR_GPU_INTERNAL_SECRET_FILE={secret}\n")
    result = launcher(["up", "--gpu-devices", "0,2", "--skip-verify"], **stub)
    assert result.returncode == 0, result.stderr
    assert any("ocr-worker-g0 ocr-worker-g2" in line for line in result.invocations)
    state = (
        support.STACK_SH.parent
        / ".sdm-gpu"
        / "projects"
        / "smart-document-manager.json"
    )
    assert json.loads(state.read_text())["devices"] == [0, 2]
    assert "fake-" not in state.read_text()
    with Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"]).open("a") as handle:
        handle.write("OCR_GPU_DEVICES=1,3\nOCR_ARCHIVE_ONLY=true\n")
    for command in ("restart", "status", "logs", "down"):
        result = launcher([command], **stub)
        assert result.returncode == 0, result.stderr
        assert any("smart-document-manager.yml" in line for line in result.invocations)
        if command == "restart":
            assert any("ocr-worker-g2" in line for line in result.invocations)
    assert not state.exists()


def test_down_uses_explicit_env_project_without_touching_override_map(launcher, stub):
    env_file = Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"])
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("COMPOSE_PROJECT_NAME=overrides\n")
    root = support.STACK_SH.parent / ".sdm-gpu"
    (root / "projects").mkdir(parents=True)
    limits = root / "overrides.json"
    limits.write_text("{}")
    active = root / "projects" / "overrides.yml"
    active.write_text("services: {}\n")
    result = launcher(["down", "--env-file", str(env_file)], **stub)
    assert result.returncode == 0, result.stderr
    assert any("overrides.yml" in line for line in result.invocations)
    assert limits.exists() and not active.exists()


def test_gpu_group_requires_private_secret_even_when_skipping_verify(launcher, stub):
    result = launcher(["up", "--gpu-devices", "0,2", "--skip-verify"], **stub)
    assert result.returncode == 2, result.stderr
    assert "OCR_GPU_INTERNAL_SECRET_FILE" in result.stderr
    assert not any(" build " in f" {line} " for line in result.invocations)


def test_gpu_group_config_and_verify_stay_offline(launcher, stub):
    # Neither GPU exists in the stub inventory and the daemon is unreachable.
    stub["env"]["STACK_STUB_INFO_EXIT"] = "1"
    result = launcher(["config", "--gpu-devices", "5,3"], **stub)
    assert result.returncode == 0, result.stderr
    assert any(line.count("--file") == 2 for line in result.invocations)
    state = support.STACK_SH.parent / ".sdm-gpu"
    assert not (state / "projects").exists()
    overlay = next((state / "overlays").glob("*.yml")).read_text(encoding="utf-8")
    assert "ocr-worker-g5" in overlay and "ocr-worker-g3" in overlay
    assert "fake-api-secret" not in overlay
    result = launcher(["verify", "--gpu-devices", "5,3"], **stub)
    assert result.returncode == 2 and "OCR_GPU_INTERNAL_SECRET_FILE" in result.stderr
    assert "info" not in result.invocations


def test_build_failure_stops_start_and_preserves_docker_exit_code(launcher, stub):
    stub["env"].update(STACK_STUB_FAIL_OPERATION="build", STACK_STUB_FAIL_CODE="19")
    result = launcher(["up"], **stub)
    assert result.returncode == 19, result.stderr
    assert any(" build " in f" {line} " for line in result.invocations)
    assert not any(" up " in f" {line} " for line in result.invocations)


def test_storage_failure_prevents_api_start(launcher, stub):
    env_file = Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"])
    values = env_file.read_text(encoding="utf-8") + "COMPOSE_PROFILES=storage\n"
    for role in ("ADMIN_", "", "READER_", "BROWSER_"):
        for kind in ("ACCESS_KEY", "SECRET_KEY"):
            values += f"OCR_S3_{role}{kind}={role}{kind}\n"
    values += "OCR_SEAWEED_ADMIN_PASSWORD=admin\nOCR_SEAWEED_READER_PASSWORD=reader\n"
    env_file.write_text(values, encoding="utf-8")
    stub["env"].update(STACK_STUB_FAIL_OPERATION="run", STACK_STUB_FAIL_CODE="19")
    result = launcher(["up", "--no-build"], **stub)
    assert result.returncode == 19, result.stderr
    assert any("storage-init" in line for line in result.invocations)
    assert not any(
        " up " in f" {line} " and "ocr-api" in line for line in result.invocations
    )


def test_readme_commands_and_flags_match_both_help_outputs(launcher, stub):
    result = launcher(["help"], **stub)
    assert result.returncode == 0
    reference = (support.REPOSITORY_ROOT / "scripts/README.md").read_text(
        encoding="utf-8"
    )
    for command in (
        "help",
        "version",
        "verify",
        "up",
        "build",
        "pull",
        "restart",
        "config",
        "urls",
        "status",
        "logs",
        "down",
    ):
        assert f"| `{command}` |" in reference
        assert re.search(rf"^  {command}\s", result.stdout, re.MULTILINE)
    pattern = (
        r"--[a-z]+(?:-[a-z]+)*"
        if launcher == support.run_bash_launcher
        else r"(?<!\w)-[A-Z][A-Za-z]+"
    )
    flag_table = reference.split("| Bash | PowerShell |", 1)[1].split("\n\n", 1)[0]
    documented = set(re.findall(pattern, flag_table))
    actual = set(re.findall(pattern, result.stdout))
    assert documented == actual


def test_config_redacts_multiline_and_numeric_credentials(launcher, stub):
    path = Path(stub["env"]["STACK_STUB_CONFIG_FILE"])
    config = json.loads(path.read_text(encoding="utf-8"))
    config["services"]["ocr-api"]["environment"] = {
        "OCR_SERVER_API_TOKENS": "secret-line-one\nsecret-line-two",
        "OCR_S3_SECRET_KEY": 123456789,
        "OCR_REQUEST_TIMEOUT": "600",
        "UNSET_TOKEN": "",
    }
    path.write_text(json.dumps(config), encoding="utf-8")
    result = launcher(["config"], **stub)
    assert result.returncode == 0, result.stderr
    assert "secret-line" not in result.stdout and "123456789" not in result.stdout
    assert "<redacted>" in result.stdout and "600" in result.stdout
    assert (
        json.loads(result.stdout)["services"]["ocr-api"]["environment"]["UNSET_TOKEN"]
        == ""
    )


def test_config_docker_failure_is_not_masked_by_redactor(launcher, stub):
    stub["env"]["STACK_STUB_CONFIG_EXIT"] = "37"
    result = launcher(["config"], **stub)
    assert result.returncode == 37, result.stderr
    assert result.stdout == ""


def test_volume_removal_requires_confirmation_even_without_python(launcher, stub):
    result = launcher(["down", "--volumes"], **stub)
    assert result.returncode == 2, result.stderr
    assert not any(" down " in f" {line} " for line in result.invocations)


def test_recovery_ignores_broken_local_dotenv_and_python(
    launcher, stub, tmp_path, monkeypatch
):
    repo = tmp_path / "recovery repo"
    repo.mkdir()
    for name in ("stack.ps1", "stack.sh", "compose.yml", ".env.example"):
        (repo / name).write_bytes((support.REPOSITORY_ROOT / name).read_bytes())
    (repo / ".env").write_text("BROKEN='unterminated\n", encoding="utf-8")
    monkeypatch.setattr(support, "STACK_SH", repo / "stack.sh")
    monkeypatch.setattr(support, "STACK_PS1", repo / "stack.ps1")
    stub["env"]["PATH"] = support.python_free_path(tmp_path / "path without python")
    for command in (
        ["status"],
        ["logs", "--tail", "5"],
        ["down"],
        ["help"],
        ["version"],
    ):
        result = launcher(command, **stub)
        assert result.returncode == 0, result.stderr
        if command[0] not in {"help", "version"}:
            assert any("--profile storage" in line for line in result.invocations)


@pytest.mark.parametrize(
    "arguments",
    [
        ["up", "--dry-run"],
        ["up", "--wait", "--no-build", "--dry-run"],
        ["up", "--no-mcp", "--no-frontend", "--dry-run"],
        ["up", "--gpu-device", "1", "--dry-run"],
        ["build", "--dry-run"],
        ["pull", "--dry-run"],
        ["restart", "--dry-run"],
        ["config", "--dry-run"],
        ["urls"],
        ["status", "--dry-run"],
        ["logs", "--tail", "10", "--service", "ocr-api,ocr-mcp", "--dry-run"],
        ["down", "--volumes", "--yes", "--dry-run"],
    ],
)
def test_shell_parity_and_no_cpu_gpu_profile(arguments, stub):
    if support.bash_executable() is None or support.powershell_executable() is None:
        pytest.skip("Parity requires Bash and PowerShell")
    bash = support.run_bash_launcher(arguments, **stub)
    powershell = support.run_powershell_launcher(arguments, **stub)
    assert bash.returncode == powershell.returncode == 0, (
        bash.stderr,
        powershell.stderr,
    )

    def normalized(lines):
        return [
            line.replace("\\", "/").replace('"', "").replace("/c/", "C:/").strip()
            for line in lines
        ]

    assert normalized(bash.invocations) == normalized(powershell.invocations)
    assert "--profile cpu" not in bash.stdout and "--profile gpu" not in bash.stdout


@pytest.mark.parametrize("version,expected", [("2.24.3", 1), ("2.100.1", 0)])
def test_compose_version_gate_handles_numeric_versions(
    launcher, stub, version, expected
):
    stub["env"]["STACK_STUB_COMPOSE_VERSION"] = version
    result = launcher(["status"], **stub)
    assert result.returncode == expected


def test_unreachable_daemon_fails_status_with_human_message(launcher, stub):
    stub["env"]["STACK_STUB_INFO_EXIT"] = "1"
    result = launcher(["status"], **stub)
    assert result.returncode == 1
    assert "Docker daemon not reachable" in result.stderr


def archive_only_stub(stub):
    """Give the stub env the storage roles archive-only mode insists on."""
    env_file = Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"])
    env_file.write_text(
        env_file.read_text(encoding="utf-8") + support.CANNED_ARCHIVE_ENVIRONMENT,
        encoding="utf-8",
    )
    return stub


def test_archive_only_up_verifies_both_shapes_and_never_starts_vllm(launcher, stub):
    result = launcher(["up", "--archive-only", "--no-build"], **archive_only_stub(stub))
    assert result.returncode == 0, result.stderr
    # The verifier resolves four shapes itself; on Windows its subprocess may
    # reach the real Docker rather than the stub, so its own report is the proof.
    assert (
        "Compose security: OK (base, storage and archive-only shapes" in result.stdout
    )
    starts = [line for line in result.invocations if " up " in f" {line} "]
    assert starts and all("compose.archive-only.yml" in line for line in starts)
    assert not any("vllm-paddleocr" in line for line in starts)
    assert any(
        "rm --stop --force vllm-paddleocr" in line for line in result.invocations
    )
    assert "archive-only" in result.stdout and "8081" not in result.stdout


def test_archive_only_refuses_without_storage_before_any_mutation(launcher, stub):
    result = launcher(["up", "--archive-only"], **stub)
    assert result.returncode == 2, result.stderr
    assert "OCR_STORAGE_BROWSER_ENABLED" in result.stderr
    assert not any(
        any(f" {verb} " in f" {line} " for verb in ("up", "build", "rm"))
        for line in result.invocations
    )


@pytest.mark.parametrize(
    "arguments",
    [
        ["up", "--archive-only", "--dry-run"],
        ["up", "--archive-only", "--no-mcp", "--dry-run"],
        ["build", "--archive-only", "--dry-run"],
        ["pull", "--archive-only", "--dry-run"],
        ["restart", "--archive-only", "--dry-run"],
        ["config", "--archive-only", "--dry-run"],
        ["urls", "--archive-only"],
    ],
)
def test_archive_only_shell_parity(arguments, stub):
    if support.bash_executable() is None or support.powershell_executable() is None:
        pytest.skip("Parity requires Bash and PowerShell")
    archive_only_stub(stub)
    bash = support.run_bash_launcher(arguments, **stub)
    powershell = support.run_powershell_launcher(arguments, **stub)
    assert bash.returncode == powershell.returncode == 0, (
        bash.stderr,
        powershell.stderr,
    )

    def normalized(lines):
        return [
            line.replace("\\", "/").replace('"', "").replace("/c/", "C:/").strip()
            for line in lines
        ]

    assert normalized(bash.invocations) == normalized(powershell.invocations)
    assert normalized(bash.stdout.splitlines()) == normalized(
        powershell.stdout.splitlines()
    )
    # Planned argv lines are indented; vllm-paddleocr may appear only as the
    # target of the one `rm --stop --force` step that frees the GPU on `up`.
    argv = [line.strip() for line in bash.stdout.splitlines() if line.startswith("  ")]
    assert argv.count("vllm-paddleocr") == (1 if arguments[0] == "up" else 0)
    # `urls` plans no step; `pull` without the storage profile has nothing left
    # to fetch once the vLLM image is out of the picture.
    if arguments[0] not in {"urls", "pull"}:
        assert "compose.archive-only.yml" in bash.stdout


def test_throughput_requires_cold_start_before_changes(launcher, stub):
    env_file = Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"])
    with env_file.open("a", encoding="utf-8") as handle:
        handle.write("\nOCR_TUNING_OBJECTIVE=throughput\n")
    stub["env"].update(STACK_STUB_FAIL_OPERATION="ps", STACK_STUB_FAIL_CODE="19")
    result = launcher(["up", "--no-build"], **stub)
    assert result.returncode == 2
    assert not any(" up " in f" {line} " for line in result.invocations)
    assert any(" ps " in f" {line} " for line in result.invocations)


@pytest.mark.parametrize("command", ["up", "config", "verify", "build", "pull", "urls"])
def test_cpu_only_shell_parity_without_daemon_or_hardware(command, stub):
    if support.bash_executable() is None or support.powershell_executable() is None:
        pytest.skip("Parity requires Bash and PowerShell")
    stub["env"].update(STACK_STUB_OTHER_EXIT="29", STACK_STUB_INFO_EXIT="29")
    (stub["stub_dir"] / "nvidia-smi").write_text("#!/bin/sh\nexit 30\n", newline="\n")
    (stub["stub_dir"] / "nvidia-smi.cmd").write_text("@exit /b 30\n")
    args = [command, "--cpu-only", "--dry-run"]
    bash = support.run_bash_launcher(args, **stub)
    ps = support.run_powershell_launcher(args, **stub)
    assert bash.returncode == ps.returncode == 0, (bash.stderr, ps.stderr)
    assert bash.stdout.replace("\\", "/") == ps.stdout.replace("\\", "/")
    for result in (bash, ps):
        assert all(
            "compose version" in line or "config --environment" in line
            for line in result.invocations
        )
        assert "cpu" in result.stderr.lower()
        assert "vllm" not in result.stdout.lower()
        assert "fake-" not in result.stdout + result.stderr
        if command not in ("urls", "verify"):
            assert "compose.cpu.yml" in result.stdout
    assert not (support.STACK_SH.parent / ".sdm-gpu").exists()


def test_cpu_transition_build_failure_and_recovery(launcher, stub, tmp_path):
    project = support.STACK_SH.parent / ".sdm-gpu/projects/smart-document-manager.json"
    initial = launcher(["up", "--skip-verify"], **stub)
    assert initial.returncode == 0, initial.stderr
    old = project.read_bytes(), project.with_suffix(".yml").read_bytes()
    stub["env"]["STACK_STUB_FAIL_OPERATION"] = "build"
    run = launcher(["up", "--cpu-only", "--skip-verify"], **stub)
    assert run.returncode == 19, run.stderr
    assert old == (project.read_bytes(), project.with_suffix(".yml").read_bytes())
    assert not any(line.startswith("ps ") for line in run.invocations)
    del stub["env"]["STACK_STUB_FAIL_OPERATION"]
    run = launcher(["up", "--cpu-only", "--skip-verify"], **stub)
    assert run.returncode == 0, run.stderr
    assert json.loads(project.read_bytes())["mode"] == "cpu"
    assert "ocr-cpu-vl" in project.with_suffix(".yml").read_text(encoding="utf-8")
    with Path(stub["env"]["STACK_STUB_ENVIRONMENT_FILE"]).open("a") as handle:
        handle.write("OCR_GPU_DEVICES=1,3\nOCR_ARCHIVE_ONLY=true\n")
    restart = launcher(["restart"], **stub)
    assert restart.returncode == 0, restart.stderr
    assert any("restart ocr-cpu-vl ocr-api" in line for line in restart.invocations)
    (support.STACK_SH.parent / ".env").write_text("BROKEN='unterminated\n")
    stub["env"]["PATH"] = support.python_free_path(tmp_path / "without python")
    for command in ("logs", "status", "down"):
        run = launcher([command], **stub)
        assert run.returncode == 0, run.stderr
        assert any("smart-document-manager.yml" in line for line in run.invocations)
        assert not any("--volumes" in line for line in run.invocations)
    assert not project.exists()
