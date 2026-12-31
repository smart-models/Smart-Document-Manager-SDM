"""Launch planning for the supported OCR service topologies."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from scripts.stack_core import (
    DEFAULT_VLLM_IMAGE,
    ConfigurationError,
    build_plan,
    redact_config,
    render_shell,
    sibling,
)


def plan(command="up", env=None, **cli):
    """Build a launch plan with default test paths and optional overrides."""
    return build_plan(
        env or {},
        {
            "command": command,
            "compose-file": "/repo with spaces/compose.yml",
            "env-file": "/repo with spaces/.env",
            **cli,
        },
    )


def test_up_builds_before_start_and_waits_for_model_and_api():
    result = plan()
    assert result.steps[0].argv[-4:] == [
        "build",
        "vllm-paddleocr",
        "ocr-api",
        "ocr-mcp",
    ]
    starts = [step.argv for step in result.steps if "up" in step.argv]
    assert starts[0][-1] == "vllm-paddleocr"
    assert "--wait" in starts[0]
    assert any("ocr-api" in argv and "--wait" in argv for argv in starts)
    assert starts[-1][-1] == "ocr-mcp"
    assert all(
        "cpu" not in step.argv and "gpu" not in step.argv for step in result.steps
    )


def test_storage_provisioning_finishes_before_api_start():
    result = plan(env={"COMPOSE_PROFILES": "storage"})
    descriptions = [step.description for step in result.steps]
    provision = next(i for i, step in enumerate(result.steps) if "run" in step.argv)
    api = next(
        i
        for i, step in enumerate(result.steps)
        if "up" in step.argv and "ocr-api" in step.argv
    )
    assert provision < api, descriptions
    assert result.steps[provision].argv[-3:] == ["--rm", "--no-deps", "storage-init"]
    assert any(
        "storage-gateway" in step.argv and "--wait" in step.argv
        for step in result.steps[:provision]
    )
    assert all("--profile" in step.argv for step in result.steps)


def test_no_mcp_builds_only_api_and_removes_existing_mcp():
    result = plan(**{"flag-no-mcp": "true"})
    assert result.steps[0].argv[-3:] == ["build", "vllm-paddleocr", "ocr-api"]
    assert any(
        step.argv[-4:] == ["rm", "--stop", "--force", "ocr-mcp"]
        for step in result.steps
    )
    assert not any(
        "up" in step.argv and "ocr-mcp" in step.argv for step in result.steps
    )


def test_no_build_keeps_existing_images():
    assert not any("build" in step.argv for step in plan(**{"no-build": "true"}).steps)


def test_frontend_cli_override_is_exported_not_a_secret_argument():
    result = plan(env={"EXPOSE_FRONTEND": "true"}, **{"flag-no-frontend": "true"})
    assert result.environment == {"EXPOSE_FRONTEND": "false"}


def test_gpu_device_cli_override_is_exported_over_the_env_file():
    result = plan(env={"OCR_GPU_DEVICE": "0"}, **{"gpu-device": "1"})
    assert result.environment == {"OCR_GPU_DEVICE": "1"}
    assert "NVIDIA GPU 1" in " ".join(result.messages)


def test_gpu_device_falls_back_to_the_env_file_then_gpu_zero():
    assert plan(env={"OCR_GPU_DEVICE": "2"}).resolved["gpu_device"] == "2"
    assert plan("config").resolved["gpu_device"] == "0"
    assert plan().environment == {}


def test_gpu_device_is_validated_in_env_file_and_limited_to_up_and_config():
    with pytest.raises(ConfigurationError):
        plan(env={"OCR_GPU_DEVICE": "all"})
    with pytest.raises(ConfigurationError):
        plan("build", **{"gpu-device": "1"})


def test_cli_mcp_override_has_precedence_over_invalid_environment():
    result = plan(env={"MCP_SERVER_ENABLED": "invalid"}, **{"flag-no-mcp": "true"})
    assert result.resolved["mcp_server_enabled"] == "false"


def test_urls_describe_actual_security_without_credential_values():
    result = plan(
        "urls",
        env={
            "OCR_SERVER_API_TOKENS": "secret-api-value:console",
            "MCP_API_TOKENS": "secret-mcp-value:agent",
            "OCR_SERVER_PORT": "8120",
            "COMPOSE_PROFILES": "storage",
        },
    )
    output = json.dumps(asdict(result))
    assert "secret-api-value" not in output and "secret-mcp-value" not in output
    assert "127.0.0.1:8120" in output and "8021/mcp" in output
    assert "8081" in output and "8333" in output and "23646" in output
    assert "bearer" in output.lower()
    assert "without authentication" in " ".join(plan("urls").summary)


def test_pull_targets_registry_images_and_does_not_ignore_failures():
    result = plan("pull", env={"COMPOSE_PROFILES": "storage"})
    argv = result.steps[0].argv
    assert argv[-3:] == ["build", "--pull", "vllm-paddleocr"]
    assert result.steps[1].argv[-3:] == ["pull", "seaweedfs", "storage-gateway"]
    assert "--ignore-pull-failures" not in argv


def test_custom_vllm_image_is_pulled_and_never_overwritten_by_launcher_builds():
    environment = {"OCR_VLLM_IMAGE": "registry.example/ocr:custom"}
    for command in ("build", "up"):
        result = plan(command, env=environment)
        builds = [step.argv for step in result.steps if "build" in step.argv]
        assert builds and all("vllm-paddleocr" not in argv for argv in builds)
    assert plan("pull", env=environment).steps[0].argv[-2:] == [
        "pull",
        "vllm-paddleocr",
    ]


def test_default_vllm_image_matches_compose_and_template():
    root = Path(__file__).resolve().parents[1]
    compose = (root / "compose.yml").read_text(encoding="utf-8")
    template = (root / ".env.example").read_text(encoding="utf-8")
    assert f"${{OCR_VLLM_IMAGE:-{DEFAULT_VLLM_IMAGE}}}" in compose
    assert f"OCR_VLLM_IMAGE={DEFAULT_VLLM_IMAGE}" in template.splitlines()


def test_engine_image_of_another_release_is_refused_before_launch():
    """An env file kept across an upgrade must not start the previous engine."""
    stale = {"OCR_VLLM_IMAGE": "ocr-vllm:0.32.0-security"}
    for command in ("up", "verify", "build", "pull"):
        with pytest.raises(ConfigurationError, match=DEFAULT_VLLM_IMAGE):
            plan(command, env=stale)
        assert plan(command, env={"OCR_VLLM_IMAGE": DEFAULT_VLLM_IMAGE}).warnings == []
        assert plan(command, env={**stale, "OCR_CPU_ONLY": "true"})
    # Recovery and inspection of a running older stack stay available.
    for command in ("restart", "config", "urls"):
        assert plan(command, env=stale)


@pytest.mark.parametrize(
    "cli",
    [
        {"flag-mcp": "true", "flag-no-mcp": "true"},
        {"flag-frontend": "true", "flag-no-frontend": "true"},
        {"hardware": "cpu"},
        {"wait-timeout": "0"},
        {"gpu-device": "-1"},
        {"gpu-device": "x"},
        {"gpu-device": "0,1"},
        {"gpu-device": "01"},
    ],
)
def test_invalid_cli_rejected(cli):
    with pytest.raises(ConfigurationError):
        plan(**cli)


def test_unknown_profiles_and_multiline_output_rejected():
    with pytest.raises(ConfigurationError):
        plan(env={"COMPOSE_PROFILES": "cpu"})
    with pytest.raises(ConfigurationError):
        render_shell(plan(**{"env-file": "bad\npath"}))


def test_restart_preserves_container_environment_and_skips_one_shot_init():
    result = plan("restart", env={"COMPOSE_PROFILES": "storage"})
    assert len(result.steps) == 1
    assert "storage-init" not in result.steps[0].argv
    assert "vllm-paddleocr" in result.steps[0].argv


def test_redaction_includes_the_aws_access_key_id_alias_used_by_seaweedfs():
    config = {
        "environment": {
            "AWS_ACCESS_KEY_ID": "admin-access-key",
            "AWS_SECRET_ACCESS_KEY": "admin-secret",
        }
    }
    assert redact_config(config) == {
        "environment": {
            "AWS_ACCESS_KEY_ID": "<redacted>",
            "AWS_SECRET_ACCESS_KEY": "<redacted>",
        }
    }


ARCHIVE_ENV = {"OCR_STORAGE_ENABLED": "true", "OCR_STORAGE_BROWSER_ENABLED": "true"}


def test_archive_only_up_never_builds_starts_or_waits_for_vllm_or_a_gpu():
    result = plan(
        env={**ARCHIVE_ENV, "COMPOSE_PROFILES": "storage"},
        **{"flag-archive-only": "true"},
    )
    assert result.resolved["archive_only"] == "true"
    assert result.resolved["gpu_device"] == ""
    assert result.environment == {"OCR_ARCHIVE_ONLY": "true"}
    assert all(
        any(arg.endswith("compose.archive-only.yml") for arg in step.argv)
        for step in result.steps
    )
    assert result.steps[0].argv[-3:] == ["build", "ocr-api", "ocr-mcp"]
    starts = [step.argv for step in result.steps if "up" in step.argv]
    assert starts and not any("vllm-paddleocr" in argv for argv in starts)
    removal = next(
        i
        for i, step in enumerate(result.steps)
        if step.argv[-4:] == ["rm", "--stop", "--force", "vllm-paddleocr"]
    )
    launches = [
        (i, step.argv[-1])
        for i, step in enumerate(result.steps)
        if "up" in step.argv or "run" in step.argv
    ]
    assert removal < launches[0][0]
    assert [target for _, target in launches] == [
        "storage-gateway",
        "storage-init",
        "ocr-api",
        "ocr-mcp",
    ]
    assert "archive-only" in " ".join(result.messages).lower()
    assert "NVIDIA GPU" not in " ".join(result.messages)
    summary = " ".join(result.summary)
    assert "archive-only" in summary and "8081" not in summary


def test_archive_only_from_the_env_file_covers_every_planned_command():
    env = {**ARCHIVE_ENV, "OCR_ARCHIVE_ONLY": "true", "COMPOSE_PROFILES": "storage"}
    assert plan("build", env=env).steps[0].argv[-3:] == ["build", "ocr-api", "ocr-mcp"]
    pull = plan("pull", env=env)
    assert [step.argv[-3:] for step in pull.steps] == [
        ["pull", "seaweedfs", "storage-gateway"]
    ]
    assert plan("pull", env={**env, "COMPOSE_PROFILES": ""}).steps == []
    restart = plan("restart", env=env)
    assert len(restart.steps) == 1 and "vllm-paddleocr" not in restart.steps[0].argv
    config = plan("config", env=env)
    assert config.steps[0].argv.count("--file") == 2
    assert config.environment == {}  # configured, not forced: nothing to export
    assert plan("urls", env=env).resolved["archive_only"] == "true"
    custom = plan("pull", env={**env, "OCR_VLLM_IMAGE": "registry.example/ocr:x"})
    assert not any("vllm-paddleocr" in step.argv for step in custom.steps)
    assert custom.warnings == []


def test_archive_only_refuses_incomplete_storage_and_gpu_selection():
    for env in (
        {},
        {"OCR_STORAGE_ENABLED": "true"},
        {"OCR_STORAGE_BROWSER_ENABLED": "true"},
    ):
        with pytest.raises(ConfigurationError, match="OCR_STORAGE_BROWSER_ENABLED"):
            plan(env=env, **{"flag-archive-only": "true"})
    with pytest.raises(ConfigurationError, match="OCR_STORAGE_BROWSER_ENABLED"):
        plan("verify", env={"OCR_ARCHIVE_ONLY": "true"})
    with pytest.raises(ConfigurationError, match="gpu-device"):
        plan(env=ARCHIVE_ENV, **{"flag-archive-only": "true", "gpu-device": "1"})


def test_standard_plan_is_unchanged_without_archive_only():
    result = plan(env=ARCHIVE_ENV)
    assert result.resolved["archive_only"] == "false"
    assert not any("compose.archive-only.yml" in step.argv for step in result.steps)
    assert not any("rm" in step.argv for step in result.steps)
    assert "8081" in " ".join(result.summary)


def test_sibling_keeps_the_callers_separator_style():
    assert (
        sibling("/repo with spaces/compose.yml", "x.yml") == "/repo with spaces/x.yml"
    )
    assert sibling(r"C:\repo\compose.yml", "x.yml") == r"C:\repo\x.yml"
    assert sibling("compose.yml", "x.yml") == "x.yml"


def test_throughput_launch_has_fresh_id_only_on_managed_up():
    env = {"OCR_TUNING_OBJECTIVE": "throughput"}
    current = plan(env=env)
    assert current.environment["SDM_RUNTIME_ID"]
    assert (
        current.environment["SDM_RUNTIME_ID"]
        != plan(env=env).environment["SDM_RUNTIME_ID"]
    )
    for command in ("config", "restart", "build", "verify"):
        assert "SDM_RUNTIME_ID" not in plan(command, env).environment
    assert (
        "SDM_RUNTIME_ID"
        not in plan(
            env={**env, **ARCHIVE_ENV, "COMPOSE_PROFILES": "storage"},
            **{"flag-archive-only": "true"},
        ).environment
    )


def test_gpu_devices_order():
    from scripts.stack_core import parse_gpu_devices

    assert parse_gpu_devices("2,0") == (2, 0)


def test_gpu_group_plans_independent_pairs_before_public_services():
    result = plan(env={"OCR_GPU_DEVICES": "2,0"})
    assert result.resolved["gpu_devices"] == "2,0"
    assert result.resolved["gpu_device"] == ""
    assert result.steps[0].argv[-3:] == ["vllm-paddleocr-g2", "ocr-api", "ocr-mcp"]
    assert all(step.argv.count("--file") == 2 for step in result.steps)
    starts = [step.argv for step in result.steps if "up" in step.argv]
    assert starts[0][-2:] == ["vllm-paddleocr-g2", "vllm-paddleocr-g0"]
    assert starts[1][-2:] == ["ocr-worker-g2", "ocr-worker-g0"]
    assert [s[-1] for s in starts[2:]] == ["ocr-api", "ocr-mcp"]
    assert all("--wait" in step for step in starts[:3])
    assert "8081" not in " ".join(result.summary)


@pytest.mark.parametrize(
    "env,cli,device,devices",
    [
        ({"OCR_GPU_DEVICE": "0"}, {"gpu-devices": "2,0"}, "", "2,0"),
        ({"OCR_GPU_DEVICES": "2,0"}, {"gpu-device": "1"}, "1", ""),
        ({"OCR_GPU_DEVICES": "2,0"}, {"process-gpu-device": "3"}, "3", ""),
        ({"OCR_GPU_DEVICE": "0"}, {"process-gpu-devices": "3,1"}, "", "3,1"),
        (
            {"OCR_GPU_DEVICE": "2"},
            {"process-gpu-devices": "3,1", "gpu-device": "1"},
            "1",
            "",
        ),
    ],
)
def test_gpu_selection_is_one_choice_per_source(env, cli, device, devices):
    result = plan("config", env=env, **cli)
    assert result.resolved["gpu_devices"] == devices
    assert result.resolved["gpu_device"] == device
    assert result.steps[0].argv.count("--file") == (2 if devices else 1)


def test_gpu_selection_rejects_conflicts_and_explicit_archive_flags():
    for level in ("", "process-"):
        with pytest.raises(ConfigurationError, match="cannot be combined"):
            plan(**{f"{level}gpu-device": "1", f"{level}gpu-devices": "0,2"})
    selection = {"OCR_GPU_DEVICE": "1", "OCR_GPU_DEVICES": "0,2"}
    with pytest.raises(ConfigurationError, match="cannot be combined"):
        plan("verify", env=selection)
    archive = {**ARCHIVE_ENV, "OCR_ARCHIVE_ONLY": "true", **selection}
    assert plan("verify", env=archive).resolved["gpu_devices"] == ""
    with pytest.raises(ConfigurationError, match="gpu-devices"):
        plan("verify", env=archive, **{"gpu-devices": "0,2"})
    with pytest.raises(ConfigurationError):
        plan("restart", **{"gpu-devices": "0,2"})
    assert plan("verify", **{"gpu-devices": "0,2"}).resolved["gpu_devices"] == "0,2"


@pytest.mark.parametrize("value", ["", "0", "0,0", "0,-1", "1,", "01,2", "all"])
def test_gpu_devices_invalid(value):
    from scripts.stack_core import ConfigurationError, parse_gpu_devices

    with pytest.raises(ConfigurationError):
        parse_gpu_devices(value)


def test_cpu_plan_starts_cpu_server_before_api():
    result = build_plan({}, {"command": "up", "flag-cpu-only": "true"})
    starts = [s.argv for s in result.steps if "--detach" in s.argv]
    assert [a[-1] for a in starts] == ["ocr-cpu-vl", "ocr-api", "ocr-mcp"]
    assert "--wait" in starts[0] and "--wait" in starts[1]
    assert result.steps[0].argv[-4:] == ["build", "ocr-cpu-vl", "ocr-api", "ocr-mcp"]
    assert result.resolved["mode"] == "cpu"
    assert result.resolved["gpu_device"] == result.resolved["gpu_devices"] == ""
    assert result.environment == {"OCR_CPU_ONLY": "true"}
    assert "vllm" not in render_shell(result).lower()
    assert "8081" not in render_shell(result)


def test_cpu_commands_ignore_custom_vllm_image_and_keep_storage_order():
    env = {
        "OCR_CPU_ONLY": "true",
        "OCR_VLLM_IMAGE": "custom",
        "OCR_TUNING_OBJECTIVE": "throughput",
        "COMPOSE_PROFILES": "storage",
        "MCP_SERVER_ENABLED": "false",
    }
    for action in ("up", "build", "config", "pull", "verify", "urls"):
        result = plan(action, env)
        assert not result.warnings
        assert "SDM_RUNTIME_ID" not in result.environment
        assert "vllm" not in render_shell(result).lower()
        assert "cpu" in render_shell(result).lower()
        assert all(
            "/repo with spaces/compose.cpu.yml" in step.argv for step in result.steps
        )
    pull = plan("pull", env)
    assert pull.steps[0].argv[-4:] == ["build", "--pull", "ocr-cpu-vl", "ocr-api"]
    assert pull.steps[1].argv[-3:] == ["pull", "seaweedfs", "storage-gateway"]
    up = plan("up", env, **{"no-build": "true"})
    assert [s.argv[-1] for s in up.steps] == [
        "ocr-mcp",
        "ocr-cpu-vl",
        "storage-gateway",
        "storage-init",
        "ocr-api",
    ]
    assert all("build" not in s.argv for s in up.steps)


@pytest.mark.parametrize(
    "env,cli",
    [
        ({"OCR_GPU_DEVICE": "0"}, {"flag-cpu-only": "true"}),
        ({"OCR_GPU_DEVICES": "0,2"}, {"flag-cpu-only": "true"}),
        ({"OCR_CPU_ONLY": "true"}, {"process-gpu-device": "0"}),
        ({"OCR_CPU_ONLY": "true"}, {"gpu-devices": "2,0"}),
        ({"OCR_CPU_ONLY": "true"}, {"flag-archive-only": "true"}),
        ({"OCR_ARCHIVE_ONLY": "true"}, {"flag-cpu-only": "true"}),
        ({"OCR_CPU_ONLY": "maybe"}, {}),
    ],
)
def test_cpu_refuses_incompatible_modes_and_explicit_gpus(env, cli):
    with pytest.raises(ConfigurationError, match="CPU"):
        plan(env={**ARCHIVE_ENV, **env}, **cli)


def test_cpu_flag_for_restart_is_rejected():
    with pytest.raises(ConfigurationError):
        plan("restart", **{"flag-cpu-only": "true"})
