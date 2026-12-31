# scripts — Docker stack launchers and operational checks

> **Read this when** starting, verifying, inspecting, recovering or stopping the Smart Document Manager stack.
> **Audience** — operators and agents maintaining the Docker launch workflow.
> **Source of truth** — this file for CLI commands and flags; [`.env.example`](../.env.example) for settings; [`compose.yml`](../compose.yml) for containers.
> **Prerequisite** — [project requirements](../README.md) and [environment template](../.env.example).

---

## Purpose and boundaries

`stack.ps1` and `stack.sh` provide the same Docker workflow on Windows and
Linux/macOS. They perform cross-service checks before startup and order storage
initialization and OCR readiness. They do not install Docker, NVIDIA drivers,
Python or dependencies, modify `.env`, rotate credentials, or download models
outside the configured containers.

Install Docker Compose **2.24.4 or newer** (the workflow uses
`config --environment` and health waits) and Python **3.11 or newer**.
The default GPU mode also needs the NVIDIA container runtime described
in the root README. The launcher Python
code uses only the standard library. Use PowerShell 5.1+ or PowerShell 7 on
Windows; use Bash on Linux/macOS and **Git Bash**, rather than an unconfigured
WSL stub, when testing the Bash launcher on Windows.

## Mental model

1. The shells resolve shell-versus-file precedence with Compose, send values
   over stdin to one Python planner, and execute the returned argv arrays.
2. Every normal `up` runs the token/storage preflight and Compose security
   checks before building. Builds finish before any running service is changed.
3. Startup waits for every selected vLLM instance and, for a group, all
   calibrated workers. It then starts local storage when selected, runs `storage-init`
   synchronously, waits for API calibration/readiness, and finally starts MCP.
   In [archive-only mode](#archive-only-mode) the vLLM stage becomes a
   stop/remove of any leftover model container and the API skips calibration.
   In [CPU-only mode](#cpu-only-mode) the private CPU server handles inference.
4. `down`, `logs`, `status`, `version` and `help` bypass Python. Recovery uses
   `.env.example` when no env file was explicitly selected, and includes the
   `storage` profile even if local `.env` is missing or malformed.

## Map of the code

| Path | Role | Change it when |
|---|---|---|
| [`../stack.ps1`](../stack.ps1), [`../stack.sh`](../stack.sh) | Arguments, prerequisites, recovery and execution | Changing shell interfaces or process handling |
| [`stack_core.py`](stack_core.py) | Pure planner and structured config redaction | Changing service selection, startup order or endpoint summaries |
| [`gpu_launch.py`](gpu_launch.py) and [`gpu_topology.py`](gpu_topology.py) | NVIDIA inventory, Compose overlays and active topology per project | Changing device selection, service isolation or managed transitions |
| [`../compose.cpu.yml`](../compose.cpu.yml) | Local CPU images for the API, model and storage bootstrap | Changing CPU service limits or isolation |
| [`../compose.archive-only.yml`](../compose.archive-only.yml) | Overlay merged after `compose.yml` by archive-only runs: parks `vllm-paddleocr`, strips the API's vLLM dependency and GPU reservation, sets `OCR_ARCHIVE_ONLY=true` | Changing what archive-only mode removes from the standard shape |
| [`verify_token_config.py`](verify_token_config.py) | API/MCP relationships and storage credentials | Changing supported authentication or storage roles |
| [`verify_compose_security.py`](verify_compose_security.py) | Publication and hardening checks for the standard and archive-only configurations plus the selected CPU or GPU group configuration, each with and without storage | Changing the Compose security boundary |
| [`configure_storage.py`](configure_storage.py) | Explicit local credential generation | Changing storage setup |
| [`../tests/test_stack_launchers.py`](../tests/test_stack_launchers.py) | Real-shell tests against fake Docker | Changing commands, flags, recovery or error handling |

## Interface reference

Run all examples from the repository root. No command accepts a CPU/GPU
positional argument. The default is GPU inference. The optional
`storage` profile is selected by `COMPOSE_PROFILES` in `.env`.

| Command | Effect |
|---|---|
| `help` | Print usage; also the result of a bare invocation |
| `version` | Report launcher, Engine and Compose versions; missing tools are reported without failure |
| `verify` | Check tokens, storage and Compose hardening for standard, archive-only and any requested CPU mode or GPU group, with and without storage. Works without a daemon or GPU. |
| `up` | Verify, build, start in readiness order and report configured URLs |
| `build` | Build the selected local model image, `ocr-api` and, when enabled, `ocr-mcp` |
| `pull` | Refresh the selected model image and selected storage images. CPU mode refreshes both CPU images. |
| `restart` | Restart selected existing services; retain their environment and images |
| `config` | Print resolved Compose JSON with credential values redacted |
| `urls` | Print configured endpoints/authentication state; no live health probe |
| `status` | Show all stack containers, including optional storage |
| `logs` | Show container logs; follow by default |
| `down` | Stop/remove containers; keep all named volumes by default |

| Bash | PowerShell | Accepted by | Effect |
|---|---|---|---|
| `--dry-run` | `-DryRun` | All except help/version | Print planned steps; skip verifiers and mutations; still resolve Compose |
| `--env-file <path>` | `-EnvFile <path>` | All except help/version | Select an existing env file; no implicit template fallback |
| `--project-name <name>` | `-ProjectName <name>` | All except help/version | Select Compose project bookkeeping; see the fixed-name limitation below |
| `--no-build` | `-NoBuild` | up | Reuse existing images |
| `--wait` | `-Wait` | up | Also wait for the final MCP healthcheck; upstream stages always wait |
| `--wait-timeout <seconds>` | `-WaitTimeout <seconds>` | up | Positive per-stage readiness budget, default 3600; implies wait |
| `--skip-verify` | `-SkipVerify` | up | Bypass the general preflight. GPU modes still require host inventory and groups need the dedicated secret. |
| `--cpu-only` | `-CpuOnly` | up/config/verify/build/pull/urls | Force `OCR_CPU_ONLY=true` for this run. See [CPU-only mode](#cpu-only-mode). |
| `--mcp` / `--no-mcp` | `-Mcp` / `-NoMcp` | up/config/verify/build/pull/restart/urls | Override `MCP_SERVER_ENABLED`; disabled MCP is stopped/removed during up |
| `--archive-only` | `-ArchiveOnly` | up/config/verify/build/pull/restart/urls | Force `OCR_ARCHIVE_ONLY=true` for this run: serve stored archives with no `vllm-paddleocr`, no GPU reservation and the OCR routes disabled; needs `OCR_STORAGE_ENABLED` and `OCR_STORAGE_BROWSER_ENABLED`, see [Archive-only mode](#archive-only-mode) |
| `--frontend` / `--no-frontend` | `-Frontend` / `-NoFrontend` | up/config | Override the API's `EXPOSE_FRONTEND` setting |
| `--gpu-device <index>` | `-GpuDevice <index>` | up/config | Override `OCR_GPU_DEVICE`: the one Docker/NVIDIA GPU index both `vllm-paddleocr` and `ocr-api` reserve |
| `--gpu-devices <list>` | `-GpuDevices <list>` | up/config/verify | Select a group via `OCR_GPU_DEVICES`, for example `0,2`. Quote the list in PowerShell. |
| `--show-secrets` | `-ShowSecrets` | config | Print unredacted config, with an explicit stderr warning |
| `--tail <lines>` | `-Tail <lines>` | logs | Positive line count; suppress implicit follow |
| `--follow` | `-Follow` | logs | Explicitly follow logs, including with tail/since |
| `--since <time>` | `-Since <time>` | logs | Pass a Compose timestamp/duration; suppress implicit follow |
| `--service <name>` | `-Service <name>` | logs | Service names; Bash repeatable/comma-separated, PowerShell comma-separated |
| `--volumes` | `-Volumes` | down | Delete named volumes, including models, tuning profiles and stored OCR archives |
| `--remove-orphans` | `-RemoveOrphans` | down | Remove obsolete service containers |
| `--yes` | `-Yes` | down | Confirm volume deletion non-interactively |

Opposing switches are rejected together. Unknown flags and flags used with
the wrong command are rejected before mutations. Volume deletion requires
typing `yes` at a terminal, or the explicit confirmation flag; redirected stdin
without confirmation is refused. A dry run does not ask for destructive confirmation.

`config` continues to show all Compose service definitions, including MCP when
disabled: disabling MCP affects launcher execution, not the Compose model.
Archive-only is different: `config` renders the merged overlay, so
`vllm-paddleocr` is absent and `ocr-api` carries neither `depends_on` nor a
GPU reservation.

## Configuration

CLI flag → shell environment → selected env file → built-in default. For
example, `MCP_SERVER_ENABLED=true` in `.env` and `-NoMcp` for a single run
starts without MCP; later invocations without that override use the configured
default. Copy [`.env.example`](../.env.example) only when `.env` does not exist,
then configure the tokens described in [`.env.example`](../.env.example).

The launchers never create or rewrite `.env`. Local storage activation is an
explicit operation through `python scripts/configure_storage.py`; use that
script's `--env-file` option when working with an alternate env file.

### GPU selection

The singular and plural options express one choice. The first nonempty layer
wins across both spellings, in order of CLI, process environment, selected
file and default GPU 0. At that layer, setting both is an error. For example,
`-GpuDevice 1` selects only device 1 even if the file sets `OCR_GPU_DEVICES=0,2`.
Use two or more distinct decimal indices without spaces, signs or leading
zeroes for a group. The order is preserved. Archive-only mode rejects both
explicit GPU switches and ignores both inherited selections.

On large hosts, OpenBLAS and OpenMP can size their thread pools from the
host CPU count and exhaust the container's 200-task limit. Compose sets
`OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS` to 8 for vLLM and 4 for
`ocr-api`. These per-process settings stay fixed if you change `OCR_API_CPUS`.
In a GPU group, each engine and worker uses its share of 8 and 4 respectively,
rounded down to at least one thread. The CPU-only entrypoints set their own
thread counts.

The experimental group runs one private model and OCR worker per selected
GPU. Each model must fit on its own GPU. Independent documents can run
concurrently. Each document stays on one worker. Only the coordinator serves
the public OCR API. The group has no host vLLM Swagger port.

Allow for separate weights, calibration data and memory on each device.
Each model container has a 16 GiB host memory ceiling and each worker 4 GiB.
The coordinator starts at 4 GiB for two devices and allows 5 GiB for three,
6 GiB for four. It reserves one quarter for the rest of the API and budgets
about 1 GiB per in-flight document. Higher element or upload limits can
reduce document concurrency. Check actual memory pressure before increasing
the number of devices. These limits apply to host memory, separately from
the VRAM budget on each GPU.

Set `OCR_GPU_INTERNAL_SECRET_FILE` to a protected host file with one dedicated
printable ASCII token without spaces, distinct from API, MCP and storage
credentials. The file can hold up to 4096 bytes including the optional final
line ending. Keep this file outside the repository and bind-mounted directories. On Linux, ensure the launcher
and both services running as UID 1000 can read it. Use mode `0400` or `0600`
with owner UID 1000, or `0440` or `0640` with group GID 1000. On Windows,
use a restricted ACL. The coordinator and workers read the file at
`/run/secrets/ocr_gpu_internal`. Its contents never enter Compose.

`verify` and `config` resolve the requested selection offline. Real GPU
`up` checks the host indices and UUIDs with `nvidia-smi` before building
and rechecks them before changing services. Optional per-UUID limits in
`.sdm-gpu/overrides.json` apply once the host identities are known.
Keep the defaults until the individual GPUs have been qualified.

After a build, a mode change, change of GPU selection or fresh group generation first
checks the project and service labels of the old containers and probes
the running API's authenticated `/stats`. Stop sending work and wait for
requests to finish before switching. Busy or unreachable APIs block the
transition. If a failed worker leaves `gpu_workers_busy` above zero and
the coordinator cannot confirm completion, inspect the logs and outstanding
jobs. Use an explicit `down` without `--volumes` after accounting for
unfinished work. Then run `up` with the intended selection. The automatic
transition stops the API, then workers and models with a
bounded wait and no forced kill. A timeout can leave a partially stopped
stack. Inspect `status` and `logs` before retrying. The launcher keeps
named volumes and leaves storage and unrelated applications alone.

The ignored `.sdm-gpu/` directory stores a per-project recovery overlay
and an atomic JSON record of the selected indices, UUIDs, mode and service
names. Version 2 distinguishes `gpu`, `gpu_group`, `cpu` and `archive_only`.
The launcher reads version 1 records in memory and writes version 2 on
the next managed `up`. These files are installed before the first start so that a
failed startup is recoverable. `status`, `logs`, `restart` and `down` use the
recorded selection even if the env file later changes. A successful `down`
clears the active record. Specify the same project name for recovery.
Dry runs perform no writes or hardware probes.

The default `OCR_VLLM_IMAGE=ocr-vllm:0.33.0-security` is built from
`Dockerfile.vllm`. An env file kept across an upgrade can still name the engine of
an earlier release, such as `ocr-vllm:0.32.0-security`. `up`, `verify`, `build` and
`pull` refuse it, because the launch settings match the current engine only.
Replace the value with the default. When migrating from the old upstream `v0.26.0`
image, make the same change to receive the security updates. A custom image
override is preserved: launchers skip its build and `pull` fetches it from its
registry; its dependencies require their own audit. With a custom override, use
the launchers instead of `docker compose up --build`: Compose treats `image` as a
build output tag and that explicit command would overwrite the local custom tag.

## Behaviour contracts

The CPU qualification harness uses `python -m scripts.verify_cpu_live --output DIR`
with `OCR_API_BASE_URL` and `UPSTREAM_CLIENT_TOKEN`. Mount DIR/traces at
`/app/cpu-verification` with write access only for the API user and set
`SDM_TEST_CPU_TRACE=1` in a dedicated test container. It stays off in ordinary
deployments. The `--smoke` subset checks the calibration table and always
leaves release approval open. Keep the signed-off comparative evidence and
host measurements separate from diagnostic runs. Use a fresh directory
for collection. Use `--evaluate-only` to recheck the closed run without
HTTP. It writes only `valutazione.json` and `decisione.md`.

For serial trials, set `SDM_TEST_CPU_BUILD` to the frozen build SHA-256.
The dedicated model process must append only its post-resize
`image_tokens->nx = N` and `image_tokens->ny = N` lines to an initially
empty `traces/grids.log`. Never persist raw debug output. A missing pair
or a pair reused across submissions invalidates the run.
Freeze `build`, `fixtures`, `page_hashes`, `gpu`, `expected` and the per-case
`inputs` SHA-256 map in `protocollo.json`. Before collection, set `expected_counts`
to a map with exactly one positive integer per case ID in `expected`. Use the
unit defined by each case. For instance, a `load-25` trial measuring page
coverage expects 25 pages even when one HTTP request carries the document.
Each observation's `expected_count` and `observed_count` must both match the
frozen value for its case. Also freeze `model_sha256` for the CPU
model and `references_sha256` for the reviewed reference manifest. Include
the same two lowercase SHA-256 digests at the top level of `misure.json`.
Missing or mismatched digests prevent approval. Each independent observation in
`misure.json` must match `prove/<request_id>.json` and include that file's
SHA-256 as `trace_sha256`. The file contains the observation without the
digest field, including the case and request IDs, input, build and protocol
hashes, elapsed seconds, expected and observed counts, errors and verdicts.
Bind each file to its collection with `requests_sha256`, the SHA-256 of
the ordered calibration request IDs joined by LF without a trailing LF.
Extra case files invalidate the run.
These checks assume trusted measurement writers.

- vLLM and API readiness waits have a finite budget per stage. Cold starts can
  take tens of minutes. A timeout leaves containers available for diagnosis;
  it does not erase volumes or automatically undo completed provisioning.
- `restart` retains existing container configuration. Use `up` after editing
  `.env`; use `up` with build enabled after source/image changes.
- `config` redacts nonempty credential keys, including multiline and numeric
  values, through a shared JSON redactor. `urls` never prints tokens.
- A failed preflight, build, pull, health wait or storage initialization stops
  subsequent steps. No API startup is issued after storage provisioning fails.
- Disabling the storage profile excludes it from future start/restart plans;
  already running storage containers remain until explicitly stopped or `down`.
- [Archive-only mode](#archive-only-mode) never builds, pulls, starts, restarts
  or waits for `vllm-paddleocr`; `up` stops and removes a model container left
  by a normal run and keeps every volume. The planner refuses the mode before
  any step unless `OCR_STORAGE_ENABLED` and `OCR_STORAGE_BROWSER_ENABLED` are
  true. A later `up` without the flag restores the standard dependencies, GPU
  reservation, calibration and healthcheck, unless `.env` sets
  `OCR_ARCHIVE_ONLY=true`: that default is the launchers' resolved environment,
  so edit it, or override it for one run from the shell
  (`OCR_ARCHIVE_ONLY=false bash stack.sh up`; in PowerShell
  `$env:OCR_ARCHIVE_ONLY='false'; pwsh .\stack.ps1 up`). Neither switch deletes
  archives, buckets, volumes or model caches.
- API/MCP/storage containers have explicit non-root users, read-only root
  filesystems, dropped capabilities and no-new-privileges. The named upstream
  **vLLM exception** retains its image's user/writable filesystem for model
  runtime compatibility; all other checks still apply to it.

## Capabilities and limits

### Project names and fixed resources

`--project-name` does **not** create independent stacks or data isolation.
`container_name`, named volume `name:` entries and `smart-document-manager-private` /
`smart-document-manager-storage` network names
are fixed in Compose. A second stack can collide with containers and shares
the globally named volumes. Use one stack per Docker daemon with this layout.

MCP's healthcheck proves its TCP listener is reachable, not authenticated tool
discovery. `verify` checks configuration without contacting model/S3 services.
It checks the actual single API token and MCP list; the API does not accept an
additional service token automatically. Disabling MCP omits MCP auth checks.

### CPU-only mode

NVIDIA remains the default. CPU inference is an experimental option for
Linux x86-64. Qualification on a physical host without NVIDIA is pending.
Preview the plan from either shell with
`pwsh stack.ps1 up -CpuOnly -DryRun -EnvFile .env.example` or
`bash stack.sh up --cpu-only --dry-run --env-file .env.example`.
The preview resolves Compose without starting containers or probing NVIDIA.
To check the template without MCP credentials, run
`pwsh stack.ps1 verify -CpuOnly -NoMcp -EnvFile .env.example` or
`bash stack.sh verify --cpu-only --no-mcp --env-file .env.example`.
Use a configured env file for startup.

Select CPU explicitly with the switch or `OCR_CPU_ONLY=true`. Leave
`OCR_GPU_DEVICE` and `OCR_GPU_DEVICES` empty at all levels, including
the shell, and set `OCR_ARCHIVE_ONLY=false`. An explicit GPU index of
zero conflicts with CPU mode. Missing GPU hardware never selects CPU.
Only `storage` belongs in `COMPOSE_PROFILES`.

The CPU overlay builds local images for `ocr-cpu-vl` and `ocr-api`.
Storage initialization reuses the CPU API image. The launcher waits for the
private model server, starts and provisions optional storage, then waits for
the API before starting optional MCP. GPU calibration stays off. The server
has no host port. Use `--no-build` or `-NoBuild` only with prepared images.

The overlay maps `OCR_CPU_PAGE_TIMEOUT` (300 s) and `OCR_CPU_REQUEST_TIMEOUT`
(1,800 s) to the API page and request limits. The console uses the effective
request limit plus 60 s. `MCP_CPU_HTTP_TIMEOUT` (1,860 s) must exceed the
request limit. `MCP_CPU_CHUNK_HTTP_TIMEOUT` (1,980 s) must allow at least
the request limit plus `OCR_CHUNK_TIMEOUT_SECONDS` and 30 s. These settings
take precedence in CPU mode only. For separate live checks after starting
with a command-line switch, also set `OCR_CPU_ONLY=true` in the verifier's
environment. Each CPU evaluation keeps its verdict, input hashes and exit
code in a new numbered directory under `valutazioni/`.

Check table headings, row and column counts and totals against the source.
In a three-page form test both engines merged columns at 200 DPI and lost
a row at 250 DPI. A complete response without warnings can still contain
these errors. Compare each amount with its row label before exporting it.

Leave `OCR_API_CPUS` and `OCR_CPU_VL_CPUS` empty to let CPU-only `up` read
the Docker daemon's logical CPU count. The launcher caps the API at 4 CPUs
and the model at 8, lowering each default to fit smaller hosts and VMs.
Positive overrides, including fractional quotas, take precedence. An
override above the Docker CPU count fails before any build or replacement.
On a one-CPU host omit the optional storage profile, since SeaweedFS needs
two CPUs. Offline previews and direct Compose commands use the 4 and 8 CPU
fallbacks. GPU and archive-only modes retain their existing defaults.

Leave `OCR_LAYOUT_THREADS` and `OCR_CPU_VL_THREADS` empty for automatic
selection at process startup. Each container counts the physical cores
within its affinity mask when Linux exposes sibling lists. Otherwise it
counts allowed logical CPUs. Its cgroup CPU quota limits this count,
rounded down to whole CPUs with a minimum of one. The model uses that
budget. Layout uses half the API budget, rounded down with a minimum of
one, leaving room for other API tasks. These are conservative defaults.
For a reproducible reference, set `OCR_LAYOUT_THREADS=2` and
`OCR_CPU_VL_THREADS=8`. Explicit positive values override automatic
selection, even when they exceed available cores. Docker quotas still apply.

The CPU live verifier records page structure, response completeness and
generation evidence separately. A clean trace cannot override an incomplete
response. Collect a fresh run if older measurements lack `payload_complete`.
CPU element requests are sent once, even after a connection failure.

Change modes with `up`. To return to GPU, clear the CPU switch, set
`OCR_CPU_ONLY=false` and choose the desired GPU or group. To read stored
documents only, clear the CPU selection and use archive-only mode with both
storage roles. The launcher builds before draining the old services and
keeps named volumes. A failed build leaves the previous selection intact.
After a drain timeout, inspect `status` and `logs` for partially stopped
services. Restart uses the saved mode even after environment edits.

### Archive-only mode

`pwsh .\stack.ps1 up -ArchiveOnly` / `bash stack.sh up --archive-only` consult
the documents already archived in S3 — through the console, REST `/storage/*`
and the MCP storage tools — while `vllm-paddleocr` stays stopped and no service
reserves a GPU, so the stack allocates no VRAM. The launchers merge
[`compose.archive-only.yml`](../compose.archive-only.yml) after `compose.yml`;
`OCR_ARCHIVE_ONLY=true` in `.env` makes the mode the configured default and the
flag forces it for one run; with that default set, a plain `up` stays
archive-only until the value is edited or overridden from the shell
(`OCR_ARCHIVE_ONLY=false`), because shell variables outrank the env file. It
needs `OCR_STORAGE_ENABLED=true`,
`OCR_STORAGE_BROWSER_ENABLED=true` and archives created by earlier OCR runs:
nothing new is recognized. Both explicit GPU switches are refused. Inherited
`OCR_GPU_DEVICE` and `OCR_GPU_DEVICES` are ignored for that run.

| Command | Archive-only behaviour |
|---|---|
| `up` | Verify; build `ocr-api` and, when enabled, `ocr-mcp`; stop and remove a leftover `vllm-paddleocr` container (volumes kept); start storage and run `storage-init` when the profile is selected; start `ocr-api` without calibration and wait for its health; start MCP |
| `build` | Build `ocr-api` and `ocr-mcp` only |
| `pull` | Pull the storage images only; the vLLM image is neither built nor pulled |
| `restart` | Restart storage, `ocr-api` and `ocr-mcp`; `vllm-paddleocr` is not touched, so a model container left by OCR mode stays up: switching modes needs `up` |
| `config` | Render the merged overlay: no `vllm-paddleocr`, `ocr-api` without `depends_on` or GPU reservation, `OCR_ARCHIVE_ONLY=true` |
| `verify` | The same token/storage preflight; `verify_compose_security.py` always validates the standard and the archive-only shapes, each with and without storage |
| `urls` | Report the mode and `vLLM API / Swagger: not started (archive-only)` |
| `--dry-run` / `-DryRun` | Print the steps above without building, removing, starting or waiting |

Inside the API, `/parse`, `/ocr` and `/parse/chunks` answer `503` with
`{"detail": {"code": "ocr_disabled_archive_only", "message": "OCR inference is disabled in archive-only mode."}}`,
`/health` reports `mode=archive_only`, `vllm=disabled` and `ocr_enabled=false`,
`healthy` once the archive bucket probe has succeeded, and `/chunk`,
`/office/pdf`, `/storage/*`, `/stats` and `/metrics` keep working
([API reference](../ocrserver/README.md#behaviour-contracts)). Chunking needs
an available tokenizer. After a 1.6 to 1.8 upgrade, the pinned 1.6 tokenizer
can serve archive-only mode if its bytes match the known 1.8 SHA-256.

## Recipes

For a visual, offline walkthrough, open the [CLI field guide](../guide/cli.html).
The [getting-started guide](../guide/getting-started.html) teaches the first run.

**First start or apply changes** — configure `.env` first:

```powershell
pwsh .\stack.ps1 verify
pwsh .\stack.ps1 up -Wait
```

```bash
bash stack.sh verify
bash stack.sh up --wait
```

**Preview a startup without MCP**, including the resolved service selection:

```powershell
pwsh .\stack.ps1 up -NoMcp -DryRun
```

```bash
bash stack.sh up --no-mcp --dry-run
```

**Run on another GPU of a multi-GPU host** — index as Docker/NVIDIA numbers it,
usually the `nvidia-smi` order; set `OCR_GPU_DEVICE` in `.env` to keep it:

```powershell
pwsh .\stack.ps1 up -GpuDevice 1 -Wait
```

```bash
bash stack.sh up --gpu-device 1 --wait
```

**Preview an experimental GPU group** and verify its dedicated secret
before starting on a suitable host.

```powershell
pwsh .\stack.ps1 up -GpuDevices '0,2' -DryRun
pwsh .\stack.ps1 verify -GpuDevices '0,2'
```

```bash
bash stack.sh up --gpu-devices 0,2 --dry-run
bash stack.sh verify --gpu-devices 0,2
```

**Inspect readiness and recent logs:**

```powershell
pwsh .\stack.ps1 status
pwsh .\stack.ps1 logs -Service ocr-api,vllm-paddleocr -Tail 100
pwsh .\stack.ps1 urls
```

```bash
bash stack.sh status
bash stack.sh logs --service ocr-api,vllm-paddleocr --tail 100
bash stack.sh urls
```

**Enable local storage** — generate credentials explicitly, then startup runs
the synchronous bucket/identity initializer before the API:

```powershell
python scripts/configure_storage.py
pwsh .\stack.ps1 up -Wait
```

```bash
python3 scripts/configure_storage.py
bash stack.sh up --wait
```

**Consult existing archives without a GPU** — storage must already be
configured; nothing is recognized and no VRAM is allocated:

```powershell
pwsh .\stack.ps1 up -ArchiveOnly -Wait
```

```bash
bash stack.sh up --archive-only --wait
```

**Stop while retaining model caches and archives:**

```powershell
pwsh .\stack.ps1 down
```

```bash
bash stack.sh down
```

### Isolated GPU trials

`python scripts/gpu_trial.py` operates on one `--campaign DIR --variant NAME
--device N` at a time. Use an ignored directory. Export reference A using
`git archive 8e684ffd68fe3471882746979f180603da77f0c1` into `DIR/A/source`.
Give each comparison its own export under `DIR/NAME/source`. The host tools
stay outside the export. For B explicitly list any new Python files with
repeatable `--allow-source path` flags on freeze. For untracked synthetic
calibration PDFs, add `--allow-source calibration/field_report.pdf` and
`--allow-source calibration/operations_bulletin.pdf`. These two files must
match the SHA-256 hashes in the repository's `calibration/manifest.json`,
which must also match the exported copy. Never copy a working tree
with credentials, model caches or trial outputs.

1. `freeze --source DIR/A/source` builds dedicated images and saves source
   hashes, image IDs and installed package versions in `DIR/A/seal-N.json`.
   Use another name for each build. Only a separate candidate may specify
   `--recipe Dockerfile.vllm-036`.
   The 0.36 trial image passes its package checks with Torch's NCCL 2.30.7
   pin, but rejects the shipped WSL runner setting. Keep it out of deployment.
   Use `--api-from R32` on a candidate freeze to reuse the sealed API image
   from the same campaign and GPU. Export the same file set for both builds.
   Only engine recipes, vLLM security pins, Stage 1 and its tier module may
   differ. The image tag must still resolve to the recorded ID.
2. `validate --env-file PATH` checks Compose, image IDs and device UUID
   without starting services. The environment file defaults to the root
   local configuration. Use the same file for `activate`. This trial runs
   only the model and API with separate volumes and storage disabled.
3. `activate` starts the pair with builds and pulls disabled. Only override
   candidate concurrency with `--lanes N` or `--slots N` (shared VL slots).
   Use a cold GPU and free loopback ports. Allow time for isolated cold caches.
4. Save `inspect` JSON before and after each run, outside the timer. Discard
   a measurement if either check fails or `run_identity` changes. Compare
   A, B and A again. Confirm the same A source and image IDs after restart.
5. `stop` drains and removes only the owned pair. It preserves trial volumes.

Use the same `--campaign`, `--variant`, `--device` and `--env-file` for both
measurement tools. For example, with A on host GPU 0 and the default env file,
run these two commands from the repository root after activation.

```powershell
python benchmark.py run --campaign docs/trial --variant A --device 0 --split tuning --input-format pdf --dpi 250 --source-dpi 200 --no-resume --output-dir docs/trial/tuning-A1
python scripts/verify_gpu_profile.py --campaign docs/trial --variant A --device 0 --scenario native --output-dir docs/trial/native-A1
```

The native corpus contains 88 pages. Choose `crops` for element requests or `mixed` with
`--clients 4` or `--clients 12`. The verifier reads the upstream token and
loopback API port from the process or local configuration. It never retries
inference. Use a fresh directory for each run. See the [benchmark
contract](../benchmarks/README.md#behaviour-contracts).

Use `--scenario document --pdf PATH --expected-pages 38` for one complete
PDF. The verifier checks the local page count and sends that exact limit.
Native and mixed trials still request at most 20 pages per PDF. Use
`--scenario repeat --crop-id 7da589cf --repeat 120 --clients 4` for a
unique SHA-256 prefix under native PDF load. Check `crop_reads`,
`crop_truncations` and `overlapping_crops` even on a failed run.
Compare defect counts only when the two runs have the same number of
reads and all reads overlap the PDF workload. A chart truncation counts
as a defect even though the verifier returns a nonzero exit status.
Report other errors separately. If the PDFs finish first, repeat both
variants with the same longer PDF queue. A non-significant Fisher test
does not establish equivalence.

Compare five paired candidate/reference rates with
`scripts.gpu_compare.speed_verdict` (default H200, `gpu="4060"` for the
local check requiring a median ratio of at least 1.00), component points
with `quality_verdict` and
matched defect counts with `defect_verdict`. These checks alone do not
qualify a release.

Trials require 250 DPI, serial layout, table reread enabled, rectification
off and the stock limits for page pixels and timeouts. Both the API and
engine must use the pinned revision and the `PaddleOCR-VL-0.9B` alias.
Inspection includes the normalized settings and a profile digest. Keep
the host measurement files unchanged across the comparison.

For an isolated calibration run, `verify_autotune_live.py` accepts
`--objective balanced|latency|throughput` (default `balanced`).
A managed `up` with the throughput objective assigns a fresh internal
`SDM_RUNTIME_ID` to both containers. Start from a drained, stopped pair
so that current free memory does not already account for a layout process.
Container restart retains this identity. A second throughput `up` with a
running pair fails before replacement. Once stopped, a new throughput `up`
creates a new generation. This ID does not enter the hardware profile cache key.
If an automatic model restart would change engine limits within the same
generation, startup fails. Drain and stop the pair, then run a fresh
launcher `up` so layout and vLLM agree on the new limits.

### Qualifying a new device

Keep the shipped quick, balanced profile for mixed use. A fixed lane count
requires evidence for the specific device, image, model and container limits.
No fixed throughput configuration has passed all acceptance checks. For an
isolated, cold run on a compatible device with the pinned vLLM 0.33.0 image,
use a dedicated shell and leave manual lane and engine overrides unset.
The following examples use device 0.

```powershell
$env:OCR_AUTOTUNE = 'full'
$env:OCR_TUNING_OBJECTIVE = 'throughput'
$env:OCR_VL_LANES = ''
pwsh .\stack.ps1 up -GpuDevice 0 -Wait
(Invoke-RestMethod http://127.0.0.1:8020/health).autotune
```

```bash
OCR_AUTOTUNE=full OCR_TUNING_OBJECTIVE=throughput OCR_VL_LANES='' bash stack.sh up --gpu-device 0 --wait
curl -fsS http://127.0.0.1:8020/health | python3 -c 'import json,sys; print(json.load(sys.stdin)["autotune"])'
```

For one GPU, check `autotune.action` and `autotune.effective`. A fallback
means calibration did not succeed. In group mode the coordinator reports
`autotune.action="per_worker"`. Check each worker's startup logs for its
calibration and compare `gpu_workers_ready` with `gpu_workers_total` in
`/stats`. After startup the group can stay healthy at reduced capacity.
Repeat the qualification after changes to the GPU, model, image or resource
limits. Do not copy profiles across devices.

## Verification

```text
python -m pytest tests/test_stack_core.py tests/test_stack_verifiers.py tests/test_stack_launchers.py tests/test_gpu_launch.py tests/test_gpu_topology.py tests/test_storage_setup.py -q
python -m compileall ocr_server.py autotune_entrypoint.py ocrserver vllm calibration scripts
docker compose config --quiet
```

The shell tests use fake Docker responses and isolated temporary env files,
never local credentials or a GPU. They prove planning, parity, preflight,
redaction and failure handling. They do not prove image builds, NVIDIA access,
OCR quality, IAM provisioning against live storage or cold-start timing.

## Failure modes

| Symptom | Action |
|---|---|
| Docker unavailable or daemon unreachable | Install/start Docker; `version` identifies missing tools. Read-only config/verify/urls and dry runs work without a daemon. |
| Compose too old | Upgrade to the minimum shown by `version`; use Compose v2. |
| Missing Python | Install Python 3.11+ for planned commands. Recovery commands still work. |
| Missing or malformed `.env` | Create it from the template if absent. Expanded parse errors are withheld to avoid printing secrets. Recovery uses the template unless explicitly overridden. |
| Token preflight fails | Follow the named variable diagnostic; the outbound `UPSTREAM_CLIENT_TOKEN` must appear in neither inbound list, and MCP and API inbound credentials must be distinct. |
| Missing storage credentials | Run the explicit storage configurator against the selected file, then retry. |
| Health wait times out | Inspect `status` and logs for download/tuning progress or errors; increase the finite per-stage budget when justified. |
| Volume deletion refused | Use the normal stop to keep data, or explicitly confirm destructive removal as described above. |
| Configuration edits seem ignored | `restart` retains old environment. Recreate with `up`; check shell overrides and `config`. |
| Stack runs on the wrong GPU | Pass `--gpu-device` / `-GpuDevice` to `up`, or set `OCR_GPU_DEVICE`; `docker exec vllm-paddleocr nvidia-smi -L` must list one GPU. A new GPU model recalibrates. |
| `Archive-only mode needs OCR_STORAGE_ENABLED=true and OCR_STORAGE_BROWSER_ENABLED=true` | Run `python scripts/configure_storage.py` against the selected env file (archives must already exist), or start without the flag and with `OCR_ARCHIVE_ONLY` unset or false in `.env`. |
| OCR refused with `503 ocr_disabled_archive_only` | The stack is in [archive-only mode](#archive-only-mode); run `up` without the flag, after setting or overriding `OCR_ARCHIVE_ONLY=false` if `.env` fixes it to `true`. |

| Exit code | Meaning |
|---|---|
| 0 | Success |
| 1 | Missing prerequisite: Docker, daemon, Compose version, selected env file |
| 2 | CLI usage/configuration/preflight error |
| Other | Docker process failure propagated unchanged |

PowerShell native parameter-binding failures, such as a missing or duplicate
parameter value, can exit 1 before the script body. Bash reports those as 2.

## Invariants

`tests/test_stack_core.py` pins startup ordering and service selection,
including the CPU and archive-only plans.
`tests/test_stack_verifiers.py` pins credential and publication boundaries.
`tests/test_stack_launchers.py` pins both shells' argv parity, default redaction,
recovery and destructive confirmation. Keep these synchronized with the flag
table and both help outputs whenever changing the CLI.

## Extending it

Change both shells, the planner when service execution changes, this interface
reference and the relevant tests together. Keep service-specific settings in
`.env.example` and `compose.yml`. Keep recovery out of the planner so a broken
Python/configuration environment cannot prevent shutdown.

## Related documents

| Document | Covers |
|---|---|
| [Project README](../README.md) | Requirements, API, storage and general setup |
| [Environment template](../.env.example) | Token model, file precedence and settings sections |
| [Environment field guide](../guide/environment.html) | Searchable offline parameter reference |
| [MCP README](../ocr-mcp-server/README.md) | MCP installation, native operation and protocol checks |
| [Automation guide](../.github/AGENTS.md) | CI, dependency audit and release evidence |
