# requirements — CI tooling and image audit inventories

> **Read this when** installing CI dependencies, refreshing an image inventory, or resolving an audit finding.
> **Audience** — maintainers updating Python dependencies and release evidence.
> **Source of truth** — `requirements/api.txt` and MCP `pyproject.toml` for runtime dependencies; this directory for CI tooling and captured audit inventories.
> **Prerequisite** — read the [automation guide](../.github/AGENTS.md).

---

## Purpose and boundaries

**What it is:** lightweight CI tooling plus exact-version audit snapshots captured
from the installed API, MCP and derived vLLM images.

**What it is not:** a claim that existing Docker builds are fully locked or a
replacement for their manifests. Snapshots are not installed on Windows or fed
back into existing Dockerfiles as constraints. vLLM has its own Python version.

## Mental model

1. Change dependencies in their owning runtime manifest, rebuild and validate.
2. Capture installed distributions from that image without starting its server.
3. Commit the inventory and its provenance together; CI catches direct-pin/hash drift.
4. OSV queries the inventories and generates one CycloneDX SBOM per file.

## Map of the code

| Path | Role | Change it when |
|---|---|---|
| `api.txt` | API direct pins | API runtime dependencies change |
| `api-cpu.txt` | Linux x86-64 Python dependencies for `ocr-api-cpu` and `cpu-trial` in `Dockerfile.cpu` | Requalifying the isolated [CPU trial](../benchmarks/README.md#cpu-qualification-on-linux-x86-64) |
| `../ocr-mcp-server/pyproject.toml` | MCP runtime/build dependencies | MCP dependencies change |
| `test.txt` | Lightweight API/MCP test dependencies | Test imports or duplicated runtime pins change |
| `benchmark.txt` | Host-only dataset downloader | Benchmark dataset tooling changes |
| `dev.txt` | Ruff and uv versions | CI tooling changes |
| `ci.txt` | Test environment entrypoint | Lightweight test setup changes |
| `locks/*.txt` | Captured image package inventories | An image's installed dependencies change |
| `inventory.json` | Image IDs, Python versions, inventory hashes | A snapshot is regenerated |
| `security-constraints.txt` | Exact advisory-driven policy pins | A transitive security policy is introduced |
| `vllm-security.txt` | Pins repairing upstream runtime dependency conflicts | The derived model-server build changes |
| `audit-triage.json` | Expiring, image-specific non-applicability decisions | A primary-source review establishes an absent vulnerable operation |

## Interface reference

From the repository root:

```text
python -m pip install -r requirements/ci.txt
python -m scripts.verify_dependency_inventory
python scripts/security_constraints.py
python scripts/verify_dependencies.py --triage requirements/audit-triage.json --sbom dependency-audit/sbom --json-output dependency-audit/audit.json
```

The audit returns 0 clean, 1 vulnerable, 2 invalid/verifier error, or 3 network
unavailable. It installs nothing. Package names/versions are queried against OSV.

## Configuration

CI avoids the large Paddle/GPU dependency set: `requirements/test.txt`
contains the imports used by fake-inference tests. The API's separate Uvicorn
pin is intentionally excluded; the MCP package's Uvicorn satisfies this test
process. Docker images retain independent dependency environments.

`inventory.json` records the captured image identity and SHA-256 of each file.
The vLLM image name must match the default in `compose.yml`, and its recorded
`base_image` must match the digest-pinned `FROM` in `Dockerfile.vllm`.
Inventory hashes prevent silent file edits; they are not cryptographic signatures.

## Behaviour contracts

- Snapshots contain exact names/versions and no editable URLs or credential-bearing paths.
- API/MCP direct Linux pins must match their snapshots.
- Default upstream image drift requires a new vLLM snapshot.
- Multiple visible system distributions are normalized to the version returned by
  `importlib.metadata.version`, matching runtime metadata resolution.
- Snapshot provenance and required release SBOMs change together.

## Capabilities and limits

**You can:** audit installed Python packages without installing Linux wheels on
Windows, generate portable SBOMs and detect direct-pin drift.

**You cannot:** reproduce artifact bytes from these inventories, audit OS packages,
prove the absence of unknown vulnerabilities, or credit a snapshot for a different
image. Snapshots were refreshed from rebuilt security-candidate images; refresh
them again when building an accepted release candidate.

OSV files PaddlePaddle advisories under `paddlepaddle`, while the API image
installs `paddlepaddle-gpu` (from the PaddlePaddle CUDA index, bound by sha256 in
the `Dockerfile`); review `paddlepaddle` advisories for the same version by hand,
because the audit queries only the installed distribution name.

The default vLLM build removes unused Ubuntu repository/Launchpad helpers
(`python3-apt`, `python3-httplib2`, `python3-oauthlib`) and unused incompatible
OpenTelemetry exporters. Its NCCL pin matches the installed Torch requirement;
the build runs `pip check`. The upstream setuptools `<81` requirement is retained.

`--triage` is explicit: without it the audit returns every raw finding. A decision
matches only its named advisories, package/version, inventory SHA-256 and recorded
image identity, and expires on its stated UTC date. Changes or expiration fail
closed. Reports retain `raw_findings`, `raw_unique_cves` and `not_affected` with
reasons/sources; `unique_cves` counts actionable findings. New advisories always
remain actionable. Current rationale and expiring decisions live in
[`audit-triage.json`](audit-triage.json).

## Recipes

### Experimental CPU images

Build both targets from the repository root. These local tags keep the NVIDIA
images intact. Qualification on hardware without NVIDIA is pending.

```text
docker build -f Dockerfile.cpu --target ocr-api-cpu -t ocr-api:cpu .
docker build -f Dockerfile.cpu --target cpu-server -t ocr-cpu-vl:latest .
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL ocr-api:cpu python -m cpu.assets verify --target api
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL ocr-cpu-vl:latest python -c "from cpu_server import ROOT, server_assets, verify; verify(ROOT, server_assets())"
```

The API and storage bootstrap share the first image. Capture the CPU Python
inventory from that image. Its build verifies the pinned PaddlePaddle CPU wheel
and installs LibreOffice and fonts. Only the layout model and tokenizer belong
in its model directory. The native recognizer is confined to `cpu-trial`.

The private server uses llama.cpp built from a checksum-pinned archive with
OpenBLAS and the fast vision patch. The `cpu-control` target retains the
unmodified control for the benchmark recipes. The integrated `cpu-server`
uses the embedded chat template and an expanded projector. The build checks
the upstream hashes in [models.json](../cpu/models.json) before changing
the image pixel ceiling. Both build and startup check the resulting projector
against the digest in [cpu_server.py](../cpu_server.py). A new llama.cpp
revision, patch, model or projector needs a fresh qualification run.

### Image inventory and runtime checks

**Refresh an inventory:** build and verify the target image, record its image ID
with `docker image inspect <image> --format '{{.Id}}'`, then obtain distributions
using a temporary container with `--rm --pull=never --network=none --read-only
--cap-drop=ALL --entrypoint python` (use `python3` for API/vLLM). The Python probe is:

```python
import importlib.metadata as metadata
import re
names = {re.sub(r"[-_.]+", "-", d.metadata["Name"]).lower() for d in metadata.distributions()}
for name in sorted(names):
    print(f"{name}=={metadata.version(name)}")
```

Replace that target's `locks/<target>-py<minor>-linux.txt`, retain provenance
comments and update its image, image ID, Python version and file SHA-256 in
`inventory.json`. Change release SBOM requirements if the filename changes.
Run the read-only checks and OSV audit. Do not hand-edit installed versions to
make an advisory disappear. A security-policy change requires a real rebuild.
An image with a triage decision also requires a fresh applicability review and
updated image identity; copying a prior decision is not acceptance.

**Check the PaddleX internals after a PaddleOCR or PaddleX change:** two modules
rely on PaddleX internals (`ocrserver/page_geometry.py`, `ocrserver/layout_filter.py`)
and their tests skip without `paddlex`, in CI too. After rebuilding `ocr-api`,
run them inside the image (Git Bash: prefix `MSYS_NO_PATHCONV=1`):

```bash
docker run --rm -v ocr-paddlex-cache:/home/appuser/.paddlex:ro   -v "$PWD/ocrserver:/app/ocrserver:ro" -v "$PWD/tests:/app/tests:ro"   -v "$PWD/pyproject.toml:/app/pyproject.toml:ro" -w /app --entrypoint sh ocr-api:latest   -c "pip install -q --target /tmp/pt pytest pytest-asyncio && PYTHONPATH=/tmp/pt:/app       python -m pytest -q tests/test_page_geometry.py tests/test_layout_filter_paddlex.py"
```

Every test must pass, none may be skipped: a failure means PaddleX moved a crop,
rectification or overlap-filter detail SDM replays.

**Apply a security policy:** add an exact version with advisory context to
`security-constraints.txt`, update the owning build dependencies, rebuild and
capture again. The generic `security_constraints.py --write` can prepare a pin
file, but cannot establish an image snapshot; hash drift deliberately refuses it.

## Verification

```text
python -m pytest tests/test_dependency_inventory.py tests/test_verify_dependencies.py tests/test_security_constraints.py -q
```

These checks fake OSV responses and verify parser/error behavior and provenance.
Run the actual network audit separately; local parser tests do not prove it is clean.

## Failure modes

| Symptom | Next check |
|---|---|
| Direct-pin mismatch | Rebuild using the current runtime manifest and recapture |
| Hash mismatch | Regenerate the snapshot and provenance from the actual image |
| Vulnerabilities found | Update affected dependencies/image; rebuild and retest |
| OSV unavailable | Retry deliberately; do not classify the audit as clean |
| New snapshot lacks a release SBOM | Update release workflow required evidence with the inventory |

The optional [vLLM 0.33.0 recipe](../Dockerfile.vllm-033) is an isolated
Linux AMD64 experiment. [Pinned inputs](../benchmarks/gpu/vllm-033.json)
identify the upstream index and platform manifest. The experiment replaces
only the NCCL compatibility pin in its temporary copy of the requirements.
Torch 2.14.0+cu130 requires NCCL 2.30.7. Production 0.32 keeps 2.29.7.
Keep the other security fixes and run `pip check` in the built image. Recapture inventories,
review audit findings and complete GPU qualification before any promotion.

The [vLLM 0.36.0 recipe](../Dockerfile.vllm-036) follows the same rules with its
own [pinned inputs](../benchmarks/gpu/vllm-036.json). Torch 2.14.0+cu132 also
requires NCCL 2.30.7. The recipe removes LMCache and the CUDA 12 NIXL
metapackage, which SDM does not use. The image rejects the shipped WSL runner
setting, so use it only for isolated trials.

## Invariants

`tests/test_dependency_inventory.py` checks direct pins, upstream image and hashes.
`tests/test_verify_dependencies.py` checks audit/SBOM and distinct failure states.
`tests/test_ci_workflow.py` requires one SBOM per committed inventory.

## Extending it

A new image target requires an inventory, provenance entry, direct-pin ownership,
verifier/tests and release evidence requirement. Review whether the new target
needs a separate CI environment rather than merging incompatible service pins.

## Related documents

| Document | Covers |
|---|---|
| [Automation](../.github/AGENTS.md) | Workflows and token permissions |
| [Release checklist](../.github/RELEASE_CHECKLIST.md) | Candidate identity and acceptance |
| [MCP package](../ocr-mcp-server/README.md) | Standalone MCP installation |
