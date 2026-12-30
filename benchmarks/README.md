# benchmarks — Reproducible OCR quality and performance evaluation workspace

> **Read this when** preparing OmniDocBench or Real5 splits, running a resumable OCR benchmark via `benchmark.py`, generating official evaluator configs, or inspecting benchmark manifests.
> **Audience** — agents and operators evaluating OCR accuracy, latency, and GPU utilization.
> **Source of truth** — [`../benchmark.py`](../benchmark.py) for the CLI harness and resume contract; `manifests/datasets.json` for pinned dataset/evaluator revisions; [`rag_eval/README.md`](rag_eval/README.md) for offline RAG qualification.
> **Prerequisite** — read the [application guide](../README.md) and [launcher reference](../scripts/README.md).

---

## Purpose and boundaries

**What it is:** the reproducible benchmark workspace for Smart Document Manager.
It holds versioned dataset/split manifests (`manifests/`), the offline RAG
qualification package (`rag_eval/`), and the gitignored runtime directories for
downloaded datasets, vendored evaluators, and benchmark outputs.

**What it is not:** a CI unit test or an automatic parameter tuner. Downloaded
datasets (`datasets/`), repository caches (`cache/`), vendored evaluators
(`evaluators/`), and generated run artifacts (`results/`) are intentionally
gitignored and restored from the immutable revisions recorded in
[`manifests/datasets.json`](manifests/datasets.json).

## Mental model

1. **Tuning and holdout splits are strictly separated.** `omnidocbench_split.json`
   partitions the 1,651 OmniDocBench pages into a stratified 160-page `tuning`
   split and a 1,491-page `holdout` split. Never use `holdout` or `full` to
   select tuning parameters.
2. **Completion is atomic and hash-verified.** Each sample record in
   `requests.jsonl` sets `completed: true` only after both the raw JSON response
   (`responses/<stem>.json`) and extracted Markdown (`predictions/<stem>.md`)
   are written atomically and their SHA-256 hashes are recorded.
3. **Resume validates parameters and artifacts.** Resuming checks that split,
   annotation SHA-256, concurrency, input format, and PDF DPI match `run.json`,
   and verifies both artifact hashes before skipping a completed sample.
4. **Empty Markdown is valid.** Collection, resume and summaries reject HTTP
   200 responses with page failures, missing or truncated pages, truncated
   or unverified generation, invalid or incomplete spotting coordinates, or
   malformed warnings. A low layout confidence warning alone is informational.

## Map of the code

| Path | Role | Change it when |
|---|---|---|
| [`../benchmark.py`](../benchmark.py) | CLI harness (`verify`, `prepare`, `prepare-real5`, `run`, `summarize`, `eval-config`) | Benchmark execution, resume rules, or telemetry collection change |
| `manifests/datasets.json` | Pinned Hugging Face dataset revisions, SHA-256 hashes, and evaluator image digests | Dataset or evaluator pins are updated |
| `manifests/omnidocbench_split.json` | Deterministic 160-tuning / 1,491-holdout stratified split | Split seed or tuning size changes |
| `manifests/real5_subset.json` | Deterministic 50-image (10 base pages × 5 conditions) Real5 robustness subset | Real5 subset selection changes |
| `manifests/omnidocbench_cdm_container.yaml` | Containerized evaluator template including the CDM formula metric | Official evaluator config format changes |
| [`rag_eval/`](rag_eval/README.md) | Offline RAG chunking qualification validator and evaluator | RAG study manifest, retrieval metrics, or qualification gates change |
| [`../tests/test_benchmark.py`](../tests/test_benchmark.py) | Offline unit tests for split stratification, atomic persistence, resume, and summaries | `benchmark.py` logic changes |

## Interface reference

Run `benchmark.py` from the repository root:

| Subcommand | Purpose | Key flags |
|---|---|---|
| `verify` | Verify dataset presence and annotation SHA-256 | `--dataset-root` |
| `prepare` | Generate deterministic stratified `tuning`/`holdout` split | `--dataset-root`, `--output`, `--tuning-size`, `--seed`, `--source-revision` |
| `prepare-real5` | Download deterministic 5-condition Real5 subset (`huggingface-hub` required) | `--base-dataset-root`, `--output-root`, `--split-output`, `--base-count` |
| `run` | Execute or resume a benchmark run against `/parse` | `--split`, `--output-dir`, `--url`, `--token`, `--concurrency`, `--input-format`, `--dpi`, `--resume` / `--no-resume` |
| `summarize` | Aggregate latency, throughput, token, and GPU metrics from a run directory | `--run-dir` |
| `eval-config` | Write an OmniDocBench evaluator YAML config for a run's predictions | `--ground-truth`, `--predictions`, `--output`, `--cdm` / `--no-cdm`, `--subset-ground-truth` |

## Configuration

Host-only dataset preparation (`prepare-real5`) uses the pinned downloader in
[`../requirements/benchmark.txt`](../requirements/benchmark.txt). Benchmark
execution (`run`) uses standard library + `httpx` and `Pillow` from the test or
API environment.

| Parameter / Env | Default | Effect |
|---|---|---|
| `UPSTREAM_CLIENT_TOKEN` / `--token` | empty | Bearer token sent to `/parse` when API authentication is enabled |
| `--url` | `http://127.0.0.1:8020` | Target Smart Document Manager API base URL |
| `--vllm-metrics-url` | `http://127.0.0.1:8081/metrics` | Optional vLLM Prometheus endpoint sampled before and after the run |
| `--split` | `tuning` | `tuning` (160), `holdout` (1,491), or `full` (1,651) |
| `--input-format` | `image` | Send raw page images (`image`) or single-page wrapped PDFs (`pdf` with `--dpi` and `--source-dpi`) |
| `--limit` | `0` | Maximum samples to process (`0` means all samples in the selected split) |

## Behaviour contracts

The CPU trial protocol in `benchmarks/cpu/protocol.py` checks saved
`output=both` responses against the original PDF page count. A successful
HTTP status, contiguous ordered pages with Markdown and block lists,
and absence of failure or truncation warnings establish structural coverage.
Generation termination, rereads and quality have separate checks. Never
infer attempted pages or successful recognition from coverage alone.

- `verify` and `run` check that `OmniDocBench.json` matches the `annotation_sha256`
  in `omnidocbench_split.json` before sending any request.
- Cancellation or an output write failure stops pending requests and the
  background `nvidia-smi` GPU monitor cleanly; unfinished samples are retried on
  the next `--resume` run.
- `--concurrency`, `--timeout`, `--gpu-sample-interval`, `--dpi`, and
  `--source-dpi` must be positive; `--warmup` and `--limit` may be zero.
- Older run records without a `completed` key are accepted on resume only when
  `status == 200`, the stored response passes the current completeness checks,
  no error is present, and both `predictions/<stem>.md` and
  `responses/<stem>.json` exist and match.

- Select host GPUs with `run --gpu-devices 0,2`. This selects **telemetry**
  only. Sampling follows UUIDs across changes in enumeration order. The
  default comes from the process environment, first `OCR_GPU_DEVICES`, then
  `OCR_GPU_DEVICE`, falling back to host GPU 0. A missing sample has no
  measured peak. Each device has its own series in the segment.
  Sampling ends before the final metrics request. Each segment records
  completed polls, valid points and missing polls per GPU. Only a closed
  timing journal with complete, nonempty series passes `gpu_samples_complete`.
  Earlier manifests without poll counts cannot prove telemetry coverage.
- For groups, pass indices in launcher order or set `OCR_GPU_DEVICES`.
  Multiple indices use the authenticated coordinator endpoint
  `/stats?gpu_engines=true` exclusively. Enable API authentication and supply
  the API token as for parsing. The host checks a digest of the ordered UUIDs.
  Per-device deltas appear in `segments[].engine_deltas`. A reset or missing
  counter on any slot excludes that counter from the aggregate. Compare the
  group using one wall clock across all requests. The single-engine URL is
  ignored for these runs.
- A version 2 timing journal records every attempt and the exact selected IDs.
  Interrupted, legacy or inconsistent records retain their quality evidence
  with `timing_complete=false` and null throughput. Resume does not repair
  missing time. Use `--no-resume` with a fresh directory for official runs.
- Count each valid page once per document occurrence. Count an entire
  document only when every expected page arrives in order without error.
  Combine sequential tuning and native PDF runs as 60 times valid pages
  divided by total wall seconds. Reject candidates with new missing pages
  or failures, regardless of speed. Report short-element p95 separately.
- For a frozen single-GPU trial use `run --campaign DIR --variant NAME
  --device N --env-file PATH`. The client checks the selected container
  and GPU before the first POST and after timing. It uses the two published
  ports of that trial. API credentials are excluded from model metrics.
  Missing or reset counter pairs cannot supply a valid token rate.
  The trial verifies the model alias and revision, table reread, rectification,
  serial page processing, pixel and timeout limits and default DPI before launch
  and again on inspection. Its identity includes a digest of the reported
  tuning profile and its effective settings.
- [Trial commands](../scripts/README.md#isolated-gpu-trials) use the
  [overlay](gpu/compose.trial.yml). The candidate images for vLLM
  [0.33.0](gpu/vllm-033.json) and [0.36.0](gpu/vllm-036.json) are experimental.
  Compare each one to the pinned engine at the same concurrency, API image, GPU
  and model revision before changing any defaults. The 0.36.0 image rejects the
  shipped WSL runner setting, so keep it out of deployment.

## Capabilities and limits

**You can:** verify dataset integrity offline, generate deterministic splits,
run and resume concurrent image or PDF benchmarks, sample GPU memory/utilization
and vLLM Prometheus counters, and generate official OmniDocBench evaluator configs.

**You cannot:** run `benchmark.py run` without a live, healthy stack and local
dataset files, resume a run directory with different `--split`, `--concurrency`,
`--input-format` or `--dpi` settings, or use `holdout` results to tune runtime
parameters without invalidating the holdout evaluation.

## Recipes

### CPU qualification on Linux x86-64

Run from the repository root. The tested llama.cpp build targets x86-64
with SSE4.2, F16C, FMA, BMI2, AVX and AVX2. Check these CPU features
inside the Linux environment before running the server.
These two **experimental** images download
several GB of pinned weights at build time. They leave the application stack
and its GPU caches alone. The server requires no published ports. Use a fresh
network and fresh container name, then remove just those test resources.

```bash
docker build -f Dockerfile.cpu --target cpu-trial -t sdm-cpu-trial .
docker build -f Dockerfile.cpu --target cpu-control -t sdm-cpu-server .
docker network create --internal sdm-cpu-test
docker run -d --name sdm-cpu-model --network sdm-cpu-test --network-alias ocr-cpu-vl \
  --read-only --tmpfs /tmp:mode=1777,size=512m --cap-drop ALL \
  --security-opt no-new-privileges --cpus 4 --memory 8g sdm-cpu-server
docker exec sdm-cpu-model curl -fsS http://127.0.0.1:8080/health
docker exec sdm-cpu-model curl -fsS http://127.0.0.1:8080/v1/models
```

Wait for health and confirm the alias `PaddleOCR-VL-0.9B`. Mount only the
trial module and tests because the normal build excludes them. For the native
run stop the server first if measuring aggregate memory, then start it again
and check readiness before the remote run.

```bash
trial=(docker run --rm --read-only --tmpfs /tmp:mode=1777,size=2g --shm-size 512m
  --cap-drop ALL --security-opt no-new-privileges
  -e OMP_NUM_THREADS=2 -e OPENBLAS_NUM_THREADS=2 -e MKL_NUM_THREADS=2
  -v "$PWD/benchmarks/cpu:/app/benchmarks/cpu:ro" -v "$PWD/tests:/app/tests:ro")
"${trial[@]}" --network none --cpus 8 --memory 16g sdm-cpu-trial \
  python -m benchmarks.cpu.trial --engine native
"${trial[@]}" --network sdm-cpu-test --cpus 4 --memory 8g sdm-cpu-trial \
  python -m benchmarks.cpu.trial --engine llama --url http://ocr-cpu-vl:8080/v1
docker stop sdm-cpu-model
docker rm sdm-cpu-model
docker network rm sdm-cpu-test
```

The default input is the calibration table. Use `--input` for a single-frame
image or a single-page PDF. Use `--task` for isolated element prompts. The first
JSONL record is cold. Warm replicas carry crop hashes, per-generation
termination, timing, RSS and cumulative cgroup counters. Capture stderr
separately. Check `table_matches` on the calibration table, compare two
engines with `pair_matches`, and reject truncated or unobserved generations.
The trial container's peak excludes the separate server. Measure their
simultaneous consumption externally for any resource comparison.

For an isolated native thread trial, add `--cpu-threads 8` to the Python
command and keep the container quota at 8 CPUs. This sets Paddle, OpenMP,
MKL and OpenBLAS before model loading. It also sets the local MKL thread
limit inside the native generation worker and restores the prior setting
on exit. The pinned CPU wheel supplies the Linux MKL library. A missing
library or an ineffective override fails the trial. Each JSONL row includes
the requested count, library environment, and `mkl_calls` with the limits
seen before and during each generation. These limits are distinct from
actual CPU utilization. Without the flag Paddle keeps its two-thread
default for this trial and library settings are inherited. The flag never
changes the remote server.

For the native CPU experiment, `--cpu-threads 8 --decode-threads 2` keeps
the initial image and prompt processing at eight threads and switches
MKL and OpenMP to two threads after the first output projection. Both
limits are restored on exit, including errors. Use a positive decoder
count no larger than the explicit CPU count. The trial records the
number of subsequent decoder steps and the elapsed time from the first
projection until generation returns. A missing projection fails the run.
This option is experimental. Compare repeated runs with the same CPU
quota, input, and runtime environment, including `KMP_BLOCKTIME`.

To locate a timeout in a single native element request, wrap `run_case`
in `benchmarks.cpu.timing.observe_generation(model)`, where `model` is
`pipeline.paddlex_pipeline._pipeline.vl_rec_model.infer`. The context
manager yields a snapshot function that a watchdog thread can call
before terminating the isolated trial. Save the snapshot at the deadline.
It includes time spent in the current layer and no document content.
The first step ends at the first output projection, before token selection.
`decode_steps` counts subsequent projections. Attention, MLP and output
projection timings cover only those later steps and work in progress.
Use one context per crop and keep these instrumented runs separate from
acceptance timings. A snapshot cannot establish a successful generation.

For the native CPU experiment only, add `--split-attention` to test the
two key/value groups separately. The alternative runs on single-query
FP32 decode calls with a batch size of one and the pinned model's
16 query heads, two key/value heads and head dimension of 128. It uses
the original method for prefill. Each layer checks both outputs against
the original method on its first decode call per trial. Unexpected shapes,
nonzero dropout, or divergence beyond `rtol=1e-4`, `atol=1e-5` fail the
experiment. The method is restored when the trial exits. Inspect
`split_attention.calls` and `verified_layers` in the output. For a single
element with 18 layers and at least one decode step, expect all 18 layers
verified and 18 calls per step. A one-token truncation test uses prefill
alone. Small numerical differences can change the generated text, so
repeat the quality checks before drawing conclusions about throughput.

For paired development crops, pass an `evaluate_element` callback to
`run_case` and use `benchmarks.cpu.quality.score_element` for both
recognizers. The callback receives cleaned text after inference. Keep
only metrics in the evidence. Check completion and nonempty output
before counting a case. For spotting, pass the original image size, the sent
PNG dimensions and any `spotting_padding` to `score_spotting` so both legacy
pixels and LOC envelopes are scored on the original. For table recognition,
provide an OTSL-to-HTML converter and a pinned TEDS evaluator.
Keep per-crop error counts and reference lengths, and distinguish mean
per-crop CER from aggregate CER. The chart diagnostic checks numeric
equality by label and column. Unverified annotations and incomplete
cohorts cannot establish release quality.

The compact CPU candidate applies a frequency penalty of 0.04 only on the
initial recognition of portrait tables larger than two megapixels with
at least three separate full-width rules. Small landscape tables can get an
8% white margin within the first-pass budget. Neither adjustment applies to
isolated table requests or rereads. Check both row structure and values even
when the recognizer finishes normally. A penalty can also suppress genuine
repeated values.

#### Review the 44 CPU development references offline

Use the frozen protocol and the original local corpus with its `split.json`.
Keep the review directory private, outside the corpus and on the same drive.
The page embeds the original annotations and links to the inputs. No model
predictions or network access are needed.

1. Run `python -m scripts.review_cpu_references prepare --protocol protocollo.json --corpus corpus-1.8 --output review`.
   Open `review/index.html` in a recent browser. Use **Riprendi da CSV** to
   reload a saved review. Preparing again preserves the CSV.
2. Compare each input and reference, sign with your name and date, and choose
   **Approvato**, **Corretto** or **Incerto**. Check totals and item prices on
   CORD 032. Keep the 32 estimated points of chart 00795994017065 marked separately.
   For an error, put a uniquely named corrected JSON copy in
   `review/corrections/`, preserving the source and fields. Select it and
   click **Conferma correzione** to bind its SHA-256 to the decision.
   Use **Scarica giudizi.csv** and save the download as `review/giudizi.csv`
   before closing. Changes stay in memory until downloaded.
3. Run `python -m scripts.review_cpu_references validate --protocol protocollo.json --corpus corpus-1.8 --output review`.
   See `review/esito.json` for unresolved IDs. Append `#<id>` to the page
   URL to reopen a card. Only 44 valid approvals or corrections yield exit
   code 0 and `review/manifest.json`. A changed correction needs fresh review.
   Recheck with `validated_manifest(protocol, corpus, output)` using Path objects
   before scoring both engines against the same manifest. Original paths are
   relative to the corpus and correction paths are relative to the review.
   Review completion alone does not qualify an engine.

For paired table diagnostics, use
`benchmarks.cpu.document_quality.compare_cells(baseline, candidate, expected_numbers)`
on the extracted rows of cell strings, before discarding both readings.
Check the source crop, generation status and cell spans first. Different row
widths suppress the positional comparison. The report lists zero-based
positions and edit counts after Unicode, case and whitespace normalization.
It distinguishes changes in digit sequences from changes in numeric strings,
including signs and separators. Both require review. Numeric matches count
exact occurrences up to their reference multiplicity. A matching amount
alone does not establish its association with a label or its decimal scale.

For document images matching a text fixture in `calibration/manifest.json`,
`calibration_cer` reports normalized character error rate against the
verified ground truth. Other inputs have no text calibration score.
Evaluate generation status, elapsed time and quality separately.

For resize diagnostics run `python -m benchmarks.cpu.projector` in the
remote client container against a fresh server started with
`-e LLAMA_ARG_LOG_VERBOSITY=5`. Use only the synthetic inputs in this mode.
Pipe `docker logs sdm-cpu-model 2>&1` into
`python -m benchmarks.cpu.projector --read-log` to check observed grids.
Missing or duplicate observations invalidate the test. The one-token
requests cap generation and do not measure quality. The pinned projector
has a 1,003,520-pixel ceiling. A larger upload can yield the same visual
grid, so this diagnostic is required before considering any scale-based
reread strategy. The trial does not enable CPU OCR in the deployed stack.

#### Separate 2,560-token projector experiment

The optional trial below creates a **modified copy** of the
[Apache-2.0 PaddleOCR-VL-1.8 GGUF projector](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.8-GGUF)
in the server's temporary filesystem. Only the uint32 metadata entry
`clip.vision.image_max_pixels` changes, from 1,003,520 to 2,007,040.
The source revision and hashes are pinned in `cpu/models.json`. The output
hash is pinned in `benchmarks/cpu/expanded.py`. The original files stay
read-only. Keep the two configurations and their results separate.

Use the trial array above and a fresh internal network. Start the server,
wait for health, and check the same model alias before starting the client.

```bash
docker network create --internal sdm-expanded-test
docker run -d --name sdm-expanded-model --network sdm-expanded-test \
  --network-alias ocr-cpu-vl --read-only --tmpfs /tmp:mode=1777,size=2g \
  --cap-drop ALL --security-opt no-new-privileges --cpus 4 --memory 8g \
  -v "$PWD/benchmarks/cpu:/app/benchmarks/cpu:ro" sdm-cpu-server \
  python -m benchmarks.cpu.expanded
docker exec sdm-expanded-model curl -fsS http://127.0.0.1:8080/health
docker exec sdm-expanded-model curl -fsS http://127.0.0.1:8080/v1/models
"${trial[@]}" --network sdm-expanded-test --cpus 4 --memory 8g sdm-cpu-trial \
  python -m benchmarks.cpu.trial --engine llama --expanded-projector \
  --url http://ocr-cpu-vl:8080/v1
docker stop sdm-expanded-model
docker rm sdm-expanded-model
docker network rm sdm-expanded-test
```

Use `--expanded-projector` only with this server. It enables special token
output to preserve location markers. The client removes one trailing
`</s>` only on a confirmed stop and resizes each crop before PNG encoding
according to the recorded pixel budget. `sent_grids` describes the client's
target dimensions. Confirm the effective grids separately on the server
with synthetic inputs before drawing conclusions about rereads.

For a separate document trial, add `--compact-first-pass` to the client
with `--expanded-projector`. This limits each initial region to 640 visual
tokens (501,760 pixels) before PNG encoding. It can reduce detail on large
regions. The default experiment still allows 1,280. The input page, layout,
block coordinates, reread and form-check budgets, and generation limit are
unchanged. This option is unavailable for individual element tasks. Keep
`compact_first_pass` results separate and compare `sent_grids`, completion
reasons, reread decisions and recognition quality on the same inputs.

Independently, `--pad-text-strips` tests vertical white margins on initial
OCR regions at least 12 times as wide as they are tall. It centers the
original pixels in a canvas with height rounded up to one sixth of the
width. The canvas must fit within 112,896 pixels before resizing, or
501,760 when combined with `--compact-first-pass`. A `length` finish with
2,048 identical trailing characters sets `repeated_suffix` in the diagnostic
record. This flag never changes the recognized text. The
trial logs its BGR `padded_shape` in `sent_grids` only when applied. This
option also requires an expanded document trial. Both flags default to
off. Neither changes the stored crop hash or page geometry. Check that
the padded strip still contains the expected text and that all subsequent
groups complete before counting the page.

#### Time the enlarged calibration table

For a serial diagnostic, start a fresh expanded server as above with
`--cpus 6 -e OCR_CPU_VL_THREADS=6` and append `--profile` to
`python -m benchmarks.cpu.expanded`. It filters verbose server output
to numeric grids, stage timings and backend settings. Use synthetic
inputs only. After checking readiness and the alias, run the client once.

```bash
"${trial[@]}" --network sdm-expanded-test --cpus 2 --memory 8g sdm-cpu-trial \
  python -m benchmarks.cpu.reread
docker logs sdm-expanded-model
docker stop sdm-expanded-model
docker rm sdm-expanded-model
docker network rm sdm-expanded-test
```

The client uses the original calibration table for warmup, then enlarges
it threefold in memory. Each page has its own existing page timeout.
Registration times in `dispatch` precede PNG encoding and HTTP submission.
Exit 124 means the client reached its deadline. The server may continue
processing until stopped. Keep any later server measurements separate.

Check the client exit code and both JSONL records. A successful stress
case requires the same crop and prompt, a completed reread decision,
normal generation termination and all expected cells. Independently
confirm server grids of 29 × 6 for warmup, 72 × 13 for the enlarged
page and 118 × 21 for its reread. Estimate image processing time from the
timestamp of the grid to the first `decoding image batch` message. The
batched path can omit the individual slice timing. Sum the subsequent
`image decoded` durations separately from text generation. The server's
prompt evaluation time already includes image work.
This one synthetic page cannot qualify a CPU engine on its own.

#### Isolate visual attention on AVX2

The optional `cpu-vision-server` target builds a modified llama.cpp from
the same archive as `cpu-server`. The [patch](../cpu-vision/vision.patch)
requires the two pinned source hashes and OpenBLAS pthread 0.3.21+ds-4.
It preserves the original CPU implementation for other tensor shapes.
The [specialized path](../cpu-vision/vision72.inc) reuses the packed
keys and values across query blocks for unmasked, 16-head attention
with 72 channels per head. The 64-key softmax order stays unchanged.
Weights and the pixel budgets remain those of the expanded experiment.

Build the variants separately. The first compilation can take several
minutes. Keep the image IDs and the printed server binary hashes.

```bash
for mode in reference checked fast; do
  docker build -f Dockerfile.cpu --target cpu-vision-server \
    --build-arg CPU_VISION_TRIAL="$mode" -t "sdm-vision:$mode" .
done
```

| Variant | Evidence |
|---|---|
| `reference` | OpenBLAS with original attention and per-operation vision timings |
| `checked` | Specialized attention, timings and a bitwise comparison of the first, middle and last row of each worker range against the original implementation |
| `fast` | Specialized attention without graph callbacks or comparison work |

Use the expanded server recipe with `sdm-vision:$mode` and `--profile`.
Start a fresh server for each run. On the test host both containers used
`--cpus 8 --cpuset-cpus 0,2,4,6,8,10,12,14 --memory 8g`, sharing the
same eight logical CPUs. Choose the IDs for one thread per physical core
on the actual host. Set `-e OCR_CPU_VL_THREADS=8 -e OPENBLAS_NUM_THREADS=8`
on the server. Its OpenMP spin count is 3000 with passive waiting and an
OpenBLAS thread timeout of 1. Run the client with the same CPU set and
`python -m benchmarks.cpu.reread --cpu-threads 8`. Record the exit status.
Both passes must stop normally and the resulting table must match.

Before removing each diagnostic server, pipe its filtered logs to
`python -m benchmarks.cpu.projector --read-reference` or
`python -m benchmarks.cpu.projector --read-checked` respectively.
For each grid the reader expects 27 attention operations and 165 matrix
multiplications. Durations are in microseconds. The difference between
wall time and the sum of operation times includes scheduling overhead.
Compare the grids with the three expected values above. Validate the
deadline separately on `fast`. Only the client can establish whether the
page finished on time. Repeat qualification for any modified engine
before integrating it with the API.

**Verify the dataset and prepare the split:**

```powershell
python benchmark.py verify --dataset-root benchmarks/datasets/omnidocbench
python benchmark.py prepare --dataset-root benchmarks/datasets/omnidocbench
```

**Run a resumable tuning evaluation and summarize results:**

```powershell
python benchmark.py run --split tuning --output-dir benchmarks/results/baseline-tuning
python benchmark.py summarize --run-dir benchmarks/results/baseline-tuning
```

**Generate an OmniDocBench evaluator configuration:**

```powershell
python benchmark.py eval-config --predictions benchmarks/results/baseline-tuning/predictions --output benchmarks/results/baseline-tuning/eval.yaml
```

## Verification

Run the offline benchmark harness unit suite from the repository root:

```powershell
python -m pytest tests/test_benchmark.py tests/test_rag_qualification.py -q
```

These offline tests verify split determinism, atomic artifact writes, hash
verification, resume rejection on mismatched parameters, and summary statistics
without a live server or dataset download.

## Failure modes

| Symptom | Next check |
|---|---|
| `dataset annotation hash does not match split manifest` | Check `datasets/omnidocbench/OmniDocBench.json` against `manifests/datasets.json` revision `aa1ee96d...` |
| Resume refuses with mismatched comparable settings | Use the original `--split`, `--concurrency`, `--input-format`, and `--dpi`, or choose a new `--output-dir` |
| Samples re-run unexpectedly on resume | Inspect `requests.jsonl` for page-level OCR errors or modified/missing files under `predictions/` and `responses/` |
| `prepare-real5` fails importing `huggingface_hub` | Install `python -m pip install -r requirements/benchmark.txt` |

## Invariants

- Dataset and evaluator revisions remain pinned in `manifests/datasets.json`.
- `tuning` and `holdout` splits remain disjoint and deterministic for seed
  `personal-smart-ocr-v1`: enforced by `tests/test_benchmark.py`.
- No downloaded dataset images, vendored evaluator repositories, or result
  directories are committed to Git (`.gitignore` excludes `benchmarks/datasets/`,
  `benchmarks/cache/`, `benchmarks/evaluators/`, `benchmarks/results/`).

## Extending it

When adding a benchmark metric or CLI option, update `benchmark.py`, add offline
regression coverage in `tests/test_benchmark.py`, and keep `run.json` schema
compatibility for resumed runs. If a dataset revision changes, update both
`benchmark.py` constants and `manifests/datasets.json` in the same commit.

## Related documents

- [Offline RAG qualification harness](rag_eval/README.md)
- [Application reference](../README.md)
- [Launcher reference](../scripts/README.md)
- [Requirements and benchmark pins](../requirements/README.md)
