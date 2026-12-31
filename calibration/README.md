# calibration — Deterministic OCR fixtures and ground truth for startup autotuning

> **Read this when** inspecting or modifying startup calibration fixtures, `calibration/ground_truth.json`, `calibration/manifest.json`, or `calibration/generate.py`.
> **Audience** — an AI agent working in this repository, and any human reading over its shoulder.
> **Source of truth** — `calibration/manifest.json` for fixture SHA-256 hashes and provenance; `calibration/ground_truth.json` for expected text; `calibration/generate.py` for text normalization and synthetic rendering; [`../autotune_entrypoint.py`](../autotune_entrypoint.py) and [`../ocrserver/autotune/`](../ocrserver/README.md) for how calibration candidates are scored.
> **Prerequisite** — read [`../ocrserver/README.md`](../ocrserver/README.md) and [`../vllm/README.md`](../vllm/README.md).

---

## Purpose and boundaries

**What it is:** the self-contained, offline calibration corpus bundled into the
`ocr-api` image (`/app/calibration`). During container startup,
[`../autotune_entrypoint.py`](../autotune_entrypoint.py) runs candidate
concurrency configurations against these fixtures and compares the recognized
text to `ground_truth.json` (Character Error Rate, latency, and vLLM KV-cache
gates, with preemption recorded diagnostically) before starting Uvicorn.

**What it is not:** a general benchmark dataset (see [`../benchmarks/README.md`](../benchmarks/README.md)
for OmniDocBench and Real5). It requires no network access or external fonts at
runtime.

## Mental model

1. **Bundled font and deterministic fixtures.** Synthetic pages (`plain_text.png`,
   `dense_page.png`, `simple_table.png`, `formula.png`, `multipage.pdf`,
   `field_report.pdf`, `operations_bulletin.pdf`) are
   drawn with the bundled DejaVu Sans 2.37 font (`fonts/DejaVuSans.ttf`), and
   `form943.pdf` is a 3-page real-world government form with ground truth in
   `form943.txt`.
2. **Normalized Character Error Rate (CER).** `generate.normalize_text()`
   applies NFKC normalization, strips LaTeX commands (`\[a-zA-Z]+`) and HTML
   tags (`<[^>]+>`), decodes complete HTML character references once,
   casefolds alphanumeric characters and collapses whitespace
   before `ocrserver.autotune.gates.cer()` computes edit distance clamped to
   `[0.0, 1.0]`.
3. **Manifest SHA-256 hashes guard fixture integrity.** `manifest.json` records
   the exact SHA-256 of every calibration file and font asset. Changing any
   fixture byte invalidates `manifest.json` and alters autotune measurements.

## Map of the code

| Path | Role | Change it when |
|---|---|---|
| `generate.py` | `normalize_text()`, synthetic PNG/PDF generators, and `generate_calibration_set()` | Text normalization rules or synthetic calibration fixtures change |
| `ground_truth.json` | Ordered records with `name`, `kind`, `path`, `ground_truth` and optional boolean `gpu_only` for PDF fixtures | Calibration items or expected ground-truth strings change |
| `manifest.json` | SHA-256 hashes and provenance for `ground_truth.json`, all PNG/PDF/TXT fixtures, and `fonts/DejaVuSans.ttf` | Any file in `calibration/` is regenerated or updated |
| `plain_text.png`, `dense_page.png`, `simple_table.png`, `formula.png` | Single-page synthetic image fixtures covering prose, two-column dense text, tables, and formulas | Regenerated via `generate.py` only when intentionally updating the corpus |
| `multipage.pdf`, `form943.pdf`, `form943.txt` | Multi-page synthetic and real-world PDF calibration fixtures | Multi-page PDF calibration coverage changes |
| `field_report.pdf`, `operations_bulletin.pdf` | Original English and Italian single-page reports with multiple headings and text regions | GPU document calibration changes |
| `fonts/DejaVuSans.ttf`, `fonts/LICENSE` | Bundled DejaVu Sans 2.37 TrueType font and license | Never removed; required by `generate.py` |
| [`../tests/test_calibration.py`](../tests/test_calibration.py), [`../tests/test_autotune.py`](../tests/test_autotune.py) | Offline tests verifying `manifest.json` hashes, `normalize_text()`, and autotune candidate gating | Any change in `calibration/` or `autotune_entrypoint.py` |

## Interface reference

`calibration/generate.py` provides:

- `normalize_text(text: str) -> str`: shared normalizer imported by
  `autotune_entrypoint.py` to compare VLM output with `ground_truth.json`.
- `generate_calibration_set(output_dir: Path) -> list[CalibrationItem]`
  regenerates synthetic fixtures and `ground_truth.json` in a separate directory.

## Configuration

Calibration behavior is controlled by environment variables read by
`autotune_entrypoint.py` and `ocrserver/autotune/profile.py` (see `.env.example`
Section 08):

| Variable | Default | Effect |
|---|---|---|
| `OCR_AUTOTUNE` | `quick` | `off` skips calibration, `quick` probes VL lanes, `full` also screens layout threads and confirms contenders |
| `OCR_TUNING_OBJECTIVE` | `balanced` | Choose document speed, latency, or a mix of document speed and short-image latency |
| `OCR_AUTOTUNE_FORCE` | `false` | Recalibrate even if a matching profile exists; on failure the old file is preserved but not applied |
| `OCR_AUTOTUNE_MAX_SECONDS` | empty | Admission budget: empty means 600 seconds quick / 1200 full; running native work can overrun |
| `OCR_AUTOTUNE_PROFILE` | `/app/model_cache/autotune/hardware-profile.json` in Compose | Internal persistent profile location, fixed by Compose; empty when running standalone |

Manual `OCR_VL_LANES` and `OCR_LAYOUT_THREADS` overrides are held fixed during
calibration. The measurement uses effective API DPI, PDF limits, timeouts and
`/parse` settings for table rereads (`OCR_TABLE_REREAD`) and per-input layout
rectification (`OCR_LAYOUT_RECTIFY`). Both settings enter the profile fingerprint.
`OCR_PAGE_PARALLELISM` accepts only 1 because the predictor is serial.

On a cache miss the API starts the layout predictor under
`OCR_REQUEST_TIMEOUT`. This includes the first download of its weights.
The warm-up image then gets its own `OCR_PAGE_TIMEOUT`. Only this first load
and warm-up are excluded from the calibration budget. The baseline records
their combined duration in `startup_seconds`. The launcher readiness timeout
still covers the entire startup.

On a confirmed GPU layout, Stage 2 reads the running engine's sequence
limit. Stage 1 has already accounted for GPU memory. The API sets a ceiling
for concurrent VL requests from one document and measures the candidates
below. This leaves capacity for short OCR calls in mixed workloads without
guaranteeing a specific latency or reserving slots for individual callers.

| Engine sequences | `balanced` quick candidates | `throughput` quick candidates |
|---|---|---|
| 8 | 4 | 4, 8 |
| 16 | 4, 8 | 4, 8, 16 |
| 32 | 4, 8, 16 | 8, 16, 32 |
| 64 | 8, 16, 32 | 16, 32, 64 |

- Each sweep first measures the baseline of two lanes, or one if the
  engine only allows one. There is no further sweep at a limit of one.
- `balanced` caps automatic lanes at half the sequence limit rounded down,
  keeping the baseline available. `throughput` can test the entire limit.
  Both stop at 64 lanes. Quick mode probes the ceiling and up to two lower
  powers of two starting at four. Full mode screens 2, 4, 8, 12, 16, 24, 32,
  48 and 64 up to the ceiling and includes the ceiling if it falls between
  steps. Deadlines may end a sweep early. Only measured gains can win.
- After checking the baseline, quick GPU `throughput` mode measures the
  candidates in descending and then ascending order. For a 16-sequence
  engine the speed trials run at 2, 2, 16, 8, 4, 4, 8, 16. The mirrored pairs share
  the same midpoint in the sequence, reducing bias from gradual changes
  in load. The runner estimates how many pairs fit from the baseline time.
  It mirrors that many candidates starting with the smallest, then tries
  any remaining candidates in consecutive pairs if time permits. Only
  complete pairs can win. Ranking still proceeds from low to high.
  After ranking, at most one faster candidate can receive a third pass.
  It must beat the current winner by more than 5%, fail only the overall
  throughput stability check, and have time for another average pass.
  The runner skips a pair if even the best possible third rate cannot
  bring the coefficient of variation down to 20%. It tries the highest
  scoring eligible pair first and checks all three real measurements.
- `latency` retains 4/8 in quick mode and the full GPU ladder within the engine
  limit. GPU layout keeps default threads unless explicitly overridden.
  CPU or unknown layout retains 4/8 in quick mode and 2/4/8/16 plus the
  half-CPU thread alternative in full mode.
- An explicit `OCR_VL_LANES` fixes the lane count within the engine limit.
  Clearing it invalidates a fixed profile even if the value was two.

### GPU workload and scoring

For GPU layout, `throughput` and `balanced` time **seven synthetic documents
covering nine pages**. The three-page IRS form is a separate quality test.
Two single-page PDFs exercise recognition of
multiple regions on one page. The field report contains fourteen numbered
entries in two columns, read from left to right across each row. The Italian
bulletin contains ten sections in one column. Both use original multi-line
paragraphs to measure concurrent decoding beyond short headings. The
benchmark documents and holdout pages stay separate from calibration.

- `throughput` ranks candidates by the two GPU reports with many independent
  regions. First average each report's time across repetitions. The score
  (`report_documents_per_min`) is 60 divided by the geometric mean of the
  two times, in seconds. The three-page synthetic PDF also counts towards
  the PDF and overall speed checks.
- `balanced` divides the geometric mean rate of the three timed PDFs, calculated
  the same way, by the worst repetition's p95 over the
  four single-image reads. With four images this is the slowest read.
  This estimates the cost of short calls during serial calibration.
  Concurrent client latency still requires a mixed-traffic benchmark.
- Measurements retain `pages_per_min` and `p95_seconds` over the seven
  timed documents. Both GPU objectives record `geomean_documents_per_min` and
  `image_p95_seconds`. A candidate loses eligibility if overall pages per
  minute fall by more than 5% against either the baseline or the current
  winner. Both overall and PDF rates must be stable across repetitions.
  For `throughput`, the same regression limit also applies to the three-PDF
  rate, and the two-report rate must independently pass the stability check.
  The profile records the time spent on completed rereads in
  `reread_seconds`, aligned with `durations_seconds` by pass and document.
  This time remains included in scoring.
- CPU or unknown layout and the `latency` objective keep the six original
  documents and the original whole-workload scores. The source fingerprint
  includes the manifest, all fixtures and the scoring code. A change to
  any of them invalidates saved profiles on the next launch.

### Form quality check

The runner reads `form943.pdf` twice at the baseline and reserves the
observed time for two more readings at a faster setting. A slow reading
can consume the remaining budget without changing the speed ranking.
Quick mode checks the leading setting first, then earlier leaders if needed.
Full mode checks contenders as they pass confirmation. When no faster setting
passes, the verified baseline wins.

Each finalist reading must match a different baseline reading. Either order
is valid. Matches require identical digits, table structure and checkboxes,
output CER at most 0.002 and a ground-truth CER increase of at most 0.01.
One table difference is accepted, in one direction only. A reread of the main
table can lose the blank amount column and the two unchecked boxes of line 16b.
A finalist that restores exactly those fields passes, provided that every other
cell and table is unchanged, including signs, punctuation and the cell that
holds each amount. A finalist that loses the fields is rejected.
If the baseline readings agree, the finalist's readings must also agree. A
finalist with restored fields in only one of its readings counts as variable.
Both passes must return nonempty output with CER at most 0.60, no unresolved
table warnings and reliable KV-cache measurements below 95%.

The profile records durations, CER, peak KV-cache usage and hashes under
`measurements[].form_check`. A `variable` flag and a log warning identify
disagreement between readings. Two matching pairs show that the same
variants occurred in this run. They cannot establish an error frequency or
certify the form's contents. Check extracted fields against the original.

## Behaviour contracts

- `generate._font()` raises `ValueError` immediately if `fonts/DejaVuSans.ttf`
  is missing rather than falling back to a platform-dependent default font.
- `_cer()` in `autotune_entrypoint.py` raises `ValueError` if a ground-truth
  entry normalizes to an empty string.
- Timed candidates require complete output, mean normalized CER <= 0.60
  over the five common synthetic inputs (six original inputs for the legacy
  workload) and CER <= 0.60 on each additional GPU PDF.
  Every document must meet the relative CER limit of 0.01, output
  equivalence <= 0.002 CER and measured KV-cache usage < 0.95. All repetitions
  must preserve the baseline's digit sequence per normalized document.
  An apostrophe encoded as `&#x27;` contributes no digits. An encoded digit
  such as `&#50;` contributes the visible digit `2`. Escaped angle brackets
  are decoded after tag removal so that `&lt;123&gt;` keeps `123`.
  Independently, every repetition must match the initial reading's HTML
  table structure (row and cell starts, cell type, row and column spans)
  and checkbox symbols (`☐`, `☑`, `☒`) in table order. The comparison
  ignores styling. These structural checks use the original Markdown before
  text normalization. The temporary signatures never enter saved profiles.
  An unresolved table suspect rejects the measurement, including a baseline.
  A successful reread (`kept`) is allowed. Confirmed
  candidates need at least two repetitions with throughput coefficient of
  variation <= 20%. When only the overall rate of the GPU `throughput`
  baseline fails stability, the runner admits one extra repetition if the
  remaining budget exceeds the measured average pass time. All three
  repetitions then count for scoring, stability, quality and memory.
  Promotion needs a score gain > 5%. Preemption alone does not reject.
- These startup checks do not certify table structure, formula semantics or
  real-traffic p95. Use the benchmark corpus for independent quality and load
  qualification before making SOTA claims.

## Capabilities and limits

**You can:** run `normalize_text()` and verify all fixture hashes offline in
milliseconds, and regenerate synthetic fixtures in a temporary directory during
tests.

**You cannot:** edit `ground_truth.json` or fixture images in place without
updating `manifest.json` hashes and invalidating existing autotune expectations.

## Recipes

**Verify calibration fixture hashes and normalization offline:**

```powershell
python -m pytest tests/test_calibration.py tests/test_autotune.py tests/test_autotune_search.py tests/test_autotune_validation.py -q
```

## Verification

```powershell
python -m pytest tests/test_calibration.py tests/test_autotune.py tests/test_autotune_search.py tests/test_autotune_validation.py -q
```

## Failure modes

| Symptom | Next check |
|---|---|
| `test_calibration.py` reports a SHA-256 mismatch | A fixture or `ground_truth.json` was modified; revert unintended edits or update `manifest.json` intentionally |
| `Bundled calibration font is missing` | Confirm `calibration/fonts/DejaVuSans.ttf` is present and included in `.dockerignore` exceptions |
| First layout load times out | Check the API logs, persistent PaddleX cache and `OCR_REQUEST_TIMEOUT`. The first image has a separate `OCR_PAGE_TIMEOUT`. |
| Calibration succeeds with two lanes | Inspect `measurements[].rejection_reasons` in the saved profile. A changed digit, a different table structure or an unresolved table warning on one input can rule out a faster setting. If the reader loops on dot leaders, compare the extracted fields with `form943.pdf`. |
| All autotune candidates fail quality gate on live GPU | Check `vllm-paddleocr` model health and inspect per-candidate CER logs from `autotune_entrypoint.py` |

To resume the automatic search, clear `OCR_VL_LANES` and enable
`OCR_AUTOTUNE=quick` or `full`. A fixed count becomes the baseline
itself and remains in effect even on fallback. Set `OCR_AUTOTUNE_FORCE=true`
for one launch to repeat a cached sweep. Check `autotune.action` and
`autotune.effective.vl_lanes` in `/health`.

## Invariants

- Every file listed in `calibration/manifest.json` exists and matches its
  recorded SHA-256 hash: enforced by `tests/test_calibration.py`.
- `calibration/` is copied into the `ocr-api` runtime image (`/app/calibration`)
  in `Dockerfile` so `autotune_entrypoint.py` always has local access to the
  corpus.

## Extending it

If you add a new calibration item, include its file in `calibration/`, add its
entry to `ground_truth.json`, record its SHA-256 in `manifest.json`, and verify
in `tests/test_calibration.py` and `tests/test_autotune.py` that
the total admission budget (`OCR_AUTOTUNE_MAX_SECONDS`) remains sufficient.

## Related documents

- [Core API and autotune package](../ocrserver/README.md)
- [Stage-1 vLLM entrypoint](../vllm/README.md)
- [Environment template (Section 08)](../.env.example)
