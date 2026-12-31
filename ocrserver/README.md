# ocrserver — Core FastAPI service, RAG chunker, autotuner, and S3 storage

> **Read this when** looking up an HTTP endpoint, request/response schema, environment variable, admission/memory limit, RAG chunking rule, S3 storage workflow, or hardware autotuning gate, or when modifying `ocr_server.py`, `autotune_entrypoint.py`, or `ocrserver/`.
> **Audience** — an AI agent working in this repository, and any human reading over its shoulder.
> **Source of truth** — this file for the HTTP and module architecture; `ocrserver/config.py` and `ocrserver/autotune/tiers.py` for settings and hardware tiers; `ocrserver/schemas.py` and `ocrserver/chunking/rag.schema.json` for JSON contracts; [`.env.example`](../.env.example) for deployment defaults.
> **Prerequisite** — read the root [`AGENTS.md`](../AGENTS.md) and [`scripts/README.md`](../scripts/README.md).

---

## Purpose and boundaries

`ocrserver/` is the core Python package served by [`../ocr_server.py`](../ocr_server.py)
inside the `ocr-api` (`smart-document-manager`) container. It sits between callers
(browser console, REST clients, and [`ocr-mcp-server`](../ocr-mcp-server/README.md))
and the GPU-backed `vllm-paddleocr` model server plus optional SeaweedFS S3 storage.

```
Client / Console / MCP ──► ocr_server.py + ocrserver/ (FastAPI, :8020) ──► vllm-paddleocr (:8080)  [GPU VLM]
                                                                       ──► storage-gateway (:8333) [Optional S3]
```

**What it owns:**

1. **Document parsing (`/parse`)** — validate PDF, image, or Office/OpenDocument
   bytes, convert Office files via headless LibreOffice, rasterize PDF pages
   within pixel budgets, run layout analysis (`PP-DocLayoutV4`, on the GPU via
   `paddlepaddle-gpu`, capped by `OCR_LAYOUT_GPU_MEMORY_MB`) and
   block recognition against `vllm-paddleocr`, normalize Markdown/tables, and
   optionally build `json_rag` structure.
2. **Focused element recognition (`/ocr`)** — recognize a single cropped image
   element (`ocr`, `table`, `formula`, `chart`, `spotting`, `seal`) under
   dedicated slot and memory admission budgets.
3. **Deterministic RAG chunking (`/chunk`, `/parse/chunks`)** — segment parsed
   OCR documents into token-bounded, section-aware RAG chunks using the local
   PaddleOCR-VL tokenizer on CPU, without calling the GPU model server when
   existing `/parse` JSON is supplied.
4. **S3 archive & RAG refinement (`/storage/*`)** — persist outputs to S3 when
   enabled, browse/download/delete stored archives using separated IAM roles,
   and refine or split stored RAG chunk plans (`rag_refinement.py`, `rag_split.py`).
5. **Pre-start hardware calibration (`autotune/`)** — benchmark candidate
   concurrency/lane/thread settings against [`../calibration/`](../calibration/README.md)
   before `exec`-ing Uvicorn, persisting a fingerprint-bound profile.

**What it is not:**

- Not the VLM weight server. Generative vision-language inference runs in the
  separate `vllm-paddleocr` container (`vllm/`).
- Not an MCP server. The MCP protocol layer lives in `ocr-mcp-server/` and
  communicates with this package exclusively over HTTP.
- Not a vector database or embedding service. It produces normative RAG chunks
  ready for downstream ingestion.

## Mental model

1. **App factory isolation.** `create_app()` in `ocr_server.py` constructs an
   independent FastAPI instance with its own `Settings`, `TokenBucket`, queues,
   `VllmClient`, `ChunkRuntime`, and `ArtifactStore`. Tests instantiate isolated
   apps via `create_app()` with fakes.
2. **Settings precedence is explicit.** `load_settings()` resolves
   **explicit environment variable > valid autotune profile (`profile.json`) >
   dataclass defaults**. Leaving concurrency variables
   empty in `.env` lets the autotuner's measured profile win. Explicit lane/thread
   overrides stay fixed during calibration; page parallelism supports only 1.
   A fallback or disabled entrypoint never applies a previously saved profile.
3. **Two separate admission gates protect memory and GPU saturation.**
   `/parse` and `/parse/chunks` use `max_queue_size` (`OCR_MAX_QUEUE_SIZE=16`).
   `/ocr` uses both `element_max_slots` (`OCR_ELEMENT_MAX_SLOTS=32`) and an
   estimated shared byte budget `element_memory_bytes` (`512 MiB`). Overflow
   returns HTTP `429`/`503` immediately rather than queuing unboundedly.
4. **Pixel and byte caps fail closed before inference.** PDF pages exceeding
   `OCR_PDF_MAX_PAGE_PIXELS` (`25M`) are rejected with HTTP `413`—never
   silently downscaled. PDF pages are grouped into blocks of up to 24 pages and
   100 M pixels (16 A4 pages at 250 DPI), at least two 8-page layout batches,
   so layout of one batch overlaps VL recognition of the previous one; pages
   stream back per page through `predict_iter`, driving per-page progress.
5. **RAG chunking (`ocrserver/chunking/`) is CPU-bound and deterministic.**
   Given identical `/parse` JSON and chunking options, dynamic-programming
   packing (`packing.py`) produces byte-identical chunks and canonical RFC 8785
   hashes (`canonical.py`).
6. **Two distinct S3 clients enforce least privilege in-process.** When storage
   is enabled, the pipeline writes archives using `OCR_S3_ACCESS_KEY` (`writer`),
   while `/storage/*` browser routes use `OCR_S3_BROWSER_ACCESS_KEY` (`browser`).
   The provisioning `admin` key is never passed to `ocr-api`.
7. **Archive-only mode is a settings decision, not a degraded state.**
   `OCR_ARCHIVE_ONLY=true` (set by `compose.archive-only.yml` when the launchers
   run with `--archive-only` / `-ArchiveOnly` or with that variable true in
   `.env`) requires both storage roles. The
   middleware refuses `POST /parse`, `/ocr` and `/parse/chunks` with
   `503 ocr_disabled_archive_only` before reading the body, the lifespan never
   starts the vLLM poll, `autotune_entrypoint.py` runs no GPU detection or
   calibration, and `/health` reports `mode=archive_only`, `vllm=disabled` and
   `ocr_enabled=false`, `healthy` only once the archive bucket probe has
   succeeded (`degraded` before the first probe and whenever it fails).

## Map of the code

| Path | Role | Change it when |
|---|---|---|
| [`../ocr_server.py`](../ocr_server.py) | FastAPI app factory, auth, rate limiting, admission queues, `/health`, `/stats`, `/metrics`, `/parse`, `/parse/progress/{id}`, `/ocr`, `/office/pdf`, static console mount | HTTP middleware, admission, or core route handlers change |
| [`../autotune_entrypoint.py`](../autotune_entrypoint.py) | Container entrypoint: runs or reuses `autotune/` calibration, then `os.execvp` into Uvicorn | Pre-start calibration lifecycle or vLLM metric polling changes |
| `config.py` | `Settings` dataclass, validation invariants, and environment/profile precedence | Any `OCR_*` or `MAX_FILE_BYTES` setting is added or changed |
| `schemas.py` | Pydantic request/response models (`ParseJsonRequest`, `ParseResponse`, `OcrJsonRequest`, `OcrResponse`), warning builders, OpenAPI multipart helpers | Public REST JSON contracts or task enums change |
| `pipeline_backend.py` | `PipelineBackend`: orchestrates `PP-DocLayoutV4` layout detection (quadrilaterals, reading order, optional page rectification chosen per call by `rectify_for`), crop dispatch to `vllm-paddleocr`, and page assembly | Layout-to-VLM orchestration or concurrency lanes change |
| `layout_filter.py` | The one PaddleX internal SDM wraps: before PaddleOCR-VL's layout overlap filter, drops a non-framing box that holds 90% of a table and scores below it, so the table is not replaced (`install` wraps it once per process) | Layout overlap handling or the PaddleX version changes |
| `page_geometry.py` | Reproduces the first reading's crop of a block (quadrilateral, page rectification) for its second reading with PaddleX's `CropByBoxes` | Second-reading crops or rectification change |
| `quality.py` | Pure rules that mark a badly read page or block: layout score, reading-loop signs on table and list blocks, the second reading's size and its acceptance check; thresholds are constants with their evidence named | A `layout_low_confidence` or `table_suspect` rule or threshold changes |
| `vllm_client.py` | Async OpenAI-compatible client for `vllm-paddleocr`, circuit breaker, retries, and token usage extraction | Upstream vLLM request parameters or circuit-breaker rules change |
| `element_ocr.py` | Image decoding, DecompressionBomb/multiframe guards, spotting upscaling/parsing, and element task prompts | `/ocr` image handling or spotting coordinates change |
| `pdf_utils.py` | `pypdfium2` PDF signature detection (including BOM/leading whitespace), page count, and pixel-budget rasterization | PDF validation or rasterization DPI logic changes |
| `office_utils.py` | Headless LibreOffice (`soffice`) conversion of `.docx/.pptx/.xlsx/.doc/.ppt/.xls/.odt/.odp/.ods` in an isolated temporary profile | Supported Office formats or conversion timeouts change |
| `markdown_normalizer.py`, `table_md.py` | Post-processing of VLM Markdown and HTML-to-GFM table conversion | Markdown formatting or table normalization changes |
| `json_rag.py`, `rag_structure.py`, `rag_refinement.py`, `rag_split.py` | Inline `json_rag` hierarchy builder and stored-archive RAG structure refinement/splitting | Hierarchical section trees or stored RAG repair workflows change |
| `token_count.py` | Local Hugging Face `tokenizers` wrapper for exact PaddleOCR-VL token counting | Tokenizer loading or token counting changes |
| `storage.py`, `storage_browser.py`, `storage_index.py`, `artifacts.py`, `archive_names.py` | S3 `ArtifactStore` writer, `/storage/*` browser/download/delete routes, ZIP streaming, temporal archive index reconciled by `rebuild_index`, and archive key naming | S3 object layout, retention headers, or `/storage/*` routes change |
| `metrics.py` | Prometheus counters, histograms, and gauges (`ocr_*`) | Telemetry metric names or labels change |
| `autotune/` | `tiers.py` (GPU tier detection & model revision pin), `fingerprint.py`, `gates.py` (CER, latency, preemption, KV-cache gates), `profile.py`, `runner.py` | Hardware tier thresholds, model revision pin, or autotune gates change |
| `chunking/` | `api.py` (`/chunk`, `/parse/chunks`), `runtime.py` (worker pool), `engine.py`, `packing.py` (DP packer), `splitting.py`, `tables.py`, `table_units.py`, `relations.py`, `relation_mapping.py`, `overlap.py`, `provenance.py`, `canonical.py`, `rendering.py`, `validation.py`, `rag.schema.json` | RAG chunking algorithm, budget limits, or `rag.schema.json` contract changes |

## Interface reference

| Method & Path | Auth required? | Purpose |
|---|---|---|
| `GET /health` | No | Liveness, `mode` (`ocr` or `archive_only`), upstream `vllm-paddleocr` reachability (`reachable`, `unreachable`, or `disabled` in archive-only mode), `ocr_enabled`, active autotune profile, and storage status |
| `GET /stats` | Yes (when token set) | Acquired parse slots, active requests and, in group mode, GPU worker counts. |
| `GET /metrics` | Yes (when token set) | Prometheus text metrics (`ocr://metrics` in MCP) |
| `POST /parse` | Yes (when token set) | Parse a PDF, image, or Office document (multipart upload or JSON base64) into structured pages, blocks, Markdown, and optional `json_rag` |
| `GET /parse/progress/{progress_id}` | Yes (when token set) | In-memory progress of a multipart `/parse` that sent `progress_id` (state, page/block counters, ETA); rate-limit exempt for console polling; `404` unknown/expired, `422` malformed id |
| `POST /ocr` | Yes (when token set) | Focused recognition on one image element (`ocr`, `table`, `formula`, `chart`, `spotting`, `seal`) |
| `POST /chunk` | Yes (when token set) | Build normative RAG chunks from existing `/parse` JSON (`parsed_document` + explicit `options.max_tokens`) without GPU inference |
| `POST /parse/chunks` | Yes (when token set) | Parse a document and immediately build RAG chunks in one request |
| `POST /office/pdf` | Yes (when token set) | Convert an Office/OpenDocument file to PDF via headless LibreOffice and return PDF bytes |
| `GET /storage/archives` | Yes + `OCR_STORAGE_BROWSER_ENABLED` | List archived `parse`, `ocr`, or `parse-chunks` jobs in S3, one cursor page at a time |
| `GET /storage/archive` | Yes + `OCR_STORAGE_BROWSER_ENABLED` | Inspect manifest and artifact metadata for the archive at `prefix` |
| `GET /storage/file` | Yes + `OCR_STORAGE_BROWSER_ENABLED` | Download a single artifact by key with content-disposition headers |
| `GET /storage/archive.zip` | Yes + `OCR_STORAGE_BROWSER_ENABLED` | Stream the archive at `prefix` as a ZIP bundle |
| `DELETE /storage/archive` | Yes + exact `confirm` | Delete the entire archive at `prefix` |
| `DELETE /storage/file` | Yes + exact `confirm` | Delete a single archived artifact |
| `POST /storage/rag/refine`, `POST /storage/rag/split` | Yes + `OCR_STORAGE_BROWSER_ENABLED` | Refine section hierarchy or preview/apply manual group splits on a stored archive |

Whenever an HTTP route is added, removed, or re-parameterized, update
[`../ocr-mcp-server/ocr_mcp/tool_map.py`](../ocr-mcp-server/ocr_mcp/tool_map.py)
in the same commit (`tests/test_mcp_coverage.py` compares the live FastAPI
OpenAPI schema against `TOOL_ROUTES`).

## Configuration

`ocrserver/config.py` owns all runtime settings. Shipped defaults and section
descriptions live in [`.env.example`](../.env.example) and
[`../guide/environment.html`](../guide/environment.html):

- **Authentication & exposure**: `OCR_SERVER_API_TOKENS` (`token:label` list;
  empty disables bearer auth), `UPSTREAM_CLIENT_TOKEN` (service token accepted as
  `@mcp`), `EXPOSE_OCR_SWAGGER`, `EXPOSE_FRONTEND`, `OCR_CORS_ORIGINS`.
- **Admission & timeouts**: `OCR_MAX_QUEUE_SIZE` (`16`), `OCR_ELEMENT_MAX_SLOTS`
  (`32`), `OCR_ELEMENT_MEMORY_BYTES` (`536870912`), `OCR_REQUEST_TIMEOUT` (`600`),
  `OCR_PAGE_TIMEOUT` (`120`), `MAX_FILE_BYTES` (`31457280`), `OCR_MAX_PAGES` (`50`).
- **PDF & Office**: `OCR_PARSE_DPI` (`250`), `OCR_PDF_MAX_PAGE_PIXELS` (`25000000`),
  `OCR_OFFICE_ENABLED` (`true`),
  `OCR_OFFICE_TIMEOUT_SECONDS` (`120`).
- **RAG chunking (`OCR_CHUNK_*`)**: `OCR_CHUNK_MAX_INPUT_BYTES` (`32 MiB`),
  `OCR_CHUNK_MAX_BLOCKS` (`20000`), `OCR_CHUNK_MAX_TOKENS` (`32768`),
  `OCR_CHUNK_MAX_WORKERS` (`2`), `OCR_CHUNK_TIMEOUT_SECONDS` (`120`).
- **Concurrency & vLLM (`OCR_VL_*`, `OCR_VLLM_*`)**: `OCR_VL_LANES`,
  `OCR_PAGE_PARALLELISM`, `OCR_LAYOUT_THREADS`, `OCR_VL_MAX_INFLIGHT`,
  `OCR_LAYOUT_GPU_MEMORY_MB` (`3584`, layout VRAM cap), `OCR_API_CPUS` (`4.0`),
  `OCR_VLLM_URL`, `OCR_VLLM_SERVED_MODEL`, `OCR_VLLM_MODEL_REVISION`.
- **Reading quality**: `OCR_TABLE_REREAD` (empty in the template; the default,
  `true`, is set in `config.py` alone) reads a looping table or list block a
  second time; `false` only warns. `OCR_LAYOUT_RECTIFY` (`auto`, `on` or `off`;
  empty in the template, default `off` in `config.py`) requests PP-DocLayoutV4
  page rectification for image uploads only, for every page, or never. Startup
  calibration reads pages as `/parse` does, with both settings, and both are in
  the autotune fingerprint: changing either recalibrates once.
- **S3 storage (`OCR_STORAGE_*`, `OCR_S3_*`)**: `OCR_STORAGE_ENABLED`,
  `OCR_STORAGE_BROWSER_ENABLED`, `OCR_S3_ENDPOINT`, `OCR_S3_BUCKET`, writer and
  browser credentials.
- **Archive-only (`OCR_ARCHIVE_ONLY`)**: `false`; `true` is accepted only with
  both storage roles enabled and is normally set by `compose.archive-only.yml`.

## Behaviour contracts

Experimental CPU mode selects local PP-DocLayoutV4 and a private llama.cpp
endpoint. One shared slot serializes documents and elements. Autotune is
disabled. Health reports `inference_backend=llama.cpp` and a distinct
`backend_status`. A failed model probe gates inference with 503 until
recovery. Check generation warnings before accepting a complete page.
The CPU Compose overlay sets the API page and request deadlines to 300 and
1,800 seconds by default. Both CPU and GPU can return a complete page with
missing table rows or merged columns. Check the source grid and totals
before using numerical results, even in the absence of warnings.

- The API reads the engine sequence limit from the validated Stage-1
  manifest. A conflicting explicit setting fails startup. For an external
  server without a manifest the default is 16. The shared admission limit
  remains the smaller of this cap and `OCR_VL_MAX_INFLIGHT`. An incompatible
  cached profile is discarded in full. Calibration and serving both respect
  the limit even when autotune fails or is disabled.
- For GPU layout, `OCR_TUNING_OBJECTIVE=balanced` limits automatic VL
  concurrency per document to half the engine sequences, rounded down,
  while retaining the safe baseline of up to two lanes. `throughput` can
  use the full engine capacity. Both searches stop at 64 lanes. Explicit
  `OCR_VL_LANES` fixes the count up to the engine limit. GPU `throughput`
  ranks multi-region reports and guards performance on three synthetic
  PDFs and all seven timed inputs. Quick mode runs the measured candidates in opposite
  orders across two passes when time permits. When only the overall rate
  is unstable, it can recheck the baseline once and give one faster
  candidate a third pass if recovery is possible within the budget.
  All measured passes count. `balanced` scores the three synthetic PDFs and
  accounts for short image reads. Both objectives check the IRS form
  separately, pairing two readings at each prospective winner with two
  baseline readings. The first predictor load uses `OCR_REQUEST_TIMEOUT`
  before the first image gets its page timeout. The
  [calibration guide](../calibration/README.md#gpu-workload-and-scoring)
  describes the measurements and checks applied before saving a profile.
- PDF blocks render into owned contiguous BGR arrays under the PDFium lock.
  Embedded PNGs are encoded for responses requesting images and for active
  archive captures. The element route is unchanged. The Prometheus histogram
  `ocr_pipeline_phase_seconds` measures wall time for document wait, render,
  block, BGR preparation, extraction and reread. The block duration includes
  inner phases. Do not sum overlapping durations.

- **Bearer authentication (`OCR_SERVER_API_TOKENS`)** parses `token:label`
  entries at startup (malformed or duplicate entries fail fast without echoing the
  value; a leftover `OCR_SERVER_API_TOKEN` is refused) and compares the bearer
  against every accepted token with `secrets.compare_digest`. While the list is
  non-empty, `UPSTREAM_CLIENT_TOKEN` is also accepted under the label `@mcp`;
  only labels are logged: the accepted labels at startup, then one
  `request authenticated: <label> <METHOD> <path>` line per authenticated
  request. Every `POST` and `DELETE` also ends with one
  `operation <METHOD> <path>: caller= status= pages= job= duration=<s.sss>s`
  line (`-` when unknown); it never carries the query string, the file name or
  document content. Uvicorn's access lines drop the query string too, since
  storage prefixes and keys include the original file name. Only `/`, `/health`, `/assets/*` (when frontend is enabled),
  and `/docs`, `/redoc`, `/openapi.json` (when Swagger is enabled) bypass bearer auth.
- **Chunking accepts only a tokenizer that counts exactly like the local one.**
  `/chunk`, `/parse/chunks` and storage refinement compare the document's
  `usage.tokenizer` (`repo@revision`) with the loaded local tokenizer. For the
  active repository the revision must resolve in the local cache to the loaded
  snapshot (a branch such as `main` is accepted through its `refs` entry). For
  another repository only a pinned 40-hex commit listed in
  `token_count.KNOWN_TOKENIZER_SHA256` with the same `tokenizer.json` SHA-256 is
  accepted, without looking up that snapshot; PaddleOCR-VL 1.6 and 1.8 share
  that file, so archives of either version chunk on a server running the other.
  Anything else is `422 tokenizer_mismatch`. When the served model's pinned
  snapshot is not cached (an archive-only start right after an upgrade never
  downloads it), a cached pinned snapshot whose `tokenizer.json` hashes to the
  same SHA-256 stands in for it; the reported identity stays the served one.
- **Block geometry stays in the received page's pixels; rectification only
  straightens the crops.** `bbox` is always the rectangle `[x1, y1, x2, y2]`;
  `polygon` is the PP-DocLayoutV4 quadrilateral (or a contour when Paddle
  gives one). With `OCR_LAYOUT_RECTIFY` requesting it for a page (`auto`: image
  uploads only), Paddle decides per page whether to rotate or warp each region
  crop before recognition; coordinates are never transformed. Each page reports
  `geometry`: `rectify_requested` and the five layout estimates `warp_params`
  (`[roll_deg, quadrant_conf, shear_deg, kx, ky]`, non-finite values `null`),
  or `null` when Paddle reports neither. A suspect block's second reading
  (`OCR_TABLE_REREAD`) uses the same orientation and rectification decision
  as the first.
- **A weaker box never replaces a confident table.** PaddleOCR-VL keeps the
  larger of two heavily overlapping layout boxes, whatever their scores. Before
  that filter, `layout_filter` drops a box that is not itself a framing region
  (table, image, chart, seal, header or footer image), holds 90% or more of a
  table and scores below it. Without it a low-scored text box over a sparse
  page swallowed a table and read its rows twice. The page's layout result
  keeps every detected box. `tests/test_layout_filter_paddlex.py` pins the
  patch point inside the `ocr-api` image.
- **Per-page failures do not crash `/parse`.** If one page times out or fails VLM
  recognition, `/parse` records a structured page error and warning while
  returning results for the remaining pages.
- **`/parse` works block by block and keeps finished work.** Documents run one
  at a time in arrival order (a waiting request reports `queued`). A block
  starts only if its pages can finish at the per-page pace measured so far;
  pages never reached, or lost to the request deadline, come back as
  `page_unprocessed` with one `pages_unprocessed` warning, the archive is
  marked `partial_ocr` with `unprocessed_pages`, and `json_rag` lists them too.
  A block that exceeds its own `OCR_PAGE_TIMEOUT` share with budget left yields
  `page_failed` pages and the next block runs. A client disconnect interrupts
  the running block, starts no other and skips the archive.
- **Spotting reports the sent PNG size.** Only `/ocr` with `task=spotting`
  includes `spotting_input_size` as `[width, height]` after EXIF orientation
  and resizing. `boxes` keeps legacy rectangles in PNG pixels followed by LOC
  envelopes in 0–1000 units. Large landscape label crops on CPU can include
  `spotting_padding` as `[x, y]` per side in upright source pixels. Scale to
  `(width + 2*x, height + 2*y)`, subtract the margins and clip to the upright
  original. Absent padding means zero. Text without coordinates, coordinates alone and invalid regions
  trigger warnings. Empty text and boxes mean no regions were detected.
- **Successful delivery can contain partial OCR.** A page error or a warning
  with code `page_failed`, `pages_unprocessed`, `pages_truncated`,
  `generation_truncated`, `generation_unverified`, `spotting_invalid_coordinates`
  or `spotting_incomplete_coordinates` sets the archive's `partial_ocr` flag.
  `complete` still means the archive write finished. Archive listings and
  details also check earlier manifests for these warnings without rewriting
  stored files. Parse progress ends in `partial`. The HTTP 200 response retains
  the last available text. On CPU and GPU, `/ocr` reports a token limit as
  `generation_truncated` and any other missing or unconfirmed stop as
  `generation_unverified`. For an unfinished document generation, see the
  warning's zero-based page index, block ID, stage and finish reason.
- **Indexing requires verified recognition.** On a truncated or unverified
  generation, `/parse` with `json_rag=true` returns `json_rag: null` and
  `json_rag_incomplete_ocr`. The archive retains `json_ocr.json` and omits
  `json_rag.json`. Page-level recovery exports remain available with
  `metadata.partial_ocr=true`, `failed_pages` and `unprocessed_pages`.
  Both `/chunk` and `/parse/chunks` reject incomplete OCR with HTTP 422
  `incomplete_ocr`. An explicit `max_pages` or `accept_truncated=true` can
  accept a healthy `page_prefix` only. External JSON without a declared
  prefix can select nonconsecutive pages and retains scope `provided_document`.
  Successful `/parse/chunks` responses include `X-OCR-Scope` with
  `page_prefix` or `complete_document`, even when `metadata_fields` excludes
  `document_context`. The requested JSON projection is preserved.
- **Reading quality is checked and reported, and a looping block is read a second time.**
  `quality.py` judges every parsed page. A median layout-box score under 0.55
  yields `layout_low_confidence` (`details.layout_score`, `threshold`): the
  layout model may have left text out, though a dense page of many small blocks
  can score low and be complete. A `table` or `content` block of 0.25
  megapixels or more that has far too little text for its size, ends where
  PaddleX cut a runaway dot leader, or repeats whole rows yields
  `table_suspect` (`details.block_id`, `block_type`, `reason` `low_density` /
  `cut_repetition` / `repeated_rows`, `megapixels`, `chars`, `reread`). Areas
  and the density are measured at 200 dpi and scaled by the page's dpi. With
  `OCR_TABLE_REREAD` on, `/parse` and `/parse/chunks` ask `PipelineBackend` for a
  second reading. Startup calibration also enables this option for PDFs
  when the API does. The pipeline keeps such a page back, with the
  pages after it in the same block, until the block's stream ends. It then
  reads each suspect block again at two megapixels (a crop within the
  reader's own limit is enlarged to it) and keeps the second reading only when
  the same rules are silent on it and it says more than the first, with the
  exception for repeated rows described below.

  The separate `footnote_overlap` check also covers small plain tables.
  When the next block is a `vision_footnote` crossing the bottom edge,
  a last row with the same number groups and closely matching words can
  trigger a crop reading at the original pixel limit. The second reading
  must omit the final row and reproduce all preceding rows exactly. The footnote
  is preserved as a separate block. If the check fails or the time runs
  out, both original blocks remain available for review.

  A recovered table with `cut_repetition` may still lack its input fields.
  If a plain grid has no checkboxes and repeats at least two distinct line
  numbers at both edges, the pipeline checks the same crop once in isolation
  at the original 1,003,520-pixel limit. It accepts that reading only if
  it passes the usual checks and adds a blank trailing column and unchecked
  boxes while preserving every existing cell in order. The comparison
  decodes HTML entities, collapses whitespace and treats straight and curly
  apostrophes alike. The model supplies all cells and controls. A failed
  check or an expired budget leaves the accepted reread in place.

  The `reread` field reports the outcome.
  - `kept`: the second reading replaced the first in blocks and Markdown, and
    the warning is `info`. It passed the checks, which makes it usually whole,
    not surely: of 26 kept readings of looping blocks measured, 4 still found
    only 80 to 90% of the printed words.
  - `rejected`: a second reading was made and failed the checks; the first stays.
  - `skipped`: no second reading was applied. Second readings are made only
    while more than 60 s of the block's budget are left, that budget being the
    smaller of the request time left and `OCR_PAGE_TIMEOUT` times the pages of
    the block. When 60 s are left the pipeline delivers each waiting page
    with its saved reading and discards any work still running. A page
    awaiting its first recovery retains its original reading.
    With `OCR_PAGE_TIMEOUT` at 60 s or less a
    one-page parse is therefore never read twice. A second reading that fails
    is `skipped` too.
  - `off`: `OCR_TABLE_REREAD=false`.

  The warnings travel in the response, `json_ocr.json` and `manifest.json` and
  do not set `partial_ocr`. `json_rag` carries their codes and two page lists,
  `metadata.low_layout_confidence_pages` and `metadata.suspect_table_pages`
  (1-based; every page with a flagged block, whatever its `reread`), and
  nothing else: no chunk is marked or changed, so what an ingester loads is
  the same with and without flags. A document with no suspect block is parsed,
  streamed and exported exactly as before.
- **RAG chunking requires an explicit `options.max_tokens` budget.** In strict mode
  (`strictly: true`), an un-splittable protected table or code block exceeding
  `max_tokens` returns an actionable `422` budget conflict rather than silently
  breaking protection rules. With `strictly: false`, the protected unit gets
  its own overflow chunk. With `preserve_tables: true`, an oversized table of
  contents can split between row groups if each group fits. The chunker looks
  for at least three explicit page references such as `Pag. 10`, with entries
  followed by their page references or headings spanning columns. Each entry
  stays with its page and the chunks carry `table_index_rows`. If a row group
  is too large, the whole index follows the protected-table policy.
  With `preserve_tables: false`, cell images keep their original `<img>` tags
  when they fit. For an oversized cell, the chunker tries meaningful `alt`
  text before splitting the value. The source span points to the original tag.
- **Storage archival is non-blocking to OCR responses when disabled, and
  explicitly reported via `X-OCR-Storage-*` headers and `storage` metadata when
  enabled.**
- **Archive-only mode refuses inference explicitly and early.** With
  `OCR_ARCHIVE_ONLY=true`, `POST /parse`, `/ocr` and `/parse/chunks` return
  `503` with
  `{"detail": {"code": "ocr_disabled_archive_only", "message": "OCR inference is disabled in archive-only mode."}}`
  from the middleware, after authentication and before the body is read, so no
  rasterization, Office conversion, admission slot, PaddleOCR/VL initialization
  or vLLM call happens; `ocr_requests_rejected_total{reason="archive_only"}`
  increments and the gauge `ocr_archive_only_mode` reads `1` (so `ocr_vllm_up`
  staying `0` is not an outage); `autotune` reports `action: "disabled"` with
  the reason `archive-only mode: OCR inference is disabled`. `/health` answers
  `{"status": "healthy", "mode": "archive_only", "vllm": "disabled", "ocr_enabled": false, ...}`
  only while the archive bucket probe reports `ok`, and `degraded` before the
  first probe answers or when it reports `error`, so the Docker healthcheck
  never releases MCP onto an unverified bucket; in OCR mode the same response
  carries `mode: "ocr"` and `ocr_enabled: true` with
  the unchanged `reachable`/`unreachable` vocabulary. `/chunk` (with the
  mounted tokenizer cache), `/office/pdf`, `/storage/*`, `/stats` and `/metrics`
  keep working; the Docker healthcheck accepts the mode as healthy.
- **Whole-archive deletion unindexes best effort.** Once every object is gone the
  API removes the archive's index entry and ignores a failure: a leftover entry
  only costs listings one manifest read until the next `stack.* up` prunes it. A
  partial deletion keeps the entry, so the archive stays listed for a retry.

### Private inference in a GPU group

The [launchers](../scripts/README.md) accept an experimental group of
NVIDIA devices. The API runs as a coordinator without a local predictor or
autotune profile. The public queue, request deadline, progress registry,
rasterization, element preprocessing, chunking and archive writer remain
global. Each worker uses a single Paddle predictor and a dedicated HTTP
connection to its own model service. Each GPU has an independent memory
budget. The coordinator reads the tokenizer from the first model cache.

[The pool](gpu_pool.py) assigns each whole document to one healthy worker.
It uses FIFO admission and observed page rates. Each worker has separate
element slots and a shared vLLM limit. The scheduler prefers engines with
room under that limit before comparing costs. It accounts for active
elements and the document's configured lanes. The coordinator reserves buffer
capacity before preparing documents. Workers check byte and pixel bounds
before allocating rasters.
An uncertain request is cancelled once and the worker is excluded until a
fresh probe confirms idle state. There is no automatic replay on another GPU.

[The client](gpu_client.py) authenticates to [the worker](gpu_worker.py)
on port 8022 with a dedicated bearer credential mounted at
`/run/secrets/ocr_gpu_internal`. These five routes stay off the public API.

| Method and private route | Contract |
|---|---|
| GET `/internal/v1/ready` | Protocol version, model, revision, GPU identity, readiness, idle state, element slots, shared slots and document lanes |
| GET `/internal/v1/engine-metrics` | Bounded, allowlisted vLLM counters for this GPU without upstream labels |
| POST `/internal/v1/blocks` | Streaming BGR block followed by ordered page records and optional PNGs |
| POST `/internal/v1/element` | JSON with prepared PNG, task and remaining milliseconds. Returns text and finish reason |
| DELETE `/internal/v1/attempts/{id}` | Cancel a known attempt and report whether it is draining |

Both POSTs use a fresh UUIDv4 in `X-SDM-Attempt`. The [binary codec](gpu_wire.py)
uses network byte order. The `SDM1` header (`!4sHHII`) carries page count, flags,
DPI and remaining milliseconds. Each `!IIII` page header gives ordinal, width,
height and byte count. Exactly three BGR bytes per pixel follow. The response
uses `!BII` for type, index and length. Types 1–4 carry JSON metadata, PNG, end
and terminal error respectively. Type 5 also ends a complete response, with
zero index and length. It means a native reread is still draining. Deliver
the completed pages and keep the reservation until a fresh idle probe. The
next block waits on the same GPU within the original request deadline.
Limits are 16 MiB per metadata record, 64 MiB
per PNG, 4 KiB per error and 320 MiB of accumulated response data per document.
An exceptionally image-heavy document may reach this internal limit before
its final block. Only complete pages survive
an interrupted transfer. Neither direction accepts compression.

All workers must be ready together before first use. Later, losing the last
ready worker switches health to `degraded` and rejects new inference with 503.
Authenticated diagnostics expose `gpu_workers_total`, `gpu_workers_ready`
and `gpu_workers_busy` in `/stats`, with `ocr_` prefixes in `/metrics`.
With API authentication enabled, `GET /stats?gpu_engines=true` also collects
per-slot counters. The coordinator contacts the private workers concurrently
and verifies the identity of each response. This snapshot includes a digest
of the ordered device selection. A missing slot returns an empty object.
Routine console polls and health checks never trigger a model metrics scrape.
This experimental mode still needs performance qualification on physical pairs.

## Capabilities and limits

**You can:** parse PDFs, images, and 9 Office/OpenDocument formats; extract
layout-ordered blocks, HTML/Markdown tables, LaTeX formulas, charts, seals, and
2D text spotting coordinates; chunk documents for RAG with mathematical token
bounds and provenance; and archive outputs to S3.

**You cannot:** run OCR inference without an NVIDIA GPU (layout analysis uses
`paddlepaddle-gpu` 3.2.1 built for CUDA 12.6, which cannot import without
`libcuda`; verified on compute capability 8.9 — CUDA 12.6 has no Blackwell
`sm_120` target, so RTX 50-series cards need a newer Paddle build), run layout
on a different GPU from its paired vLLM engine, share a
card under 8 GB with vLLM at the default `OCR_LAYOUT_GPU_MEMORY_MB`, restart
`vllm-paddleocr` alone on an 8 GB card while `ocr-api` holds layout VRAM, run
`/parse` or `/ocr` without a reachable `vllm-paddleocr`
backend, run `/parse`, `/ocr` or `/parse/chunks` in archive-only mode (they
answer `503 ocr_disabled_archive_only`; that mode starts without any GPU because
Paddle loads only on the first inference, which it never admits), process multi-frame TIFF/GIF animations on `/ocr`, exceed configured
pixel/byte/page budgets without receiving `413`/`422`, mutate S3 archives
without the browser role enabled and exact `confirm` strings, or rely on
`table_suspect` to find every incomplete table. It detects reading loops and
possible footnote duplication but can miss rows omitted from large tables.
Its sizes assume a known
resolution: an image input has none and is judged at its native pixels, so a
scan far from 200 dpi is measured on a different scale. After `repeated_rows`
any second reading the rules are silent on is accepted, even a shorter one,
because the loop made the first reading long.

## Recipes

**Run a syntax check across all backend packages without starting the stack:**

```powershell
python -m compileall ocr_server.py autotune_entrypoint.py ocrserver vllm calibration
```

**Run an isolated FastAPI test client against faked inference:**

```powershell
python -m pytest tests/test_api_config.py tests/test_chunk_contract.py tests/test_storage.py -q
```

**Check the archive-only contract (API and MCP) without a GPU:**

```powershell
python -m pytest tests/test_archive_only.py tests/test_mcp_archive_only.py -q
```

## Verification

From the repository root, using a Python 3.11 environment with
`requirements/test.txt` installed:

```powershell
python -m pytest tests/ -q
python -m ruff check pyproject.toml
```

Offline tests fake `PipelineBackend`, `VllmClient`, and S3 endpoints so no GPU
or live container is required. When changing `ocrserver/schemas.py` or routes,
always include `tests/test_mcp_coverage.py` and `tests/test_mcp_schema.py`.

## Failure modes

| Symptom | Next check |
|---|---|
| `/health` returns HTTP 200 with `"status": "degraded"` | `vllm-paddleocr` is unreachable or circuit breaker is open; inspect `vllm-paddleocr` container logs and `OCR_VLLM_URL`. In archive-only mode it means the archive bucket probe has not succeeded yet, or failed: check the storage services |
| `/health` returns `"mode": "archive_only"` with `"vllm": "disabled"` | Deliberate: the stack was started with `--archive-only` / `-ArchiveOnly` or `OCR_ARCHIVE_ONLY=true`; stored archives are readable and OCR routes answer `503 ocr_disabled_archive_only` until the stack is started in OCR mode again (no flag, and `OCR_ARCHIVE_ONLY` unset or false in `.env`) |
| `413 Payload Too Large` on `/parse` or `/ocr` | Check `MAX_FILE_BYTES`, `OCR_MAX_PAGES`, `OCR_PDF_MAX_PAGE_PIXELS`, or `OCR_ELEMENT_MEMORY_BYTES` |
| `422 Unprocessable Entity` on `/chunk` | Inspect the structured chunking error code (e.g. missing `options.max_tokens` or strict protected-unit overflow) |
| `503 Service Unavailable` under load | Admission queue (`OCR_MAX_QUEUE_SIZE` or `OCR_ELEMENT_MAX_SLOTS`) is full, or `ChunkRuntime` worker queue timed out |
| `table_suspect`, or `layout_low_confidence` | The named block or page may be incomplete, most likely with `reread` `rejected`, `skipped` or `off`: compare it with the source. `OCR_TABLE_REREAD=false` turns the second reading off and leaves the warning |
| `/storage/*` returns `404` or `503` | Confirm `OCR_STORAGE_ENABLED=true`, `OCR_STORAGE_BROWSER_ENABLED=true`, and `OCR_S3_BROWSER_*` credentials are set |

## Invariants

- Every public route in `ocr_server.py` is either mapped in
  `ocr_mcp/tool_map.py` or explicitly listed as non-tool surface: enforced by
  `tests/test_mcp_coverage.py`.
- `APP_VERSION` in `ocrserver/schemas.py` is the only definition of the `ocr-api`
  release version: `/health`, the OpenAPI document, the `ocr_server_info` metric
  and archive manifests (`application_version`) read it, and the `ocr-api` stage
  `SMART_DOCUMENT_MANAGER_VERSION` default in the `Dockerfile` must equal it:
  enforced by `tests/test_release_version.py`. Changing it changes the autotune
  `source_digest`, so the next start after the upgrade recalibrates once.
- The served model is pinned once, as `DEFAULT_MODEL_REPO` (`PaddlePaddle/PaddleOCR-VL-1.8`)
  and `DEFAULT_MODEL_REVISION` (`104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5`) in
  `ocrserver/autotune/tiers.py`; `compose.yml` passes `OCR_VLLM_MODEL_REVISION`
  empty to both services, which resolve it to that default
  (`tests/test_autotune_env_contract.py`).
- `ocrserver/chunking/rag.schema.json` and `tests/fixtures/ocr-rag-chunks.schema.json`
  stay synchronized with `ocr_mcp/rag.schema.json`: enforced by
  `tests/test_chunk_contract.py` and `tests/test_chunk_mcp.py`.
- No reading-quality warning reaches a `json_rag` chunk. `layout_low_confidence`
  and `table_suspect` live in the response `warnings`, `json_ocr.json`,
  `manifest.json` and the `json_rag` metadata (codes and two page lists) only;
  the chunks of a flagged page equal those of the same page unflagged: enforced
  by `tests/test_parse_quality.py`.
- `OCR_TABLE_REREAD` has one default, `Settings.table_reread` in `config.py`;
  `compose.yml` and `.env.example` pass an empty value: enforced by
  `tests/test_autotune_env_contract.py`.

## Extending it

1. **Adding or modifying a setting:** add the field and validation to
   `ocrserver/config.py`, document it in `.env.example` and `guide/environment.html`
   (plus MCP copy), and add tests in `tests/test_api_config.py` and `guide/tests/`.
2. **Adding or modifying an endpoint:** define models in `ocrserver/schemas.py`,
   register the route in `ocr_server.py` (or `chunking/api.py` /
   `storage_browser.py`), map it in `ocr-mcp-server/ocr_mcp/tool_map.py`, and
   update `ocr-skill/` if agent-facing.

## Related documents

- [Repository agent guide](../AGENTS.md)
- [MCP server reference](../ocr-mcp-server/README.md)
- [vLLM entrypoint and model tiering](../vllm/README.md)
- [SeaweedFS S3 storage subsystem](../storage/README.md)
- [Startup calibration fixtures](../calibration/README.md)
- [Web console and browser tests](../frontend/README.md)
