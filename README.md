<p align="center">
  <img src="assets/logo.svg" alt="Smart Document Manager (SDM) logo" width="180">
</p>

<h1 align="center">Smart Document Manager (SDM)</h1>

**Development status.** This branch integrates PaddleOCR-VL 1.8 into SDM
1.1.0. Release awaits upstream confirmation of the model weights’ licence
and the maintainers’ assessment of model maturity.

## 💡 What is it?

**Smart Document Manager (SDM)** aims to be the shortest path from a pile of
PDFs, scans and Office files to text a machine can actually use — Markdown,
layout-tagged JSON blocks and retrieval-ready chunks — on hardware you already
own. Layout analysis, recognition and chunking happen on your machine rather
than behind a hosted document-AI API: a single consumer NVIDIA card is enough.

Concretely, it is an easy and efficient front door to **PaddleOCR-VL served by
vLLM**: a layout model finds the regions of each page — titles, paragraphs,
tables, formulas, figures, headers, footers, seals — a 0.9B vision-language
model reads each region in its own terms, and the service stitches the result
back into a reading order, with every block carrying its page, bounding box
and layout tag. That is what separates an extraction you can trust from a wall
of text with the table flattened into it — and running it should cost you one
command rather than a per-page bill.

**Running well on consumer-grade hardware is a design constraint, not a side
effect.** Each selected NVIDIA GPU runs one copy of the 0.9B-class VL model
in vLLM. By default the stack uses GPU 0. A pre-start autotuner checks the
device and calibrates concurrency and thread counts on a bundled corpus.

**Your documents stay on your machine — that is the reason this project
exists.** No page is ever sent to a hosted AI API, the way OCR features are
usually wired: the model runs in your own container, so nothing leaves your
machine or your VPN. Storage follows the same rule — the optional archive is
a SeaweedFS S3 store you run yourself, on this host, and the results in it
belong to you. The one boundary the stack cannot police is the agent on the
other side of MCP: this project keeps its own work on your machine, it cannot
make a cloud-hosted agent private.

## ⚙️ The stack

<p align="center">
  <img src="assets/stack.svg" alt="How the Smart Document Manager stack fits together" width="900">
</p>

## 🛠️ What can I do with this software?

* **Turn documents into structured text.** You hand it a PDF, an image or an
  Office file — `.docx`, `.pptx`, `.xlsx` and their older and OpenDocument
  cousins — and it returns page Markdown plus JSON blocks that know what they
  are: a title, a paragraph, a table with its cells, a formula in LaTeX, a
  figure with its caption, a header or footer kept apart from the body.
  Office files are converted to PDF inside the container first, so they
  follow the same path and keep the same guarantees.
* **Recognize a single element when a whole page is too much.** One image,
  one task — `ocr`, `table`, `formula`, `chart`, `spotting` or `seal` — and
  you get back exactly that: the table markup, the LaTeX, the chart data, the
  text boxes with their coordinates.
* **Prepare a RAG corpus without writing a chunker.** An explicit chunking
  step packs the parse output into token-bounded, section-aware units —
  counted with the model's own tokenizer, deterministic, on CPU, without
  calling the model again. By default, data tables and code blocks stay whole.
  A recognized table of contents can split between entries so each entry stays
  with its page reference. Page furniture stays out of the body, and every
  chunk keeps its document, page, block and section provenance. You can refine the cuts by hand afterwards; the
  model is never re-run.
* **Give a coding agent eyes for documents — and let it drive.** With the MCP
  server enabled, Claude Code or any other MCP client operates the whole
  stack in natural language: 14 tools cover everything the API can do —
  check readiness, parse a document, recognize an element, create and refine
  chunks, browse the archive — with no OCR vendor in the path. The server
  also ships its own documentation, so the same agent can read the docs and
  explain back to you how it all works. What the agent's own model does with
  the text it reads is between you and that agent.
* **Give that agent the playbook, not just the tools.** The bundled
  `ocr-skill/` directory ships two drop-in Agent Skills: `smart-document-manager`
  teaches the agent to pick the right tool, respect the confirmation gates
  around deletions and recover when a call fails; `smart-document-reader` teaches it
  to read a parse result, or its stored archive, correctly — reading order,
  tables, captions, footnotes, provenance — without running OCR again. Same agent, same tools
  — noticeably better with both.
* **Drive it from a browser instead of a terminal.** The built-in web console
  exposes the whole API as a point-and-click surface — parse a document and
  inspect it page by page with the detected blocks drawn over it, run
  element tasks, build and edit RAG chunks, browse and delete archives, watch
  live service telemetry. It is the quickest way to feel what the stack can
  do before you automate any of it.
* **Tailor the deployment to your needs.** The stack is composable — the MCP
  server, the web console, the Swagger docs and the S3 archive are each a
  switch, so you run only the modules you use and nothing unused stays
  reachable. API, MCP and storage each take their own credentials, and the
  launcher refuses to start if two of them share a token.

## 🚀 How do I start?

Install Docker with Compose 2.24.4 or newer and Python 3.11 or newer on PATH.
For experimental CPU inference on Linux x86-64 with AVX2, configure the
tokens and use `pwsh stack.ps1 up -CpuOnly -Wait` or
`bash stack.sh up --cpu-only --wait`. Allow 8 GiB each for the model and API
plus Docker overhead. See [CPU limitations](scripts/README.md#cpu-only-mode).

**Check tables against the source before using their numbers.** Both CPU
and NVIDIA can merge columns or omit a row even when every page completes.
On a three-page form, both engines returned three columns instead of four
at 200 DPI and missed one of 19 rows at 250 DPI. Check headings, row counts,
amounts and totals. A higher DPI alone does not guarantee better results.

For the default NVIDIA mode, make your NVIDIA GPU visible to Docker using NVIDIA Container Toolkit on
Linux or Docker Desktop with the WSL 2 backend on Windows. vLLM requires
compute capability 7.5 or higher. Check Paddle layout support for your GPU
as well. Copy `.env.example` to `.env`, fill in the tokens and run the
command for your platform.

    pwsh stack.ps1 up -Wait     # Windows (PowerShell)
    bash stack.sh up --wait     # Linux / macOS

The launcher verifies the tokens, builds the images, starts the model server,
waits for it, lets the API calibrate itself against your GPU, then starts
MCP. The first run downloads the model and, by default, runs a quick
calibration with the balanced objective. When it finishes, the API answers
on `http://127.0.0.1:8020` with the web console already on it, and the MCP
endpoint on `http://127.0.0.1:8021/mcp`.

Use [GPU selection](scripts/README.md#gpu-selection) to choose one device or
try the experimental multi-GPU mode. It processes independent documents in
parallel. Each document stays on one worker and each GPU must fit its own
model. The group needs a separate internal credential.

`down` stops it again, `logs` follows it, `status` shows what is running —
[`cli.html`](guide/cli.html) covers the rest.

Already have archives and no GPU at hand? `pwsh stack.ps1 up -ArchiveOnly` /
`bash stack.sh up --archive-only` starts the stack without the model server:
nothing is recognized and no VRAM is allocated, but the console, the REST
`/storage/*` routes and the MCP storage tools read everything saved earlier
([archive-only mode](scripts/README.md#archive-only-mode)).

## 🖥️ How do I interact with it?

Open that address, register the API key once, and every option is on the
page: drop a document, parse it, and read the result beside the page it came
from — then carry the settings that worked into your own client.

<p align="center">
  <img src="assets/console-parse.png" alt="The Smart Document Manager web console showing a parsed PDF beside its rendered Markdown" width="900">
</p>

The second surface is an agent, and it needs no screen at all: with the MCP
server enabled and the skills installed, the same operations happen in
conversation. You say what you want, it picks the tool and fills in the
parameters.

<p align="center">
  <img src="assets/agent-parse.png" alt="An agent parsing a document through the MCP server and reporting what it found" width="600">
</p>

## 📚 Where do I learn more?

The `guide/` directory is a complete field guide you read in the browser —
six standalone pages that open straight from disk, no server or network
needed:

* [`getting-started.html`](guide/getting-started.html) — the first run end to
  end: the `.env`, the GPU prerequisites, `up`, connecting an agent,
  installing the skills, your first extraction.
* [`cli.html`](guide/cli.html) — the launcher commands: start, stop, logs,
  previewing a plan, recovering a stuck stack.
* [`environment.html`](guide/environment.html) — the `.env` file explained:
  every parameter, searchable, with the values worth changing first.
* [`architecture.html`](guide/architecture.html) — how the pieces fit
  together: API, model server, MCP, the agent skills and the optional archive.
* [`document-pipeline.html`](guide/document-pipeline.html) — how a page
  becomes labelled regions, recognized content and a reading order, and how
  to read the JSON it returns.
* [`rag-chunking.html`](guide/rag-chunking.html) — what the chunker does with
  a parse result: budgets, sections, protected blocks and provenance.

## 🤝 How can I contribute?

**The project is open source under [AGPL-3.0](LICENSE) and anyone who wants to
contribute is welcome.** The licence covers the code. The name "Smart Document
Manager (SDM)" and its logo belong to Federico Palma and are not licensed with
it. Contributions are accepted under the terms in
[CONTRIBUTING.md](CONTRIBUTING.md). One thing is worth saying up front,
though: it was built with very heavy use of AI coding agents, and it expects
you to work the same way.

So if you find a bug or want a feature, point the coding agent you prefer at
the repository before you write anything. `AGENTS.md`, the `guide/` pages and
the MCP server's own documentation resources exist precisely so that an agent
can read this codebase and work out what is really going on — which file,
which setting, which service. Then **open an issue** with what it found: how
to reproduce it, the trail it followed, what it believes the cause to be.

That is where the conversation starts, not where it ends. How a bug should be
fixed — or whether a feature belongs in the stack at all — gets decided
afterwards, in the issue. Send a pull request only once the issue is assigned
to you: unrequested pull requests may be closed without review, however good
they are.

On our side the project keeps moving, and two directions are already set. The
first is **following PaddleOCR and vLLM as they grow**, so that what lands
upstream becomes an option here rather than a reason to rewrite. The second
is **widening the hardware it runs on**, so that a consumer NVIDIA card is the
first accelerator it supports well rather than the only one. Anyone who wants
to push in either direction is especially welcome.

---

<p align="center">
  <strong>📄 HAPPY SMART DOCUMENT PARSING! 🔎</strong>
</p>
