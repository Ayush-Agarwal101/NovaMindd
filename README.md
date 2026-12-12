# SovereignAI

> **A sovereign, local-first AI execution platform for confidential industrial and document workflows.**

SovereignAI is a local-first AI workbench for environments where sensitive documents, internal knowledge, engineering workflows and AI-driven actions must remain under organisational control.

> **The model provides intelligence. SovereignAI provides authority.**

SovereignAI places typed workflow orchestration, private hybrid retrieval, human-in-the-loop approvals, isolated sandbox execution, output validation and three-layer local observability around local models served by Ollama.

## The Problem

Confidential industrial and engineering workflows combine requirements that ordinary AI-chat applications do not address together:

- **Confidentiality:** Internal reports, operating procedures, manuals and engineering records should not be sent to external inference APIs by default.
- **Heterogeneous information:** Operational knowledge spans digital PDFs, scanned pages, tables, charts/diagrams and multiple related documents.
- **Constrained model resources:** Different tasks need different models (text, vision, coding, embeddings), while local hardware may not fit every model in VRAM at once.
- **Controlled actions:** Model-generated code or destructive actions must not execute without explicit authorization and isolation.
- **Reliable work products:** Fluent model output still requires source citations, schema/grounding validation and traceable execution history.

## What SovereignAI Does

| Capability | What it does |
|---|---|
| Local model orchestration | Routes `document`, `vision`, `coding` and `reasoning` tasks via `ModelRouter` using capability metadata, host resource budgets and live Ollama `/api/ps` residency. |
| Private hybrid retrieval | Combines BM25 lexical ranking with local SQLite float32 cosine similarity, Reciprocal Rank Fusion (`RRF_K = 60`), LLM reranking (enabled by default when a Document model is available) and global multi-document ranking (`retrieve_many`). |
| Structure-aware document AI | Extracts PDF text, visual regions and Tesseract OCR in a Bubblewrap sandbox, detects document hierarchy and adapts full-document summarisation strategies. |
| Multimodal vision analysis | Validates and analyzes uploaded images and PDF diagrams/charts through local vision-language models. |
| Human-approved & sandboxed execution | Separates code generation from explicit human-approved execution in rootless Docker with Bubblewrap fallback. |
| Deterministic deliverables | Validates `ArtifactIR` citations and grounding on a selected document to render DOCX, XLSX and PPTX artifacts, and exports Document, Reasoning and Unified Workflow reports to PDF and DOCX. |
| Three-layer privacy-first observability | Separates always-on Security Audit, opt-in metadata-only Operational Diagnostics and explicit opt-in Detailed Execution Capture in local storage. |

## Demo

<!-- TODO: Add a link to the complete SovereignAI demonstration video. -->
<!-- TODO: Add a short annotated execution walkthrough using a real SovereignAI session. -->
<!-- TODO: Add a screenshot of the main workbench. -->
<!-- TODO: Add a screenshot showing multi-document retrieval with source references. -->
<!-- TODO: Add a screenshot showing a permitted/approved and a rejected execution request with their outcomes. -->
<!-- TODO: Add a screenshot of a generated artifact alongside its execution trace. -->

## System Architecture

SovereignAI connects a 9-workspace React workbench, a FastAPI control-plane API, an acyclic dependency-staged Unified Workflow orchestrator, local Ollama inference, isolated Bubblewrap/Docker workers and local SQLite + JSON/JSONL persistence.

```mermaid
flowchart TB
    UI[React Workbench] --> API[FastAPI API + Auth & Approvals]
    API --> WF[Unified Workflow Orchestrator]
    API --> ROUTER[ModelRouter & Residency]
    WF --> ROUTER
    WF --> RET
    ROUTER --> OLLAMA["Ollama LLMs / VLM / Coding"]
    API --> EMB["Ollama Embedding Model"]

    API --> DOC["Sandboxed PDF/OCR & Structure"]
    DOC --> RET["Global Hybrid Retrieval<br/>BM25 + SQLite Embeddings"]
    EMB --> RET

    API --> SANDBOX["PreferredCodingRunner<br/>Rootless Docker / Bubblewrap"]
    API --> ART["ArtifactIR Validator &<br/>DOCX / XLSX / PPTX / PDF Export"]
    API --> OBS["3-Layer Observability<br/>Audit · Diagnostics · Capture"]
    OBS --> STORE[(Local Private Storage)]
    DOC --> STORE
```

### Authority boundary & data residency

- **Authority boundary:** Models propose plans, code and structured drafts; the platform enforces input limits, `AuthorizationGate`, one-use `HumanApprovalService` tokens, sandbox isolation and citation/grounding validation.
- **Inference & embeddings:** Generation routes through `ModelRouter` to Ollama (`http://127.0.0.1:11434` by default); embeddings call `OllamaProvider.embed` directly. Non-loopback Ollama origins require HTTPS via `SOVEREIGN_OLLAMA_BASE_URL` (this guards application-managed Ollama egress, not host-wide network traffic).
- **Local persistence:** Documents, structure hints, approvals, artifacts and observability logs live in `0700`/`0600` directories under `~/.local/share/sovereignai` (or `SOVEREIGN_DATA_DIR`), with chunk embeddings in local SQLite (`retrieval/chunks.sqlite3`).
- **External services:** None are required during normal operation. Initial setup requires downloading packages, system binaries (`bwrap`, `tesseract`) and Ollama weights unless pre-staged.

## Installation & Quick Start

### Platform Support

- **Linux (Primary):** Supported directly. Sandboxed PDF/OCR parsing, image validation and fallback coding execution require Linux namespaces via Bubblewrap (`bwrap`).
- **Windows via WSL2 (Ubuntu):** Expected to work by running the full stack inside WSL2; clean-machine verification is pending:
  1. Install WSL2 with Ubuntu (`wsl --install -d Ubuntu`) and keep the repository inside the WSL Linux filesystem (not `/mnt/c`) for permissions and I/O performance.
  2. Inside Ubuntu, install Python `3.12`, Node.js, `bubblewrap` and `tesseract-ocr`.
  3. Install and run Ollama inside WSL2 on `http://127.0.0.1:11434`.
  4. Follow the Quick Start commands below inside WSL2.
  <!-- TODO: Confirm the WSL2 setup on a clean Windows machine. -->
  <!-- TODO: Verify whether a Windows-host Ollama is reachable from WSL2 (e.g. via mirrored networking on loopback) and document it. -->
  <!-- TODO: Verify GPU acceleration for Ollama inside WSL2 and document requirements. -->
- **Native Windows & macOS:** Not supported yet because PDF/OCR and image validation require Bubblewrap (`bwrap`). See [Future_Enhancements.md](Future_Enhancements.md).

### Prerequisites

- Python `3.12` (`>=3.12,<3.13`), Node.js & npm.
- Linux `bubblewrap` (`bwrap`) and `tesseract-ocr` (`eng` traineddata); optional rootless Docker for Docker-backed coding execution.
- Local Ollama (`http://127.0.0.1:11434`) with the configured default models:

```bash
ollama pull qwen2.5:3b
ollama pull qwen3-vl:2b-instruct-q4_K_M
ollama pull qwen2.5-coder:7b
ollama pull qwen3-embedding:0.6b
```

<!-- TODO: Document verified minimum/recommended CPU, RAM and GPU VRAM requirements from a clean-machine test run. -->

### Quick Start

```bash
# Backend setup
python3.12 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# Frontend setup
npm --prefix apps/web install

# Start Ollama (if needed), FastAPI backend (127.0.0.1:8000), and Vite workbench (127.0.0.1:5173)
./start_sovereign.sh
```

Use `./start_sovereign.sh --no-browser` for headless startup.

## Technical Implementation

### Model orchestration & residency awareness

`ModelRouter` (`core/inference/routing.py`) selects a local model per pipeline (`document`, `vision`, `coding`, `reasoning`) by checking user defaults in `PlatformSettingsStore`, matching `ModelRegistry` capabilities/latency tiers, checking `HostResources` budgets and inspecting live Ollama availability (`/api/tags`) and residency (`/api/ps` via `OllamaResidency`).

### Document processing, structure & global hybrid retrieval

- **Sandboxed extraction:** `SandboxedPDFParser` runs PyMuPDF and Tesseract OCR inside Bubblewrap (`--unshare-net`, bounded pages/memory/output) to extract page text, visual regions, PDF metadata, outline TOC and font-size/bold heading hints.
- **Structure & adaptive summary:** `detect_document_structure` builds a reliable/heuristic section tree (filtering repeated running headers), and `summarize_document` selects `direct_short`, `executive_summary_assisted`, `structured_sections` or `map_reduce_fallback` with support verification.
- **Global retrieval:** Text is normalised and split at section, paragraph, sentence and word boundaries (`1200` chars, `160` overlap). `HybridRetriever.retrieve_many` combines global BM25 with SQLite cosine search via RRF (`RRF_K = 60`) and Document-model LLM reranking (`SOVEREIGN_RETRIEVAL_RERANKING_ENABLED`, `True` by default when a Document model is available; falls back to RRF if disabled or invalid).

```mermaid
flowchart TB
    subgraph INGEST["Sandboxed Ingestion & Indexing"]
        FILE[PDF / Image] --> BWRAP[Bubblewrap Worker<br/>PyMuPDF + Tesseract]
        BWRAP --> STRUCT[Structure Detection &<br/>Boundary-Aware Chunks]
        STRUCT --> BM25_IDX[BM25 Token Index]
        STRUCT --> EMB_GEN[Ollama Embeddings] --> SQLITE[(SQLite chunks.sqlite3)]
    end

    subgraph RETRIEVAL["Global Multi-Document Retrieval"]
        QUERY[Query + 1..8 Doc IDs] --> LEX[Global BM25]
        QUERY --> SEM[Global Cosine]
        LEX --> RRF["Global RRF (k=60)"]
        SEM --> RRF
        RRF --> RERANK["LLM Reranker<br/>(default on if Document model set)"] --> ANS[Answer + Citations]
    end
```

### Controlled execution & sandbox isolation

Generating, reviewing or explaining code never runs it. Executing Python requires a one-use human approval token and runs via `PreferredCodingRunner`, which prefers rootless Docker (`--network=none`) and falls back to Bubblewrap with bounded files, memory and timeouts. Workflow plans, document deletion, artifact rendering and model removal also require explicit approvals.

```mermaid
flowchart TD
    REQ[Code Execution Request] --> AUTHZ[AuthorizationGate]
    AUTHZ --> APPROVE{Human Approval Valid?}
    APPROVE -->|No| DENY[Reject + Security Audit]
    APPROVE -->|Yes| RUNNER{Rootless Docker Available?}
    RUNNER -->|Yes| DOCKER[Rootless Docker Sandbox]
    RUNNER -->|No| BWRAP[Bubblewrap Sandbox]
    DOCKER --> VALIDATE[Validate Status & Bounds] --> RECORD[Record Audit & Diagnostics]
    BWRAP --> VALIDATE
```

### Validation & deterministic deliverables

Inputs, JSON model schemas, retrieval citations and grounding checks are validated before output. Structured deliverables (`ArtifactIR`) render deterministically to **DOCX, XLSX and PPTX** (`python-docx`, `openpyxl`, `python-pptx`); workspace reports also export directly to **PDF** (PyMuPDF) and **DOCX**.

```mermaid
flowchart LR
    DOC[Selected Document] --> IR[Structured ArtifactIR<br/>DOCX · XLSX · PPTX]
    IR --> CITE[Citation & Grounding Checks]
    CITE --> APPROVE[Human Approval]
    APPROVE --> RENDER[python-docx · openpyxl · python-pptx]
    RENDER --> ART[Local Artifact Store + Provenance]
```

### Three-layer local observability

`core/control_plane/` separates local observability by principal:

1. **Security Audit (`audit.py`):** Always-on minimal security/control-plane metadata (`events.jsonl`).
2. **Operational Diagnostics (`diagnostics.py`):** Opt-in metadata-only stage timings, counts and error categories.
3. **Detailed Execution Capture (`execution_capture.py`):** Explicit opt-in prompts, raw responses and chunk previews (`off`, atomic one-shot `"next"`, `"always"`, or per-run), with separate deletion controls for captures vs all observability data.

## End-to-End Workflow

SovereignAI provides standalone workspaces plus an acyclic dependency-staged **Unified Workflow** (`core/agents/unified_workflow.py`) spanning Document, Vision, Coding and Reasoning stages:

```mermaid
flowchart LR
    PLAN[Propose DAG Plan<br/>up to 8 Docs / Images] --> APPROVE[Human Approval]
    APPROVE --> STAGES[Run Stages<br/>Global Multi-Doc · Vision · Reasoning · Coding]
    STAGES --> DELIVER[Validated Output /<br/>PDF · DOCX Report Export]
    DELIVER --> TRACE[Execution & Trace Timeline]
```

1. **Ingest:** Upload PDFs/images through the Bubblewrap extraction and SQLite indexing pipeline.
2. **Plan & approve:** Submit a task to `POST /api/workflows/plan` and explicitly approve the generated stage DAG.
3. **Execute stages:** Document stages run `HybridRetriever.retrieve_many` across all attached documents; Reasoning stages cite canonical `source_refs`; Coding stages are generation-only (sandbox execution runs separately in **Coding** with its own approval).
4. **Deliver & inspect:** Export Unified Workflow results to **PDF/DOCX** via `ReportExportActions` (or generate structured **DOCX/XLSX/PPTX** `ArtifactIR` deliverables from a selected document in **Document Intelligence**), then inspect chronological execution and grouped model traces in **Execution & Trace**.

## Technology Stack

SovereignAI integrates established local runtimes and libraries (`Ollama`, `SQLite`, `PyMuPDF`, `Tesseract`, `Bubblewrap`, `Docker`) under application-level routing, validation, approval and observability boundaries.

| Layer | Technology | What SovereignAI adds |
|---|---|---|
| Frontend | React 19, TypeScript, Vite | 9-workspace UI with light/dark themes and trace inspection |
| API | FastAPI, Uvicorn, Pydantic v2 | Auth, request/size limits, approval gates and multi-doc endpoints |
| Orchestration | Custom typed DAG planner | Acyclic stage validation, topological execution and provenance handoff |
| Local inference & embeddings | Ollama HTTP API | `ModelRouter`, `HostResources` budgets and `/api/ps` residency tracking |
| Retrieval & ranking | Custom BM25 + SQLite float32 vectors | Boundary-aware chunking, global `retrieve_many` RRF (`k=60`) and Document-model LLM reranking (`SOVEREIGN_RETRIEVAL_RERANKING_ENABLED`, default `True`) |
| Document processing & OCR | PyMuPDF + Tesseract OCR (`eng`) | Bubblewrap worker, structure detection and adaptive summarisation |
| Sandboxing | Rootless Docker + Bubblewrap (`bwrap`) | `PreferredCodingRunner` fallback and isolated PDF/image workers |
| Deliverables | `python-docx`, `openpyxl`, `python-pptx`, PyMuPDF | `ArtifactIR` citation/grounding checks (DOCX/XLSX/PPTX) & report export (PDF/DOCX) |
| Configuration & testing | `pydantic-settings`, `pytest`, `ruff`, `esbuild` | `SOVEREIGN_*` validation, security/evaluation suites and UI tests |

## Usage

1. Start the stack (`./start_sovereign.sh`) and open `http://127.0.0.1:5173`.
2. In **Document Intelligence**, upload PDFs/images. Select 1 document for single-doc Q&A or full-document summary, or check up to 8 documents for multi-document Q&A with document, page and section citations.
3. Use **Vision**, **Coding** (approval-gated execution), **Reasoning** or **Unified Workflow** for multi-stage tasks.
4. Render structured **DOCX/XLSX/PPTX** `ArtifactIR` deliverables from a selected document in **Document Intelligence**, or export **Document**, **Reasoning** and **Unified Workflow** outputs to **PDF/DOCX**.
5. Review chronological timelines and opt-in captures in **Execution & Trace**, and configure model defaults or privacy modes in **Settings**.

<!-- TODO: Add one representative user request and its actual output from the demonstration workflow. -->

## Configuration

Backend settings use `SOVEREIGN_*` environment variables (`apps/api/sovereign_api/config.py`, e.g., `SOVEREIGN_DATA_DIR`, `SOVEREIGN_OLLAMA_BASE_URL`, `SOVEREIGN_RETRIEVAL_RERANKING_ENABLED` and upload/storage limits). Persistent user preferences (default pipeline models, resource limits, diagnostics, detailed capture mode and Ollama egress policy) are stored in `platform-settings.json`.

## Repository Structure

```text
SovereignAI/
├── apps/
│   ├── api/sovereign_api/          # FastAPI routes, Pydantic schemas, config, middleware & local storage
│   └── web/                     # React/TypeScript/Vite workbench (9 workspaces) & esbuild UI tests
├── core/
│   ├── agents/                  # Unified workflow DAG planner, orchestration & artifact workflow
│   ├── artifacts/               # ArtifactIR, citation/grounding checks, DOCX/XLSX/PPTX/PDF renderers
│   ├── coding/                  # Coding pipeline, worker & PreferredCodingRunner (Docker/bwrap)
│   ├── control_plane/           # Auth, approvals, 3-layer observability, connectivity & settings
│   ├── document_ai/             # Sandboxed PDF/OCR worker, structure detection, summary & vision
│   ├── inference/               # OllamaProvider, ModelRouter, OllamaResidency & HostResources
│   ├── retrieval/               # Boundary-aware chunking, BM25, SQLite hybrid RRF & reranking
│   └── sandbox/                 # BubblewrapRunner & authenticated runner protocol
├── scripts/evaluate_local.py    # Local evaluation script
├── tests/                       # Backend unit, integration, security & evaluation pytest suites
├── start_sovereign.sh              # Local launcher (Ollama + FastAPI + Vite)
└── pyproject.toml               # Python dependencies, pytest & ruff configuration
```

## Evaluation & Testing

```bash
# Full backend suite
.venv/bin/pytest

# Focused document structure, summary, retrieval evaluation & multi-doc integration suites
.venv/bin/pytest tests/test_document_structure.py tests/test_document_summary.py tests/test_retrieval_evaluation.py tests/test_multi_doc_integration.py

# Backend lint
.venv/bin/ruff check .

# Frontend build & UI tests
npm --prefix apps/web run build
npm --prefix apps/web run test:multidoc
npm --prefix apps/web run test:trace
npm --prefix apps/web run test:render
```

<!-- TODO: Add tested hardware/software configuration and live Ollama benchmark results. -->
<!-- TODO: Add full-suite pytest totals and pass/fail results after a clean run. -->

## Roadmap

Planned work—including native Windows/macOS Docker sandboxing, PostgreSQL + `pgvector` persistence, multi-tenant RBAC, active VRAM eviction scheduling and layout-aware OCR—is tracked in [Future_Enhancements.md](Future_Enhancements.md).

## Limitations

- **Platform support:** Linux is the primary supported platform; Windows via WSL2 (Ubuntu) is expected to work by running the full stack inside WSL2 (clean-machine verification pending). Native Windows and macOS are not yet supported due to Bubblewrap (`bwrap`) requirements.
- **Authentication:** Single-principal local bearer-token auth (`LocalSessionIdentity`); no multi-tenant RBAC yet.
- **Audit logs:** Local JSONL files provide traceability, not cryptographically tamper-proof logging.
- **Multi-document scope:** Full-document summarisation (`summarize_document`) and `ArtifactIR` generation are currently single-document scoped.
- **Benchmarks:** Live Ollama and WSL2 clean-machine benchmarks are not yet recorded.

## License

<!-- TODO: Add the selected license and ensure the corresponding LICENSE file is present. -->

---

*The model reasons. SovereignAI governs execution. The system validates and records the result.*
