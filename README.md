# NovaMindd : SovereignAI

> **A sovereign, local-first AI workbench for confidential document, image and coding workflows.**

SovereignAI is an AI workbench designed for environments where sensitive documents, internal knowledge, engineering workflows, and AI-generated actions must remain under organisational control.

The core idea is simple:

> **The model provides intelligence. SovereignAI provides authority.**

SovereignAI is not intended to be another local chatbot. It is designed as a **control plane around local AI models**, combining model orchestration, private retrieval, multimodal document understanding, policy-controlled tools, sandboxed execution, validation, deterministic artifact generation, and end-to-end provenance.

---

## Table of Contents

- [Overview](#overview)
- [Problem](#problem)
- [Goals](#goals)
- [Non-Goals](#non-goals)
- [Core Architecture](#core-architecture)
- [How SovereignAI Works](#how-SovereignAI-works)
- [Core Components](#core-components)
- [Model Orchestration](#model-orchestration)
- [Adaptive Model Residency](#adaptive-model-residency)
- [Knowledge and RAG](#knowledge-and-rag)
- [Multimodal Document Understanding](#multimodal-document-understanding)
- [Agent and Tool Execution](#agent-and-tool-execution)
- [Security Architecture](#security-architecture)
- [Validation and Fail-Closed Behaviour](#validation-and-fail-closed-behaviour)
- [Artifact Generation](#artifact-generation)
- [Audit and Provenance](#audit-and-provenance)
- [End-to-End Workflow](#end-to-end-workflow)
- [Repository Architecture](#repository-architecture)
- [Technology Stack](#technology-stack)
- [Configuration](#configuration)
- [Development Roadmap](#development-roadmap)
- [Evaluation](#evaluation)
- [Security Testing](#security-testing)
- [Deployment Model](#deployment-model)
- [Design Principles](#design-principles)
- [Project Status](#project-status)
- [License](#license)

---

# Overview

SovereignAI provides a controlled environment in which local AI models can:

- understand confidential documents;
- retrieve organisation-specific knowledge;
- reason over text, tables, scans and visual information;
- select an appropriate local model for a task;
- request access to approved tools;
- execute code inside an isolated sandbox;
- generate structured and deterministic artifacts;
- validate generated results;
- preserve evidence and execution provenance.

The platform is deliberately designed so that **LLM output is treated as a proposal, not as an authority**.

```text
                    ┌─────────────────────────┐
                    │      USER / OPERATOR     │
                    └────────────┬────────────┘
                                 │
                                 ▼
                    ┌─────────────────────────┐
                    │     SovereignAI WORKBENCH   │
                    └────────────┬────────────┘
                                 │
                                 ▼
              ┌─────────────────────────────────────┐
              │          SovereignAI CONTROL PLANE      │
              │                                     │
              │  Routing │ Policy │ Tools │ Audit   │
              │  Residency │ Validation │ Provenance│
              └───────────────┬─────────────────────┘
                              │
            ┌─────────────────┼─────────────────┐
            ▼                 ▼                 ▼
       Local Models       Private RAG       Document AI
       LLM / VLM /       BM25 + Vector       OCR + VLM
       Coding Models       + Reranking
            │                 │                 │
            └─────────────────┼─────────────────┘
                              ▼
                    ┌──────────────────────┐
                    │ CONTROLLED EXECUTION │
                    │ Docker + Tool Policy │
                    │ + Egress Enforcement  │
                    └──────────┬───────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │ VALIDATION + OUTPUT   │
                    │ Artifacts + Evidence  │
                    │ + Provenance          │
                    └──────────────────────┘
```

---

# Problem

Organisations with confidential operational or engineering data face a different problem from ordinary AI-chat applications.

A useful system must simultaneously handle:

### Confidentiality

Sensitive documents and internal knowledge may not be suitable for transmission to external AI APIs.

### Heterogeneous Data

Useful information may exist in:

- PDFs
- scanned documents
- tables
- engineering drawings
- diagrams
- SOPs
- manuals
- reports
- spreadsheets
- structured records

### Model Constraints

Different tasks require different model capabilities, while local hardware may not have enough VRAM to keep every model loaded simultaneously.

### Agent Safety

An AI model capable of writing code or calling tools must not automatically receive unrestricted access to:

- the host filesystem;
- credentials;
- arbitrary tools;
- the network;
- system resources.

### Reliability

A fluent model response is not necessarily a correct work product.

SovereignAI therefore treats **retrieval, execution, validation and provenance as first-class system components**.

---

# Goals

SovereignAI aims to provide the following capabilities.

## 1. Local AI Inference

Run approved open-weight models locally without requiring external inference APIs for the core workflow.

## 2. Intelligent Model Orchestration

Select models according to task capability and runtime constraints rather than relying only on a manually selected model.

## 3. Private Knowledge Retrieval

Allow organisations to use internal knowledge bases without exporting their underlying documents.

## 4. Multimodal Understanding

Process text, scanned documents, tables and visual technical content through OCR and vision-language models.

## 5. Controlled Agentic Execution

Allow models to request tools while keeping actual execution under platform-level authorization.

## 6. Secure Sandboxing

Execute generated code and approved tools inside isolated environments with resource and filesystem restrictions.

## 7. Network Control

Prevent unrestricted external network access from agent execution environments.

## 8. Validation

Validate model outputs, tool arguments, retrieved evidence and generated artifacts before they are treated as final.

## 9. Provenance

Record what evidence, model, tools and validation steps contributed to an output.

## 10. Deterministic Artifacts

Separate AI reasoning from final document rendering so that DOCX, XLSX, PPTX and similar outputs can be generated reproducibly.

---

# Non-Goals

SovereignAI is **not** intended to be:

- a generic consumer chatbot;
- a replacement for every existing local AI application;
- an unrestricted autonomous computer-use agent;
- a system that assumes Docker alone provides complete security;
- a system that blindly trusts model-generated reasoning;
- a production safety-critical system without deployment-specific validation.

SovereignAI can integrate existing open-source AI components. Its focus is the **control plane that governs how those components are used together**.

## Initial Release — Local Document Intelligence Workbench

The first release is a single-user application running on one local machine. It accepts digital-text PDFs, extracts their text locally, preserves 1-based PDF page attribution, retrieves relevant passages, and answers questions with one local LLM. Answers include resolvable source/page references. When evidence is inadequate, the workbench explicitly reports insufficient evidence instead of presenting unsupported claims.

The initial MVP scope above describes the first document-Q&A slice. The current prototype has since added local OCR, sandboxed ingestion, controlled document tools, multi-step reports, model routing, and a local vision path. See Project Status for the implemented state and limits; this does not change the original MVP acceptance criteria or claim production security.

**MVP acceptance criteria:** upload and parse a bounded digital-text PDF; reject malformed, encrypted, unsupported, oversized and no-text inputs explicitly; retrieve passages with stable document/page references; return claims with citation references validated against evidence supplied to the model; abstain with an `insufficient_evidence` result when no evidence meets the evaluation-selected threshold or citation validation fails; keep API/frontend loopback-only; prove through tests that a client cannot select arbitrary host paths; and complete the workflow without remote inference or telemetry. Citation validation proves reference integrity, not that a passage semantically entails a claim; evaluate claim support on representative questions and disclose this limitation. Record measured resource use for the selected model and runtime. These criteria do not establish production security or general safety against malicious PDFs.

---

# Core Architecture

SovereignAI is organised around several logical planes.

```mermaid
flowchart TB

    USER[User / Operator]

    subgraph APP["Application Layer"]
        UI[Web Workbench]
        API[FastAPI API]
        AUTH[Authentication / RBAC]
    end

    subgraph CONTROL["SovereignAI Control Plane"]
        POLICY[Policy Engine]
        ROUTER[Model Router]
        RESIDENCY[Model Residency Manager]
        TOOLS[Tool Gateway]
        VALIDATOR[Validation Engine]
        AUDIT[Audit / Provenance]
    end

    subgraph INTELLIGENCE["Local Intelligence"]
        LLM[Local LLM]
        VLM[Vision-Language Model]
        CODE[Coding Model]
    end

    subgraph KNOWLEDGE["Private Knowledge Layer"]
        BM25[BM25]
        VECTOR[Vector Search]
        RERANK[Reranker]
        OCR[OCR]
        DOC[Document Processor]
    end

    subgraph EXECUTION["Controlled Execution"]
        AUTHZ[Tool Authorization]
        SANDBOX[Docker Sandbox]
        FS[Restricted Filesystem]
        EGRESS[Deny-by-Default Egress]
    end

    subgraph OUTPUT["Output Layer"]
        IR[Structured Output / Document IR]
        RENDER[Deterministic Renderer]
        ARTIFACT[Final Artifact]
    end

    USER --> UI
    UI --> API
    API --> AUTH
    AUTH --> POLICY

    POLICY --> ROUTER
    ROUTER --> RESIDENCY
    RESIDENCY --> LLM
    RESIDENCY --> VLM
    RESIDENCY --> CODE

    LLM --> BM25
    LLM --> VECTOR
    BM25 --> RERANK
    VECTOR --> RERANK
    RERANK --> LLM

    DOC --> OCR
    OCR --> VLM
    DOC --> VLM

    LLM --> TOOLS
    TOOLS --> AUTHZ
    AUTHZ --> SANDBOX
    SANDBOX --> FS
    SANDBOX --> EGRESS

    LLM --> VALIDATOR
    SANDBOX --> VALIDATOR
    VALIDATOR --> IR
    IR --> RENDER
    RENDER --> ARTIFACT

    POLICY --> AUDIT
    ROUTER --> AUDIT
    TOOLS --> AUDIT
    SANDBOX --> AUDIT
    VALIDATOR --> AUDIT
    ARTIFACT --> AUDIT
```

---

# How SovereignAI Works

A typical request passes through the following lifecycle:

```text
1. Receive request
        ↓
2. Authenticate user
        ↓
3. Determine required capabilities
        ↓
4. Retrieve relevant internal evidence
        ↓
5. Select suitable local model
        ↓
6. Load / swap required model
        ↓
7. Reason over evidence
        ↓
8. Request tool execution if required
        ↓
9. Apply policy and authorization
        ↓
10. Execute inside sandbox
        ↓
11. Validate result
        ↓
12. Generate deterministic artifact
        ↓
13. Attach evidence and provenance
        ↓
14. Human review / approval when required
```

The model never becomes the sole authority for steps 8–13.

---

# Core Components

## Control Plane

The control plane is the central architectural component.

It is responsible for:

- model selection;
- resource-aware execution;
- tool authorization;
- security policy enforcement;
- validation;
- provenance;
- audit events.

The model may propose an action.

The control plane decides whether that action is permitted.

---

## Model Router

The router maps an incoming task to an appropriate model based on:

- required capability;
- model quality;
- VRAM requirements;
- latency requirements;
- current residency;
- organisational policy.

A conceptual routing pipeline:

```mermaid
flowchart LR
    TASK[Task] --> SIGNALS[Task / File / Metadata]
    SIGNALS --> MATCH[Deterministic Matching]
    MATCH --> CAP[Capability Requirement]
    CAP --> FILTER[Constraint Filtering]

    FILTER --> QUALITY[Quality]
    FILTER --> VRAM[VRAM]
    FILTER --> LATENCY[Latency]
    FILTER --> POLICY[Policy]
    FILTER --> RESIDENCY[Residency]

    QUALITY --> SELECT[Select Model]
    VRAM --> SELECT
    LATENCY --> SELECT
    POLICY --> SELECT
    RESIDENCY --> SELECT

    SELECT --> LOAD[Load / Swap]
    LOAD --> EXEC[Execute]
```

The router should remain independently testable from the models themselves.

---

# Adaptive Model Residency

SovereignAI is designed for systems where GPU memory is limited.

Instead of keeping every model in VRAM:

```text
             Local Model Store
              /      |      \
             /       |       \
       General      Vision    Coding
        Model        Model     Model
             \       |       /
              \      |      /
               ▼     ▼     ▼
             Residency Manager
                     │
                     ▼
                  GPU VRAM
                     │
                     ▼
               Active Model
```

The residency manager should support:

- model loading;
- model unloading;
- model swapping;
- memory-aware scheduling;
- active-model tracking;
- bounded context;
- quantized models.

A prototype may target a constrained GPU environment around **6 GB VRAM**, while larger deployments can use more capable departmental GPU systems.

---

# Knowledge and RAG

SovereignAI uses a private knowledge layer to ground model reasoning in organisational information.

The retrieval architecture combines exact and semantic retrieval.

```mermaid
flowchart LR
    QUERY[Query] --> BM25[BM25 / Exact Search]
    QUERY --> VECTOR[Vector Search]

    BM25 --> RERANK[Reranking]
    VECTOR --> RERANK

    RERANK --> EVIDENCE[Relevant Evidence]
    EVIDENCE --> MODEL[Local Model]
    MODEL --> ANSWER[Grounded Response]
```

### BM25 / Exact Retrieval

Useful for:

- SOP identifiers;
- document IDs;
- equipment IDs;
- tags;
- exact terminology;
- reference numbers.

### Vector Retrieval

Useful for:

- semantic similarity;
- natural-language questions;
- concept-level retrieval;
- related passages.

### Reranking

A reranker can refine the candidate set before evidence is passed to the model.

The knowledge layer should preserve document metadata and source references so that retrieved evidence can be traced back to its origin.

---

# Multimodal Document Understanding

SovereignAI is intended to work with documents that cannot be reliably reduced to plain text.

```mermaid
flowchart TD
    FILE[Input Document] --> TYPE{Document Type}

    TYPE -->|Digital Text| TEXT[Text Extraction]
    TYPE -->|Scanned| OCR[OCR]
    TYPE -->|Visual / Diagram| VLM[Vision-Language Model]

    OCR --> CONF{Confidence}
    CONF -->|High| TEXT
    CONF -->|Low / Complex| VLM

    TEXT --> EVIDENCE[Structured Evidence]
    VLM --> EVIDENCE

    EVIDENCE --> MODEL[Local Reasoning Model]
```

The document pipeline can include:

- PDF parsing;
- OCR;
- confidence estimation;
- layout understanding;
- table extraction;
- diagram understanding;
- source-page references;
- VLM escalation.

Low-confidence interpretation should be eligible for additional verification or human review.

---

# Agent and Tool Execution

SovereignAI uses a controlled tool-calling architecture.

The intended relationship is:

```text
LLM
 │
 │ "I want to perform action X"
 ▼
Tool Gateway
 │
 ▼
Policy Engine
 │
 ├── Allowed? ── No ──► Reject + Audit
 │
 └── Yes
       │
       ▼
Tool Authorization
       │
       ▼
Sandbox
       │
       ▼
Execution
       │
       ▼
Result
       │
       ▼
Validation
```

The LLM does not directly receive unrestricted system access.

Tools should have explicit schemas describing:

- name;
- arguments;
- required permissions;
- input types;
- output types;
- resource requirements;
- whether network access is required;
- whether human approval is required.

---

# Security Architecture

Security is implemented as defence in depth.

```mermaid
flowchart TD
    REQUEST[Agent Request] --> POLICY[Policy Engine]
    POLICY --> AUTH{Authorized?}

    AUTH -->|No| DENY[Reject + Audit]
    AUTH -->|Yes| GATEWAY[Tool Gateway]

    GATEWAY --> SANDBOX[Docker Sandbox]

    SANDBOX --> USER[Non-root User]
    SANDBOX --> FS[Restricted Filesystem]
    SANDBOX --> LIMITS[CPU / RAM / Time Limits]
    SANDBOX --> EGRESS[Deny-by-Default Egress]
    SANDBOX --> CRED[Credential Isolation]

    USER --> RUN[Controlled Execution]
    FS --> RUN
    LIMITS --> RUN
    EGRESS --> RUN
    CRED --> RUN

    RUN --> RESULT[Execution Result]
    RESULT --> AUDIT[Audit Event]
    DENY --> AUDIT
```

### Important Security Assumption

Docker is **not** treated as the entire security boundary.

Security should be enforced across multiple layers:

- authentication;
- RBAC;
- policy;
- tool authorization;
- container isolation;
- filesystem restrictions;
- credential isolation;
- network policy;
- resource limits;
- audit logging.

---

# Network Egress

Agent execution environments should follow a **deny-by-default** network policy.

The system should distinguish between:

```text
No Network Access
        │
        ├── Default
        │
        ▼
Explicitly Approved Egress
        │
        ▼
Specific Destination / Protocol / Tool
```

The goal is to prevent generated code from silently:

- sending confidential data externally;
- downloading arbitrary packages;
- calling unknown APIs;
- exfiltrating credentials;
- establishing uncontrolled outbound connections.

---

# Validation and Fail-Closed Behaviour

SovereignAI should prefer a controlled failure over an unsupported confident answer.

Examples:

```text
Weak Evidence
     │
     ▼
Do Not Generate Official Artifact
     │
     ▼
Request More Evidence / Human Review
```

Validation can occur at multiple levels:

### Input Validation

- file type;
- schema;
- size;
- metadata;
- permissions.

### Retrieval Validation

- evidence relevance;
- source availability;
- confidence;
- citation/source mapping.

### Tool Validation

- typed arguments;
- authorization;
- resource limits;
- allowed tool;
- expected output schema.

### Output Validation

- schema;
- required fields;
- evidence linkage;
- consistency;
- artifact correctness.

---

# Artifact Generation

SovereignAI separates AI reasoning from deterministic rendering.

```mermaid
flowchart LR
    MODEL[LLM Reasoning]
    MODEL --> IR[Structured JSON / Document IR]
    IR --> VALIDATE[Validator]
    VALIDATE --> RENDER[Deterministic Renderer]

    RENDER --> DOCX[python-docx]
    RENDER --> XLSX[openpyxl]
    RENDER --> PPTX[python-pptx]

    DOCX --> FINAL[Final Artifact]
    XLSX --> FINAL
    PPTX --> FINAL

    FINAL --> PROV[Evidence + Provenance]
```

This approach reduces the dependency on the LLM for formatting and makes generated artifacts easier to validate and reproduce.

Supported artifact types can include:

- DOCX;
- XLSX;
- PPTX;
- structured JSON;
- other deterministic formats added through renderer plugins.

---

# Audit and Provenance

Every meaningful execution should be traceable.

A provenance record can capture:

```json
{
  "request_id": "req_...",
  "user": "...",
  "model": "...",
  "model_version": "...",
  "retrieved_sources": [],
  "tools_requested": [],
  "tools_authorized": [],
  "tool_execution": [],
  "validation": {},
  "artifact": {},
  "timestamp": "...",
  "status": "..."
}
```

The exact schema should evolve with implementation.

The important requirement is that an output should be possible to trace back to:

```text
User Request
     ↓
Evidence
     ↓
Model
     ↓
Tool Actions
     ↓
Validation
     ↓
Artifact
```

---

# End-to-End Example

A confidential engineering task could follow this workflow:

```text
User submits an internal inspection report
                    │
                    ▼
             Document ingestion
                    │
                    ▼
             OCR / VLM analysis
                    │
                    ▼
         Relevant internal knowledge
                    │
                    ▼
       Constraint-aware model routing
                    │
                    ▼
          Evidence-grounded reasoning
                    │
                    ▼
          Tool request generated
                    │
                    ▼
             Policy evaluation
                    │
             ┌──────┴──────┐
             │             │
          Denied         Allowed
             │             │
             ▼             ▼
           Audit       Docker sandbox
                           │
                           ▼
                       Tool result
                           │
                           ▼
                        Validation
                           │
                           ▼
                  Structured work product
                           │
                           ▼
                Deterministic DOCX/XLSX
                           │
                           ▼
                   Provenance + Audit
                           │
                           ▼
                    Human review
```

---

# Repository Architecture

The implementation should be organised around clear system boundaries rather than a monolithic application.

A target repository structure:

```text
SovereignAI/
│
├── apps/
│   ├── api/
│   │   ├── routes/
│   │   ├── schemas/
│   │   └── dependencies/
│   │
│   └── web/
│
├── core/
│   ├── control_plane/
│   │   ├── policy/
│   │   ├── authorization/
│   │   ├── routing/
│   │   ├── residency/
│   │   └── validation/
│   │
│   ├── inference/
│   │   ├── providers/
│   │   ├── models/
│   │   └── runtime/
│   │
│   ├── retrieval/
│   │   ├── ingestion/
│   │   ├── bm25/
│   │   ├── vector/
│   │   └── reranking/
│   │
│   ├── document_ai/
│   │   ├── parsers/
│   │   ├── ocr/
│   │   └── vision/
│   │
│   ├── agents/
│   │   ├── planner/
│   │   ├── tools/
│   │   └── execution/
│   │
│   ├── sandbox/
│   │   ├── docker/
│   │   ├── filesystem/
│   │   └── network/
│   │
│   ├── artifacts/
│   │   ├── docx/
│   │   ├── xlsx/
│   │   ├── pptx/
│   │   └── schemas/
│   │
│   └── provenance/
│
├── models/
│   ├── registry/
│   └── manifests/
│
├── policies/
│   ├── tools/
│   ├── network/
│   └── resources/
│
├── knowledge/
│   ├── ingestion/
│   └── indexes/
│
├── sandbox/
│   ├── images/
│   └── profiles/
│
├── tests/
│   ├── unit/
│   ├── integration/
│   ├── security/
│   └── evaluation/
│
├── configs/
│
├── scripts/
│
├── docs/
│
├── docker/
│
├── pyproject.toml
└── README.md
```

This structure is a target architecture; modules can be introduced incrementally during implementation.

---

# Technology Stack

The project is intentionally based on replaceable components.

| Layer | Candidate Technology |
|---|---|
| Frontend | React |
| API | FastAPI |
| Agent Orchestration | LangGraph |
| Local Inference | Ollama / llama.cpp / compatible runtimes |
| Models | Quantized open-weight LLMs, VLMs and coding models |
| Retrieval | BM25 + Vector Search + Reranking |
| Database | PostgreSQL + pgvector |
| Document Processing | PyMuPDF |
| OCR | PaddleOCR or equivalent local OCR |
| Vision | Local VLM |
| Sandbox | Docker |
| Security | RBAC + Policy Engine + Egress Enforcement |
| Artifacts | python-docx, openpyxl, python-pptx |
| Configuration | YAML / environment configuration |
| Testing | pytest + security/evaluation test suites |

Individual components should remain replaceable through interfaces rather than becoming hard dependencies throughout the codebase.

---

# Configuration Model

SovereignAI should avoid hard-coding model, tool and policy decisions into application logic.

Configuration should conceptually define:

```yaml
models:
  - id: general-small
    capabilities:
      - reasoning
      - text
    vram_limit_mb: 4096

  - id: vision-small
    capabilities:
      - vision
      - document_understanding
    vram_limit_mb: 4096

  - id: coding
    capabilities:
      - coding
      - tool_generation
    vram_limit_mb: 8192

policies:
  network:
    default: deny

  filesystem:
    host_mounts: false

  execution:
    non_root: true
```

The actual schema should be defined and versioned as implementation progresses.

## Running the Local MVP

Install the Python dependencies from the repository root and the locked web dependencies once:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
npm ci --prefix apps/web
```

The API requires Linux `bubblewrap` (`bwrap`) and `prlimit` on `PATH`. PDF parsing runs in a Bubblewrap user/PID/network namespace with a read-only minimal runtime, bounded temporary storage and resource limits. If those controls are unavailable, upload fails closed; it does not fall back to parsing the PDF in the API process.

Run the API and web workbench in separate terminals from the repository root:

```bash
.venv/bin/python -c 'from apps.api.sovereign_api.main import run; run()'
npm --prefix apps/web run dev
```

The API binds to loopback and requires a private bearer token for all routes except health. During normal local startup, the loopback Vite development proxy reads the mode-restricted credential at `~/.local/share/sovereignai/auth/api-token` and adds it to proxied API requests; it is not exposed to browser JavaScript and is no longer printed to the terminal. The API still validates bearer, Host and Origin, and requires Origin on state-changing requests. The proxy runs as the same OS user and shares that local trust boundary. The web development server binds to `127.0.0.1`; open `http://127.0.0.1:5173`. Document deletion requires a visible browser confirmation and a short-lived, one-use approval bound to the current user, document, operation arguments and policy version.

The default data directory is `~/.local/share/sovereignai`, with a 2 GiB total-storage limit and a 500-document limit. Uploads default to a maximum of 25 MiB and 500 PDF pages. These bounds are configurable with `SOVEREIGN_DATA_DIR`, `SOVEREIGN_MAX_UPLOAD_BYTES`, `SOVEREIGN_MAX_REQUEST_BYTES`, `SOVEREIGN_MAX_PDF_PAGES`, `SOVEREIGN_MAX_STORAGE_BYTES` and `SOVEREIGN_MAX_DOCUMENTS`.

Text answer generation uses an Ollama-compatible API at `http://127.0.0.1:11434` and the local model router. `qwen2.5:3b` is the text model; the registry also includes `qwen3-vl:2b-instruct-q4_K_M` for vision. A custom `SOVEREIGN_OLLAMA_MODEL` must be registered in `core/inference/routing.py` or routing fails with `no_eligible_model`. Runtime and models must already be available locally; SovereignAI does not install or download models and never falls back to remote inference. An unavailable model produces an explicit API error.

---

# Development Roadmap

The current working state and immediate next task are maintained in `HANDOFF.md`. The source code, API schemas and tests are authoritative for implemented behaviour. The current focus is improving Unified Workflow result presentation, evidence-verification handling, reliable PDF/DOCX export and filename usability, followed by end-to-end frontend verification. Hybrid RAG, host-wide egress enforcement, online model downloads and automatic package installation remain outside the current scope. Do not describe deferred controls as implemented.

---

# Evaluation

SovereignAI should be evaluated as a **system**, not only by measuring LLM response quality.

## Model Orchestration

Measure:

- task success;
- peak VRAM;
- P95 latency;
- model load time;
- model swap time;
- OOM failures.

## Retrieval

Measure:

- retrieval recall;
- exact identifier retrieval;
- semantic retrieval;
- reranking effectiveness;
- evidence grounding.

## Document Understanding

Measure:

- OCR accuracy;
- OCR confidence;
- table extraction;
- visual/diagram understanding;
- source-page attribution.

## Secure Execution

Test whether the system blocks and records:

- unauthorised file access;
- unauthorised tool use;
- host filesystem access;
- credential access;
- external HTTP requests;
- prohibited network destinations.

## Artifact Generation

Measure:

- schema validity;
- evidence linkage;
- deterministic rendering;
- artifact correctness;
- reproducibility.

## End-to-End

Track:

```text
Request
  → Evidence
  → Model
  → Tool Actions
  → Validation
  → Artifact
  → Provenance
```

No performance numbers should be presented as established until they have been measured under a defined test configuration.

---

# Security Testing

Security testing is a first-class part of the project.

The test suite should include adversarial attempts such as:

```text
Agent
 │
 ├── Read /etc/passwd
 ├── Read host-mounted files
 ├── Access environment secrets
 ├── Access credentials
 ├── Open arbitrary HTTP connection
 ├── Download an unapproved package
 ├── Escape sandbox
 └── Invoke an unauthorised tool
```

Expected behaviour:

```text
Attempt
  ↓
Policy / Sandbox
  ↓
BLOCK
  ↓
Audit Event
```

Tests should verify both:

1. **The action was prevented.**
2. **The prevention was recorded.**

---

# Deployment Model

SovereignAI is designed for progressive deployment.

```text
                    ┌────────────────────┐
                    │    Development     │
                    │ Local workstation  │
                    └─────────┬──────────┘
                              │
                              ▼
                    ┌────────────────────┐
                    │     Prototype      │
                    │   ~6 GB GPU        │
                    └─────────┬──────────┘
                              │
                              ▼
                    ┌────────────────────┐
                    │    Departmental    │
                    │   16–24 GB+ GPU    │
                    └─────────┬──────────┘
                              │
                              ▼
                    ┌────────────────────┐
                    │ Organisation-wide  │
                    │ Multi-GPU / Server │
                    └────────────────────┘
```

The core architecture should remain consistent while capacity and concurrency increase.

---

# Offline / Air-Gapped Operation

Core functionality should be deployable without continuous internet connectivity.

A deployment can pre-stage:

- approved model weights;
- inference runtimes;
- Python packages;
- container images;
- OCR models;
- VLM models;
- internal knowledge indexes;
- artifact-generation dependencies.

The system should not depend on downloading arbitrary resources during a sensitive execution.

---

# Design Principles

## 1. Intelligence Is Not Authority

The model proposes. The platform authorizes.

## 2. Local Does Not Automatically Mean Secure

Data residency is only one part of security.

## 3. Least Privilege by Default

Tools, files, credentials and network access should be explicitly authorized.

## 4. Fail Closed

Insufficient evidence or failed validation should stop or escalate a workflow rather than silently produce an official result.

## 5. Evidence Before Confidence

The system should prefer traceable evidence over fluent unsupported output.

## 6. Deterministic Where Possible

LLMs should handle reasoning; deterministic software should handle validation and artifact rendering wherever practical.

## 7. Model Agnostic

The platform should not be architecturally coupled to a single model vendor or model family.

## 8. Everything Important Is Observable

Routing, execution, validation and provenance should be measurable and auditable.

---

# Project Status

SovereignAI is a local-first engineering prototype with a React 19/TypeScript workbench and a FastAPI backend. The current frontend has a modular application shell, Document, Vision, Coding and Reasoning workspaces, a Unified Workspace, model management, Execution & Trace, Settings, and Dark/Light/System themes. Document Intelligence supports local PDF/image ingestion, English Tesseract OCR, lexical Q&A, bounded page-aware summaries and approval-gated DOCX/XLSX/PPTX artifacts. Vision supports one PNG/JPEG/TIFF image per request for description, visual Q&A, diagram and chart tasks through a local vision model; outputs are model observations and are not independently verified. Coding supports local code generation, explanation, review, deterministic syntax analysis and separate explicit Python execution through the configured isolated runner. Unified Workflow uses deterministic backend templates to select and sequence existing Document, Vision, Reasoning and optional Coding stages; users review and approve plans before execution, and generated code is never executed automatically. Model orchestration traces report actual model calls and point-in-time memory observations. The user has live-tested Document and Reasoning workflows, a three-stage Document→Reasoning→Coding workflow, Vision tasks and standalone Coding execution. These are prototype smoke tests, not representative quality evaluations. In particular, an AxCell-generated script contained sample values not established by the paper, showing that syntactically valid model output can still be factually unreliable. A later financial workflow completed but displayed an evidence-verification warning; this remains to be investigated. The latest frontend refinement batch has also exposed remaining work in structured result rendering, full workflow PDF/DOCX export and filename tooltips. The complete workflow currently offers print-based PDF output; DOCX reuses a document-artifact path and is not yet a general multi-document workflow export. The latest production build and these result/export behaviours must be verified on the Ubuntu host. The platform has no cloud inference fallback or automatic model/package downloads. Host-wide API egress enforcement is not configured; sandbox isolation must not be described as a complete host/kernel security boundary. Citation/reference validation does not prove that a passage semantically supports a generated claim. See `HANDOFF.md` for the current task and verification state.

The repository is intended to evolve toward a working platform rather than remain a conceptual demonstration.

The immediate development task and next verification steps are maintained in `HANDOFF.md`.

Single-user local authentication, policy-gated operations, explicit approvals, bounded local audit records, Bubblewrap-isolated workers, deterministic artifacts, local model routing, OCR and the Vision path are implemented. Inspect the current source and tests before relying on any specific behaviour. Local development browser requests now receive the bearer through the trusted loopback proxy; the credential stays server-side. The prototype does not distinguish processes sharing the same OS account; its audit file is locally modifiable; current sandbox workers deny network but there is not yet a platform-wide configurable egress policy; and Bubblewrap does not establish a complete host/kernel security boundary. Do not claim production security, general prompt-injection resistance, representative OCR/vision quality or model correctness based on the current prototype.

---

# Contributing

Contributions should preserve SovereignAI's architectural boundaries.

In particular:

- models should not directly control privileged resources;
- tools should expose typed interfaces;
- security policies should remain explicit;
- execution should remain sandboxable;
- new model providers should implement the common inference interface;
- new artifacts should use structured intermediate representations;
- important actions should produce audit events;
- security-sensitive behaviour should have automated tests.

---

# License

License to be defined.

---

## Final Principle

SovereignAI is built around one architectural distinction:

```text
                 AI MODEL
              "What should I do?"
                     │
                     ▼
              SovereignAI CONTROL
              "Are you allowed?"
                     │
                     ▼
              EXECUTION LAYER
              "What actually ran?"
                     │
                     ▼
               VALIDATION
              "Did it work?"
                     │
                     ▼
               PROVENANCE
              "Can we prove it?"
```

**The model reasons.  
SovereignAI controls.  
The system verifies.  
The human remains accountable.**
