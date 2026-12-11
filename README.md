# AgentOps — AI Research & Workflow Agent

AgentOps reads a set of PDF documents and carries out a multi-step research task.

- It plans research questions and retrieves evidence with hybrid search.
- It runs deterministic analysis tools that extract figures, compare them across documents, compute changes and classify risks.
- It **verifies every finding against its sources** and writes a structured report.
- Every citation opens the exact passage and PDF page.

Each step is observable: decisions, retrieval queries, tool calls, verification
outcomes, retries and errors.

![Research workspace](docs/screenshots/research.png)

| Report with source panel | Workflow observability |
|---|---|
| ![Report](docs/screenshots/report-citation.png) | ![Observability](docs/screenshots/observability.png) |

## What it does

- **Document workspace.** Upload PDFs with size, type and page validation. Text is extracted
  page by page with PyMuPDF; headers and footers are removed; text is chunked page-aware and
  indexed in ChromaDB. Each document shows its status, metadata, page previews, extraction
  errors and flagged passages, and can be searched.
- **Research workspace.** Describe a task and select documents. An 8-step LangGraph
  workflow runs with a live stepper and an activity feed.
- **Reports.** Nine sections:
  - executive summary;
  - main findings (facts, computed analysis and interpretation, kept apart);
  - risks;
  - comparisons;
  - contradictions;
  - missing information;
  - limitations;
  - conclusion;
  - an evidence index.

  Rejected claims are listed separately, and the report exports to Markdown.
- **Observability.** Per-step durations, tool calls with arguments and results, retrieval
  scores, verification outcomes, fallbacks and errors. There is no chain-of-thought;
  events record actions only.
- **Retrieval Lab.** Test BM25, vector and hybrid (RRF) retrieval with scores and pages.
- **Provider abstraction.** Groq or any OpenAI-compatible server (Ollama, LM Studio,
  OpenRouter…), or a **clearly labelled deterministic demo mode** that needs no key and
  costs nothing.

## Quality and safety

The core of AgentOps is not the LLM; it is what surrounds it:

- **Evidence ids, not free text.** The model can only cite `E1`, `E2`…, ids of passages
  actually retrieved in that run. File, page and chunk are attached by AgentOps, never by
  the model.
- **Verification.** Invented ids, numbers missing from the sources (years must match
  exactly), numbers recombined across sentences, negation mismatches and weakly supported
  claims are caught. Unsupported claims never reach the report body.
- **The model proposes figures, AgentOps checks them.** With an LLM, figures are extracted
  by the model, each with the exact text it read. AgentOps keeps a figure only if that quote
  is in the cited passage, the number is in the quote, and the quote reads that number as that
  metric rather than as another figure ("Adjusted EBIT amounted to EUR 1,470.6 million", one
  column of a flattened table row); it computes the value and unit itself, and keeps a period
  only when the quote or the last period heading above it states it.
- **Documents are data.** Instruction-like text is flagged, fenced and excluded from
  evidence. Tools are allow-listed and their arguments validated. Nothing from a document is executed.
- **Graceful degradation.** If the LLM fails or returns invalid JSON, that step falls back
  to the deterministic engine, and the fallback is visible in Observability.

## Measured results

Measured with `python scripts/run_evaluation.py` on four small **fictional** documents
(details and limits in [`data/evaluation/README.md`](data/evaluation/README.md)):

| What | Result |
|---|---|
| Retrieval, 30 labelled queries (hybrid) | Recall@3 100%, Hit@1 93.3%, MRR 0.967 — on a 12-chunk corpus, so this is easy |
| Claim verification, 40 labelled claims | F1 0.839 for detecting unsupported claims, vs 0.222 (citation-only baseline) and 0.609 (citation + number check) |
| Research workflow, 5 tasks × 3 runs, demo mode | 15/15 completed; 6/6 planted contradictions found with no false alarms; injected "no material risks" claim reported 0 times; identical results across repeats |
| Error handling | 6/6 scenarios handled (unknown document, invalid task, non-PDF, tool crash mid-run, …) |

On real reports, `python scripts/benchmark_real_documents.py` compares the extracted figures
with figures checked by hand in the PDFs (correct, no period, wrong period, missed). 10 figures
checked by hand in 2 reports: A.P. Moller - Maersk, *Interim Report Q3 2025*
([press release, 6 November 2025](https://www.maersk.com/news/articles/2025/11/06/maersk-reports-strong-q3-2025-results)), and Amadeus, *9M 2025 results release*
([amadeus.com/en/investors](https://amadeus.com/en/investors)). The PDFs and the expected
figures stay in `local/`, which git ignores.

| Extractor | correct | no period | wrong period | missed |
|---|---|---|---|---|
| Pattern rules only | 1 | 4 | 0 | 5 |
| Model, then checked | 5-6 | 0 | 0 | 4-5 |

In three runs with the final checks, no figure was given a wrong period or stored under the
wrong metric. Segment figures were stored as group figures; the limitation below says how many,
and what AgentOps does about it. Ten figures in two reports is a small sample, the model's
answer varies between runs, and the free-tier rate limit can still force the fallback to the
pattern extractor, which `--pause` makes less likely.

The verifier's known blind spots are measured, not hidden:
- single-word swaps ("Hold" → "Buy");
- antonyms;
- a wrong year that appears in the same sentence;
- synonym paraphrases, which are wrongly rejected.

## Quick start

See **[QUICK_START.md](QUICK_START.md)** for exact Windows / VS Code commands. In short:

```powershell
# terminal 1
cd backend; py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 8000

# terminal 2
cd frontend; npm install; npm run dev        # http://localhost:5173
```

Then go to **Documents → Load sample documents → Research → Example 1 → Run research**.

## Tech stack

| Layer | Stack |
|---|---|
| Backend | Python 3.11–3.13, FastAPI, Pydantic v2, LangGraph, ChromaDB, PyMuPDF, SQLite, httpx |
| Retrieval | Hybrid: embeddings (local hashing by default, optional Sentence-Transformers) + BM25, fused with Reciprocal Rank Fusion |
| Frontend | React 19, TypeScript, Vite, Tailwind CSS v4, TanStack Query, React Router |
| Quality | pytest (150 tests, ~92% coverage), Vitest, ruff, evaluation suite, live smoke test (23 checks), Playwright browser check during development |
| Optional | Docker Compose (backend + nginx frontend) |

## Documentation

- [TECHNICAL_GUIDE.md](TECHNICAL_GUIDE.md) explains how everything works: architecture,
  RAG, LangGraph nodes, tools, verification, providers, testing, evaluation,
  troubleshooting, extension guides, security, and API examples.
- [QUICK_START.md](QUICK_START.md) gives the Windows commands.
- [data/evaluation/README.md](data/evaluation/README.md) covers the evaluation datasets, metrics and limits.
- Interactive API docs are at `http://127.0.0.1:8000/docs` when the backend runs.

## Project status and limitations

This is a **portfolio project and working prototype**, not a production system:

- No authentication, multi-tenancy or rate limiting. It is meant for one user on a local machine.
- Research runs execute in in-process threads (a task queue would be needed at scale).
- No OCR. Without an LLM, figure extraction is pattern-based and English-only. Tables are
  read as flattened text, not as tables.
- Segment figures written in prose inside a segment's section, without naming the segment, are
  not recognised as segment figures ("Revenue grew by 1.0% ... to USD 11.1bn" under a "Logistics
  & Services" heading): the sentence names no subject, so nothing AgentOps can check in the text
  says otherwise. In the three measured runs, 4 of 10, 1 of 6 and 6 of 10 figures kept for
  Maersk were Logistics & Services figures stored as group figures. When such a figure conflicts
  with the group's figure for the same metric and period, AgentOps reports the inconsistency and
  shows neither as the company's figure; when it is the only value (a segment's EBITDA margin,
  say), it is shown as the company's. Figures read from a table row, and any the model
  attributes to a segment, are checked against that row's own words and are never stored as the
  group's.
- Real LLM providers are tested with mocked HTTP and a scripted model, and were run with
  Groq on real public reports during development.
  Semantic embeddings are implemented but not evaluated here (see the evaluation README).
All sample documents, companies and figures are **fictional** and were generated for testing.

## Licence

Copyright (C) 2026 Sofien Krir

AGPL-3.0, because AgentOps uses PyMuPDF (AGPL-3.0). The full text is in
[LICENSE](LICENSE); `AGPL-3.0-or-later` is the SPDX identifier. Anyone who redistributes
AgentOps, or runs a modified version as a network service, has to offer the corresponding
source under the same licence.

PDF extraction is the one part that makes this the licence: it sits behind
`extract_pdf()` in `backend/app/document_processing/extractor.py` and nothing else in the
project imports a PDF library, so a variant under a permissive licence — `pypdf` (BSD) or
`pdfplumber` (MIT) — is a contained change to that module. It would have to be measured
again: page text decides chunk boundaries, and the extraction rules were tuned on what
PyMuPDF reads.
