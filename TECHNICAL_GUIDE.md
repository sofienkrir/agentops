# AgentOps — Technical Guide

This guide explains how AgentOps works, why it is built this way, and how to extend it.
It follows the 22 topics below. Diagrams use Mermaid (rendered by GitHub and by the
VS Code "Markdown Preview Mermaid Support" extension).

1. [Purpose and use cases](#1-purpose-and-use-cases)
2. [Overall architecture](#2-overall-architecture)
3. [Folders and modules](#3-folders-and-modules)
4. [How the frontend talks to FastAPI](#4-how-the-frontend-talks-to-fastapi)
5. [PDF extraction](#5-pdf-extraction)
6. [Chunking and embeddings](#6-chunking-and-embeddings)
7. [How ChromaDB stores and retrieves chunks](#7-how-chromadb-stores-and-retrieves-chunks)
8. [How RAG works in this project](#8-how-rag-works-in-this-project)
9. [How LangGraph manages the workflow](#9-how-langgraph-manages-the-workflow)
10. [What each workflow node does](#10-what-each-workflow-node-does)
11. [How tools are called](#11-how-tools-are-called)
12. [How evidence verification works](#12-how-evidence-verification-works)
13. [How citations are generated and validated](#13-how-citations-are-generated-and-validated)
14. [How LLM providers are configured](#14-how-llm-providers-are-configured)
15. [Demo mode vs real LLM execution](#15-demo-mode-vs-real-llm-execution)
16. [Running the automated tests](#16-running-the-automated-tests)
17. [Evaluating retrieval and report quality](#17-evaluating-retrieval-and-report-quality)
18. [Troubleshooting](#18-troubleshooting)
19. [Adding a new tool](#19-adding-a-new-tool)
20. [Adding a new LLM provider](#20-adding-a-new-llm-provider)
21. [Extending the workflow](#21-extending-the-workflow)
22. [Security considerations and limitations](#22-security-considerations-and-limitations)

Appendices: [A. API reference with examples](#appendix-a-api-reference-with-examples) ·
[B. Most important classes and functions](#appendix-b-most-important-classes-and-functions) ·
[C. Configuration reference](#appendix-c-configuration-reference)

---

## 1. Purpose and use cases

AgentOps is a **research agent for PDF documents**. You give it a set of PDFs and a task
such as *"identify the main financial risks, compare the documents and list
contradictions"*. It then works through these steps:

1. Analyses the task and plans research questions.
2. Retrieves evidence passages from the documents (hybrid vector + keyword search).
3. Checks whether every question and document has enough evidence, and searches again if not.
4. Runs deterministic tools that extract figures, compare them across documents, compute changes and classify risks.
5. Drafts findings, each tied to evidence ids or tool results.
6. **Verifies every finding** against the cited passages and rejects unsupported ones.
7. Writes a structured report. Every citation opens the exact passage and PDF page.

Everything the agent does is recorded as **observable events** (decisions, retrieval
queries, tool calls, verification outcomes, retries, errors). Prompts and model
reasoning are not stored.

Typical use cases:

| Use case | Example task |
|---|---|
| Financial / credit analysis | Compare an annual report with an analyst note; flag inconsistent figures. |
| Due diligence | Summarise the risks across a data room of PDFs, with page citations. |
| Compliance / audit preparation | Check what several policy documents say about one topic. |
| Research synthesis | Extract and compare reported metrics across studies or reports. |

What AgentOps is **not**: a chatbot, a general web researcher, or an OCR system (scanned
PDFs without a text layer are rejected with a clear message).

---

## 2. Overall architecture

```mermaid
flowchart LR
    subgraph Browser["Browser — React + TypeScript (Vite)"]
        UI[Dashboard · Documents · Research · Reports · Observability · Retrieval Lab]
    end
    subgraph Backend["FastAPI backend (Python)"]
        API[REST API /api/v1]
        DS[DocumentService<br/>upload → extract → chunk → embed]
        RS[ResearchService<br/>runs LangGraph in a worker thread]
        G[LangGraph workflow<br/>8 nodes]
        T[Tool registry<br/>6 deterministic tools]
        V[Evidence verifier]
        P[LLM provider<br/>demo · Groq · OpenAI-compatible]
        R[Retriever<br/>vector + BM25 + RRF]
    end
    subgraph Storage["Local storage (storage/)"]
        SQL[(SQLite<br/>documents · pages · chunks<br/>tasks · events · reports)]
        CH[(ChromaDB<br/>persistent vectors)]
        PDF[(uploads/*.pdf)]
    end
    UI -- "JSON over HTTP (polling)" --> API
    API --> DS & RS
    DS --> PDF & SQL & CH
    RS --> G
    G --> R & T & V & P
    R --> CH & SQL
    G -- events --> SQL
```

Design principles:

- **The LLM is optional.** Retrieval, tools, contradiction detection and verification are
  deterministic Python and run identically with or without an LLM. The LLM (when
  configured) only analyses the task, plans, drafts findings and writes the narrative.
  Everything it produces is validated and verified.
- **Everything local.** SQLite and ChromaDB run on disk under `storage/`. There are no
  external services and no paid dependency.
- **Traceability first.** Every finding references evidence ids (`E1`, `E2`…) or tool
  result ids (`T1`…). Every evidence id maps to a chunk, a page and a file.

---

## 3. Folders and modules

```text
AgentOps/
├── backend/
│   ├── app/
│   │   ├── main.py                 FastAPI app factory, error handlers, CORS
│   │   ├── api/
│   │   │   ├── deps.py             dependency injection (container → services)
│   │   │   └── routes/             system.py, documents.py, search.py, research.py
│   │   ├── core/
│   │   │   ├── config.py           Settings (pydantic-settings, reads .env)
│   │   │   ├── errors.py           AppError hierarchy → JSON error body
│   │   │   ├── logging.py          logging with API-key redaction
│   │   │   └── security.py         PDF sniffing, file names, prompt-injection screening
│   │   ├── db/database.py          SQLite schema and queries
│   │   ├── document_processing/    extractor.py (PyMuPDF), cleaning.py, chunking.py
│   │   ├── rag/                    embeddings.py, vector_store.py, bm25.py,
│   │   │                           retriever.py, context.py, text.py
│   │   ├── tools/                  registry.py, builtin.py, figures.py, calculator.py, risks.py
│   │   ├── providers/              base.py, demo.py, openai_compatible.py, factory.py
│   │   ├── agents/                 research_agent.py (LLM + deterministic engine), prompts.py
│   │   ├── workflows/              state.py, graph.py (LangGraph)
│   │   ├── verification/           verifier.py
│   │   ├── reporting/              report_builder.py, markdown.py
│   │   ├── services/               container.py, documents.py, research.py, events.py
│   │   ├── schemas/                api.py (HTTP models), research.py (workflow models)
│   │   └── evaluation/             metrics.py, runner.py (offline evaluation only)
│   ├── tests/                      pytest suite (136 tests)
│   ├── requirements*.txt           pinned dependencies
│   └── pyproject.toml              package metadata, pytest and ruff config
├── frontend/
│   └── src/
│       ├── api/                    client.ts (fetch wrapper), types.ts
│       ├── hooks/queries.ts        TanStack Query hooks with polling
│       ├── components/             ui/, layout/, documents/, research/, report/
│       ├── pages/                  one file per screen
│       └── test/                   Vitest tests
├── data/
│   ├── sample_documents/           4 fictional PDFs (+ README)
│   └── evaluation/                 labelled datasets, README, results/
├── scripts/                        generate_sample_documents.py, run_evaluation.py,
│                                   smoke_test.py, reset_storage.py
├── docker/ + docker-compose.yml    optional containers
├── docs/screenshots/               UI screenshots
└── storage/                        runtime data (created automatically, git-ignored)
```

The runtime code (`backend/app`, except `evaluation/`), the evaluation code
(`app/evaluation`, `scripts/run_evaluation.py`) and the data (`data/`) are kept apart.
The evaluation package is never imported by the API.

**Dependency wiring.** `services/container.py → build_container(settings)` creates one
instance of each component (database, embedder, vector store, retriever, document
service, provider, tool registry, research service) when the app starts. Routes receive
them through `api/deps.py`. Tests build their own container on a temporary folder.

---

## 4. How the frontend talks to FastAPI

The React app never calls an LLM or touches files directly. It only calls the REST API
under `/api/v1`.

```mermaid
sequenceDiagram
    participant U as User
    participant FE as React (TanStack Query)
    participant API as FastAPI
    participant W as Worker thread (LangGraph)
    U->>FE: Run research
    FE->>API: POST /api/v1/research {task, document_ids}
    API->>W: submit run (ThreadPoolExecutor)
    API-->>FE: 202 Accepted {id, status: "queued"}
    loop every 800 ms while running
        FE->>API: GET /research/{id}  (steps, progress)
        FE->>API: GET /research/{id}/events?after=N
    end
    W-->>API: report saved, status = completed
    FE->>API: GET /research/{id}/report
    FE-->>U: report with clickable citations
```

- **Development:** Vite serves the UI on port 5173 and proxies `/api` to
  `http://127.0.0.1:8000` (`frontend/vite.config.ts`). There is no CORS issue because the
  browser sees one origin.
- **Docker:** nginx serves the built UI and proxies `/api` to the backend container.
- **API client:** `src/api/client.ts` wraps `fetch`. It turns the backend error body
  `{"error": {"code", "message", "details"}}` into an `ApiError`, and turns a network
  failure into a readable "Cannot reach the AgentOps backend" message.
- **Live updates:** polling with TanStack Query `refetchInterval`. It only polls while a
  document or task is queued or running, then stops. Polling was chosen over WebSockets
  for simplicity and robustness: runs last seconds, and events are persisted, so a
  page reload loses nothing.

```ts
// frontend/src/hooks/queries.ts (simplified)
export const useTask = (id: string | null) =>
  useQuery({
    queryKey: ["task", id],
    queryFn: () => api.task(id!),
    enabled: !!id,
    refetchInterval: (q) => (isActive(q.state.data?.status) ? 800 : false),
  });
```

---

## 5. PDF extraction

File: `app/document_processing/extractor.py` (PyMuPDF).

Upload path (`services/documents.py → DocumentService.save_upload`):

```mermaid
flowchart TD
    A[multipart upload] --> B{size ≤ MAX_UPLOAD_MB?<br/>streamed in 1 MB blocks}
    B -- no --> E1[413 payload_too_large]
    B -- yes --> C{starts with %PDF- ?}
    C -- no --> E2[415 unsupported_file]
    C -- yes --> D{sha256 already stored?}
    D -- yes --> DUP[return existing document, duplicate=true]
    D -- no --> F[move temp file → storage/uploads/&lt;id&gt;.pdf]
    F --> G[background: process]
    G --> H[extract_pdf] --> I[clean] --> J[chunk] --> K[injection scan] --> L[embed + upsert] --> M[status = ready]
    H -- encrypted / no text / too many pages --> X[status = failed + reason]
```

`extract_pdf(path, max_pages)` opens the file with PyMuPDF and, for each page, calls
`page_text(page)`. That function reads the page's text **blocks** and orders them by column:
a block narrower than half the page belongs to the left or right column, a wider block spans
the page and starts a new band, and inside a band the left column is read before the right
one. Each block becomes one paragraph.

Why not `get_text("text", sort=True)`? Plain top-to-bottom sorting interleaves the lines of a
two-column report: a real interim report gave "Bunker efficiency faster responses to
disruptions...", half a sentence from each column. Block order keeps each column intact.

After extraction, `clean_page` keeps a short title line ("Financial review 9M 2025") on its
own line instead of gluing it to the first sentence of the paragraph below it. It returns:

```python
ExtractedDocument(
    page_count=3,
    pages=[ExtractedPage(page_number=1, text="Kestrel Freight Group - Annual Report 2025 ..."), ...],
    title="Kestrel Freight Group - Annual Report 2025",   # from PDF metadata
    author="Kestrel Freight Group (fictional)",
    warnings=[],
)
```

It raises `ExtractionError` with a user-readable message for:
- unreadable or corrupt files;
- password-protected files;
- zero pages;
- more than `MAX_PAGES_PER_DOCUMENT` pages;
- **no extractable text** (a scanned PDF; AgentOps has no OCR).

**Page metadata is never lost.** Each page is stored in the `pages` table with its
1-based page number. Every chunk carries `page_number`, and its id encodes the page
(`<doc>:p<page>:c<index>`). That is how a citation can open page N of the original PDF
(`GET /documents/{id}/file#page=N`).

**Cleaning** (`cleaning.py`):
- Lines repeated on at least 60% of pages (headers and footers, in documents of two or more pages) are removed.
- Bare page-number lines ("Page 2 of 3", "- 4 -") are removed.
- Words hyphenated across a line break ("finan-\ncial") are re-joined.
- Paragraphs are re-flowed.

The test suite checks each of these on generated PDFs.

---

## 6. Chunking and embeddings

**Chunking** (`chunking.py → chunk_document`) is page-aware: chunks never span two
pages, so each chunk has exactly one page number.

- Target size is `CHUNK_SIZE_CHARS=700` characters, with `CHUNK_OVERLAP_CHARS=120` of overlap.
- Text is split on sentence ends, blank lines and list bullets, so chunks do not cut sentences in half.
- Colons and semicolons are deliberately not split points, so "(2024: EUR 27.5 million)" stays intact.
- Each `Chunk` has `id`, `document_id`, `page_number`, `chunk_index`, `text`, `char_start` and `char_end`.

**Embeddings** (`rag/embeddings.py`) sit behind one interface:

```python
class Embedder(ABC):
    id: str              # e.g. "hashing-v1-1024" — vectors from different embedders never mix
    dimensions: int
    is_semantic: bool
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...
```

| Embedder | When | How |
|---|---|---|
| `HashingEmbedder` (default) | Always available, offline, deterministic | Feature hashing of stemmed words, word bigrams and character 4-grams into 1,024 signed buckets (BLAKE2b), log-scaled and L2-normalised. The signal is **lexical** (it matches words and spellings, not meanings). |
| `SentenceTransformerEmbedder` | `EMBEDDING_PROVIDER=sentence_transformers` (install `requirements-semantic.txt`) | `all-MiniLM-L6-v2` by default: 384-dimensional semantic vectors, normalised. Downloads the model once. |

If the semantic embedder cannot load (package missing, download blocked), the app
**falls back to hashing embeddings**. It logs a warning and shows it in `/system` and the
UI. If the embedder changes, ready documents are **re-indexed automatically** at
startup (`DocumentService.reindex_if_needed`).

---

## 7. How ChromaDB stores and retrieves chunks

File: `rag/vector_store.py → ChromaVectorStore`.

- `chromadb.PersistentClient(path="storage/chroma")`, with anonymous telemetry disabled.
- One **collection per embedder**: `chunks-<embedder id>` (for example
  `chunks-hashing-v1-1024`), with cosine distance. This keeps vectors of different
  dimensions or models from ever being compared.
- AgentOps computes the embeddings itself and passes them explicitly. Chroma's built-in
  embedding function is never used, so Chroma never downloads anything.
- Each record holds the id (the chunk id), the embedding, the chunk text (document), and
  metadata `{document_id, filename, page_number, chunk_index}`.

```python
store.upsert(chunks, vectors)                        # after processing a document
hits = store.query(embedding, top_k=20, document_ids=["0d639c0f50b6", "7d20bfe0bfcc"])
# → [VectorHit(chunk_id="0d639c0f50b6:p2:c2", score=0.243, ...), ...]   score = 1 - cosine distance
store.delete_document(document_id)                    # on DELETE /documents/{id}
```

The `document_ids` filter becomes a Chroma `where={"document_id": {"$in": [...]}}`
clause, so a research run only ever sees the documents the user selected.

SQLite holds the same chunks (text, page, injection flag). SQLite is the source of truth
for BM25, page text and citations. Chroma is only the vector index and can be rebuilt
from SQLite.

---

## 8. How RAG works in this project

```mermaid
flowchart LR
    Q[question / search query] --> VQ[embed query]
    VQ --> VS[Chroma top-N by cosine]
    Q --> BM[BM25 top-N over selected chunks]
    VS --> F[Reciprocal Rank Fusion k=60]
    BM --> F
    F --> TOP[top-k passages<br/>with page + scores]
    TOP --> POOL[EvidencePool<br/>dedupe → ids E1, E2, ...]
    POOL --> CTX[fenced evidence context<br/>for the LLM / demo engine]
    POOL --> TOOLS[tools read the same pool]
    POOL --> VER[verifier checks claims<br/>against the same pool]
```

1. **Retrieval** (`rag/retriever.py → Retriever.search`) has three modes:
   - `vector` ranks chunks by cosine similarity.
   - `bm25` uses a pure-Python BM25 (k1 = 1.5, b = 0.75) over chunk text. The index is cached and rebuilt when documents change.
   - `hybrid` (the default) fuses the two rankings with **Reciprocal Rank Fusion**: `score = Σ 1/(60 + rank)`. It is normalised so that 1.0 means "ranked first by both".

   RRF needs no score calibration between methods, which is why it is the default.
2. **Filtering.** Only `ready` documents in the selected set are searched. `min_score` can drop weak vector hits.
3. **Context building** (`rag/context.py`):
   - `EvidencePool.add(passage, question_id)` deduplicates by chunk and assigns stable ids `E1`, `E2`…
   - `build_prompt_context` wraps each passage in a fenced block (see section 22):

   ```text
   <evidence id="E4" source="meridian_analyst_note_kestrel_2025.pdf, p. 2">
   Liquidity risk is elevated in our view because the EUR 120 million term loan matures ...
   </evidence>
   ```
4. **Citation mapping.** A finding cites `E4`. The pool maps `E4` → chunk
   `7d20bfe0bfcc:p2:c1` → file `meridian_analyst_note_kestrel_2025.pdf`, page 2. The
   verifier turns that into a `Citation` with the closest sentence as the quote.

**Retrieval rounds.** Each research question first gets its own queries. Then the
coverage node checks whether every question has at least 2 passages and every document
is represented. If not, a second round searches only the gaps (`MAX_RETRIEVAL_ROUNDS=2`).

---

## 9. How LangGraph manages the workflow

File: `workflows/graph.py → build_research_graph(...)`. The state is a `TypedDict`
(`workflows/state.py → ResearchState`) that holds the task, the documents, the analysis,
the plan, the evidence pool, the tool results, the findings and the report.

```mermaid
stateDiagram-v2
    [*] --> analyze_task
    analyze_task --> plan_research
    plan_research --> retrieve_evidence
    retrieve_evidence --> assess_coverage
    assess_coverage --> retrieve_evidence: gaps and round < max
    assess_coverage --> run_tools: coverage ok (or round limit reached)
    run_tools --> synthesize_findings
    synthesize_findings --> verify_findings
    verify_findings --> generate_report
    generate_report --> [*]
```

```python
graph = StateGraph(ResearchState)
graph.add_node("analyze_task", analyze_task)
# ... 7 more nodes
graph.add_edge(START, "analyze_task")
graph.add_conditional_edges("assess_coverage", route_after_coverage,
                            {"retrieve_evidence": "retrieve_evidence", "run_tools": "run_tools"})
graph.add_edge("generate_report", END)
compiled = graph.compile()
final_state = compiled.invoke(initial_state, {"recursion_limit": 30})
```

Every node is wrapped by `EventRecorder.node(name)`. The wrapper emits `node_started`,
`node_completed` (with duration) or `node_failed`, and updates `current_step`. That is
how the stepper in the UI and the step durations in Observability are produced.
`ResearchService.run` executes the graph in a background thread, saves the report, and
marks the task `completed` or `failed` with the error message. Tasks that were running
when the server stopped are marked `failed` ("interrupted") at the next start.

---

## 10. What each workflow node does

| Node | What it does | LLM used? | Main events |
|---|---|---|---|
| `analyze_task` | Finds the objective, focus areas (risks, financial metrics, comparison, contradictions), metrics of interest, and the evidence needed. | Optional (`task_analysis`) | `decision` |
| `plan_research` | Writes up to `MAX_SUB_QUESTIONS` research questions, each with search queries, and the list of tool calls. Unknown metrics are dropped. | Optional (`research_planning`) | `decision` |
| `retrieve_evidence` | Runs every query of every question (in round 2, only the gaps). The overview question searches each document separately. Adds passages to the `EvidencePool`. | No | `retrieval` (query, results, scores, flags) |
| `assess_coverage` | Counts passages per question and per document, then decides to loop back or continue. | No | `decision` |
| `run_tools` | Executes the planned tool calls through the registry. For each trend that `compare_metric` finds, it calls `calculate(percent_change)`. When documents are compared, it also compares **every metric that two or more documents report**. | No | `tool_call` (args, ok, error, duration) |
| `synthesize_findings` | Turns evidence and tool outputs into `Finding`s (fact / analysis / interpretation), each with `evidence_ids` and/or `tool_result_ids`, plus the missing information. | Optional (`findings_synthesis`) | `decision` |
| `verify_findings` | Runs the `EvidenceVerifier` on every finding (section 12). | No | `verification` |
| `generate_report` | Writes the narrative (executive summary and conclusion). In LLM mode, it removes any narrative sentence whose numbers are not in verified findings. Then it assembles the report: 9 sections, evidence index, rejected claims, quality metrics. | Optional (`report_narrative`) | `warning` (removed sentences), `done` |

The demo engine's deterministic finding types:
- document overview;
- reported figures (from `extract_figures`, phrased with per-metric templates);
- trends (from `calculate`);
- contradictions (from `compare_metric`);
- risk sentences and cross-document risk interpretations (from `scan_risks`);
- task-relevant sentences;
- missing information (a metric asked for but not found in a document).

---

## 11. How tools are called

Tools are plain Python functions registered in a `ToolRegistry`
(`tools/registry.py`). Each has a **Pydantic argument model** with `extra="forbid"`.

```python
result = registry.execute(ctx, call_id="T7", name="compare_metric", args={"metric": "net_debt"})
# ToolResult(id="T7", tool="compare_metric", args={...}, ok=True, output={...}, error=None, duration_ms=0.4)
```

`execute` never raises:
- an **unknown tool name** gives `ok=False`, "Unknown tool 'x'. Allowed: …";
- **invalid arguments** give `ok=False` with the validation errors;
- an **exception** inside the tool gives `ok=False` with the exception message.

The workflow continues either way, and the failure is visible in Observability. An
LLM can only *request* tools by name from this allow-list. It cannot run code.

| Tool | Purpose | Output (abridged) |
|---|---|---|
| `search_documents` | Extra retrieval for a query, added to the evidence pool | passages with evidence ids |
| `document_statistics` | Pages, words, chunks, flagged passages per document | `{documents, pages, per_document: [...]}` |
| `extract_figures` | Pattern-based extraction of 13 metrics (revenue, net income, EBITDA margin, net debt, leverage, cash, …) with value, unit, period, entity, evidence id. It reads only evidence that was retrieved and skips flagged sentences. | `{count, figures: [...]}` |
| `calculate` | `percent_change`, `difference`, `ratio`, `sum`, `average`, `cagr`, `share`. Arithmetic in Python, no `eval`. | `{operation, result, formula, label}` |
| `compare_metric` | Groups one metric's values by entity, period and unit across documents. Values that differ by more than 0.5% are **contradictions**. Same-document period pairs become **trend candidates**. | `{by_document, contradictions, inconsistent_values, trend_candidates, documents_without_value}` |
| `scan_risks` | Classifies evidence sentences into 9 risk categories (liquidity and refinancing, customer concentration, FX, cyber, regulatory, …) with a keyword lexicon | `{categories: {name: [{sentence, evidence_id, filename}]}}` |

---

## 12. How evidence verification works

File: `verification/verifier.py → EvidenceVerifier`. It is deterministic and
provider-independent: it behaves the same in demo mode and with any LLM.

For each finding it checks, in order:

1. **Citation validity.** Every cited evidence id must exist in the pool, meaning it was
   really retrieved during this run. Invented ids (e.g. `E999`) are removed and reported.
2. **Injection-free evidence.** Sentences flagged as possible prompt injection are
   removed from the evidence text, so instruction-like text can never support a claim.
3. **Numbers.** Every number in the claim must appear in the cited passages, or in the
   output of a cited successful tool. Whole numbers (years, counts) must match exactly.
   Decimals allow rounding.
4. **Term support.** This is the share of the claim's content words (stemmed, without
   stop words or generic words like "report") found in the cited text. Document
   metadata (file name, title, entity) counts, so "Kestrel Freight Group: …" is supported
   by a passage from Kestrel's report.
5. **Number co-location.** If the claim has 2 or more numbers, one cited sentence must
   contain all of them, so a value and a year cannot be stitched together from different
   sentences.
6. **Period.** A figure stated without a period ("the EBITDA margin is 15.2%") whose only source is
   a sentence or flattened table listing several periods side by side is marked partially supported:
   the reader cannot tell which year it belongs to. Only fully verified figures may appear in the
   LLM-written summary.
7. **Table column.** PDF tables are flattened into one line ("In €M 9M 2024 9M 2025 … Revenue 32,543
   32,323"). The verifier reads the header periods and the row values; a claim that puts a value in
   a period whose column holds a different value ("9M 2025 revenue of 32,543") is **unsupported**.
   Combined headers ("9M 2024 9M 2025") and split headers ("Q3 Q3 9M 9M 12M … 2025 2024 …", two tables
   side by side) are handled; partial rows are ignored rather than guessed.
8. **Polarity.** A negated claim ("did not…", "no…") needs a negated supporting
   sentence, and vice versa.

| Finding kind | Rule |
|---|---|
| `fact` | Verified if term support ≥ 0.60, all numbers found, co-location and polarity OK. Partially supported if support ≥ 0.35. Otherwise unsupported. |
| `interpretation` | Same as a fact, with a 0.50 threshold. |
| `analysis` | Needs at least one **successful tool result**; its numbers must come from the tool output or evidence. |
| any | A missing number makes the claim **unsupported**. |

Outcome:
- `verified` findings go to the report body.
- `partially_supported` findings stay in the body, labelled as such, with the issues listed.
- `unsupported` findings are moved to **Rejected claims** and never reach the main sections.

The report's `verification` block counts each status, the invalid citations removed, and
how many findings cite flagged sources.

> **Measured limits.** This is a lexical and numeric check, not proof of truth. On the
> labelled claim set (section 17) it still accepts single-word swaps ("Hold" → "Buy"),
> antonyms ("reduction" → "increased") and a wrong year that appears in the same
> sentence. It is too strict on synonym paraphrases. An NLI or LLM entailment check is
> the natural next step (section 21).

---

## 13. How citations are generated and validated

```mermaid
flowchart LR
    P[Passage from retrieval<br/>chunk 7d20…:p2:c1] -->|EvidencePool.add| E[E4]
    E -->|finding cites E4| F[Finding]
    F -->|verifier| C["Citation{evidence_id: E4, document_id, filename,<br/>page_number: 2, chunk_id, quote}"]
    C -->|UI click| D[Citation panel: passage + highlighted quote]
    D -->|Open PDF| PDF["/documents/{id}/file#page=2"]
```

- Citation objects are **built by the verifier** from the evidence pool, never taken
  from model output. A model can only say "E4"; the file, page and chunk come from
  AgentOps's own records.
- `quote` is the sentence of the passage closest to the claim (`best_quote`).
- The UI's citation panel shows the full retrieved passage with the quote highlighted,
  a **Show full page text** button (`GET /documents/{id}/pages/{n}`), and **Open the
  PDF at page N** (the browser's PDF viewer honours `#page=N`).
- `scripts/smoke_test.py` checks, against a running backend, that every citation's
  passage text appears on the cited page.

---

### Text quality filters (real-document lessons)

Real reports contain tables, running headers and column fragments that look like sentences.
These rules decide what can be shown as a finding or a risk statement:

| Rule | Where | Example it stops |
|---|---|---|
| `is_prose()`: starts with a capital, 6+ words, under 25% numeric tokens, no run of 4 numbers, balanced parentheses, not a `a | b | c` header | `rag/text.py`, used by `scan_risks` and the deterministic sentence picker | "Invested capital 33,133 30,832 CAPEX 897 561 ..." |
| Risk statements need a risk cue (risk, uncertainty, could, may, exposure, volatility, inflation, disruption ...) or a "... risk." heading just before | `tools/risks.py → reads_as_risk` | "Excluding the EU ETS costs, bunker costs decreased by 15%." |
| A bare `M`/`k` without a currency is not a scale | `tools/figures.py` | the column header "Q3 Q3 9M 9M 12M" read as "revenue 9 million" |
| `<metric> per <unit>` is a ratio, not the metric | `tools/figures.py` | "Revenue per move ... USD 369" |
| `net <keyword>` is not that keyword | `tools/figures.py` | "net cash position of USD 15.4bn" read as cash |
| No sentence split after an initial or a common abbreviation | `rag/text.py` | "A.P. Moller", "(pp. 15-22)" |

### Multi-document reports (real-document lessons, 2nd round)

| Rule | Where | Example it stops |
|---|---|---|
| Period mismatch: a claim naming "Q3 2025" is only partially supported when the text around the value (its sentence, else its passage heading) names other periods of that year and not Q3 | `verifier.py → label_mismatch` | "EBITDA margin for Q3 2025 was 11.4%" cited from a "Financial review 9M 2025" section |
| "The report does not provide X" is moved from findings to missing information | `research_agent.py → _synthesis_from_llm` | absence statements shown as partially supported findings |
| With 2+ documents, a kept finding citing one document gets "<Entity>: " in front when it does not name it (after verification; rejected claims stay as drafted) | `verifier.py → label_and_dedupe` | "Leverage was 0.90 times" without saying which company |
| Kept findings citing the same document with the same figures are merged (best status wins); the verification counts are adjusted | `verifier.py → label_and_dedupe`, `graph.py` | the model's finding and the tool's finding for the same net debt |
| With 2+ documents, summary sentences that give figures must name a company; an empty summary falls back to the template | `verifier.py → unnamed_figure_sentences`, `graph.py` | "Net financial debt was EUR 2,219.9 million, and leverage was 0.90 times." |
| A figure in brackets right after another one is a prior-period comparative and is left out of comparisons | `figures.py → is_comparative` | "USD 14.2bn (USD 15.8bn)" listed as two current revenues |
| One document, one metric, one period, one unit, two values that differ by more than the tolerance: neither is shown as the company's figure. They are reported as `inconsistent_values` with their pages, and the report gains a limitation line | `builtin.py → compare_metric` | Logistics & Services' "USD 11.1bn" (p.12) shown as Maersk's nine-month revenue beside the group's "USD 40.7bn" (p.6) |

| Summary and conclusion sentences written by the model that claim data is absent ("does not provide", "lacks any", "only X is disclosed") are removed; an empty section falls back to the template | `verifier.py → absence_sentences`, `graph.py` | "nor does it provide revenue ... for Amadeus" while Amadeus revenue was extracted |
| A model-written missing-information note is removed when a figure for one of its metrics was found in a document it names (or in any document if it names none); AgentOps' own "X was not found in: ..." lines are kept | `report_builder.py → drop_contradicted_missing` | "Revenue, EBITDA ... for Amadeus" listed as missing |
| Deterministic engine: a figure whose sentence states no period is quoted as written (one sentence per document and metric, earliest page first, never a sentence about a segment) instead of being dropped | `research_agent.py`, deterministic synthesis | fallback reports listing only boilerplate ("prepared in accordance with IAS 34") |
| A possessive business name before the metric marks a segment, unless it is the company itself | `figures.py → _is_segment(entity=)` | "Ocean's EBITDA dropped to USD 1.8bn" read as the group EBITDA |
| "provide only ..." counts as an absence claim in the summary | `verifier.py → ABSENCE_RE` | "The available data provide only the net debt figure for Amadeus." |
| "11.4 percent" / "per cent" is matched as "11.4%" | `verifier.py → _ABBREVIATIONS` | "Terms not found in the cited sources: percent" |

The prompts also ask the model to start each finding with the company, never to mix
documents in one sentence, and never to derive values in the summary.

Known limit: the risk cue list is lexical, so a positive sentence that mentions a risk word
("even under challenging weather conditions") can still be picked in demo mode. With a real
LLM provider the model writes the risk findings and the verifier checks them.

### Figure extraction with a language model (`tools/llm_figures.py`)

Pattern rules cannot keep up with real reports: periods sit in section headings, prior-year
values sit in brackets, segments look like the group, tables are flattened. With an LLM
configured (and `LLM_FIGURE_EXTRACTION=true`, the default), the `extract_figures` tool asks the
model once per run for the figures in the retrieved passages (`prompts.EXTRACT_FIGURES`).
The model only proposes; `verify_llm_figures` decides:

| Check | Rejects or corrects |
|---|---|
| The evidence id exists and the metric is a known one | invented ids or metrics |
| `quote` is in the cited passage (spacing, quote marks, dashes and "18. 9%" PDF spacing aside) | text the passage does not contain |
| `as_written` ("USD 14.2bn", "€2,219.9 million", "18.9%", "0.90 times", "14,206") is in the quote | numbers the quote does not contain |
| AgentOps computes value and unit from `as_written` (currency, bn/m/k, %, x); a bare table cell needs a unit the passage states ("Amounts in USD million") | the model's own arithmetic is never used |
| The quote must read the number as the metric it is filed under: the metric is named in the quote, or no other figure is; in a list ("an EBITDA and EBIT of USD 2.7bn and USD 1.3bn, respectively") the number's place names it | "Adjusted EBIT amounted to EUR 1,470.6 million" stored as EBITDA |
| A quote that names no figure must at least read as a sentence; a table cell or row that names none does not say which number is which ("Ocean 26,659", "Terminals 3,986 3,271 1,403 ...") | the 2024 revenue of "Ocean 26,659 27,486 5,133 6,365 ..." stored as the 2025 EBITDA |
| An adjusted or underlying measure is not the figure the report states | "Adjusted profit increased 8.2%, to EUR 1,108.9 million" stored as the net income of EUR 1,088.2m |
| `subject` (who the quote is about, copied from the quote) must be named in the quote when it is a segment, division or brand, and such a figure is always marked as a segment's, whatever `segment` says | "Revenue decreased by USD 827m to USD 26.7bn" read as Ocean's without the passage saying so, and Ocean's revenue compared with the group's |
| A line that does not read as a sentence and prints more than one number must name its subject | the Ocean column of "Total revenue 26,659 11,139 3,986 1,119 -2,246 40,657" stored as the group's revenue |
| The period must be written in the passage, or be the last period heading above it on the same page; otherwise the figure is kept **without** a period | "Q3 2025" put on a figure from a "Financial review 9M 2025" section |
| A period named inside another sentence does not govern a figure; the last period *heading* above it does | "the strong volume performance in Q2 and Q3 2025" making the nine-month revenue below it a Q3 figure |
| A value in brackets after another number is a comparative, whatever the model says, but only when both are counted in the same thing | "USD 15.8bn" in "USD 14.2bn (USD 15.8bn)"; and the ratio in "EUR 2,219.9 million (0.90 times last-twelve-month EBITDA)" read as last year's debt |
| Change or level is decided from the words before the number ("by", "up", "increased" … → change; "to", "amounted to" → level), never from the model's flag | "USD 14.2bn (USD 15.8bn), down 9.9%" flagged as a change and left out of comparisons |
| A date on a flow metric (revenue, EBITDA, margins, net income) becomes the passage's part-year label ("9M 2025") or no period | revenue "at 30 Sep 2025" |
| Passages go to the model in up to 2 calls of 12,000 characters, most relevant first | tables and later pages cut off by one prompt budget |
| A tidied quote ("last-twelve-month" for the PDF's "last-twelvemonth") is accepted only if the number as written is printed in the passage and 85% of the quote's words are there; the passage's own sentence then replaces the quote | paraphrases carrying another number |
| A bare year is kept only if the model said a year and no part-year label ("9M 2025", "nine months ended September 2025", "Jan-Sep 2025") governs the passage | a nine-month figure stored as the full year |
| "The text above the passage" includes the end of the previous page for a passage at the top of a page; a table cell's unit may also be stated there | headings and "Amounts in USD million" lines that sit just before the chunk |

Checked model figures come first; every pattern figure the model did not also report is kept
(`merge_figures`), so the model can add figures and periods but never removes what the
pattern extractor found (or the contradictions built on it). Each figure carries `source` ("llm" or "pattern"); the tool output reports
how many of each, and Observability shows how many proposals were accepted or rejected and why.
If the model call fails, the run continues with the pattern extractor (a "fallback" event).

`scripts/benchmark_real_documents.py` measures both extractors on real reports against figures
checked by hand (format: `data/evaluation/real_documents.example.json`; the real file and PDFs
live in `local/`, ignored by git).

### What the model may not write

The summary and conclusion are written by the model, but not the list of what is missing: the
narrative prompt forbids it, sentences claiming an absence are removed (`absence_sentences`),
and the conclusion ends with a sentence built from the comparison tool's results
(`gap_sentence`: "Not found in the retrieved passages: EBITDA for Amadeus; net debt for
Maersk."). Missing-information notes from the model that only repeat AgentOps' own "X was not
found in: ..." lines are left out, so each metric and company appears once.

### Indexing noise

Table-of-contents lines (dot leaders), copyright lines and web-page chrome from "print to PDF"
are removed during cleaning, and chunks with fewer than 25 letters are not indexed. Documents
uploaded before this change keep their old index until they are uploaded again.

## 14. How LLM providers are configured

All providers implement `providers/base.py → LLMProvider`:

```python
class LLMProvider(ABC):
    name: str
    model: str | None
    is_demo: bool
    def info(self) -> ProviderInfo: ...
    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult: ...
```

`providers/factory.py → build_provider(settings)` chooses one from `.env`:

| `LLM_PROVIDER` | Needs | Result |
|---|---|---|
| `demo` (default) | nothing | `DemoProvider`: never called for generation; the deterministic engine is used. |
| `groq` | `LLM_API_KEY` | `OpenAICompatibleProvider(base_url="https://api.groq.com/openai/v1", model=LLM_MODEL)` |
| `openai_compatible` | `LLM_BASE_URL` (+ key if the server needs one) | Same class, any OpenAI-compatible server: Ollama, LM Studio, vLLM, OpenRouter, OpenAI… |

A missing key or base URL **does not crash** the app. It falls back to demo mode with
the reason, e.g. `"LLM_PROVIDER=groq but LLM_API_KEY is empty."`, shown in the header
and on `/system`.

`OpenAICompatibleProvider` details:
- It sends `POST {base_url}/chat/completions` with `response_format: {"type": "json_object"}`.
  If the server rejects that parameter, it retries once without JSON mode.
- `parse_json_object` strips code fences and extracts the outer `{...}`.
- 429, 5xx, timeouts and invalid JSON are retried with backoff (`LLM_MAX_RETRIES`).
  401 and 403 fail immediately with a clear message.
- The API key is a `SecretStr`. It is never logged, and the logging filter redacts
  `gsk_…`, `sk-…`, `Bearer …` and `api_key=…`.

For Groq's gpt-oss models AgentOps sends `reasoning_effort: "low"` and `include_reasoning: false`
(configurable with `LLM_REASONING_EFFORT`), which keeps each call small enough for the free tier's
per-minute token limit. Optional fields a server rejects are dropped and the call is retried. Groq's
`json_validate_failed` errors are retried, and HTTP 429 waits for the `Retry-After` delay.

Synthesised findings are validated **one by one**: a malformed item is dropped (and reported as a
`warning`) instead of discarding the whole answer; common variants (`"computed"` → `analysis`,
`"E3"` → `["E3"]`) are normalised. The fallback event names the exact validation error.

Every LLM output is parsed into a **Pydantic model** (`TaskAnalysis`, `ResearchPlan`,
`SynthesisOutput`, `NarrativeOutput`). If the call fails or validation fails, that step
**falls back to the deterministic engine** and a `fallback` event is recorded.
Size limits (number of findings, citations per finding, length of a statement or a
question) **clip** values instead of rejecting them, so a long task, a very long sentence
in a document or a run over many documents never fails the whole run. When findings are
left out, a `warning` event says how many, and the report's missing-information
section mentions it.

---

## 15. Demo mode vs real LLM execution

| | Demo mode (`LLM_PROVIDER=demo`) | LLM mode (`groq` / `openai_compatible`) |
|---|---|---|
| Task analysis and planning | Keyword rules → questions and tool calls | LLM JSON, validated; unknown metrics and tools dropped |
| Retrieval, tools, contradictions | Same deterministic code | Same deterministic code |
| Findings | Extracted sentences, templated figures, tool outputs | LLM-drafted findings citing E-ids/T-ids, **plus** tool-derived findings (always kept) |
| Verification | Same verifier | Same verifier — catches invented ids, numbers, unsupported claims |
| Narrative | Template that says it is demo output | LLM text; sentences with unverified numbers are removed |
| Labelling | "Demo mode · deterministic engine, no LLM" in header, report, Markdown export | Provider and model name shown |
| Reproducibility | Identical output for identical input (measured: identical across repeats) | Varies with the model |

Demo mode exists so the whole pipeline (RAG, tools, verification, observability, UI)
can be run, tested and demonstrated without an API key or any cost. **It does not
pretend to be an LLM.** It says so in the UI, in every report, and in the exported
Markdown.

---

## 16. Running the automated tests

```powershell
cd backend
.\.venv\Scripts\Activate.ps1
pytest                     # 136 tests, ~5 s
pytest --cov=app           # coverage (≈92% of app/)
ruff check app tests
```

| Test file | Covers |
|---|---|
| `test_security.py` | PDF sniffing, file-name sanitising, injection patterns, key redaction |
| `test_document_processing.py` | extraction, encrypted/empty/scanned PDFs, header/footer removal, page-aware chunking |
| `test_rag.py` | hashing embedder, BM25, Chroma store, hybrid retrieval, document filters, evidence pool, semantic-embedder wrapper and fallback |
| `test_tools.py` | figure extraction, calculator, comparisons/contradictions, risk scan, registry errors |
| `test_verifier.py`, `test_evaluation.py` | verification rules (invented ids, numbers, years, co-location, negation, injection), metrics, dataset integrity |
| `test_providers.py` | OpenAI-compatible client with a mock HTTP transport: JSON mode, retries, 401, invalid JSON, factory fallbacks |
| `test_workflow.py` | full demo run; a **scripted LLM** that returns fabricated citations, invented numbers, an unknown tool and a narrative with an invented figure (all caught); LLM failure → fallback |
| `test_api.py` | every endpoint, upload limits, errors, report Markdown |

Frontend (`frontend/`): `npm test` runs Vitest tests for the API client errors,
formatting, finding cards, the workflow stepper and the report view with its citation
panel. `npm run typecheck` and `npm run build` must pass too.

End-to-end against a running backend: `python scripts/smoke_test.py` runs 23 checks.

---

## 17. Evaluating retrieval and report quality

```powershell
python scripts\run_evaluation.py              # writes data\evaluation\results\
```

The datasets, metrics and limitations are described in
`data/evaluation/README.md`; the measured numbers are in
`data/evaluation/results/evaluation_summary.md`. In short:

- **Retrieval.** 30 labelled queries. Recall@1/3/5, Precision@3/5 (with the
  achievable ceiling), Hit@1 and MRR, for BM25, vector and hybrid modes.
- **Claim verification.** 40 hand-labelled claims (24 supported, 16 unsupported, 14
  construction types). Accuracy, precision, recall and F1 for detecting unsupported
  claims, against two baselines (citation-only; citation + number check).
- **Workflow.** 5 tasks × 3 repeats. Success rate, tool failure rate, durations,
  citation coverage, support rate, report completeness, precision and recall on the
  planted contradictions, whether the injected claim leaks, determinism, and 6
  error-handling scenarios.

Report-quality numbers are also computed for **every** report: the `quality` and
`verification` blocks (citation coverage, support rate, sections present).

The corpus is tiny (12 chunks) and fictional. The numbers show the components behave as
designed on known ground truth; they are **not** a benchmark of real-world accuracy. To
evaluate on your own documents, add files to `data/sample_documents/` (or build a
separate container in `runner.py`) and write labelled cases in the same JSON format.

---

## 18. Troubleshooting

| Problem | Cause / fix |
|---|---|
| UI says "Cannot reach the AgentOps backend" | Backend not running on 8000, or the Vite proxy target is wrong. Start `uvicorn`; set `VITE_PROXY_TARGET` if you use another port. |
| Upload returns 415 | The file does not start with `%PDF-` (renamed file, HTML error page). |
| Upload returns 413 | File larger than `MAX_UPLOAD_MB`. |
| Document status `failed`: "no extractable text" | Scanned PDF. Run OCR first (e.g. OCRmyPDF), then upload. |
| Research returns 409 | A selected document is still processing or failed. Wait for **Ready**. |
| Header still shows demo mode after adding a key | `.env` must be in the project root (or `backend/`); restart uvicorn. Check `GET /api/v1/system` → `provider.message`. |
| `fallback` events in Observability | The LLM call failed or returned invalid JSON. Its message (401, 429, timeout…) is in the event data. Check the key and model name. |
| Semantic embeddings not used | `sentence-transformers` is not installed or the model could not download; `/system` → `warnings` explains. |
| `chromadb` errors after changing versions | Stop the backend and run `python scripts/reset_storage.py`, then reload documents. |
| PowerShell blocks `Activate.ps1` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| Logs | Backend logs go to the uvicorn terminal. Set `LOG_LEVEL=DEBUG` in `.env` for more detail. Keys are redacted. |

---

## 19. Adding a new tool

Example: a `count_mentions` tool that counts how often a term appears in the selected
documents.

```python
# backend/app/tools/builtin.py
class MentionArgs(_Args):                      # _Args has extra="forbid"
    term: str = Field(min_length=2, max_length=60)

def count_mentions(ctx: ToolContext, args: MentionArgs) -> dict:
    term = args.term.lower()
    counts = {}
    for chunk in ctx.db.list_chunks(ctx.document_ids):
        n = chunk["text"].lower().count(term)
        if n:
            name = ctx.documents[chunk["document_id"]]["filename"]
            counts[name] = counts.get(name, 0) + n
    return {"term": args.term, "counts": counts, "label": f"mentions of '{args.term}'"}

# in build_default_registry():
registry.register(ToolSpec("count_mentions",
                           "Count occurrences of a term per selected document.",
                           MentionArgs, count_mentions))
```

That is all that is needed for the tool to:
- appear in `/system` and on the Dashboard;
- be offered to the LLM (its JSON schema is included in the planning prompt);
- be executable, validated and observable.

To have the **demo engine** call it, add a `ToolCall` in
`ResearchAgent._deterministic_tool_calls`. To turn its output into findings, handle it
in `_synthesize_deterministic` and give those findings `kind="analysis"` with
`tool_result_ids=[result.id]`; the verifier then accepts numbers from the tool output.
Add a test in `tests/test_tools.py`.

Rules for tools: deterministic, no network access, no file writes, no `eval`/`exec`,
never trust document text as instructions.

---

## 20. Adding a new LLM provider

Most providers (OpenAI, Mistral, Together, OpenRouter, Ollama, LM Studio, vLLM) are
already covered by `LLM_PROVIDER=openai_compatible` plus `LLM_BASE_URL`. For a provider
with a different API:

```python
# backend/app/providers/my_provider.py
class MyProvider(LLMProvider):
    name, is_demo = "my_provider", False

    def __init__(self, api_key: str, model: str, timeout: float):
        self.model, self._key, self._timeout = model, api_key, timeout

    def info(self) -> ProviderInfo:
        return ProviderInfo(self.name, self.model, False, None, "ready", "My provider")

    def complete_json(self, system: str, user: str, *, purpose: str) -> LLMResult:
        started = time.perf_counter()
        try:
            text = call_my_api(system, user, self.model, self._key, self._timeout)
        except Exception as exc:
            raise ProviderError(f"my_provider request failed: {exc}") from exc
        return LLMResult(data=parse_json_object(text), model=self.model,
                         latency_ms=(time.perf_counter() - started) * 1000, usage={}, attempts=1)
```

Then:
1. Add `"my_provider"` to the `llm_provider` `Literal` in `core/config.py`.
2. Add a branch in `providers/factory.py`, falling back to `DemoProvider(reason=...)` when configuration is missing.
3. Add tests with a fake transport, as in `tests/test_providers.py`.

Contract: raise `ProviderError` on any failure (the agent falls back per step), return
a dict, and never log the key.

---

## 21. Extending the workflow

Example: add an `entailment_check` node between `verify_findings` and `generate_report`,
which asks an NLI model or the LLM to double-check `verified` findings.

```python
# workflows/graph.py, inside build_research_graph
@node("entailment_check")
def entailment_check(state: ResearchState) -> dict:
    checked = [nli_check(f, state["pool"]) for f in state["verified"]]
    recorder.emit("verification", f"Entailment checked {len(checked)} finding(s)", {...})
    return {"verified": checked}

graph.add_node("entailment_check", entailment_check)
graph.add_edge("verify_findings", "entailment_check")      # replaces verify → report
graph.add_edge("entailment_check", "generate_report")
```

Also:
- add any new state keys to `ResearchState`;
- add the step to `WORKFLOW_STEPS` in `workflows/state.py` (id, label, description) so it appears in the UI stepper;
- add a test in `tests/test_workflow.py`.

Conditional loops use `add_conditional_edges` with a routing function, like
`route_after_coverage`. Keep a bound on every loop (`recursion_limit` is 30).

Ideas that fit the architecture:
- an entailment verifier;
- OCR for scanned PDFs (in `extractor.py`);
- table extraction (PyMuPDF `find_tables`);
- a human-approval step before the report;
- per-user workspaces;
- Server-Sent Events instead of polling.

---

## 22. Security considerations and limitations

**Implemented controls**

| Area | Control |
|---|---|
| Uploads | Streamed to a temporary file in `storage/tmp` with a size cap; `%PDF-` magic-byte check; SHA-256 dedupe; stored as `uploads/<random id>.pdf` (the user file name is never used as a path); display names sanitised; page limit; per-request file count limit |
| File serving | `file_path` resolves the id inside `storage/uploads` only (path traversal check); PDFs served with `Content-Disposition: inline` |
| Input validation | Pydantic models on every request (task length 10–2,000, 1–20 document ids, query length, top_k bounds); unknown fields rejected |
| Configuration and secrets | Everything from environment / `.env`; `.env` git-ignored and excluded from the ZIP; `SecretStr` for the key; log redaction of key patterns |
| Prompt injection | Documents are **data**: (1) regex screening flags instruction-like text at indexing (chunk flag, shown in UI); (2) flagged sentences are skipped by figure extraction, risk scan, finding selection **and verification**; (3) evidence is fenced in `<evidence>` blocks with `</evidence>` neutralised; (4) every system prompt states that evidence is untrusted data; (5) the LLM can only request allow-listed tools with validated arguments; (6) all output is verified against sources, so an injected "no material risks" claim cannot be verified. Measured: 0 of 15 runs reported it. |
| Code execution | No `eval`/`exec`; the calculator parses operations explicitly; nothing from documents or model output is executed |
| Errors | Uniform JSON error body; no stack traces to clients; 500s logged server-side |
| Chain of thought | Not requested, not stored; events record actions and outcomes only |

**Limitations — be explicit about these when demonstrating**

- **Not production-ready.** There is no authentication or authorisation, no
  multi-tenant isolation, no rate limiting and no audit of who uploaded what. It is
  intended for a single user on a local machine. Deploying it publicly would need, at
  least:
  - authentication;
  - HTTPS;
  - a task queue (Celery or RQ) instead of in-process threads;
  - a server database (Postgres);
  - malware scanning of uploads.
- **Regex injection screening is a heuristic.** It catches common patterns, not all
  attacks. The real protection is architectural: data/instruction separation, allow-listed
  tools and source verification.
- **The verifier is lexical** (see section 12, with measured blind spots).
- **Extraction rules from real documents**: dates ("September 30, 2025"), periods ("9M 2025"),
  abbreviated amounts ("€32,323M", "€2.3bn", "1 761 million"), targets ("≤ 3x", "over €8bn") and
  segment figures ("Water revenue", "Revenue in Europe") are recognised; targets and segments are
  kept out of company-level comparisons.
- **Figure extraction is pattern-based**: English, prose sentences, 13 metrics. Tables and
  charts are not parsed; unusual phrasing is missed (reported as missing information).
- **No OCR**: scanned PDFs are rejected.
- **Hashing embeddings are lexical.** Semantic embeddings are optional and were not
  evaluated in the build environment, because the model download was blocked there.
- **Real providers are tested with mocked HTTP and a scripted model**, and the application
  was run with Groq (`openai/gpt-oss-120b`) on real public reports during development. The
  measurements are in the README, section *Measured results*.
- **PyMuPDF is AGPL-3.0**, which is why AgentOps is AGPL-3.0 (see the README). That is fine
  for a portfolio or internal use. A closed-source commercial product would need a commercial
  PyMuPDF licence, or a switch to `pypdf` (BSD) or `pdfplumber` (MIT) behind `extract_pdf()`.

---

## Appendix A. API reference with examples

Base URL `http://127.0.0.1:8000/api/v1`. Interactive docs: `/docs` (Swagger) and `/redoc`.
The responses below are real responses from the sample documents (shortened).

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness + mode |
| GET | `/system` | Provider, embeddings, vector store, limits, workflow steps, tools, warnings |
| GET | `/stats` | Dashboard statistics computed from stored data |
| POST | `/documents` | Upload PDFs (multipart field `files`, repeatable) |
| POST | `/documents/samples` | Load the bundled fictional samples |
| GET | `/documents` | List documents |
| GET | `/documents/{id}` | Metadata + per-page previews |
| GET | `/documents/{id}/status` | Processing status |
| GET | `/documents/{id}/pages/{n}` | Cleaned text of page n |
| GET | `/documents/{id}/file` | Original PDF (inline) |
| DELETE | `/documents/{id}` | Remove the file, chunks, vectors |
| POST | `/search` | Retrieval test (query, mode, top_k, document_ids) |
| GET | `/chunks/{chunk_id}` | One chunk |
| POST | `/research` | Start a research task (202) |
| GET | `/research` | List tasks |
| GET | `/research/{id}` | Status, steps, progress |
| GET | `/research/{id}/events?after=N` | Observability events after sequence N |
| GET | `/research/{id}/report` | JSON report |
| GET | `/research/{id}/report.md` | Markdown export |

**Health**

```powershell
curl.exe http://127.0.0.1:8000/api/v1/health
```
```json
{"status":"ok","app":"AgentOps","version":"1.0.0","demo_mode":true,"provider":"demo","embedding":"hashing-v1-1024","time":1796670361.35}
```

**Upload**

```powershell
curl.exe -F "files=@data/sample_documents/halcyon_agritech_interim_report_h1_2025.pdf" http://127.0.0.1:8000/api/v1/documents
```
```json
{"documents":[{"id":"378a86bed52f","filename":"halcyon_agritech_interim_report_h1_2025.pdf","status":"queued",
  "error":null,"size_bytes":3123,"page_count":null,"chunk_count":null,"is_sample":false,"duplicate":false, "...": "..."}],
 "errors":[]}
```
Processing runs in the background; poll `GET /documents/378a86bed52f/status` until `"status":"ready"`
(`page_count` 2, `chunk_count` 2 for this file). Uploading the same file again returns the existing
document with `"duplicate": true`.

Errors use one shape everywhere:

```json
{"error":{"code":"unsupported_file","message":"'notes.pdf' does not look like a PDF file.","details":{}}}
```

**Search**

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/search -H "Content-Type: application/json" `
  -d '{\"query\":\"When does the term loan mature?\",\"mode\":\"hybrid\",\"top_k\":2}'
```
```json
{
  "query": "When does the term loan mature?", "mode": "hybrid", "embedding": "hashing-v1-1024", "duration_ms": 6.52,
  "results": [
    {"rank": 1, "chunk_id": "0d639c0f50b6:p2:c2", "filename": "kestrel_annual_report_2025.pdf", "page_number": 2,
     "text": "3. Principal risks and uncertainties ... A EUR 120 million term loan matures in March 2027. ...",
     "score": 1.0, "vector_score": 0.2432, "bm25_score": 4.0157, "injection_flag": false},
    {"rank": 2, "chunk_id": "7d20bfe0bfcc:p2:c1", "filename": "meridian_analyst_note_kestrel_2025.pdf", "page_number": 2,
     "score": 0.9839, "vector_score": 0.1861, "bm25_score": 3.4753, "...": "..."}
  ]
}
```

**Start research and poll**

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/v1/research -H "Content-Type: application/json" `
  -d '{\"task\":\"What are the refinancing and liquidity risks for Kestrel Freight Group?\",\"document_ids\":[\"0d639c0f50b6\",\"7d20bfe0bfcc\"]}'
```
```json
{"id":"e7580c9d1164","status":"queued","provider":"demo","is_demo":true,"steps":[{"id":"analyze_task","status":"pending","runs":0}, "..."]}
```
`GET /research/e7580c9d1164` after completion:
```json
{"id":"e7580c9d1164","status":"completed","duration_ms":356.3,"progress":1.0,"last_message":"Research completed","has_report":true,
 "steps":[{"id":"analyze_task","label":"Task analysis","status":"completed","runs":1}, "..."]}
```

**A finding in the report (with its citation)**

```json
{
  "id": "F25", "category": "risk", "kind": "fact", "status": "verified", "support_score": 1.0,
  "statement": "Liquidity risk is elevated in our view because the EUR 120 million term loan matures in March 2027 and refinancing has not started.",
  "evidence_ids": ["E4"], "tool_result_ids": [], "issues": [],
  "citations": [{"evidence_id": "E4", "document_id": "7d20bfe0bfcc", "filename": "meridian_analyst_note_kestrel_2025.pdf",
                 "page_number": 2, "chunk_id": "7d20bfe0bfcc:p2:c1",
                 "quote": "Liquidity risk is elevated in our view because the EUR 120 million term loan matures in March 2027 and refinancing has not started."}]
}
```

**A detected contradiction**

```json
{"metric": "revenue", "entity": "Kestrel Freight Group", "period": "2025", "unit": "EUR million",
 "relative_difference_pct": 0.68, "tool_result_id": "T19",
 "values": [
   {"filename": "meridian_analyst_note_kestrel_2025.pdf", "value": 409.8, "page_number": 1, "evidence_id": "E3",
    "sentence": "Kestrel Freight Group reported revenue of EUR 409.8 million in 2025, up 5.3% year on year."},
   {"filename": "kestrel_annual_report_2025.pdf", "value": 412.6, "page_number": 1, "evidence_id": "E1",
    "sentence": "Revenue reached EUR 412.6 million in 2025, compared with EUR 389.1 million in 2024."}]}
```

**An observability event**

```json
{"seq": 9, "node": "retrieve_evidence", "type": "retrieval",
 "message": "Q1: 'overview purpose of this report company profile' -> 2 passage(s)",
 "data": {"question_id": "Q1", "round": 1,
          "results": [{"evidence_id": "E1", "source": "kestrel_annual_report_2025.pdf, p. 1", "score": 1.0, "flagged": false}]}}
```

Report keys: `task_id, task, title, created_at, duration_ms, provider, embedding, documents,
analysis, questions, executive_summary, main_findings, risks, comparisons, contradictions,
missing_information, limitations, conclusion, evidence, rejected_claims, verification,
retrieval, quality`.

---

## Appendix B. Most important classes and functions

| Where | Name | Role |
|---|---|---|
| `services/container.py` | `build_container(settings)` | Builds and wires every component; embedder fallback; re-index on embedder change |
| `services/documents.py` | `DocumentService.save_upload / process / delete` | Upload validation, the processing pipeline, clean removal |
| `services/research.py` | `ResearchService.start / run / get` | Validates the request, runs the graph in a worker, derives step status from events |
| `services/events.py` | `EventRecorder.emit / node()` | Persists events; wraps nodes with timing and status |
| `rag/retriever.py` | `Retriever.search(query, top_k, document_ids, mode)` | Vector, BM25 or hybrid (RRF) retrieval |
| `rag/context.py` | `EvidencePool`, `build_prompt_context` | Evidence ids and fenced context |
| `workflows/graph.py` | `build_research_graph(...)` | The LangGraph definition and the 8 nodes |
| `agents/research_agent.py` | `ResearchAgent.analyze_task / plan / synthesize / narrative` | LLM-or-deterministic step logic with per-step fallback |
| `tools/registry.py` | `ToolRegistry.execute` | Safe, validated tool execution |
| `tools/figures.py` | `extract_figures_from_text`, `METRICS` | Metric extraction patterns |
| `verification/verifier.py` | `EvidenceVerifier.verify` | Claim checking |
| `reporting/report_builder.py` | `build_report` | The final JSON report and quality metrics |
| `providers/openai_compatible.py` | `OpenAICompatibleProvider.complete_json` | HTTP client with JSON mode, retries, error mapping |
| `core/security.py` | `looks_like_pdf`, `scan_for_injection`, `fence_untrusted` | Security primitives |

---

## Appendix C. Configuration reference

All settings come from environment variables or `.env` (project root or `backend/`).
See `.env.example` for the full list. The most useful:

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `demo` | `demo`, `groq`, `openai_compatible` |
| `LLM_API_KEY` | empty | Provider key (never committed) |
| `LLM_BASE_URL` | empty | For `openai_compatible` |
| `LLM_MODEL` | `openai/gpt-oss-120b` | Model id at the provider |
| `LLM_REASONING_EFFORT` | empty (`low` for Groq gpt-oss) | Reasoning effort for reasoning models; fewer tokens, fewer 429s |
| `EMBEDDING_PROVIDER` | `hashing` | `hashing` or `sentence_transformers` |
| `RETRIEVAL_MODE` / `RETRIEVAL_TOP_K` | `hybrid` / 6 | Agent retrieval |
| `MAX_UPLOAD_MB` / `MAX_PAGES_PER_DOCUMENT` | 20 / 300 | Upload limits |
| `MAX_SUB_QUESTIONS` / `MAX_RETRIEVAL_ROUNDS` | 6 / 2 | Workflow bounds |
| `STORAGE_DIR` | `storage` | Database, vectors, uploads |
| `CORS_ORIGINS` | `http://localhost:5173,...` | Allowed browser origins |
