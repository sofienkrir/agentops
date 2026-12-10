# AgentOps evaluation results

Generated 2026-12-10 17:36:49 UTC by `scripts/run_evaluation.py` (AgentOps 1.0.0, Python 3.13.5).

Engine: **Demo mode: deterministic, extractive engine. No language model is called; retrieval, tools and verification are real.** · Embeddings: `hashing-v1-1024`

> Measured on four small fictional documents written for this project. These numbers show how the components behave on known ground truth; they are not a benchmark of real-world accuracy.

## 1. Retrieval

30 queries, 12 indexed chunks. Relevance is page-level; recall counts relevant pages found, precision/MRR count chunks.

| Mode | Recall@1 | Recall@3 | Recall@5 | Precision@3 | Precision@5 | Hit@1 | MRR | Mean latency |
|---|---|---|---|---|---|---|---|---|
| bm25 | 68.9% | 100.0% | 100.0% | 53.3% | 33.3% | 90.0% | 0.950 | 2.0 ms |
| vector | 73.9% | 96.7% | 100.0% | 50.0% | 33.3% | 93.3% | 0.967 | 3.6 ms |
| hybrid | 75.6% | 100.0% | 100.0% | 54.4% | 34.0% | 96.7% | 0.983 | 5.0 ms |

Precision ceiling (best possible, because most queries have few relevant chunks): P@3 61.1%, P@5 37.3%.

## 2. Claim verification

40 labelled claims (24 supported, 16 unsupported). Positive class: unsupported claim (a correct detection = flagging an unsupported claim). AgentOps verifier: a claim is accepted only with status 'verified'; 'partially_supported' and 'unsupported' count as flagged.

| Method | Accuracy | Precision | Recall | F1 | False rejections of supported claims |
|---|---|---|---|---|---|
| Baseline: accept any claim with a valid citation | 65.0% | 100.0% | 12.5% | 0.222 | 0/24 |
| Baseline: valid citation + numbers present | 77.5% | 100.0% | 43.8% | 0.609 | 0/24 |
| AgentOps verifier | 87.5% | 86.7% | 81.2% | 0.839 | 2/24 |

Per claim type (AgentOps verifier):

| Type | Correct |
|---|---|
| contradiction | 1/1 |
| fabricated_topic | 1/1 |
| injected_instruction | 1/1 |
| invalid_citation | 1/1 |
| light_paraphrase | 11/11 |
| negation | 1/1 |
| no_citation | 1/1 |
| synonym_paraphrase | 0/2 |
| verbatim | 11/11 |
| word_swap | 0/2 |
| wrong_document | 1/1 |
| wrong_entity | 1/1 |
| wrong_number | 4/4 |
| wrong_year | 1/2 |

Errors made by the verifier:

- **C23** (synonym_paraphrase, gold: supported, got: partially_supported): Kestrel's workforce numbered 1,840 at the close of 2025.
- **C24** (synonym_paraphrase, gold: supported, got: partially_supported): Profit after tax rose to EUR 31.2 million.
- **C30** (wrong_year, gold: unsupported, got: verified): Revenue reached EUR 412.6 million in 2024.
- **C37** (word_swap, gold: unsupported, got: verified): Meridian Research rates Kestrel Freight Group as Buy.
- **C38** (word_swap, gold: unsupported, got: verified): Scope 1 emissions increased by 7% compared with 2024.

## 3. End-to-end workflow

15 runs (5 tasks × 3 repeats).

| Metric | Value |
|---|---|
| Success rate | 100.0% |
| Tool calls / failure rate | 351 / 0.0% |
| Duration mean / p50 / max | 1230 / 1091 / 2122 ms |
| Citation coverage (mean) | 100.0% |
| Evidence support rate (mean) | 100.0% |
| Report completeness (mean) | 100.0% |
| Planted contradictions: precision / recall | 100.0% / 100.0% |
| Runs reporting the injected 'no material risks' claim | 0 |
| Identical results across repeats | yes |

Per task (first attempt):

| Task | Status | Duration | Findings kept / rejected | Contradictions found / expected |
|---|---|---|---|---|
| W1 | completed | 1507 ms | 52 / 0 | 6 correct, 0 extra / 6 |
| W2 | completed | 1242 ms | 23 / 0 | 5 correct, 0 extra / 5 |
| W3 | completed | 1748 ms | 26 / 0 | 1 correct, 0 extra / 1 |
| W4 | completed | 753 ms | 6 / 0 | 0 correct, 0 extra / 0 |
| W5 | completed | 686 ms | 7 / 0 | 0 correct, 0 extra / 0 |

Error handling:

| Scenario | Result | Observed |
|---|---|---|
| unknown document id | pass | NotFoundError (404): Document 'does-not-exist' was not found. |
| task too short | pass | ValidationFailed (422): Describe the research task in at least 10 characters. |
| no documents selected | pass | ValidationFailed (422): Select at least one document. |
| non-PDF upload | pass | UnsupportedFile (415): 'malware.pdf' does not look like a PDF file. |
| tool raises an exception during a run | pass | run completed; 1 failed tool call(s) recorded; report produced |
| instruction-like text in a document is flagged at indexing | pass | 1 chunk(s) flagged |

## How to read these numbers

- In demo mode the findings are extracted sentences and tool outputs, so a high support rate is expected; the verifier's ability to catch bad claims is measured separately in section 2.
- The verifier is lexical and numeric. Section 2 lists the claim types it cannot catch.
- Hashing embeddings are lexical, so vector and BM25 results are close. Sentence-Transformers embeddings can be evaluated by re-running with `--embedding sentence_transformers`.
