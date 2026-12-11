"""Measure figure extraction on real reports against figures checked by hand.

    python scripts/benchmark_real_documents.py                       # both extractors
    python scripts/benchmark_real_documents.py --mode pattern        # no language model needed
    python scripts/benchmark_real_documents.py --pause 60            # wider gap between documents
    python scripts/benchmark_real_documents.py --expected local/real_documents.json --pdf-dir local/pdfs

The expected-figures file lists, for each document, figures a person read in the PDF
(metric, period, value, unit, page). Third-party PDFs and this file stay on your machine:
`local/` is ignored by git. See `data/evaluation/real_documents.example.json` for the format.

For every expected figure the script retrieves passages the way the agent does
("<entity> <metric> <period>"), runs the extractor(s) on them and classifies the result:

  correct       a figure of that document and metric with the value (within 1%) and the period
  no period     the value was found but without a period (safe: shown as "—", never as a claim)
  wrong period  the value was found with another period (the dangerous case)
  missed        the value was not found, or found only as a change, a forecast, a segment's or a
                prior-period comparative, which `compare_metric` leaves out of its reports

Nothing here changes the application; it only reads.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "backend"))

from app.agents.research_agent import ResearchAgent  # noqa: E402
from app.core.config import Settings  # noqa: E402
from app.evaluation.runner import _release_chroma  # noqa: E402
from app.rag.context import EvidencePool  # noqa: E402
from app.services.container import build_container  # noqa: E402
from app.tools.builtin import FiguresArgs, extract_figures  # noqa: E402
from app.tools.figures import METRICS  # noqa: E402
from app.tools.llm_figures import preceding_text_lookup  # noqa: E402
from app.tools.registry import ToolContext  # noqa: E402

TOLERANCE = 0.01

# The flags `compare_metric` excludes. Every expected figure is the company's own figure for
# the period stated, so a figure carrying one of these is not that figure, whatever it reads.
EXCLUDED_FLAGS = ("is_change", "is_forecast", "is_segment", "is_comparative")


def wait_before_document(seconds: float, index: int, calls_model: bool) -> float:
    """How long to wait before the document at `index`, in seconds.

    One document is one model call, and the rate limit of a free account is counted per
    minute, so reading two documents back to back can cost the second one its call. The
    wait is only worth anything before a document that calls the model, and never before
    the first one, which has nothing to wait for.
    """
    if index <= 0 or seconds <= 0 or not calls_model:
        return 0.0
    return seconds


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= TOLERANCE * max(abs(a), abs(b), 1e-9)


def _classify(expected: dict, doc_id: str, figures: list[dict]) -> tuple[str, dict | None]:
    candidates = [f for f in figures if f["document_id"] == doc_id and f["metric"] == expected["metric"]
                  and not any(f.get(flag) for flag in EXCLUDED_FLAGS) and f["unit"] == expected["unit"]
                  and _close(f["value"], expected["value"])]
    for f in candidates:
        if (f.get("period") or "") == expected["period"]:
            return "correct", f
    wrong = [f for f in candidates if f.get("period")]
    if wrong:
        return "wrong period", wrong[0]
    if candidates:
        return "no period", candidates[0]
    return "missed", None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--expected", default=str(REPO / "local" / "real_documents.json"))
    parser.add_argument("--pdf-dir", default=str(REPO / "local" / "pdfs"))
    parser.add_argument("--mode", choices=["both", "pattern", "llm"], default="both")
    parser.add_argument("--pause", type=float, default=30.0, metavar="SECONDS",
                        help="seconds to wait between documents, to stay under the model's rate limit "
                             "(default: 30; ignored when no document calls the model)")
    args = parser.parse_args()

    expected_path, pdf_dir = Path(args.expected), Path(args.pdf_dir)
    if not expected_path.exists():
        print(f"Expected-figures file not found: {expected_path}\n"
              "Copy data/evaluation/real_documents.example.json there and fill it in.")
        return 2
    spec = json.loads(expected_path.read_text(encoding="utf-8"))

    tmp = Path(tempfile.mkdtemp(prefix="agentops-bench-"))
    try:
        settings = Settings(storage_dir=tmp, research_workers=1)
        container = build_container(settings)
        try:
            agent = ResearchAgent(container.research.provider, container.registry.describe())
            modes = ["pattern", "llm"] if args.mode == "both" else [args.mode]
            if "llm" in modes and not agent.uses_llm:
                print("No language model configured (LLM_PROVIDER=demo): measuring the pattern extractor only.")
                modes = ["pattern"]

            documents = {}
            for entry in spec["documents"]:
                path = pdf_dir / entry["file"]
                if not path.exists():
                    print(f"Skipping {entry['file']}: not found in {pdf_dir}")
                    continue
                doc = container.documents.save_upload(io.BytesIO(path.read_bytes()), path.name)
                container.documents.wait(doc["id"])
                row = container.db.get_document(doc["id"])
                if row["status"] != "ready":
                    print(f"Skipping {entry['file']}: {row.get('error') or row['status']}")
                    continue
                documents[entry["file"]] = row

            # One pool and one model call per document, like one research run: the passages
            # retrieved for every expected figure of that document, read together.
            rows, totals, diagnostics = [], {m: {} for m in modes}, {}
            by_file: dict[str, list[dict]] = {}
            for exp in spec["figures"]:
                if exp["file"] in documents:
                    by_file.setdefault(exp["file"], []).append(exp)
            for index, (file, expected) in enumerate(by_file.items()):
                delay = wait_before_document(args.pause, index, "llm" in modes)
                if delay:
                    print(f"Waiting {delay:g}s before the next document, to stay under the rate limit.",
                          flush=True)
                    time.sleep(delay)
                doc = documents[file]
                pool = EvidencePool()
                for exp in expected:
                    query = f"{doc.get('entity') or ''} {METRICS[exp['metric']]['label']} {exp['period']}"
                    for passage in container.retriever.search(query, top_k=6, document_ids=[doc["id"]]):
                        pool.add(passage, "Q1")
                ctx = ToolContext(retriever=container.retriever, db=container.db, pool=pool,
                                  document_ids=[doc["id"]], documents={doc["id"]: doc})
                figures_by_mode = {}
                for mode in modes:
                    if mode == "pattern":
                        figures_by_mode[mode] = extract_figures(ctx, FiguresArgs())["figures"]
                    else:
                        events: list[tuple] = []
                        model = agent.extract_figures_llm(
                            pool, [doc], lambda kind, message, data=None, _ev=events, **_: _ev.append(
                                (kind, message, data)),
                            preceding_text_lookup(container.db))
                        figures_by_mode[mode] = model or []
                        diagnostics[file] = (len(pool), events, model or [])
                for exp in expected:
                    results = {}
                    for mode, figures in figures_by_mode.items():
                        outcome, fig = _classify(exp, doc["id"], figures)
                        totals[mode][outcome] = totals[mode].get(outcome, 0) + 1
                        results[mode] = (outcome, fig)
                    rows.append((exp, results))
        finally:
            container.shutdown()
            _release_chroma()  # Windows keeps Chroma's files locked until its clients are closed
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{len(rows)} expected figure(s)\n")
    for exp, results in rows:
        label = f"{Path(exp['file']).stem[:28]:28} {exp['metric']:14} {exp['period']:12} {exp['value']:>10g}"
        parts = []
        for mode, (outcome, fig) in results.items():
            extra = f" (as {fig.get('period') or '—'}, p.{fig['page_number']})" if fig else ""
            parts.append(f"{mode}: {outcome}{extra}")
        print(f"  {label}  " + " | ".join(parts))
    for file, (passages, events, accepted) in diagnostics.items():
        print(f"\nModel on {Path(file).stem[:40]} ({passages} passages):")
        for kind, message, data in events:
            if kind in ("fallback", "verification"):
                print(f"  {message}")
                for reason, count in Counter((data or {}).get("rejected", [])).most_common():
                    print(f"    rejected {count}x: {reason}")
        for f in accepted:
            flags = [n for n in ("is_change", "is_comparative", "is_segment", "is_forecast") if f.get(n)]
            print(f"    kept: {f['metric']:14} {f['value']:>10g} {f['unit']:12} {f.get('period') or '—':12} "
                  f"p.{f['page_number']} {' '.join(flags)}")
    print("\n| Extractor | correct | no period | wrong period | missed |\n|---|---|---|---|---|")
    for mode, counts in totals.items():
        print(f"| {mode} | {counts.get('correct', 0)} | {counts.get('no period', 0)} | "
              f"{counts.get('wrong period', 0)} | {counts.get('missed', 0)} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
