"""Run the AgentOps evaluation suite and write measured results.

Usage (from the repository root, with the backend virtual environment active):

    python scripts/run_evaluation.py                       # demo mode, hashing embeddings
    python scripts/run_evaluation.py --repeats 1
    python scripts/run_evaluation.py --embedding sentence_transformers   # needs requirements-semantic.txt

Results go to data/evaluation/results/ (evaluation_results.json + evaluation_summary.md).
The evaluation uses a temporary storage folder; your own uploads are not touched.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.logging import configure_logging  # noqa: E402
from app.evaluation import runner  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=3, help="runs per workflow task (default 3)")
    parser.add_argument("--embedding", choices=["hashing", "sentence_transformers"], default=None)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "evaluation" / "results")
    args = parser.parse_args()
    configure_logging("WARNING")

    if args.embedding:
        original = runner.build_eval_container
        runner.build_eval_container = lambda storage, **kw: original(  # type: ignore[assignment]
            storage, embedding_provider=args.embedding, **kw)

    results = runner.run_all(args.output, repeats=args.repeats)
    print((args.output / "evaluation_summary.md").read_text(encoding="utf-8"))
    print(f"Embedding used: {results['meta']['embedding']}")
    print(f"Wrote {args.output / 'evaluation_results.json'}")


if __name__ == "__main__":
    main()
