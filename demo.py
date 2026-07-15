"""Walkthrough of both halves of the pipeline.

    uv run python demo.py              # build if needed, then ask the demo questions
    uv run python demo.py --ask "..."  # ask one question of your own
    uv run python demo.py --rebuild    # force the offline pass to run again

Runs as a plain script, so there is no notebook kernel to configure — `uv run`
executes it in the project's .venv.

Needs an OpenAI key in a .env at the repo root:

    OPENAI_API_KEY=sk-...
"""

import argparse
import json
from pathlib import Path

from src.corpus_extraction import build_corpus_schema
from src.search_in_corpus import search_in_corpus

DATA = "data/ICRI Field Archive"
OUT = "build"

QUESTIONS = [
    # A species tag fans out across every case filed under it; the answer covers
    # all of them, and the analyst is a different role from the investigator.
    "Who was the analyst on cases involving Yeti?",
    # A case ID pins exactly one case.
    "What happened in ICRI-AFR-2020-6143, and what evidence was collected?",
    # A person, matched on surname whatever title the document uses.
    "Which cases did Fenwick lead, and where were they?",
    # Nothing in the schema models a smell — the answer comes from the text.
    "What did witnesses report smelling during Yeti sightings?",
    # The model knows Godzilla; the archive doesn't. It should say so.
    "What did the Godzilla investigation conclude?",
]


def rule(title: str) -> None:
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def show_a_case(out: str) -> None:
    """Print one case: the tags a query filters on, and the text it answers from."""
    cases = [json.loads(line) for line in Path(out, "cases.jsonl").open(encoding="utf-8")]
    case = max(cases, key=lambda c: len(c["source_doc_ids"]))

    print(f"\n{len(cases)} cases in the corpus. The one drawing on the most documents:\n")
    print("TAGS — what a query filters on")
    for k, v in case.items():
        if k not in ("text", "narrative", "source_paths") and v not in (None, [], ""):
            print(f"  {k:20} {v}")

    print("\nTEXT — what the answer is written from")
    print(f"  {len(case['text']):,} chars from {len(case['source_doc_ids'])} documents:")
    for p in case["source_paths"]:
        print(f"    {p}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ask", help="Ask a single question instead of the demo set.")
    ap.add_argument("--rebuild", action="store_true", help="Rebuild even if cases.jsonl exists.")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()

    # ---- Offline: archive -> cases.jsonl. Once; the caches make a re-run cheap.
    if args.rebuild or not Path(args.out, "cases.jsonl").exists():
        rule("OFFLINE — building the corpus")
        print("Reading every document, OCR-ing the scans, extracting case fields.")
        print("First run takes a few minutes; after that it is cached.\n")
        build_corpus_schema(data=args.data, out=args.out)
    else:
        rule("OFFLINE — corpus already built")
        print(f"Using {args.out}/cases.jsonl. Pass --rebuild to run the offline pass again.")

    show_a_case(args.out)

    # ---- Online: question -> tags -> matching cases -> answer from their text.
    rule("ONLINE — asking the corpus")
    for q in [args.ask] if args.ask else QUESTIONS:
        print(f"\nQ: {q}")
        print(f"A: {search_in_corpus(q, out=args.out, verbose=True)}")
        print("-" * 72)


if __name__ == "__main__":
    main()
