"""Offline: turn the document archive into the case corpus.

    build_corpus_schema()                     # from Python
    uv run python -m src.corpus_extraction    # from the shell

One pass over every file: clean it up, get its text (OCR for scans), read the
case fields off it, then group by case ID and write one line per case to
`cases.jsonl` — tags plus the full text of every document behind that case.

Both slow stages are cached by content hash under the output directory, so
only new or changed documents hit OCR or the API.
"""

import argparse
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .export import write_cases
from .extract import extract
from .llm import DEFAULT_MODEL, get_client, parse_with_llm
from .normalize import CASE_RE
from .parse import detect_type, parse_document
from .schema import (
    FI3,
    FIELD_NOTE,
    MAU,
    REGIONAL,
    TRANSCRIPT,
    Case,
    Document,
)

SUPPORTED = {".pdf", ".docx", ".html", ".jpg", ".jpeg", ".png"}

# Fields relying on LLM extraction.
LLM_TYPES = {FI3, REGIONAL, FIELD_NOTE, TRANSCRIPT, MAU}

# Conflict handling: Which source to believe when two documents state the same field differently.
TRUST = {FI3: 0, REGIONAL: 1, FIELD_NOTE: 2, MAU: 3, TRANSCRIPT: 4}

MERGE_FIELDS = [
    "subject_raw", "subject_canonical", "subject_type", "classification",
    "date_filed", "date_incident",
    "investigator", "analyst", "sample_type",
    "locality", "region", "terrain", "time_of_day", "weather",
    "visibility", "duration", "distance", "witness_ref", "n_witnesses",
    "reliability", "narrative",
]

# A normalized date travels with the raw string it came from, so both are taken
# from the same source rather than merged independently.
DATE_FIELDS = {"date_filed": "date_filed_raw", "date_incident": "date_incident_raw"}

_YEAR4 = re.compile(r"\b\d{4}\b")

# What each document type is actually authoritative about; types not listed
# speak to the whole case - distinguishing between weaker and stronger sources.
TYPE_OWNS = {
    MAU: {
        "subject_raw", "subject_canonical", "subject_type",
        "analyst", "sample_type", "date_filed", "date_filed_raw",
    },
    TRANSCRIPT: {
        "subject_raw", "subject_canonical", "investigator", "locality", "region",
        "date_incident", "date_incident_raw", "narrative", "n_witnesses",
        "time_of_day", "weather", "visibility", "duration",
    },
    FIELD_NOTE: {
        "subject_raw", "subject_canonical", "classification", "locality", "region",
        "date_incident", "date_incident_raw", "witness_ref",
    },
}


def build_corpus_schema(
    data: str = "data/ICRI Field Archive",
    out: str = "build",
    ocr: bool = True,
    llm: bool = True,
    api_key: str = None,
    model: str = DEFAULT_MODEL,
    workers: int = 8,
    quiet: bool = False,
) -> Dict:
    """Build `cases.jsonl` from the archive. The offline half of the pipeline.

    Returns a summary; the file on disk is the actual output.
    """
    data_dir, out_dir = Path(data), Path(out)
    if not data_dir.is_dir():
        raise NotADirectoryError(data_dir)

    docs = _read_documents(data_dir, out_dir, ocr, quiet)
    cases = _form_cases(docs, out_dir, llm, api_key, model, workers, quiet)
    path = write_cases(out_dir, cases)

    if not quiet:
        _report(docs, cases, path)

    return {
        "documents": len(docs),
        "cases": len(cases),
        "path": str(path),
    }


def _read_documents(data_dir: Path, out_dir: Path, ocr: bool, quiet: bool) -> List[Document]:
    """Clean up every file and get its text."""
    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED)
    if not quiet:
        print(f"Reading {len(files)} files from {data_dir}")

    docs: List[Document] = []
    cache = out_dir / "text"
    for i, path in enumerate(files, 1):
        rel = path.relative_to(data_dir)
        text, method, n_pages = extract(path, allow_ocr=ocr, cache_dir=cache)
        docs.append(
            Document(
                doc_id=path.stem,
                path=str(rel),
                folder=rel.parts[0] if len(rel.parts) > 1 else ".",
                ext=path.suffix.lower(),
                doc_type=detect_type(text, path.suffix.lower()),
                n_pages=n_pages,
                n_chars=len(text),
                extraction_method=method,
                text=text,
            )
        )
        if not quiet and (i % 50 == 0 or i == len(files)):
            print(f"  read {i}/{len(files)}")
    return docs


def _form_cases(
    docs: List[Document],
    out_dir: Path,
    llm: bool,
    api_key: Optional[str],
    model: str,
    workers: int,
    quiet: bool,
) -> List[Case]:
    """Read fields off each document, then group by case ID."""
    client = get_client(api_key) if llm else None

    # Field extraction runs concurrently: each document is an independent
    # network call, so the wall clock is the slowest one, not the sum.
    llm_docs = [d for d in docs if client and d.doc_type in LLM_TYPES and d.text.strip()]
    extracted: Dict[str, Case] = {}
    if llm_docs:
        if not quiet:
            print(f"Extracting fields from {len(llm_docs)} documents via {model}")
        extracted = _llm_pass(llm_docs, client, model, out_dir / "llm", workers, quiet)

    claims: Dict[str, List[Tuple[str, Case]]] = defaultdict(list)
    texts: Dict[str, List[Document]] = defaultdict(list)

    for doc in docs:
        case = extracted.get(doc.doc_id)
        if case is None and doc.doc_type in LLM_TYPES:
            # LLM off, or the call failed — the regex parsers still cover it.
            parsed = parse_document(doc.text, doc.doc_type, doc.doc_id)
            case = parsed[0] if parsed else None
        if case is not None:
            claims[case.case_id].append((doc.doc_type, _mask_to_role(case, doc.doc_type)))

        # A document joins every case it cites, which is what puts a memo, a lab
        # report or a knowledge base article's text onto the right cases without
        # a rule per document type.
        for case_id in set(CASE_RE.findall(doc.text or "")):
            texts["ICRI-%s-%s-%s" % case_id].append(doc)

    cases = []
    for case_id in sorted(set(claims) | set(texts)):
        cases.append(_merge(case_id, claims.get(case_id, []), texts.get(case_id, [])))
    return cases


def _llm_pass(llm_docs, client, model, cache_dir, workers, quiet) -> Dict[str, Case]:
    out: Dict[str, Case] = {}
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(parse_with_llm, d.text, d.doc_id, client, model, cache_dir): d
            for d in llm_docs
        }
        for fut in as_completed(futures):
            d = futures[fut]
            try:
                case = fut.result()
            except Exception as e:  # noqa: BLE001 - fall back rather than abort
                print(f"    {d.path}: {type(e).__name__}: {e}")
                case = None
            if case is not None:
                out[d.doc_id] = case
            done += 1
            if not quiet and (done % 25 == 0 or done == len(llm_docs)):
                print(f"  extracted {done}/{len(llm_docs)}")
    return out


def _mask_to_role(case: Case, doc_type: str) -> Case:
    """Blank the fields this document type has no standing to state."""
    owns = TYPE_OWNS.get(doc_type)
    if owns is None:
        return case
    for f in MERGE_FIELDS + list(DATE_FIELDS.values()):
        if f not in owns and getattr(case, f, None) is not None:
            setattr(case, f, None)
    return case


def _merge(case_id: str, entries: List[Tuple[str, Case]], docs: List[Document]) -> Case:
    """One case from every document that spoke about it.

    Each field is filled from the most trustworthy source that states it, and
    the text of every document citing the case is carried along so the answerer
    can read the source for anything the tags don't capture.
    """
    entries = sorted(entries, key=lambda e: TRUST.get(e[0], 99))
    best = Case(case_id=case_id)

    if entries:
        best.office, best.year = entries[0][1].office, entries[0][1].year
    else:
        m = CASE_RE.search(case_id)
        best.office, best.year = (m.group(1), int(m.group(2))) if m else (None, None)

    for f in MERGE_FIELDS:
        for _, c in _order_for(f, entries):
            v = getattr(c, f)
            if v not in (None, ""):
                setattr(best, f, v)
                if raw := DATE_FIELDS.get(f):
                    setattr(best, raw, getattr(c, raw))
                break

    evidence = set()
    for _, c in entries:
        evidence |= set(c.evidence)
    best.evidence = sorted(evidence)

    docs = sorted(docs, key=lambda d: (TRUST.get(d.doc_type, 99), d.doc_id))
    best.source_doc_ids = [d.doc_id for d in docs]
    best.source_paths = [d.path for d in docs]
    best.text = "\n\n".join(
        f"--- {d.path} ({d.doc_type}) ---\n{d.text.strip()}" for d in docs if d.text.strip()
    )
    return best


def _order_for(field: str, entries: List[Tuple[str, Case]]) -> List[Tuple[str, Case]]:
    """Source order for one field: by trust, except for dates.

    A two-digit year cannot be resolved to a century from the form alone —
    "03/04/46" on a Kraken case is 1646 as often as 1946. Where another document
    states the same date with a full year, that source wins over the more
    trusted form, whose century is only ever a guess.
    """
    raw_field = DATE_FIELDS.get(field)
    if not raw_field:
        return entries
    return sorted(
        entries,
        key=lambda e: (
            0 if _YEAR4.search(getattr(e[1], raw_field) or "") else 1,
            TRUST.get(e[0], 99),
        ),
    )


def _report(docs: List[Document], cases: List[Case], path: Path) -> None:
    print("\n" + "=" * 58)
    print("COVERAGE")
    print("=" * 58)

    print("\nDocuments by type:")
    for t, n in Counter(d.doc_type for d in docs).most_common():
        print(f"  {n:4}  {t}")

    print("\nText extracted by:")
    for m, n in Counter(d.extraction_method for d in docs).most_common():
        print(f"  {n:4}  {m}")

    print(f"\nCases: {len(cases)}")
    linked = sum(len(c.source_doc_ids) for c in cases)
    print(f"Documents attached to a case: {linked} of {len(docs)}")
    multi = Counter(len(c.source_doc_ids) for c in cases)
    for k in sorted(multi):
        print(f"  {multi[k]:4}  cases with {k} document(s)")

    filled = {
        f: sum(1 for c in cases if getattr(c, f))
        for f in ("subject_canonical", "classification", "date_incident", "investigator", "locality")
    }
    print("\nTag fill rate:")
    for f, n in filled.items():
        print(f"  {100 * n / len(cases) if cases else 0:5.1f}%  {f}")

    print(f"\nWrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build the ICRI case corpus.")
    ap.add_argument("--data", default="data/ICRI Field Archive")
    ap.add_argument("--out", default="build")
    ap.add_argument("--no-ocr", action="store_true", help="Skip OCR of scans and images.")
    ap.add_argument(
        "--no-llm", action="store_true", help="Use the regex parsers (no API key needed)."
    )
    ap.add_argument("--api-key", default=None, help="OpenAI key. Defaults to OPENAI_API_KEY.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Default: {DEFAULT_MODEL}")
    ap.add_argument("--workers", type=int, default=8, help="Concurrent LLM calls.")
    args = ap.parse_args()

    build_corpus_schema(
        data=args.data,
        out=args.out,
        ocr=not args.no_ocr,
        llm=not args.no_llm,
        api_key=args.api_key,
        model=args.model,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
