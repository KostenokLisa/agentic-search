"""Read and write the corpus: one JSONL file, one case per line.

The whole store is `cases.jsonl`. It is a few hundred lines, so a consumer loads
the list and filters it in memory — no index, no database, no schema to keep in
sync.
"""

import json
from pathlib import Path
from typing import Iterator, List

from .schema import Case

CASES_FILE = "cases.jsonl"


def write_cases(out_dir: Path, cases: List[Case]) -> Path:
    """Write the corpus. Returns the path written."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CASES_FILE
    with path.open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    return path


def load_cases(out_dir: Path) -> List[dict]:
    """Load the corpus as plain dicts."""
    path = Path(out_dir) / CASES_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — run build_corpus_schema() first.")
    return list(_load_jsonl(path))


def _load_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)
