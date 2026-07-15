"""LLM-based extraction of the main case fields.

"""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Optional

from .normalize import (
    WITNESS_RE,
    canon_subject,
    clean,
    office_of,
    parse_case_id,
    parse_date,
    to_int,
    year_of,
)
from .schema import Case

DEFAULT_MODEL = os.environ.get("OPENAI_MODEL", "gpt-5-mini")

FIELDS = [
    "subject",
    "subject_type",
    "classification",
    "date_filed",
    "date_incident",
    "investigator",
    "analyst",
    "sample_type",
    "locality",
    "region",
    "terrain",
    "time_of_day",
    "weather",
    "visibility",
    "duration",
    "distance",
    "reliability",
    "n_witnesses",
    "narrative",
]

_DESCRIPTIONS = {
    "subject": "The cryptid the case is about, exactly as written (e.g. 'Sasquatch / Bigfoot').",
    "subject_type": "The subject's category, e.g. 'Hominid / ape-like cryptid'.",
    "classification": "The case class. Return just 'Class A', 'Class B', 'Class C' or 'Class D'.",
    "date_filed": "The date the case was FILED, copied verbatim (e.g. '01.01.1995', '18 Aug 2002').",
    "date_incident": "The date the sighting HAPPENED, copied verbatim. Not the filing date.",
    "investigator": "The lead investigator or interviewer, with any title (e.g. 'Dr. Theo Quill').",
    "analyst": (
        "The analyst who ran the lab work on a Materials Analysis Unit report "
        "(the ANALYST field). A different role from the lead investigator — "
        "never copy one into the other. Null unless the document is a lab report."
    ),
    "sample_type": (
        "What the lab analyzed on a Materials Analysis report, e.g. 'dermal cast'. "
        "Null unless the document is a lab report."
    ),
    "locality": "The specific place of the sighting (e.g. 'the Solukhumbu, Nepal').",
    "region": "The broader region (e.g. 'Nepal', 'Africa').",
    "terrain": "Terrain at the sighting, e.g. 'open pasture'.",
    "time_of_day": "Time of day, e.g. 'nightfall', 'late afternoon'.",
    "weather": "Weather conditions, e.g. 'light rain'.",
    "visibility": "Visibility, e.g. 'poor (fog)'.",
    "duration": "How long the sighting lasted, e.g. '45 min'.",
    "distance": "Distance to the subject, e.g. 'under 10 m'.",
    "reliability": "The reliability assessment of the witness, copied as written.",
    "n_witnesses": "Number of witnesses, as an integer.",
    "narrative": "The incident narrative describing what was seen. Copy the full text.",
}

SYSTEM_PROMPT = """\
You extract fields from documents held by the International Cryptid Research \
Institute (ICRI), a fictional archive of cryptid sighting investigations.

Rules:
- Copy values EXACTLY as they appear. Never reformat, correct, expand or \
normalize anything — dates especially. If the page says "10/25/05", return \
"10/25/05", not "2005-10-25". Downstream code does the normalizing and needs \
the original.
- Field labels vary in case, spacing and wording across form revisions, and \
scanned pages lose spaces entirely ("Point Pleasant,WV"). Match on meaning, \
not on exact label text.
- Return null for any field the document does not state. Never guess, infer or \
fill a field from another one.
- Do not confuse the filing date with the incident date; they are usually \
different and often decades apart.
- Some pages are OCR of a scan and contain garbled characters. Extract what is \
legible and return null for the rest.
- The evidence list must contain only evidence the text says was actually \
collected or is on file. Forms print the full checkbox menu of every possible \
evidence type — that list is not evidence; ignore it.\
"""


def _schema() -> dict:
    """JSON schema for the extraction.

    Strict mode requires every property to be listed in `required`, so optional
    fields are expressed as nullable rather than omitted.
    """
    props = {}
    for f in FIELDS:
        typ = "integer" if f == "n_witnesses" else "string"
        props[f] = {"type": [typ, "null"], "description": _DESCRIPTIONS[f]}
    props["evidence"] = {
        "type": ["array", "null"],
        "items": {"type": "string"},
        "description": (
            "Evidence the text says was actually collected or is on file "
            "(e.g. 'footprint cast', 'thermal imaging'). Not the form's "
            "printed list of every possible evidence type."
        ),
    }
    return {
        "type": "object",
        "properties": props,
        "required": FIELDS + ["evidence"],
        "additionalProperties": False,
    }


def _key_from_dotenv() -> Optional[str]:
    """Read OPENAI_API_KEY from a .env at the repo root, if there is one."""
    env = Path(__file__).resolve().parent.parent / ".env"
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        if name.strip() == "OPENAI_API_KEY":
            return value.strip().strip("\"'") or None
    return None


def get_client(api_key: Optional[str] = None):
    """OpenAI client, keyed from --api-key, OPENAI_API_KEY, or a .env file."""
    from openai import OpenAI

    key = api_key or os.environ.get("OPENAI_API_KEY") or _key_from_dotenv()
    if not key:
        raise RuntimeError(
            "No OpenAI API key. Put OPENAI_API_KEY=sk-... in a .env file at the "
            "repo root, export it, or pass --api-key. "
            "Run with --no-llm to use the regex parsers instead."
        )
    return OpenAI(api_key=key)


# Enough to cover the form block, the narrative and the assessment; the trailing
# pages of long documents repeat the header and add no fields.
MAX_CHARS = 12000


def extract_fields(
    text: str,
    client,
    model: str = DEFAULT_MODEL,
    cache_dir: Optional[Path] = None,
) -> Optional[dict]:
    """Ask the model for the raw field values. Returns None if the call fails."""
    body = (text or "").strip()
    if not body:
        return None
    body = body[:MAX_CHARS]

    cached = _cache_get(cache_dir, body, model)
    if cached is not None:
        return cached

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": body},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "icri_case_fields",
                    "strict": True,
                    "schema": _schema(),
                },
            },
        )
        data = json.loads(resp.choices[0].message.content)
    except Exception as e:  # noqa: BLE001 - one bad document must not kill the run
        print(f"    LLM extraction failed: {type(e).__name__}: {e}")
        return None

    _cache_put(cache_dir, body, model, data)
    return data


def parse_with_llm(
    text: str,
    doc_id: str,
    client,
    model: str = DEFAULT_MODEL,
    cache_dir: Optional[Path] = None,
) -> Optional[Case]:
    """Build a Case from a document using the LLM for the main fields.

    The case ID and witness ref still come from regex — they are strict formats
    that regex reads exactly, and the case ID is the key everything joins on.
    """
    case_id = parse_case_id(text)
    if not case_id:
        return None

    f = extract_fields(text, client, model=model, cache_dir=cache_dir)
    if f is None:
        return None

    wm = WITNESS_RE.search(text or "")
    subject_raw = clean(f.get("subject"))
    date_filed_raw = clean(f.get("date_filed"))
    date_incident_raw = clean(f.get("date_incident"))

    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=subject_raw,
        subject_canonical=canon_subject(subject_raw),
        subject_type=clean(f.get("subject_type")),
        classification=_class_of(f.get("classification")),
        date_filed=parse_date(date_filed_raw),
        date_filed_raw=date_filed_raw,
        date_incident=parse_date(date_incident_raw),
        date_incident_raw=date_incident_raw,
        investigator=clean(f.get("investigator")),
        analyst=clean(f.get("analyst")),
        sample_type=clean(f.get("sample_type")),
        locality=clean(f.get("locality")),
        region=clean(f.get("region")),
        terrain=clean(f.get("terrain")),
        time_of_day=clean(f.get("time_of_day")),
        weather=clean(f.get("weather")),
        visibility=clean(f.get("visibility")),
        duration=clean(f.get("duration")),
        distance=clean(f.get("distance")),
        witness_ref=wm.group(0) if wm else None,
        n_witnesses=to_int(str(f["n_witnesses"])) if f.get("n_witnesses") else None,
        reliability=clean(f.get("reliability")),
        narrative=clean(f.get("narrative")),
        evidence=sorted({e.lower().strip() for e in (f.get("evidence") or []) if e}),
        source_doc_ids=[doc_id],
    )


def _class_of(v: Optional[str]) -> Optional[str]:
    """Keep the classification to 'Class A/B/C/D' whatever wording came back."""
    if not v:
        return None
    m = re.search(r"Class\s*([ABCD])\b", v, re.I)
    return f"Class {m.group(1).upper()}" if m else clean(v)


def _key(body: str, model: str) -> str:
    """Cache key for one extraction.

    The prompt and schema are part of the key, not just the text: changing a
    field or an instruction changes what the answer should be, and a key that
    ignored them would keep serving results extracted under the old rules.
    """
    spec = json.dumps(_schema(), sort_keys=True) + SYSTEM_PROMPT
    spec_hash = hashlib.sha256(spec.encode()).hexdigest()[:8]
    return hashlib.sha256(f"{model}\x00{spec_hash}\x00{body}".encode()).hexdigest()[:32]


def _cache_get(cache_dir: Optional[Path], body: str, model: str) -> Optional[dict]:
    if cache_dir is None:
        return None
    p = Path(cache_dir) / f"{_key(body, model)}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def _cache_put(cache_dir: Optional[Path], body: str, model: str, data: dict) -> None:
    if cache_dir is None:
        return
    p = Path(cache_dir) / f"{_key(body, model)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
