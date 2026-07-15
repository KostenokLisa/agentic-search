"""Canonical schema for the ICRI Field Archive.

Two records:

    Document  the artifact on disk, and how its text was obtained.
    Case      the investigation record, keyed by case_id — the tags a query
              filters on, plus the full text of every document behind it.

Case is what the corpus is made of: one line per case in `cases.jsonl`, carrying
both the extracted tags and the text they came from, so retrieval can filter on
the tags and the answerer can read the source.

Dates keep both the normalized value and the raw string as written
(`date_incident` / `date_incident_raw`) — the archive states the same date many
ways, and the raw string is the only record of what a document actually said.
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

# Document types, by signature. See detect_type() in parse.py.
FI3 = "fi3_form"
REGIONAL = "regional_case_form"
DOSSIER = "species_dossier"
MAU = "materials_analysis"
TRANSCRIPT = "interview_transcript"
KB = "kb_article"
JOURNAL = "journal_article"
MEMO = "memo"
FIELD_NOTE = "field_note"  # scanned note, only legible after OCR
EXHIBIT = "exhibit"  # photo/depiction carrying an EXH id and a case ref
IMAGE = "image"
UNKNOWN = "unknown"


@dataclass
class Document:
    doc_id: str
    path: str
    folder: str
    ext: str
    doc_type: str = UNKNOWN
    n_pages: int = 0
    n_chars: int = 0
    extraction_method: str = ""  # pypdf | ocr | docx | html | none
    text: str = ""


@dataclass
class Case:
    """One investigation. The tags are what queries filter on."""

    case_id: str
    office: Optional[str] = None  # from case_id, authoritative over the folder
    year: Optional[int] = None  # from case_id
    subject_raw: Optional[str] = None
    subject_canonical: Optional[str] = None
    subject_type: Optional[str] = None
    classification: Optional[str] = None
    date_filed: Optional[str] = None
    date_filed_raw: Optional[str] = None
    date_incident: Optional[str] = None
    date_incident_raw: Optional[str] = None
    investigator: Optional[str] = None  # lead investigator on the case
    analyst: Optional[str] = None  # who ran the lab work; a different role
    sample_type: Optional[str] = None  # what the lab analyzed
    locality: Optional[str] = None
    region: Optional[str] = None
    terrain: Optional[str] = None
    time_of_day: Optional[str] = None
    weather: Optional[str] = None
    visibility: Optional[str] = None
    duration: Optional[str] = None
    distance: Optional[str] = None
    witness_ref: Optional[str] = None
    n_witnesses: Optional[int] = None
    reliability: Optional[str] = None
    evidence: List[str] = field(default_factory=list)
    narrative: Optional[str] = None

    # Every document that speaks about this case, and their text end to end.
    # The answerer reads this, so a question the tags don't cover can still be
    # answered from the source.
    source_doc_ids: List[str] = field(default_factory=list)
    source_paths: List[str] = field(default_factory=list)
    text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
