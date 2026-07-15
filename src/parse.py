"""Detect what a document is, then pull canonical fields out of it.

Every parser here is deterministic (regex on extracted text) — no LLM calls.
The forms are machine-generated and regular enough that this covers the bulk of
the archive; anything that doesn't match a signature is kept as an unparsed
Document with its full text, so nothing is silently dropped.
"""

import re
from typing import Dict, List, Optional

from .normalize import (
    ACCESSION_RE,
    CASE_RE,
    MAU_RE,
    WITNESS_RE,
    canon_subject,
    clean,
    office_of,
    parse_case_id,
    parse_date,
    to_int,
    year_of,
)
from .schema import (
    DOSSIER,
    EXHIBIT,
    FI3,
    FIELD_NOTE,
    IMAGE,
    JOURNAL,
    KB,
    MAU,
    MEMO,
    REGIONAL,
    TRANSCRIPT,
    UNKNOWN,
    Case,
)

FI3_RE = re.compile(r"FORM\s+FI-3\s*\(rev\.\s*([^)]*)\)")


def detect_type(text: str, ext: str) -> str:
    """Classify a document by the signature in its text.

    Signatures are matched case-insensitively against a whitespace-stripped
    copy: the archive's capitalisation is not dependable (the regional form
    renders as "subjeCt"), and OCR'd scans lose their spaces entirely
    ("ICRIFIELDNOTE").
    """
    t = text or ""
    squished = re.sub(r"\s+", "", t).upper()
    if FI3_RE.search(t):
        return FI3
    if "ICRIFIELDNOTE" in squished:
        return FIELD_NOTE
    if "/EXH/" in squished:
        return EXHIBIT
    if "NORTHAMERICANHOMINIDPROGRAM" in squished:
        return REGIONAL
    if "SPECIESDOSSIER" in squished:
        return DOSSIER
    if "MATERIALSANALYSISREPORT" in squished or MAU_RE.search(t):
        return MAU
    if "WITNESSINTERVIEW" in squished:
        return TRANSCRIPT
    if "ICRIKNOWLEDGEBASE" in squished:
        return KB
    if "JOURNALOFTHEINTERNATIONALCRYPTIDRESEARCHINSTITUTE" in squished:
        return JOURNAL
    if re.search(
        r"MEMORANDUM|CONFIDENTIAL—INTERNALDISTRIBUTION|RESTRICTED—ICRIPERSONNEL"
        r"|FOROFFICIALUSEONLY|ICRIWORKINGDOCUMENT",
        squished,
    ):
        return MEMO
    if ext in (".jpg", ".jpeg", ".png"):
        return IMAGE
    return UNKNOWN


def form_rev(text: str) -> Optional[str]:
    m = FI3_RE.search(text or "")
    return m.group(1).strip() if m else None


def _label_rx(labels: List[str], ignore_case: bool = False) -> re.Pattern:
    """Alternation of labels, longest first so 'SUBJECT TYPE' wins over 'SUBJECT'."""
    ordered = sorted(labels, key=len, reverse=True)
    flags = re.I if ignore_case else 0
    return re.compile("(" + "|".join(re.escape(x) for x in ordered) + ")", flags)


def parse_labels(
    text: str, labels: List[str], ignore_case: bool = False, skip: tuple = ()
) -> Dict[str, str]:
    """Pull `LABEL value LABEL value` pairs off each line.

    The forms pack two fields per line and the PDF text layer often drops the
    space between a label and its value ("DATE OF INCIDENT18 Aug 2002") or
    between a value and the next label ("...Annex, MDREGION Headquarters"), so
    values are taken as the span up to wherever the next label begins rather
    than by splitting on whitespace.
    """
    rx = _label_rx(labels, ignore_case)
    out: Dict[str, str] = {}
    for line in (text or "").splitlines():
        s = line.strip()
        if not s or s.upper() in skip:
            continue
        matches = list(rx.finditer(s))
        for i, m in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(s)
            val = clean(s[m.end() : end])
            key = _norm_key(m.group(1))
            if val and key not in out:
                out[key] = val
    return out


def _norm_key(label: str) -> str:
    k = label.lower().replace(".", "").replace("/", " ")
    return re.sub(r"\s+", " ", k).strip()


def _section(text: str, start: str, end: Optional[str] = None) -> Optional[str]:
    """Text between two section headers."""
    i = text.find(start)
    if i < 0:
        return None
    i += len(start)
    j = text.find(end, i) if end else -1
    return clean(text[i : j if j > 0 else len(text)])


# What the archive can hold as evidence. Matched against the narrative, NOT the
# PHYSICAL EVIDENCE block: that block is the form's full checkbox list and the
# text layer gives no way to tell a ticked box from an empty one. The narrative
# names what was actually collected.
EVIDENCE_VOCAB = [
    "eyewitness testimony",
    "footprint cast",
    "hair / fiber sample",
    "audio recording",
    "photographic",
    "video / trail camera",
    "scat sample",
    "track line",
    "structure / nest",
    "physical impression",
    "thermal imaging",
    "dermal cast",
]

FI3_SECTIONS = (
    "CASE IDENTIFICATION",
    "WITNESS",
    "LOCATION & CONDITIONS",
    "INCIDENT NARRATIVE",
    "PHYSICAL EVIDENCE",
    "INVESTIGATOR ASSESSMENT",
)

FI3_LABELS = [
    "CASE ID",
    "SUBJECT TYPE",
    "SUBJECT",
    "DATE FILED",
    "DATE OF INCIDENT",
    "FIELD OFFICE",
    "CLASSIFICATION",
    "LEAD INVESTIGATOR",
    "WITNESS REF.",
    "NO. OF WITNESSES",
    "AGE BAND",
    "OCCUPATION",
    "RELIABILITY",
    "PRIOR REPORTS",
    "LOCALITY",
    "REGION",
    "TERRAIN",
    "TIME OF DAY",
    "WEATHER",
    "VISIBILITY",
    "DURATION",
    "DISTANCE TO SUBJECT",
]


def find_evidence(*blocks: Optional[str]) -> List[str]:
    hay = " ".join(b for b in blocks if b).lower()
    return [e for e in EVIDENCE_VOCAB if e in hay]


def parse_fi3(text: str, doc_id: str) -> Optional[Case]:
    """Parse an FI-3 field investigation report (all 5 revisions).

    Revisions A/B/C and 2/4 differ in layout but use the same field labels, so
    one label-driven pass handles them all.
    """
    head = text.split("INCIDENT NARRATIVE")[0]
    # Labels are uppercase, so match case-sensitively: narrative prose contains
    # words like "region" and "duration" that would otherwise match as labels.
    f = parse_labels(head, FI3_LABELS, ignore_case=False, skip=FI3_SECTIONS)

    # The field's value can't be trusted on its own: the text layer sometimes
    # wraps a case ID across lines ("CASE ID ICRI-" / "ASI-2017-1934"), leaving
    # the label's line holding only "ICRI-". Take the first well-formed ID from
    # the field, else from anywhere in the document, and give up if there is
    # none rather than inventing a malformed key that nothing can join on.
    m = CASE_RE.search(f.get("case id") or "") or CASE_RE.search(text or "")
    if not m:
        return None
    case_id = m.group(0)

    narrative = _section(text, "INCIDENT NARRATIVE", "PHYSICAL EVIDENCE")
    assessment = _section(text, "INVESTIGATOR ASSESSMENT", "I C R I")

    witness_ref = f.get("witness ref")
    if witness_ref:
        m = WITNESS_RE.search(witness_ref)
        witness_ref = m.group(0) if m else witness_ref

    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=f.get("subject"),
        subject_canonical=canon_subject(f.get("subject")),
        subject_type=f.get("subject type"),
        classification=_class_of(f.get("classification")),
        date_filed=parse_date(f.get("date filed")),
        date_filed_raw=f.get("date filed"),
        date_incident=parse_date(f.get("date of incident")),
        date_incident_raw=f.get("date of incident"),
        investigator=f.get("lead investigator"),
        locality=f.get("locality"),
        region=f.get("region"),
        terrain=f.get("terrain"),
        time_of_day=f.get("time of day"),
        weather=f.get("weather"),
        visibility=f.get("visibility"),
        duration=f.get("duration"),
        distance=f.get("distance to subject"),
        witness_ref=witness_ref,
        n_witnesses=to_int(f.get("no of witnesses")),
        reliability=f.get("reliability"),
        narrative=narrative,
        evidence=find_evidence(narrative, assessment),
        source_doc_ids=[doc_id],
    )


REGIONAL_LABELS = [
    "Case ID",
    "subject",
    "classification",
    "incident date",
    "state / county",
    "nearest town",
    "lead office",
    "investigator",
    "access",
]


def parse_regional(text: str, doc_id: str) -> Optional[Case]:
    """Parse the North American Hominid Program case form.

    Its labels render with scrambled capitalisation ("subjeCt",
    "ClassIfICatIon"), so labels are matched case-insensitively — safe here
    because only the header block above the narrative is scanned.
    """
    head = text.split("narrative")[0].split("NARRATIVE")[0]
    f = parse_labels(head, REGIONAL_LABELS, ignore_case=True)

    case_id = parse_case_id(text)
    if not case_id:
        return None

    locality = f.get("nearest town")
    region = f.get("state county")
    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=f.get("subject"),
        subject_canonical=canon_subject(f.get("subject")),
        classification=_class_of(f.get("classification")),
        date_incident=parse_date(f.get("incident date")),
        date_incident_raw=f.get("incident date"),
        investigator=f.get("investigator"),
        locality=locality,
        region=region,
        narrative=None,
        evidence=find_evidence(text),
        source_doc_ids=[doc_id],
    )


TRANSCRIPT_LABELS = ["CASE", "SUBJECT", "INTERVIEWER", "WITNESS REF", "DATE / OFFICE"]


def parse_transcript(text: str, doc_id: str) -> Optional[Case]:
    """Parse a witness interview transcript (.docx).

    Header fields sit on the line *after* their label, unlike the PDF forms.
    """
    f: Dict[str, str] = {}
    lines = [x.strip() for x in (text or "").splitlines()]
    for i, line in enumerate(lines[:30]):
        key = _norm_key(line)
        if key in {_norm_key(x) for x in TRANSCRIPT_LABELS} and i + 1 < len(lines):
            val = lines[i + 1]
            if val and val not in ("", "—"):
                f.setdefault(key, val)

    case_id = parse_case_id(text)
    if not case_id:
        return None

    date_office = f.get("date office", "")
    date_raw = date_office.split("·")[0].strip() if date_office else None
    wm = WITNESS_RE.search(f.get("witness ref", "") or text)

    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=f.get("subject"),
        subject_canonical=canon_subject(f.get("subject")),
        date_filed=parse_date(date_raw),
        date_filed_raw=date_raw,
        investigator=f.get("interviewer"),
        witness_ref=wm.group(0) if wm else None,
        narrative=None,
        evidence=find_evidence(text),
        source_doc_ids=[doc_id],
    )


FIELD_NOTE_LABELS = ["OFFICE", "CASE", "SUBJECT", "DATE", "LOCALITY", "CLASS"]


def parse_stacked_labels(text: str, labels: List[str]) -> Dict[str, str]:
    """Pull labels whose value sits on the same line or the next one.

    Scanned notes are laid out as a label above its value, but OCR sometimes
    pulls the value up onto the label's line ("OFFICE....Appalachian Field
    Station(APP)"), so both shapes are accepted.
    """
    ordered = sorted(labels, key=len, reverse=True)
    rx = re.compile(r"^(" + "|".join(ordered) + r")\s*[.:]*\s*(.*)$", re.I)
    lines = [x.strip() for x in (text or "").splitlines()]
    out: Dict[str, str] = {}
    for i, line in enumerate(lines):
        m = rx.match(line)
        if not m:
            continue
        val = m.group(2).strip(" .:")
        if not val and i + 1 < len(lines):
            val = _strip_leader(lines[i + 1])
        key = _norm_key(m.group(1))
        if val and key not in out:
            out[key] = val
    return out


def _strip_leader(line: str) -> str:
    """Drop the dotted leader in front of a scanned note's value.

    OCR often breaks a label across boxes and leaves its last letter stranded on
    the value's line: "SUBJECT" / "T...Flatwoodsmonster", "LOCALITY" /
    "Y..Gallipolis Ferry". A single letter followed by dots is that stray tail,
    never part of the value.
    """
    return re.sub(r"^[A-Za-z]?\.{1,}\s*", "", line.strip()).strip(" .:")


def parse_field_note(text: str, doc_id: str) -> Optional[Case]:
    """Parse a scanned intake note (only legible after OCR).

    These are preliminary — they mark their own class "(prelim.)" — so the
    FI-3 form outranks them wherever both describe a case.
    """
    f = parse_stacked_labels(text, FIELD_NOTE_LABELS)
    case_id = parse_case_id(text)
    if not case_id:
        return None
    wm = WITNESS_RE.search(text)
    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=f.get("subject"),
        subject_canonical=canon_subject(f.get("subject")),
        classification=_class_of(f.get("class")),
        date_incident=parse_date(f.get("date")),
        date_incident_raw=f.get("date"),
        locality=f.get("locality"),
        witness_ref=wm.group(0) if wm else None,
        evidence=find_evidence(text),
        source_doc_ids=[doc_id],
    )


MAU_LABELS = [
    "REPORT NO.",
    "ASSOCIATED CASE",
    "SUBJECT",
    "SAMPLE TYPE",
    "RECEIVED",
    "REPORTED",
    "ANALYST",
    "METHOD",
    "INSTRUMENT",
]


def parse_mau(text: str, doc_id: str) -> Optional[Case]:
    """Parse a Materials Analysis Unit lab report.

    Contributes the sample as evidence on the case it references.
    """
    f = parse_labels(text, MAU_LABELS, ignore_case=False)
    case_id = parse_case_id(f.get("associated case", "") or text)
    if not case_id:
        return None
    sample = f.get("sample type")
    return Case(
        case_id=case_id,
        office=office_of(case_id),
        year=year_of(case_id),
        subject_raw=f.get("subject"),
        subject_canonical=canon_subject(f.get("subject")),
        date_filed=parse_date(f.get("reported")),
        date_filed_raw=f.get("reported"),
        evidence=[sample.lower()] if sample else [],
        source_doc_ids=[doc_id],
    )


def _class_of(v: Optional[str]) -> Optional[str]:
    """Reduce a classification to 'Class A/B/C'.

    Dossiers append a rationale and field notes mark theirs "(prelim.)"; OCR
    drops the space, so the separator is optional.
    """
    if not v:
        return None
    m = re.search(r"Class\s*([ABCD])\b", v, re.I)
    return f"Class {m.group(1).upper()}" if m else clean(v)


def parse_document(text: str, doc_type: str, doc_id: str) -> List[Case]:
    """Dispatch to the parser for this document type. Returns 0 or 1 cases.

    The regex fallback for when the LLM is off or a call failed.
    """
    parser = {
        FI3: parse_fi3,
        REGIONAL: parse_regional,
        FIELD_NOTE: parse_field_note,
        TRANSCRIPT: parse_transcript,
        MAU: parse_mau,
    }.get(doc_type)
    if parser is None:
        return []
    case = parser(text, doc_id)
    return [case] if case else []
