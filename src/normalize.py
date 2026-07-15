"""Normalize the values the archive states inconsistently.

The archive was filed over decades by a dozen offices, so the same fact shows up
in many shapes: dates as ``10/25/05`` or ``18 Aug 2002`` or ``01.01.1995``, and
one cryptid as "Bigfoot", "Sasquatch / Bigfoot" or "Bigfoot (Sasquatch)".
Callers keep the raw string alongside whatever these functions return — a
normalized value is an interpretation, not a replacement for the source.
"""

import re
from datetime import datetime
from typing import Optional

# Tried in order. Day-first is checked before month-first for dotted dates
# because those come from the European desk; ambiguous ones like 01.01.1995
# are identical either way, but 25.10.2005 only parses day-first.
DATE_FORMATS = [
    "%Y-%m-%d",
    "%B %d, %Y",  # January 01, 1994
    "%b %d, %Y",  # Jan 01, 1994
    "%d %B %Y",  # 18 August 2002
    "%d %b %Y",  # 18 Aug 2002
    "%B %Y",  # February 1980
    "%b %Y",
    "%d.%m.%Y",  # 01.01.1995
    "%m/%d/%Y",  # 10/25/2005
    "%m/%d/%y",  # 10/25/05
    "%Y/%m/%d",
    "%Y",
]

def parse_date(raw: Optional[str]) -> Optional[str]:
    """Best-effort ISO-8601 date. Returns None if nothing parses.

    Partial dates are padded ("February 1980" -> 1980-02-01), so a consumer
    that needs to know the precision must look at the raw string.
    """
    if not raw:
        return None
    s = raw.strip()
    # Drop trailing qualifiers: "July 03, 1970 (Summer)", "circa 1885"
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)
    s = re.sub(r"^(circa|c\.|approx\.?|about)\s+", "", s, flags=re.I)
    s = s.strip().rstrip(".,;")
    if not s:
        return None
    for candidate in (s, repair_ocr_date(s)):
        for fmt in DATE_FORMATS:
            try:
                dt = datetime.strptime(candidate, fmt)
            except ValueError:
                continue
            if "%y" in fmt and dt.year > datetime.now().year:
                dt = dt.replace(year=dt.year - 100)
            return dt.strftime("%Y-%m-%d")
    return None


# Alias clusters: variant spelling -> canonical name. Matched on a normalized
# key (lowercased, punctuation stripped), so only genuinely distinct wordings
# need listing here.
ALIASES = {
    "bigfoot": "Bigfoot",
    "sasquatch": "Bigfoot",
    "sasquatch bigfoot": "Bigfoot",
    "bigfoot sasquatch": "Bigfoot",
    "yeti": "Yeti",
    "abominable snowman": "Yeti",
    "loch ness monster": "Loch Ness Monster",
    "nessie": "Loch Ness Monster",
    "mokele mbembe": "Mokele-mbembe",
    "chupacabra": "Chupacabra",
    "el chupacabra": "Chupacabra",
    "mothman": "Mothman",
    "jersey devil": "Jersey Devil",
    "black dog": "Black dog (folklore)",
    "black dog folklore": "Black dog (folklore)",
    "black shuck": "Black dog (folklore)",
    "flatwoods monster": "Flatwoods monster",
    "mothman": "Mothman",
    "champ": "Champ (folklore)",
    "champ folklore": "Champ (folklore)",
    "siren": "Siren (mythology)",
    "siren mythology": "Siren (mythology)",
}


def _key(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Spaces are not dependable: OCR runs words together, so a scan reads
# "Flatwoodsmonster" where the form says "Flatwoods monster". Matching on a
# space-stripped key lets both land on the same canonical name.
_ALIASES_NOSPACE = {k.replace(" ", ""): v for k, v in ALIASES.items()}


def canon_subject(raw: Optional[str]) -> Optional[str]:
    """Resolve a subject name to its canonical form.

    Unknown subjects pass through cleaned but otherwise intact — the archive has
    a long tail of one-off cryptids that need no alias handling.
    """
    if not raw:
        return None
    s = raw.strip()
    if not s:
        return None
    k = _key(s)
    if k in ALIASES:
        return ALIASES[k]
    if k.replace(" ", "") in _ALIASES_NOSPACE:
        return _ALIASES_NOSPACE[k.replace(" ", "")]
    # "Sasquatch / Bigfoot" -> try each side before giving up.
    for part in re.split(r"\s*[/(]\s*", s):
        pk = _key(part)
        if pk in ALIASES:
            return ALIASES[pk]
        if pk.replace(" ", "") in _ALIASES_NOSPACE:
            return _ALIASES_NOSPACE[pk.replace(" ", "")]
    return s


CASE_RE = re.compile(r"\bICRI-([A-Z]{2,4})-(\d{4})-(\d{3,5})\b")
WITNESS_RE = re.compile(r"\bW-\d{2,6}\b")
ACCESSION_RE = re.compile(r"\b([A-Z]{2,4})/ACC/(\d{3,6})\b")
MAU_RE = re.compile(r"\bMAU-([A-Z]{2,4})-(\d{3,6})\b")
EXHIBIT_RE = re.compile(r"\b([A-Z]{2,4})/EXH/(\d{3,6})\b")

_MONTHS = "Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec"


def repair_ocr_date(s: str) -> str:
    """Undo the two ways OCR mangles a date on a scanned note.

    It reads the O of a month abbreviation as a zero and loses the spaces around
    it, so "03 Oct 2020" comes back as "030ct 2020" and "05 May 2023" as
    "05May2023".
    """
    s = re.sub(r"0(ct)\b", r"O\1", s, flags=re.I)
    s = re.sub(rf"(?<=\d)(?=({_MONTHS}))", " ", s, flags=re.I)
    s = re.sub(rf"(?<=({_MONTHS}))(?=\d)", " ", s, flags=re.I)
    return s


def parse_case_id(text: str) -> Optional[str]:
    """First case ID mentioned in the text, if any."""
    m = CASE_RE.search(text or "")
    return m.group(0) if m else None


def office_of(case_id: Optional[str]) -> Optional[str]:
    """Office code from a case ID.

    Authoritative over the containing folder: `_intake/` holds an ASI case, and
    a misfiled document keeps its real office in its ID.
    """
    if not case_id:
        return None
    m = CASE_RE.search(case_id)
    return m.group(1) if m else None


def year_of(case_id: Optional[str]) -> Optional[int]:
    if not case_id:
        return None
    m = CASE_RE.search(case_id)
    return int(m.group(2)) if m else None


# Values that mean "no value". An LLM asked for JSON sometimes writes the word
# rather than the literal, and forms use dashes for a blank. Matched whole, so
# real values like "None on file" survive.
_NULLISH = {"null", "none", "n/a", "na", "unknown", "-", "--", "—", "?"}


def clean(v: Optional[str]) -> Optional[str]:
    """Tidy a value pulled off a form line."""
    if v is None:
        return None
    v = re.sub(r"\s+", " ", v).strip(" \t.·:-—")
    if not v or v.lower() in _NULLISH:
        return None
    return v


def to_int(v: Optional[str]) -> Optional[int]:
    if not v:
        return None
    m = re.search(r"\d+", v)
    return int(m.group(0)) if m else None
