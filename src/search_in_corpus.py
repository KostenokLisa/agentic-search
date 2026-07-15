"""Online: answer a question from the case corpus.

    search_in_corpus("Who was the analyst on Yeti cases?")  # from Python
    uv run python -m src.search_in_corpus "..."             # from the shell

    query -> LLM reads filter tags off it
          -> keep the cases matching every tag
          -> feed those cases' full text to the LLM
          -> it answers, or says the corpus doesn't have it

Needs `build_corpus_schema()` to have run first. Filtering is over the tags the offline
pass already resolved, which is the point of having a schema: "cases involving
Yeti" is a field match, and it finds the case whether the subject was named on
an FI-3 form, a lab report or a scanned field note.

Tags are ANDed, so each one narrows the set and the result is their overlap. A
query that pins no tags searches every case rather than none, narrowed by
keyword so the answering context stays inside a context window.

The answer comes from the documents' full text, not from the tags, so a question
the tags don't model — anything at all about a case — is still answerable.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from .export import load_cases
from .llm import DEFAULT_MODEL, get_client
from .normalize import CASE_RE, canon_subject

NO_INFO = "No information in the corpus."

# The corpus is far larger than any context window, so the tag filter has to be
# what narrows it. These bound what survives.
MAX_CASES = 12
MAX_CHARS_PER_CASE = 6000
MAX_TOTAL_CHARS = 80000

TAG_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_id": {
            "type": ["string", "null"],
            "description": "A case ID like ICRI-AFR-2020-6143, if the query names one.",
        },
        "species": {
            "type": ["string", "null"],
            "description": "The cryptid asked about, e.g. 'Yeti', 'Bigfoot'. Singular.",
        },
        "person": {
            "type": ["string", "null"],
            "description": (
                "Any person named — investigator, analyst, interviewer. Return the "
                "surname alone ('Fenwick' for 'Dr. Rafael Fenwick') so it matches "
                "whatever title the document uses."
            ),
        },
        "office": {
            "type": ["string", "null"],
            "description": (
                "Field office code if named: AFR, APP, ASI, EUR, GLK, HLD, HQ, "
                "LAT, OCE, PAC, PNW, SWD."
            ),
        },
        "classification": {
            "type": ["string", "null"],
            "description": "Case class if named: 'Class A', 'Class B', 'Class C' or 'Class D'.",
        },
        "year": {
            "type": ["integer", "null"],
            "description": "Four-digit year of the case file, if the query pins one.",
        },
        "locality": {
            "type": ["string", "null"],
            "description": "Place of the sighting, e.g. 'Point Pleasant', 'Congo basin'.",
        },
        "witness_ref": {
            "type": ["string", "null"],
            "description": "A witness reference like W-4166, if named.",
        },
        "keywords": {
            "type": ["array", "null"],
            "items": {"type": "string"},
            "description": (
                "Distinctive content words to match against the case text, for "
                "anything the other tags don't capture (e.g. 'sulphurous odour', "
                "'thermal imaging'). Omit generic words like 'case' or 'report'."
            ),
        },
    },
    "required": [
        "incident_id", "species", "person", "office", "classification",
        "year", "locality", "witness_ref", "keywords",
    ],
    "additionalProperties": False,
}

TAG_SYSTEM = """\
You turn a question about the International Cryptid Research Institute (ICRI) \
archive into search tags, which filter a corpus of cryptid sighting cases.

Extract only what the question actually states. Return null for every tag the \
question does not pin down — tags are ANDed, so a wrong tag silently excludes \
the right cases, and guessing is worse than returning null. Do not infer a \
species from a person's name, or an office from a place name.

A tag names what to filter on, not what the question asks for. "Who was the \
analyst on Yeti cases?" filters on species='Yeti' — the analyst is the answer, \
not a filter, so person stays null.\
"""

ANSWER_SYSTEM = f"""\
You answer questions about the International Cryptid Research Institute (ICRI) \
archive, a fictional collection of cryptid sighting investigations.

You are given the full text of the cases that matched the question. Answer only \
from them. They are the entire evidence base — do not use outside knowledge \
about real folklore or cryptids, and do not infer beyond what they say.

If they do not contain the answer, reply exactly: {NO_INFO}

Cite the case IDs you drew on. When the question spans several cases, cover all \
of them rather than answering from the first. If the documents disagree with \
each other, say so and give both readings rather than silently picking one.

Watch the roles: a case's lead investigator, a lab report's analyst and an \
interviewer are different people. Answer about the one asked for.\
"""


def extract_tags(query: str, client, model: str = DEFAULT_MODEL) -> Dict:
    """Read filter tags off the user's question."""
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": TAG_SYSTEM},
            {"role": "user", "content": query},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "icri_query_tags", "strict": True, "schema": TAG_SCHEMA},
        },
    )
    tags = json.loads(resp.choices[0].message.content)
    return {k: v for k, v in tags.items() if v not in (None, "", [])}


def _has(field: Optional[str], needle: str) -> bool:
    return bool(field) and needle.lower() in field.lower()


def _class_letter(v: str) -> Optional[str]:
    """The class letter out of 'Class A', 'class-b', or a bare 'A'.

    The letter has to be read *after* the word "class": scanning for the first
    A-D character finds the C in "CLASS" and turns every Class A query into a
    Class C query, silently.
    """
    s = v.upper()
    m = re.search(r"CLASS\s*[-:]?\s*([ABCD])\b", s) or re.fullmatch(r"\s*([ABCD])\s*", s)
    return m.group(1) if m else None


def _matches(case: dict, tags: Dict) -> bool:
    """Does this case satisfy every given tag?

    Every tag must hold, so the tags intersect and the result is their overlap.
    A tag the query didn't set is not checked.

    Where a tag's field is empty, the case text is checked instead. Not every
    case has its fields filled — some are known only from a passing citation in
    a memo or a knowledge base article, which carries the text but no form to
    read fields off. Without the fallback those cases would be silently excluded
    by any tag at all, which is the worst kind of miss: invisible.
    """
    if cid := tags.get("incident_id"):
        m = CASE_RE.search(cid.upper())
        if (case.get("case_id") or "").upper() != (m.group(0) if m else cid.upper()):
            return False

    if sp := tags.get("species"):
        # Match the canonical name so "Sasquatch" finds cases filed as "Bigfoot".
        canon = (canon_subject(sp) or sp).lower()
        if (case.get("subject_canonical") or "").lower() != canon and not _has(
            case.get("subject_raw"), sp
        ) and not (not case.get("subject_canonical") and _has(case.get("text"), sp)):
            return False

    if person := tags.get("person"):
        # Any role: the query rarely knows which one the archive filed them under.
        if not any(
            _has(case.get(f), person) for f in ("investigator", "analyst")
        ) and not _has(case.get("text"), person):
            return False

    if off := tags.get("office"):
        # Office is derived from the case ID, so it is always present.
        if (case.get("office") or "").upper() != off.upper():
            return False

    if cls := tags.get("classification"):
        m = _class_letter(cls)
        have = (case.get("classification") or "").upper()
        if m and have and have != f"CLASS {m}":
            return False
        if m and not have and not _has(case.get("text"), f"Class {m}"):
            return False

    if (yr := tags.get("year")) and case.get("year") != int(yr):
        return False

    if loc := tags.get("locality"):
        if not (_has(case.get("locality"), loc) or _has(case.get("region"), loc)):
            if case.get("locality") or not _has(case.get("text"), loc):
                return False

    if (w := tags.get("witness_ref")) and (case.get("witness_ref") or "").upper() != w.upper():
        return False

    return True


def retrieve(cases: List[dict], tags: Dict) -> List[dict]:
    """Cases matching every given tag, best first. No tags means every case."""
    matched = [c for c in cases if _matches(c, tags)]
    keywords = tags.get("keywords") or []

    # With no tag but a keyword, the whole corpus is in play — narrow it by
    # keyword so the answering context fits. If nothing hits, keep the set
    # rather than losing it.
    if keywords and not any(k for k in tags if k != "keywords"):
        hits = [c for c in matched if _score(c, keywords)]
        matched = hits or matched

    matched.sort(key=lambda c: (-_score(c, keywords), c["case_id"]))
    return matched


def _score(case: dict, keywords: List[str]) -> int:
    """Rank by keyword hits, so the most on-topic cases survive the cap."""
    if not keywords:
        return 0
    text = (case.get("text") or "").lower()
    return sum(text.count(k.lower()) for k in keywords if k)


def build_context(cases: List[dict]) -> str:
    """Pack the matched cases' full text into the prompt, under a hard budget."""
    parts, total = [], 0
    for c in cases[:MAX_CASES]:
        body = (c.get("text") or "").strip()[:MAX_CHARS_PER_CASE]
        if not body:
            continue
        block = f"===== CASE {c['case_id']} =====\n{body}"
        if total + len(block) > MAX_TOTAL_CHARS:
            break
        parts.append(block)
        total += len(block)
    return "\n\n".join(parts)


def answer(query: str, context: str, client, model: str = DEFAULT_MODEL) -> str:
    if not context.strip():
        return NO_INFO
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": ANSWER_SYSTEM},
            {"role": "user", "content": f"{context}\n\n=====\n\nQuestion: {query}"},
        ],
    )
    return resp.choices[0].message.content.strip()


def search_in_corpus(
    query: str,
    out: str = "build",
    api_key: str = None,
    model: str = DEFAULT_MODEL,
    verbose: bool = False,
) -> str:
    """Answer a question from the corpus. The online half of the pipeline.

    Returns the answer, or "No information in the corpus." if the tags matched
    nothing.
    """
    client = get_client(api_key)
    cases = load_cases(Path(out))

    tags = extract_tags(query, client, model)
    matched = retrieve(cases, tags)

    if verbose:
        print(f"tags:    {json.dumps(tags, ensure_ascii=False)}")
        print(f"matched: {len(matched)} cases -> {[c['case_id'] for c in matched[:MAX_CASES]]}")

    if not matched:
        return NO_INFO
    return answer(query, build_context(matched), client, model)


def main() -> None:
    ap = argparse.ArgumentParser(description="Ask a question about the ICRI corpus.")
    ap.add_argument("query", help="The question to answer.")
    ap.add_argument("--out", default="build", help="Directory holding cases.jsonl.")
    ap.add_argument("--api-key", default=None, help="OpenAI key. Defaults to OPENAI_API_KEY.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("-v", "--verbose", action="store_true", help="Show tags and hit counts.")
    args = ap.parse_args()

    print(search_in_corpus(args.query, args.out, args.api_key, args.model, args.verbose))


if __name__ == "__main__":
    main()
