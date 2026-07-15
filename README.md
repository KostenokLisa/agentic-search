# agentic-search

An agent that searches over a collection of documents to answer questions about the corpus.

The corpus is the **ICRI Field Archive**: 378 cryptid sighting investigations filed over
decades across a dozen field offices, as PDFs, Word documents, HTML pages and photographs.
The same facts arrive in many shapes — five revisions of one form, a regional variant with
different labels, lab reports, interview transcripts, and 79 scans with no text layer at all.

```
  archive ──[offline]──> cases.jsonl ──[online]──> answer
  378 files              205 cases                 grounded in source text
```

## Setup

*Requirements*: OpenAI API key, Python 3.10+, uv. OCR is CPU-only and pip-installed
(`rapidocr-onnxruntime` + `pypdfium2`) — no tesseract or poppler needed.

0. Put your key in a `.env` at the repo root (git-ignored):

   ```
   OPENAI_API_KEY=sk-...
   ```

1. Install uv project manager (skip if already installed):
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Install dependencies:
   ```bash
   uv sync
   ```

## Usage — CLI

`uv run` executes everything in the project's `.venv`, so nothing needs activating.

**Walkthrough** — builds the corpus if needed, then runs a set of demo questions:

```bash
uv run python demo.py
uv run python demo.py --ask "Which cases did Fenwick lead?"   # a question of your own
uv run python demo.py --rebuild                               # force the offline pass
```

The two halves are also available as commands of their own.

**Build the corpus** (once — reads the archive, writes `build/cases.jsonl`):

```bash
uv run python -m src.corpus_extraction --data "data/ICRI Field Archive" --out build
```

**Ask a question** (any time after that):

```bash
uv run python -m src.search_in_corpus "Who was the analyst on cases involving Yeti?"
uv run python -m src.search_in_corpus "Which cases did Fenwick lead?" -v   # show the tags
```

```
$ uv run python -m src.search_in_corpus "Who was the analyst on cases involving Yeti?" -v
tags:    {"species": "Yeti"}
matched: 10 cases -> ['ICRI-ASI-1994-9666', 'ICRI-ASI-2002-1393', ...]

Of these, only ICRI-ASI-2005-4635 includes a Materials Analysis report naming an
analyst: Nigel Birdsong (analyst on MAU-ASI-6300).
```

Useful flags — `--help` on either command lists them all:

| Flag | Command | Effect |
|---|---|---|
| `--no-llm` | extraction | Use the regex parsers; no API key needed |
| `--no-ocr` | extraction | Skip scans and photos; much faster |
| `--workers N` | extraction | Concurrent extraction calls (default 8) |
| `-v` | search | Print the extracted tags and matched cases |
| `--model` | both | Override the model (default `gpt-5-mini`) |
| `--out` | both | Where `cases.jsonl` lives (default `build`) |

## Pipeline

- **Offline — corpus preprocessing.** `src/extract.py` gets text out of every format: pdf,
  docx, html, and OCR for scans and images. The smallest
  information unit is the **case**, with fields — analyst, species, date, … — used to filter
  at query time. Fields are extracted by an LLM to handle noisy data and inconsistent
  formats. Cases are written one per line to `cases.jsonl`, each carrying its fields and the
  full text of every document behind it.

- **Online — query time.** Extract tags from the user's question, pull in the relevant cases
  by tag (if a tag isn't specified, it doesn't filter). Retrieve their full text and feed it
  to the LLM to get a grounded response.

- **Future improvements.** Knowledge graph building, to reduce the complexity of filtering by
  tag (depth-first search) and better handle relations between cases. Better OCR via
  vision-language LLMs.

## Public API

The two halves are independent: build once, then query as often as you like.

```python
from src.corpus_extraction import build_corpus_schema
from src.search_in_corpus import search_in_corpus

build_corpus_schema()                                   # once: archive -> cases.jsonl
search_in_corpus("Who was the analyst on Yeti cases?")  # then: ask anything
```

See `demo.py` for a worked walkthrough of both.

### Offline — `build_corpus_schema()`

Reads every document, extracts its text, reads the case fields off it, groups by case ID,
and writes `cases.jsonl`.

```python
build_corpus_schema(
    data="data/ICRI Field Archive",  # archive root
    out="build",                     # where cases.jsonl is written
    ocr=True,                        # OCR scans and photos
    llm=True,                        # False -> regex parsers, no API key needed
    api_key=None,                    # defaults to OPENAI_API_KEY / .env
    model="gpt-5-mini",
    workers=8,                       # concurrent extraction calls
) -> dict                            # summary; the file on disk is the output
```

```bash
uv run python -m src.corpus_extraction --data "data/ICRI Field Archive" --out build
uv run python -m src.corpus_extraction --no-llm    # regex parsers; no API key needed
uv run python -m src.corpus_extraction --no-ocr    # skip scans/images; much faster
```

First run takes minutes. Both slow stages are cached by content hash: OCR text in
`build/text/`, LLM extractions in `build/llm/`. Re-running only costs for new or changed
documents. The cache key covers the prompt and schema, so changing either re-extracts
rather than serving stale fields. Delete a cache directory to force that stage to re-run.

### Online — `search_in_corpus()`

Answers a question from the corpus. Requires `build_corpus_schema()` to have run first.

```python
search_in_corpus(
    query,                # the question
    out="build",          # directory holding cases.jsonl
    api_key=None,         # defaults to OPENAI_API_KEY / .env
    model="gpt-5-mini",
    verbose=False,        # print the extracted tags and matched cases
) -> str                  # the answer, or "No information in the corpus."
```

```bash
uv run python -m src.search_in_corpus "Which cases did Fenwick lead?" -v
```

Tags are ANDed, so each one narrows the set and the result is their overlap. A question that
pins no tags searches every case rather than none. Because the answer is written from the
retrieved text and not from the tags, questions the schema never modelled still work.

## How fields are extracted

Field labels are not dependable across this archive — the regional form renders as
`subjeCt` / `ClassIfICatIon`, the FI-3 comes in five revisions, OCR'd scans lose case and
spacing entirely (`ICRIFIELDNOTE`, `Point Pleasant,WV`), and the text layer can wrap a value
across lines. So the case fields are read by an LLM (`src/llm.py`), which matches on meaning
rather than exact label text. Identifiers stay deterministic, because that is more reliable:

| Read by | What |
|---|---|
| Regex | The identifiers — `ICRI-{OFFICE}-{YEAR}-{NNNN}` (case), `W-####` (witness). Strict formats a regex matches exactly, and the case ID is the key everything joins on. |
| LLM | The case fields on FI-3 forms, regional forms, field notes, transcripts and lab reports. |

The model returns values **exactly as written** and never reformats them; normalization
(dates → ISO, subject aliases, office from case ID) stays in `src/normalize.py`. Each date
keeps its raw string beside the normalized value, because the raw form is the only record of
what a document actually said. If a call fails, that document falls back to the regex parsers
rather than dropping out of the build.

Two data-quality traits the archive has by design, and how they are handled:

- **Ambiguous dates.** Forms write `10/25/05`, `18 Aug 2002`, `01.01.1995`,
  `July 03, 1970 (Summer)`. A two-digit year has no recoverable century — `03/04/46` on a
  Kraken case is 1646 as readily as 1946 — so a source stating the year in full wins over a
  more-trusted form whose century is only a guess.
- **Folder is not the office.** `_intake/` holds an `ASI` case, so the office is always taken
  from the case ID, never the containing directory.

## Dataset Schema

One JSON object per line in `cases.jsonl`. Everything above `source_doc_ids` is a tag used to
filter at query time; `text` is what the answer is written from.

| Field | Type | Description |
|-------|------|-------------|
| `case_id` | `string` | Unique case identifier. |
| `office` | `string` | Investigating field office code (e.g., `LAT`). |
| `year` | `integer` | Year the case was filed. |
| `subject_raw` | `string` | Subject name as it appears in the source document. |
| `subject_canonical` | `string` | Canonicalized subject name. |
| `subject_type` | `string` | Category of the reported subject. |
| `classification` | `string` | Investigation classification level. |
| `date_filed` | `string (YYYY-MM-DD)` | Normalized filing date. |
| `date_filed_raw` | `string` | Original filing date as written in the document. |
| `date_incident` | `string (YYYY-MM-DD)` | Normalized incident date. |
| `date_incident_raw` | `string` | Original incident date as written in the document. |
| `investigator` | `string \| null` | Lead investigator. |
| `analyst` | `string \| null` | Analyst who ran the lab work — a different role. |
| `sample_type` | `string \| null` | Biological or physical sample type, if available. |
| `locality` | `string` | Specific location of the reported incident. |
| `region` | `string` | Geographic region or country. |
| `terrain` | `string` | Terrain where the incident occurred. |
| `time_of_day` | `string` | Reported time of day. |
| `weather` | `string` | Weather conditions during the incident. |
| `visibility` | `string` | Visibility conditions. |
| `duration` | `string` | Estimated duration of the encounter. |
| `distance` | `string` | Estimated distance from the witness to the subject. |
| `witness_ref` | `string` | Internal witness reference identifier. |
| `n_witnesses` | `integer` | Number of witnesses. |
| `reliability` | `string` | Investigator's assessment of witness reliability. |
| `evidence` | `array[string]` | Types of evidence collected during the investigation. |
| `narrative` | `string` | Structured summary of the incident. |
| `source_doc_ids` | `array[string]` | Source document identifier(s). |
| `source_paths` | `array[string]` | Relative path(s) to the source document(s). |
| `text` | `string` | Full text of every source document behind the case. |

Not every case has every tag: some are known only from a passing citation in a memo or a
knowledge base article, which carries text but no form to read fields off. Those cases are
still retrievable — a tag whose field is empty falls back to matching the case text.

## Corpus

378 files — 272 `.pdf`, 58 `.jpg`, 42 `.docx`, 6 `.html` — filed under one folder per field
office (`AFR`, `APP`, … plus `_intake`), resolving to 205 cases. A document joins a case by
citing its ID, so a memo, a lab report or a knowledge base article lands on the cases it
mentions without needing a rule of its own.

| Document type | Format | Carries |
|---|---|---|
| FI-3 field report (5 revisions: A/B/C/2/4) | pdf | the case record |
| Regional case form (North American Hominid Program) | pdf | the case record, different labels |
| Materials analysis report | pdf | lab findings and the analyst on a case's sample |
| Witness interview transcript | docx | the witness's account, and the interviewer |
| Field note | pdf (scanned) | preliminary intake; legible only after OCR |
| Knowledge base article | html | an incidents table citing many cases |
| Memo / journal article | docx, pdf | cites cases in passing |
| Exhibit photo | jpg | a case reference on its caption |

## Layout

```
demo.py                    walkthrough of both halves
src/corpus_extraction.py   offline: archive -> cases.jsonl
src/search_in_corpus.py    online:  question -> answer
src/extract.py             text out of pdf / docx / html / OCR
src/parse.py               document classification + regex fallback parsers
src/llm.py                 LLM field extraction
src/normalize.py           dates, aliases, identifiers
src/schema.py              the Document and Case records
src/export.py              read/write cases.jsonl
```
