"""Get text out of every format in the archive.

Text-bearing documents (pdf with a text layer, docx, html) are cheap. Scans
(pdfs with no text layer, and loose jpgs) need OCR, which is the only slow step
in the pipeline — so extracted text is cached under ``<out>/text/`` and keyed by
content hash. Deleting that directory is the only way to force a re-OCR.

OCR is CPU-only and pip-installable (rapidocr-onnxruntime + pypdfium2), so the
pipeline needs no system binaries like tesseract or poppler.
"""

import html as html_mod
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional, Tuple, Union

from pypdf import PdfReader

# Rasterize scans at 2x; enough for form labels without making OCR crawl.
OCR_SCALE = 2

_ocr_engine = None


def read_pdf(f: Union[str, Path]) -> List[str]:
    """Extract text from a PDF, returning one string per page.

    Comes back empty for a scan, which is the signal to OCR it.
    """
    reader = PdfReader(f)
    return [page.extract_text() or "" for page in reader.pages]


def _get_ocr():
    """Load the OCR engine once, on first use — import costs seconds."""
    global _ocr_engine
    if _ocr_engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _ocr_engine = RapidOCR()
    return _ocr_engine


def _ocr_image(img) -> str:
    import numpy as np

    result, _ = _get_ocr()(np.array(img))
    if not result:
        return ""
    return "\n".join(line[1] for line in result)


def ocr_pdf(f: Union[str, Path]) -> List[str]:
    """Render each page of a scanned PDF and OCR it, one string per page."""
    import pypdfium2 as pdfium

    pdf = pdfium.PdfDocument(str(f))
    pages = []
    for page in pdf:
        pil = page.render(scale=OCR_SCALE).to_pil()
        pages.append(_ocr_image(pil))
    return pages


def ocr_jpg(f: Union[str, Path]) -> str:
    from PIL import Image

    with Image.open(f) as img:
        return _ocr_image(img.convert("RGB"))


def read_docx(f: Union[str, Path]) -> str:
    """Extract text from a .docx via its raw XML — avoids a python-docx dep."""
    with zipfile.ZipFile(f) as z:
        xml = z.read("word/document.xml").decode("utf-8", "replace")
    # Paragraph and row ends become newlines; tabs/cell ends become spaces.
    xml = re.sub(r"</w:(p|tr)>", "\n", xml)
    xml = re.sub(r"</w:(tc)>", " ", xml)
    xml = re.sub(r"<[^>]+>", "", xml)
    text = html_mod.unescape(xml)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


class _HTMLText(HTMLParser):
    """Flatten HTML to text, keeping table structure as ' | ' separated cells.

    The KB articles carry their facts in an infobox table and an incidents
    table, so cell boundaries have to survive extraction for parse_kb() to
    recover rows.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in ("td", "th"):
            self.parts.append(" | ")
        elif tag in ("tr", "p", "div", "br", "h1", "h2", "h3", "li"):
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in ("p", "tr", "h1", "h2", "h3", "li"):
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            # HTML treats a newline inside an element as plain whitespace. Keep
            # it that way, or a table cell split across source lines would look
            # like a row break and tear the incidents table in half.
            self.parts.append(data.replace("\n", " "))

    def text(self) -> str:
        out = "".join(self.parts)
        out = re.sub(r"[ \t]+", " ", out)
        out = re.sub(r"\n\s*\n+", "\n", out)
        return out.strip()


def read_html(f: Union[str, Path]) -> str:
    p = _HTMLText()
    p.feed(Path(f).read_text(encoding="utf-8", errors="replace"))
    return p.text()


def extract(
    f: Union[str, Path], allow_ocr: bool = True, cache_dir: Optional[Path] = None
) -> Tuple[str, str, int]:
    """Extract text from any supported file.

    Returns (text, method, n_pages) where method is one of
    pypdf | ocr | docx | html | none.
    """
    f = Path(f)
    ext = f.suffix.lower()

    if ext == ".pdf":
        pages = read_pdf(f)
        text = "\n".join(pages).strip()
        if text:
            return text, "pypdf", len(pages)
        # No text layer: it's a scan.
        if not allow_ocr:
            return "", "none", len(pages)
        cached = _cache_get(cache_dir, f)
        if cached is not None:
            return cached, "ocr", len(pages)
        pages = ocr_pdf(f)
        text = "\n".join(pages).strip()
        _cache_put(cache_dir, f, text)
        return text, "ocr", len(pages)

    if ext == ".docx":
        return read_docx(f), "docx", 1

    if ext == ".html":
        return read_html(f), "html", 1

    if ext in (".jpg", ".jpeg", ".png"):
        if not allow_ocr:
            return "", "none", 1
        cached = _cache_get(cache_dir, f)
        if cached is not None:
            return cached, "ocr", 1
        text = ocr_jpg(f)
        _cache_put(cache_dir, f, text)
        return text, "ocr", 1

    return "", "none", 0


def _cache_path(cache_dir: Optional[Path], f: Path) -> Optional[Path]:
    if cache_dir is None:
        return None
    return Path(cache_dir) / (f.stem + ".txt")


def _cache_get(cache_dir: Optional[Path], f: Path) -> Optional[str]:
    p = _cache_path(cache_dir, f)
    if p is not None and p.exists():
        return p.read_text(encoding="utf-8")
    return None


def _cache_put(cache_dir: Optional[Path], f: Path, text: str) -> None:
    p = _cache_path(cache_dir, f)
    if p is not None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
