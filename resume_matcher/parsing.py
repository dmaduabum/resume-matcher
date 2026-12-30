"""Read résumés and job descriptions, and split them into matchable pieces."""

import io
import re
from pathlib import Path

_BULLET = re.compile(r"^\s*(?:[-•*▪●◦–]|\d+[.)])\s+")
_HEADING = re.compile(r"^[A-Z][A-Za-z &/]{2,40}:?$")
# "Data Scientist, Acme (2021–present)": a role header, not evidence
_ROLE_LINE = re.compile(r"\b(19|20)\d{2}\s*[-–—]\s*((19|20)\d{2}|present|current|now)\b", re.I)


def read_text(source, filename=None):
    """Return plain text from a path, bytes or file-like object.

    Supports .pdf, .docx and plain text. ``filename`` is used to pick the
    format when ``source`` is bytes or a file-like object.
    """
    if isinstance(source, (str, Path)) and Path(source).exists():
        filename = filename or str(source)
        data = Path(source).read_bytes()
    elif isinstance(source, bytes):
        data = source
    elif hasattr(source, "read"):
        data = source.read()
        filename = filename or getattr(source, "name", None)
    else:  # already text
        return str(source)

    ext = Path(filename).suffix.lower() if filename else ""
    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if ext == ".docx":
        import docx
        doc = docx.Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs)
    return data.decode("utf-8", errors="ignore")


def clean(text):
    text = text.replace("\r", "\n").replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def split_units(text, min_words=4):
    """Split text into bullet- or sentence-sized units for matching.

    Bullets and lines become units. Long paragraphs are split into
    sentences. Headings and fragments shorter than ``min_words`` words are
    dropped.
    """
    units = []
    for raw in clean(text).split("\n"):
        line = _BULLET.sub("", raw).strip()
        if not line or _HEADING.match(line):
            continue
        if _ROLE_LINE.search(line) and len(line.split()) <= 10:
            continue
        parts = re.split(r"(?<=[.;])\s+(?=[A-Z])", line) if len(line.split()) > 40 else [line]
        for p in parts:
            p = p.strip(" .;")
            if len(p.split()) >= min_words:
                units.append(p)
    # keep order, drop exact duplicates
    seen, out = set(), []
    for u in units:
        key = u.lower()
        if key not in seen:
            seen.add(key)
            out.append(u)
    return out
