"""Caveat checking for the Bridge Streamlit application and LangChain agent.

The app calls ``analyze_uploaded_file(file_bytes, filename)`` from a sidebar
tool button. That initial analysis checks every caveat in ``data/caveats.csv``.
The LangChain tool also supports an optional audience for targeted checks.
"""

import csv
import difflib
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field
from document_retrieval import extract_sections


DATA_DIR = Path(__file__).resolve().parent / "data"
CAVEATS_CSV_PATH = DATA_DIR / "caveats.csv"
CAVEAT_COLUMN = "caveat"
REQUIRED_FOR_COLUMN = "required_for"
ALL_KEYWORD = "All"


class _VisibleHTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag.lower() in {"script", "style"}:
            self.skip_depth += 1
        elif tag.lower() in {"p", "br", "div", "li", "tr", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag.lower() in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag.lower() in {"p", "div", "li", "tr", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("cp1252")
        except UnicodeDecodeError as exc:
            raise ValueError("The uploaded file could not be decoded as text.") from exc


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            document_xml = archive.read("word/document.xml")
        root = ET.fromstring(document_xml)
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError("The uploaded DOCX file could not be read.") from exc
    namespace = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(f"{namespace}p"):
        pieces = []
        for element in paragraph.iter():
            if element.tag == f"{namespace}t" and element.text:
                pieces.append(element.text)
            elif element.tag == f"{namespace}tab":
                pieces.append("\t")
            elif element.tag == f"{namespace}br":
                pieces.append("\n")
        paragraphs.append("".join(pieces))
    return "\n".join(paragraphs)


def _extract_uploaded_text(file_bytes: bytes, filename: str) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json", ".xml"}:
        return _decode_text(file_bytes)
    if suffix in {".html", ".htm"}:
        parser = _VisibleHTMLText()
        parser.feed(_decode_text(file_bytes))
        return "".join(parser.parts)
    if suffix == ".docx":
        return _extract_docx(file_bytes)
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise ValueError("PDF support requires the 'pypdf' package (pip install pypdf).") from exc
        try:
            reader = PdfReader(io.BytesIO(file_bytes))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        except Exception as exc:
            raise ValueError(f"The uploaded PDF could not be read: {exc}") from exc
    raise ValueError("Supported file types: TXT, Markdown, CSV, JSON, XML, HTML, DOCX, and PDF.")


def _normalize(text: str) -> str:
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


def _is_all(name: str) -> bool:
    return _normalize(name) == _normalize(ALL_KEYWORD)


def _split_audiences(cell: str) -> list[str]:
    values = [part.strip() for part in re.split(r"[,;|]", cell or "")]
    values = [value for value in values if value]
    return values or [ALL_KEYWORD]


def _load_caveats() -> list[dict]:
    with open(CAVEATS_CSV_PATH, newline="", encoding="utf-8-sig") as csv_file:
        reader = csv.DictReader(csv_file)
        fields = reader.fieldnames or []
        headers = {header.strip().lower(): header for header in fields}
        caveat_key = headers.get(CAVEAT_COLUMN.lower())
        if caveat_key is None:
            raise ValueError(
                f"Required column '{CAVEAT_COLUMN}' not found; columns found: {fields}"
            )
        audience_key = headers.get(REQUIRED_FOR_COLUMN.lower())

        caveats = []
        for row in reader:
            text = (row.get(caveat_key) or "").strip()
            if text:
                audience_cell = (row.get(audience_key) or "") if audience_key else ""
                caveats.append(
                    {"text": text, "required_for": _split_audiences(audience_cell)}
                )
    return caveats


def _audiences_in(caveats: list[dict]) -> list[str]:
    seen, names = set(), []
    for caveat in caveats:
        for audience in caveat["required_for"]:
            key = _normalize(audience)
            if not _is_all(audience) and key not in seen:
                seen.add(key)
                names.append(audience)
    return names


class CaveatsInput(BaseModel):
    draft: str = Field(description="The full text of the draft to check.")
    audience: Optional[str] = Field(
        default=None,
        description=(
            "Optional audience from the caveats CSV. Ask the user rather than "
            "guessing. Use 'All' to check every caveat."
        ),
    )


@tool("check_caveats", args_schema=CaveatsInput)
def check_caveats(draft: str, audience: Optional[str] = None) -> str:
    """Check whether required approved caveats appear in a draft."""
    if not draft.strip():
        return json.dumps({"error": "The document is empty, so there is nothing to check."})

    try:
        caveats = _load_caveats()
    except (OSError, UnicodeDecodeError, ValueError, csv.Error) as exc:
        return json.dumps({"error": f"Could not load the caveats CSV: {exc}"})

    if not caveats:
        return json.dumps({"error": "The caveats CSV contains no caveats."})

    audiences = _audiences_in(caveats)
    notes = []
    requested = (audience or "").strip()

    if not requested:
        return json.dumps(
            {
                "needs_audience": True,
                "message": "Specify an audience or use 'All' to check every caveat.",
                "options": audiences,
            }
        )
    if _is_all(requested):
        applicable, shown = caveats, ALL_KEYWORD
    elif not audiences:
        notes.append(
            f"The CSV has no specific audiences in '{REQUIRED_FOR_COLUMN}'; "
            "all caveats were checked."
        )
        applicable, shown = caveats, requested
    else:
        by_key = {_normalize(name): name for name in audiences}
        key = _normalize(requested)
        if key not in by_key:
            close = difflib.get_close_matches(key, list(by_key), n=3, cutoff=0.6)
            return json.dumps(
                {
                    "error": f"No audience matching '{requested}' in the caveats CSV.",
                    "did_you_mean": [by_key[name] for name in close],
                    "available_audiences": audiences,
                }
            )
        shown = by_key[key]
        applicable = [
            caveat
            for caveat in caveats
            if any(
                _is_all(name) or _normalize(name) == key
                for name in caveat["required_for"]
            )
        ]

    if not applicable:
        return json.dumps({"error": f"No caveats in the CSV are required for '{shown}'."})

    normalized_draft = _normalize(draft)
    checklist = [
        {
            "caveat": caveat["text"],
            "required_for": caveat["required_for"],
            "present": _normalize(caveat["text"]) in normalized_draft,
        }
        for caveat in applicable
    ]
    missing = [item["caveat"] for item in checklist if not item["present"]]
    return json.dumps(
        {
            "audience": shown,
            "total_caveats": len(applicable),
            "found": len(applicable) - len(missing),
            "missing": missing,
            "all_present": not missing,
            "checklist": checklist,
            "notes": notes,
        }
    )


def _format_result(result: dict) -> str:
    if result.get("needs_audience"):
        raise ValueError(result["message"])
    if "error" in result:
        raise ValueError(result["error"])

    audience = result["audience"]
    count = result["total_caveats"]
    if result["all_present"]:
        heading = f"All {count} caveats required for {audience} are present."
    else:
        heading = (
            f"{len(result['missing'])} of {count} caveats required for "
            f"{audience} are missing:"
        )
    lines = [
        f"- {'Present' if item['present'] else 'Missing'}: {item['caveat']}"
        for item in result["checklist"]
    ]
    lines.extend(f"- Note: {note}" for note in result.get("notes", []))
    return "**Caveat check — all audiences**\n\n" + heading + "\n\n" + "\n".join(lines)


def analyze_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from a common document format and check every caveat."""
    draft = "\n\n".join(section["text"] for section in extract_sections(file_bytes, filename))

    raw_result = check_caveats.invoke({"draft": draft, "audience": ALL_KEYWORD})
    return _format_result(json.loads(raw_result))
