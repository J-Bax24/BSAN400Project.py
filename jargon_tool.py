"""Glossary-based jargon lookup for Bridge's Streamlit app and LangChain agent.

The app calls ``analyze_uploaded_file(file_bytes, filename)`` from its sidebar
button. The tool suggests plain-language equivalents and never edits a draft.
"""

import json
import re
import io
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from document_retrieval import extract_sections


DATA_DIR = Path(__file__).resolve().parent / "data"
GLOSSARY_CSV_PATH = DATA_DIR / "glossary.csv"
TERM_COLUMN = "term"
PLAIN_COLUMN = "plain_language"


def _load_glossary() -> list[tuple[str, str]]:
    dataframe = pd.read_csv(
        GLOSSARY_CSV_PATH, dtype=str, encoding="utf-8-sig", keep_default_na=False
    )
    dataframe.columns = dataframe.columns.str.strip().str.lower()
    for column in (TERM_COLUMN, PLAIN_COLUMN):
        if column.lower() not in dataframe.columns:
            raise ValueError(
                f"Required column '{column}' not found; columns found: "
                f"{list(dataframe.columns)}"
            )

    rows = pd.DataFrame(
        {
            "term": dataframe[TERM_COLUMN].str.strip(),
            "plain": dataframe[PLAIN_COLUMN].str.strip(),
        }
    )
    rows = rows[(rows["term"] != "") & (rows["plain"] != "")]
    rows = rows[~rows["term"].str.lower().duplicated(keep="first")]
    return list(rows.itertuples(index=False, name=None))


def _snippet(text: str, start: int, end: int, padding: int = 40) -> str:
    left, right = max(0, start - padding), min(len(text), end + padding)
    excerpt = re.sub(r"\s+", " ", text[left:right]).strip()
    return ("…" if left else "") + excerpt + ("…" if right < len(text) else "")


class _VisibleHTMLText(HTMLParser):
    """Collect visible HTML text while skipping script and style contents."""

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
    raise ValueError(
        "Jargon lookup supports TXT, Markdown, CSV, JSON, XML, HTML, DOCX, "
        "and PDF files."
    )


class JargonInput(BaseModel):
    draft: str = Field(description="The full text of the draft to scan for glossary terms.")


@tool("replace_jargon", args_schema=JargonInput)
def replace_jargon(draft: str) -> str:
    """Find glossary terms and suggest their plain-language equivalents."""
    try:
        glossary = _load_glossary()
    except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
        return json.dumps({"error": f"Could not load the glossary CSV: {exc}"})

    if not glossary:
        return json.dumps({"error": "The glossary CSV contains no terms."})

    occupied: list[tuple[int, int]] = []
    found = []
    # Longer phrases are matched first to avoid double-counting their shorter parts.
    for term, plain in sorted(glossary, key=lambda row: len(row[0]), reverse=True):
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        matches = [
            match
            for match in pattern.finditer(draft)
            if not any(match.start() < end and match.end() > start for start, end in occupied)
        ]
        if matches:
            occupied.extend((match.start(), match.end()) for match in matches)
            found.append(
                {
                    "term": term,
                    "plain_language": plain,
                    "count": len(matches),
                    "example": _snippet(draft, matches[0].start(), matches[0].end()),
                    "first_position": matches[0].start(),
                }
            )

    found.sort(key=lambda item: item["first_position"])
    for item in found:
        del item["first_position"]
    return json.dumps(
        {
            "glossary_size": len(glossary),
            "terms_found": len(found),
            "total_occurrences": sum(item["count"] for item in found),
            "replacements": found,
        }
    )


def analyze_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from a common document format and scan it for glossary terms."""
    draft = "\n\n".join(section["text"] for section in extract_sections(file_bytes, filename))
    result = json.loads(replace_jargon.invoke({"draft": draft}))
    if "error" in result:
        raise ValueError(result["error"])
    if result["terms_found"] == 0:
        return "**Glossary scan**\n\nNo glossary terms were found in the document."

    lines = [
        f"- **{item['term']}** → {item['plain_language']} "
        f"(found {item['count']} time(s); example: “{item['example']}”)"
        for item in result["replacements"]
    ]
    return (
        f"**Glossary scan**\n\nFound {result['terms_found']} term(s) "
        f"({result['total_occurrences']} total occurrences). Suggestions only; "
        "the document was not changed.\n\n"
        + "\n".join(lines)
    )
