"""Readability analysis tool for the Bridge Streamlit application.

The Streamlit app calls ``analyze_uploaded_file`` with the uploaded file's
bytes and filename. ``readability_score`` remains a LangChain tool for agent
use and accepts extracted draft text.
"""

import json
import io
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path

import textstat
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from document_retrieval import extract_sections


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


class ReadabilityInput(BaseModel):
    draft: str = Field(description="The full text of the draft to score.")


@tool("readability_score", args_schema=ReadabilityInput)
def readability_score(draft: str) -> str:
    """Return the reading grade level and word count of a draft."""
    text = draft.strip()
    if not text:
        return json.dumps({"error": "The document is empty, so there is nothing to score."})

    result = {
        "grade_level": round(max(0.0, textstat.flesch_kincaid_grade(text)), 1),
        "word_count": textstat.lexicon_count(text, removepunct=True),
    }
    return json.dumps(result)


def analyze_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Extract text from a common document format and return readability results.

    This adapter matches the app's tool contract: ``(file_bytes, filename)``.
    Text is decoded as UTF-8, with a Windows-1252 fallback for common legacy
    text files. Binary document formats are rejected with a clear message.
    """
    draft = "\n\n".join(section["text"] for section in extract_sections(file_bytes, filename))

    raw_result = readability_score.invoke({"draft": draft})
    result = json.loads(raw_result)
    if "error" in result:
        raise ValueError(result["error"])

    return (
        f"**Readability analysis**\n\n"
        f"- Flesch–Kincaid grade level: {result['grade_level']}\n"
        f"- Word count: {result['word_count']}"
    )
