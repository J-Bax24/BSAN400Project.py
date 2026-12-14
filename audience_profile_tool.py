"""Audience profiles for Bridge's Streamlit app and LangChain agent.

The app calls ``analyze_uploaded_file(file_bytes, filename)`` from the sidebar.
That initial run lists every profile in ``data/audience_profiles.csv`` so the
tool finishes before chat opens. The LangChain tool still supports looking up
one audience by name.
"""

import difflib
import io
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Optional

import pandas as pd
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from document_retrieval import extract_sections


DATA_DIR = Path(__file__).resolve().parent / "data"
AUDIENCE_PROFILES_CSV_PATH = DATA_DIR / "audience_profiles.csv"
AUDIENCE_COLUMN = "audience"
LENGTH_COLUMN = "preferred_length"
TONE_COLUMN = "tone"
FORMAT_COLUMN = "format"
PROFILE_FIELDS = {
    "preferred_length": (LENGTH_COLUMN, "Preferred length"),
    "tone": (TONE_COLUMN, "Tone"),
    "format": (FORMAT_COLUMN, "Format"),
}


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


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def _load_profiles() -> pd.DataFrame:
    dataframe = pd.read_csv(
        AUDIENCE_PROFILES_CSV_PATH,
        dtype=str,
        encoding="utf-8-sig",
        keep_default_na=False,
    )
    dataframe.columns = dataframe.columns.str.strip().str.lower()
    expected = {
        "audience": AUDIENCE_COLUMN,
        **{key: value[0] for key, value in PROFILE_FIELDS.items()},
    }
    for column in expected.values():
        if column.lower() not in dataframe.columns:
            raise ValueError(
                f"Required column '{column}' not found; columns found: "
                f"{list(dataframe.columns)}"
            )
    result = pd.DataFrame(
        {key: dataframe[column.lower()].str.strip() for key, column in expected.items()}
    )
    return result[result["audience"] != ""].reset_index(drop=True)


class ProfileInput(BaseModel):
    audience: Optional[str] = Field(
        default=None,
        description="Audience name from the profiles CSV; ask the user rather than guessing.",
    )


@tool("get_audience_profile", args_schema=ProfileInput)
def get_audience_profile(audience: Optional[str] = None) -> str:
    """Return the preferred length, tone, and format for a CSV audience."""
    try:
        dataframe = _load_profiles()
    except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
        return json.dumps({"error": f"Could not load the audience profiles CSV: {exc}"})
    if dataframe.empty:
        return json.dumps({"error": "The audience profiles CSV contains no audiences."})

    normalized = dataframe["audience"].map(_norm)
    available = dataframe.loc[~normalized.duplicated(), "audience"].tolist()
    if not audience or not audience.strip():
        return json.dumps(
            {
                "needs_audience": True,
                "available_audiences": available,
                "message": "Ask the user which audience the draft is for.",
            }
        )

    matched = dataframe[normalized == _norm(audience)]
    if matched.empty:
        close = difflib.get_close_matches(_norm(audience), normalized.tolist(), n=3, cutoff=0.6)
        suggestions = [
            dataframe.loc[normalized == key, "audience"].iloc[0]
            for key in dict.fromkeys(close)
        ]
        return json.dumps(
            {
                "error": f"No profile found for '{audience}'.",
                "did_you_mean": suggestions,
                "available_audiences": available,
            }
        )

    row = matched.iloc[0]
    result = {"audience": row["audience"]}
    for key in PROFILE_FIELDS:
        result[key] = row[key] or None
    if len(matched) > 1:
        result["notes"] = [f"{len(matched)} rows matched '{audience}'; the first was used."]
    return json.dumps(result)


def analyze_uploaded_file(file_bytes: bytes, filename: str) -> str:
    """Read the uploaded document and return all audience profiles."""
    draft = "\n\n".join(section["text"] for section in extract_sections(file_bytes, filename))
    if not draft.strip():
        raise ValueError("The uploaded document contains no readable text.")

    try:
        dataframe = _load_profiles()
    except (OSError, UnicodeDecodeError, ValueError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not load the audience profiles CSV: {exc}") from exc
    if dataframe.empty:
        raise ValueError("The audience profiles CSV contains no audiences.")

    profiles = []
    seen = set()
    for audience in dataframe["audience"]:
        key = _norm(audience)
        if key in seen:
            continue
        seen.add(key)
        profile = json.loads(get_audience_profile.invoke({"audience": audience}))
        if "error" in profile:
            raise ValueError(profile["error"])
        profiles.append(profile)

    word_count = len(draft.split())
    sections = [
        f"**{profile['audience']}**\n"
        f"- Preferred length: {profile['preferred_length'] or 'Not specified'}\n"
        f"- Tone: {profile['tone'] or 'Not specified'}\n"
        f"- Format: {profile['format'] or 'Not specified'}"
        for profile in profiles
    ]
    return (
        f"**Audience profile options for {filename}**\n\n"
        f"The uploaded document contains {word_count:,} words. Choose a profile "
        "in a follow-up request to guide a reformat.\n\n"
        + "\n\n".join(sections)
    )
