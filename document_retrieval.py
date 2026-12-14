"""Document text extraction, chunking, and OpenAI vector retrieval for Bridge."""

import io
import math
import posixpath
import re
import zipfile
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path


EMBEDDING_MODEL = "text-embedding-3-small"
SUPPORTED_EXTENSIONS = {
    ".txt", ".md", ".csv", ".json", ".xml", ".html", ".htm",
    ".pdf", ".docx", ".pptx", ".xlsx",
}


class _VisibleHTMLText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag in {"script", "style"}:
            self.skip_depth += 1
        elif tag in {"p", "br", "div", "li", "tr", "h1", "h2", "h3"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in {"p", "div", "li", "tr", "h1", "h2", "h3"}:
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
            raise ValueError("This file could not be decoded as UTF-8 or Windows text.") from exc


def _xml_text(data: bytes) -> str:
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise ValueError("A document XML section could not be parsed.") from exc
    return " ".join(value.strip() for value in root.itertext() if value and value.strip())


def _extract_docx(data: bytes) -> list[dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            xml_data = archive.read("word/document.xml")
        root = ET.fromstring(xml_data)
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as exc:
        raise ValueError("The DOCX file could not be read.") from exc
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    paragraphs = []
    for paragraph in root.iter(f"{ns}p"):
        text = "".join(
            (element.text or "") if element.tag == f"{ns}t"
            else "\t" if element.tag == f"{ns}tab"
            else "\n" if element.tag == f"{ns}br"
            else ""
            for element in paragraph.iter()
        ).strip()
        if text:
            paragraphs.append(text)
    return [{"source": "document paragraphs", "text": "\n".join(paragraphs)}]


def _extract_pdf(data: bytes) -> list[dict]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("PDF support requires pypdf. Install it with: pip install pypdf") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        return [
            {"source": f"page {number}", "text": page.extract_text() or ""}
            for number, page in enumerate(reader.pages, start=1)
        ]
    except Exception as exc:
        raise ValueError(f"The PDF could not be read: {exc}") from exc


def _extract_pptx(data: bytes) -> list[dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            slide_names = [
                name for name in archive.namelist()
                if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)
            ]
            slide_names.sort(key=lambda name: int(re.search(r"slide(\d+)", name).group(1)))
            slides = []
            for slide_number, name in enumerate(slide_names, start=1):
                text = _xml_text(archive.read(name))
                slides.append({"source": f"slide {slide_number}", "text": text})
            return slides
    except (zipfile.BadZipFile, ET.ParseError) as exc:
        raise ValueError("The PowerPoint file could not be read.") from exc


def _extract_xlsx(data: bytes) -> list[dict]:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            workbook = ET.fromstring(archive.read("xl/workbook.xml"))
            relationships = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
            rel_ns = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
            pkg_rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
            targets = {
                rel.attrib["Id"]: rel.attrib["Target"]
                for rel in relationships.findall(f"{pkg_rel_ns}Relationship")
            }
            shared_strings = []
            if "xl/sharedStrings.xml" in archive.namelist():
                shared_root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
                shared_strings = [
                    "".join(shared.itertext())
                    for shared in list(shared_root)
                ]

            sheets = []
            main_ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
            for sheet in workbook.iter(f"{main_ns}sheet"):
                name = sheet.attrib.get("name", "Sheet")
                relation_id = sheet.attrib.get(f"{rel_ns}id")
                target = targets.get(relation_id, "")
                path = target.lstrip("/") if target.startswith("/") else posixpath.normpath(posixpath.join("xl", target))
                root = ET.fromstring(archive.read(path))
                rows = []
                for row in root.iter(f"{main_ns}row"):
                    values = []
                    for cell in row.findall(f"{main_ns}c"):
                        kind = cell.attrib.get("t")
                        value_node = cell.find(f"{main_ns}v")
                        value = value_node.text if value_node is not None else ""
                        if kind == "s" and value:
                            value = shared_strings[int(value)]
                        elif kind == "inlineStr":
                            inline = cell.find(f"{main_ns}is")
                            value = "".join(inline.itertext()) if inline is not None else ""
                        values.append(value or "")
                    if any(values):
                        rows.append("\t".join(values))
                sheets.append({"source": f"sheet {name}", "text": "\n".join(rows)})
            return sheets
    except (zipfile.BadZipFile, KeyError, ET.ParseError, ValueError) as exc:
        raise ValueError(f"The Excel workbook could not be read: {exc}") from exc


def extract_sections(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text into source-labeled sections from supported office/text files."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type {suffix or '(none)'}. Supported: {supported}")
    if suffix == ".pdf":
        sections = _extract_pdf(file_bytes)
    elif suffix == ".docx":
        sections = _extract_docx(file_bytes)
    elif suffix == ".pptx":
        sections = _extract_pptx(file_bytes)
    elif suffix == ".xlsx":
        sections = _extract_xlsx(file_bytes)
    elif suffix in {".html", ".htm"}:
        parser = _VisibleHTMLText()
        parser.feed(_decode_text(file_bytes))
        sections = [{"source": "HTML document", "text": "".join(parser.parts)}]
    else:
        sections = [{"source": "document", "text": _decode_text(file_bytes)}]

    sections = [
        {"source": section["source"], "text": section["text"].strip()}
        for section in sections
        if section.get("text", "").strip()
    ]
    if not sections:
        raise ValueError(
            "No selectable text was found. Scanned PDFs and image-only files need OCR first."
        )
    return sections


def chunk_sections(sections: list[dict], filename: str, chunk_words=500, overlap_words=90) -> list[dict]:
    chunks = []
    for section in sections:
        words = section["text"].split()
        if not words:
            continue
        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunks.append(
                {
                    "source": f"{filename}, {section['source']}, chunk {len(chunks) + 1}",
                    "text": " ".join(words[start:end]),
                    "embedding": None,
                }
            )
            if end == len(words):
                break
            start = max(start + 1, end - overlap_words)
    return chunks


def build_document_index(file_bytes: bytes, filename: str, client) -> dict:
    """Extract, chunk, and embed an uploaded document with OpenAI embeddings."""
    sections = extract_sections(file_bytes, filename)
    chunks = chunk_sections(sections, filename)
    if not chunks:
        raise ValueError("No searchable text could be extracted from this file.")

    for batch_start in range(0, len(chunks), 64):
        batch = chunks[batch_start:batch_start + 64]
        response = client.embeddings.create(
            model=EMBEDDING_MODEL,
            input=[chunk["text"] for chunk in batch],
        )
        for chunk, item in zip(batch, response.data):
            chunk["embedding"] = item.embedding

    return {
        "filename": filename,
        "chunks": chunks,
        "document_text": "\n\n".join(section["text"] for section in sections),
        "word_count": sum(len(section["text"].split()) for section in sections),
        "chunk_count": len(chunks),
    }


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def retrieve_relevant_chunks(index: dict, query: str, client, top_k: int = 5) -> list[dict]:
    """Embed a question and return its most relevant document chunks."""
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    query_embedding = response.data[0].embedding
    ranked = [
        {
            "source": chunk["source"],
            "text": chunk["text"],
            "score": _cosine_similarity(query_embedding, chunk["embedding"]),
        }
        for chunk in index["chunks"]
    ]
    return sorted(ranked, key=lambda chunk: chunk["score"], reverse=True)[:top_k]
