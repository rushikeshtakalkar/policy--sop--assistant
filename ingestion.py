"""Document loading + chunking. Every chunk keeps its exact origin in metadata.

Chunk metadata schema (Chroma needs primitive values only):
    source_filename : str   original file name
    page_number     : int   1-based PDF page, 0 if not applicable
    location        : str   human-readable origin: "page 3", "row 12", "section: A > B", "chunk 4"
    chunk_index     : int   position of the chunk within the file
    chunk_id        : str   deterministic id  "<filename>::<index>"
"""
import csv
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".csv", ".md"}


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig", errors="replace")


def _load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(str(path))
    docs = []
    for number, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(
                page_content=text,
                metadata={"source_filename": path.name, "page_number": number, "location": f"page {number}"},
            ))
    return docs


def _load_csv(path: Path) -> list[Document]:
    docs = []
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        # Row numbers follow spreadsheet convention: header is row 1, first record is row 2.
        for row_number, row in enumerate(csv.DictReader(f), start=2):
            text = "; ".join(f"{k}: {v}" for k, v in row.items() if k and v not in (None, ""))
            if text:
                docs.append(Document(
                    page_content=text,
                    metadata={"source_filename": path.name, "page_number": 0, "location": f"row {row_number}"},
                ))
    return docs


def _load_markdown(path: Path) -> list[Document]:
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
    )
    docs = []
    for d in splitter.split_text(_read_text(path)):
        headings = [d.metadata[h] for h in ("h1", "h2", "h3") if h in d.metadata]
        location = "section: " + " > ".join(headings) if headings else "section: (intro)"
        docs.append(Document(
            page_content=d.page_content,
            metadata={"source_filename": path.name, "page_number": 0, "location": location},
        ))
    return docs


def _load_text(path: Path) -> list[Document]:
    text = _read_text(path).strip()
    return [Document(page_content=text, metadata={"source_filename": path.name, "page_number": 0, "location": "chunk"})] if text else []


_LOADERS = {".pdf": _load_pdf, ".csv": _load_csv, ".md": _load_markdown, ".txt": _load_text}


def load_and_chunk(path: Path, chunk_size: int = 800, chunk_overlap: int = 120) -> list[Document]:
    ext = path.suffix.lower()
    if ext not in _LOADERS:
        raise ValueError(f"Unsupported file type '{ext}'. Allowed: {sorted(SUPPORTED_EXTENSIONS)}")

    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(_LOADERS[ext](path))

    for index, chunk in enumerate(chunks):
        if chunk.metadata["location"] == "chunk":  # plain .txt has no structure; use the chunk number
            chunk.metadata["location"] = f"chunk {index + 1}"
        chunk.metadata["chunk_index"] = index
        chunk.metadata["chunk_id"] = f"{path.name}::{index}"
    return chunks
