"""Document extraction module supporting PDF (via PyMuPDF) and TXT files."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import pymupdf
except ImportError:  # Fallback for older PyMuPDF installations
    import fitz as pymupdf  # type: ignore[no-redef]


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


class DocumentExtractionError(Exception):
    """Base error raised when a document cannot be read or extracted."""


class EmptyFileError(DocumentExtractionError):
    """Raised when an uploaded file or text input contains no data."""


class UnsupportedFileTypeError(DocumentExtractionError):
    """Raised when an uploaded file has an unsupported file extension."""


class EncryptedDocumentError(DocumentExtractionError):
    """Raised when a PDF is encrypted and requires a password."""


class NoExtractableTextError(DocumentExtractionError):
    """Raised when a PDF contains pages/images but no extractable text."""


@dataclass
class ExtractedDocument:
    """Structured result returned after reading a PDF or TXT document."""

    filename: str
    file_type: str
    raw_text: str
    page_count: int = 1
    pages_with_text: int = 1
    empty_pages: int = 0
    saved_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def char_count(self) -> int:
        return len(self.raw_text)

    @property
    def word_count(self) -> int:
        return len(self.raw_text.split())


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename to prevent path issues."""
    base = Path(filename or "document").name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "uploaded_document"


def save_uploaded_file(file_bytes: bytes, filename: str, upload_dir: Path | str) -> Path:
    """Persist uploaded bytes safely inside the uploads directory."""
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = sanitize_filename(filename)
    destination = target_dir / safe_name

    # Avoid silently overwriting an existing file with a different payload
    if destination.exists():
        stem = destination.stem
        suffix = destination.suffix
        counter = 1
        while destination.exists():
            destination = target_dir / f"{stem}_{counter}{suffix}"
            counter += 1

    destination.write_bytes(file_bytes)
    return destination


def extract_text_from_pdf_bytes(
    file_bytes: bytes,
    filename: str = "document.pdf",
    saved_path: str | None = None,
) -> ExtractedDocument:
    """Extract text page-by-page from a PDF byte payload using PyMuPDF."""
    if not file_bytes:
        raise EmptyFileError(f"The uploaded PDF file '{filename}' is empty (0 bytes).")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unable to open '{filename}' as a valid PDF file. "
            "The file may be corrupted or not a real PDF."
        ) from exc

    try:
        if doc.needs_pass:
            raise EncryptedDocumentError(
                f"'{filename}' is password-protected. Please remove the password "
                "or paste the text directly into the text box."
            )

        total_pages = doc.page_count
        if total_pages == 0:
            raise EmptyFileError(f"'{filename}' contains 0 pages.")

        page_texts: list[str] = []
        pages_with_text = 0
        empty_pages = 0
        total_images = 0

        for page_index in range(total_pages):
            page = doc.load_page(page_index)
            text = (page.get_text("text") or "").strip()
            total_images += len(page.get_images(full=False))

            if text and re.search(r"[A-Za-z0-9]", text):
                pages_with_text += 1
                page_texts.append(text)
            else:
                empty_pages += 1

        combined_text = "\n\n".join(page_texts).strip()
        if not combined_text or len(re.findall(r"[A-Za-z0-9]", combined_text)) < 10:
            image_hint = (
                " It contains embedded images, which usually means it is a scanned PDF."
                if total_images > 0
                else ""
            )
            raise NoExtractableTextError(
                f"No extractable text was found in '{filename}' ({total_pages} page(s))."
                f"{image_hint} PyMuPDF only extracts selectable text layers. "
                "Please convert the file with OCR, upload a text-based PDF/TXT file, "
                "or paste your notes directly."
            )

        warnings: list[str] = []
        if empty_pages > 0:
            warnings.append(
                f"{empty_pages} of {total_pages} page(s) contained no extractable text "
                "(likely blank or image-only pages) and were skipped."
            )

        return ExtractedDocument(
            filename=filename,
            file_type="pdf",
            raw_text=combined_text,
            page_count=total_pages,
            pages_with_text=pages_with_text,
            empty_pages=empty_pages,
            saved_path=saved_path,
            warnings=warnings,
        )
    finally:
        doc.close()


def extract_text_from_txt_bytes(
    file_bytes: bytes,
    filename: str = "notes.txt",
    saved_path: str | None = None,
) -> ExtractedDocument:
    """Decode and validate text from a plain-text file payload."""
    if not file_bytes:
        raise EmptyFileError(f"The uploaded TXT file '{filename}' is empty (0 bytes).")

    decoded_text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded_text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise DocumentExtractionError(
            f"Could not decode '{filename}' as text. Please save the file as UTF-8."
        )

    if not decoded_text.strip():
        raise EmptyFileError(
            f"'{filename}' contains only whitespace and no readable study content."
        )

    return ExtractedDocument(
        filename=filename,
        file_type="txt",
        raw_text=decoded_text,
        page_count=1,
        pages_with_text=1,
        empty_pages=0,
        saved_path=saved_path,
        warnings=[],
    )


def read_uploaded_document(
    file_source: Any,
    upload_dir: Path | str | None = None,
) -> ExtractedDocument:
    """Read a Streamlit UploadedFile or local file path and extract its text.

    Args:
        file_source: A Streamlit UploadedFile object or a path (`str` / `Path`).
        upload_dir: Optional directory where uploaded bytes are persisted.

    Returns:
        ExtractedDocument containing raw text, metadata, and any extraction warnings.
    """
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists() or not path.is_file():
            raise DocumentExtractionError(f"File not found: '{path}'.")
        filename = path.name
        file_bytes = path.read_bytes()
    else:
        filename = getattr(file_source, "name", "")
        if not filename:
            raise DocumentExtractionError("Uploaded file has no filename.")
        if hasattr(file_source, "getvalue"):
            file_bytes = file_source.getvalue()
        elif hasattr(file_source, "read"):
            file_bytes = file_source.read()
        else:
            raise DocumentExtractionError("Unsupported file object provided.")

    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file format '{extension or 'unknown'}'. "
            "Please upload a .pdf or .txt file."
        )

    if not file_bytes:
        raise EmptyFileError(f"The uploaded file '{filename}' is empty (0 bytes).")

    saved_path: str | None = None
    if upload_dir is not None:
        saved_file = save_uploaded_file(file_bytes, filename, upload_dir)
        saved_path = str(saved_file)

    if extension == ".pdf":
        return extract_text_from_pdf_bytes(
            file_bytes=file_bytes,
            filename=filename,
            saved_path=saved_path,
        )
    return extract_text_from_txt_bytes(
        file_bytes=file_bytes,
        filename=filename,
        saved_path=saved_path,
    )
