"""Text cleaning, chunking, and LLM-powered content analysis."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, field_validator

from prompts.study_prompts import build_content_analysis_prompt


class InsufficientTextError(ValueError):
    """Raised when input text is empty or too short to generate study materials."""


class ImportantTerm(BaseModel):
    """A key domain term and its grounded definition."""

    term: str = Field(..., min_length=1)
    definition: str = Field(..., min_length=1)

    @field_validator("term", "definition")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Term and definition must not be empty.")
        return cleaned


class ContentAnalysis(BaseModel):
    """Structured thematic analysis of the uploaded study document."""

    document_title: str = Field(..., min_length=1)
    subject_area: str = Field(..., min_length=1)
    difficulty_level: str = Field(default="Intermediate")
    summary_overview: str = Field(..., min_length=1)
    key_topics: list[str] = Field(default_factory=list)
    important_terms: list[ImportantTerm] = Field(default_factory=list)

    @field_validator("document_title", "subject_area", "difficulty_level", "summary_overview")
    @classmethod
    def _strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty.")
        return cleaned

    @field_validator("key_topics")
    @classmethod
    def _clean_topics(cls, topics: list[str]) -> list[str]:
        seen: set[str] = set()
        result: list[str] = []
        for topic in topics:
            cleaned = topic.strip()
            if cleaned and cleaned.lower() not in seen:
                seen.add(cleaned.lower())
                result.append(cleaned)
        return result


@dataclass
class ProcessedText:
    """Cleaned, normalized text alongside chunking and readability statistics."""

    cleaned_text: str
    chunks: list[str]
    char_count: int
    word_count: int
    line_count: int
    estimated_read_minutes: int
    removed_noise_lines: int = 0


_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
        "\u200c": "",
        "\u200d": "",
        "\ufeff": "",
    }
)

_PAGE_NUMBER_LINE_RE = re.compile(
    r"^\s*(?:page\s+\d+(?:\s*(?:of|/)\s*\d+)?|[-–—]?\s*\d{1,4}\s*[-–—]?)\s*$",
    re.IGNORECASE,
)


def clean_text(
    raw_text: str,
    min_chars: int = 40,
    min_words: int = 8,
    max_chunk_chars: int = 12000,
) -> ProcessedText:
    """Clean extracted PDF/TXT/pasted text and validate minimum meaningful length.

    Normalizes ligatures, joins hyphenated line breaks caused by PDF column wraps,
    strips repetitive page headers/footers and standalone page numbers, and splits
    long content into clean paragraph-aligned chunks.
    """
    if not raw_text or not raw_text.strip():
        raise InsufficientTextError(
            "No text was provided. Please upload a PDF/TXT document or paste study notes."
        )

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_LIGATURE_MAP)
    # Remove invisible control characters while preserving tabs and newlines
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    # Join words split across lines by hyphenation (e.g., "learn-\ning" -> "learning")
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)

    lines = text.split("\n")
    stripped_counts = Counter(
        line.strip()
        for line in lines
        if 4 <= len(line.strip()) <= 80
    )
    # Short lines repeated 3+ times identically across pages are typically headers/footers
    repeated_noise = {
        line for line, count in stripped_counts.items()
        if count >= 3 and not line.endswith((".", ":", "?", "!"))
    }

    cleaned_lines: list[str] = []
    removed_noise_lines = 0
    for line in lines:
        stripped = line.strip()
        if _PAGE_NUMBER_LINE_RE.match(stripped) or stripped in repeated_noise:
            removed_noise_lines += 1
            continue
        # Collapse excessive internal whitespace while keeping single spaces
        normalized_line = re.sub(r"[ \t]+", " ", stripped)
        cleaned_lines.append(normalized_line)

    cleaned = "\n".join(cleaned_lines)
    # Collapse 3+ consecutive newlines to paragraph breaks
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    word_count = len(cleaned.split())
    char_count = len(cleaned)
    if char_count < min_chars or word_count < min_words:
        raise InsufficientTextError(
            f"The extracted text is too short ({word_count} words, {char_count} characters). "
            f"Please provide at least {min_words} words and {min_chars} characters of study material."
        )

    chunks = split_into_chunks(cleaned, max_chars=max_chunk_chars, overlap_chars=400)
    line_count = len(cleaned.splitlines())
    estimated_read_minutes = max(1, round(word_count / 200))

    return ProcessedText(
        cleaned_text=cleaned,
        chunks=chunks,
        char_count=char_count,
        word_count=word_count,
        line_count=line_count,
        estimated_read_minutes=estimated_read_minutes,
        removed_noise_lines=removed_noise_lines,
    )


def split_into_chunks(
    text: str,
    max_chars: int = 12000,
    overlap_chars: int = 400,
) -> list[str]:
    """Split text into coherent chunks along paragraph or sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned) if p.strip()]
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    def _flush_current() -> str:
        return "\n\n".join(current_parts).strip()

    for para in paragraphs:
        if len(para) > max_chars:
            # Flush any buffered paragraphs first
            if current_parts:
                chunks.append(_flush_current())
                current_parts = []
                current_len = 0
            # Split oversized paragraph cleanly by sentences or fixed spans
            sentences = re.split(r"(?<=[.!?])\s+", para)
            buf = ""
            for sent in sentences:
                if len(sent) > max_chars:
                    if buf:
                        chunks.append(buf.strip())
                        buf = ""
                    step = max(1, max_chars - overlap_chars)
                    for start in range(0, len(sent), step):
                        chunks.append(sent[start : start + max_chars].strip())
                elif len(buf) + len(sent) + 1 <= max_chars:
                    buf = f"{buf} {sent}".strip()
                else:
                    if buf:
                        chunks.append(buf.strip())
                    buf = sent
            if buf:
                chunks.append(buf.strip())
            continue

        projected = current_len + len(para) + (2 if current_parts else 0)
        if projected <= max_chars:
            current_parts.append(para)
            current_len = projected
        else:
            finished = _flush_current()
            if finished:
                chunks.append(finished)

            # Carry trailing overlap paragraphs where possible for continuity
            overlap_parts: list[str] = []
            overlap_len = 0
            if overlap_chars > 0:
                for prev in reversed(current_parts):
                    if overlap_len + len(prev) <= overlap_chars:
                        overlap_parts.insert(0, prev)
                        overlap_len += len(prev) + 2
                    else:
                        break

            current_parts = [*overlap_parts, para]
            current_len = sum(len(p) for p in current_parts) + 2 * max(0, len(current_parts) - 1)

    if current_parts:
        chunks.append(_flush_current())

    return [c for c in chunks if c]


def build_analysis_sample(processed: ProcessedText, max_chars: int = 16000) -> str:
    """Select representative text for high-level content analysis without exceeding limits."""
    if processed.char_count <= max_chars:
        return processed.cleaned_text

    chunks = processed.chunks
    if len(chunks) <= 2:
        return processed.cleaned_text[:max_chars]

    # Sample beginning, middle, and ending chunks evenly so analysis covers the whole document
    indices = sorted({0, len(chunks) // 2, len(chunks) - 1})
    per_slice = max_chars // len(indices)
    excerpts = [
        f"[Excerpt {idx + 1}/{len(chunks)}]\n{chunks[idx][:per_slice]}"
        for idx in indices
    ]
    return "\n\n---\n\n".join(excerpts)


def analyze_content(processed: ProcessedText, llm_client: Any) -> ContentAnalysis:
    """Run the Content Analysis step using the configured LLM client."""
    sample_text = build_analysis_sample(processed)
    prompt = build_content_analysis_prompt(sample_text)
    return llm_client.generate_structured(
        prompt=prompt,
        schema_model=ContentAnalysis,
        schema_description=(
            "JSON object with keys: document_title (str), subject_area (str), "
            "difficulty_level (str), summary_overview (str), key_topics (list[str]), "
            "important_terms (list[{term: str, definition: str}])."
        ),
        temperature=0.2,
    )


def distribute_item_counts(total: int, num_buckets: int) -> list[int]:
    """Evenly distribute target item counts across sequential document chunks."""
    if num_buckets <= 0:
        return []
    base, remainder = divmod(total, num_buckets)
    counts = [base + (1 if idx < remainder else 0) for idx in range(num_buckets)]
    return [c for c in counts if c > 0]


def format_analysis_context(analysis: ContentAnalysis | None) -> str:
    """Format ContentAnalysis into concise context for downstream study generators."""
    if analysis is None:
        return ""
    topics = ", ".join(analysis.key_topics[:10])
    terms = "; ".join(f"{item.term}: {item.definition}" for item in analysis.important_terms[:10])
    lines = [
        f"Title: {analysis.document_title}",
        f"Subject: {analysis.subject_area} ({analysis.difficulty_level})",
        f"Overview: {analysis.summary_overview}",
    ]
    if topics:
        lines.append(f"Key Topics: {topics}")
    if terms:
        lines.append(f"Key Terms: {terms}")
    return "\n".join(lines)
