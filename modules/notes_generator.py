"""Simplified notes generator producing validated, student-friendly structured notes."""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from modules.text_processor import ContentAnalysis, ProcessedText, format_analysis_context
from prompts.study_prompts import build_notes_merge_prompt, build_notes_prompt


class DefinitionItem(BaseModel):
    """Important technical term paired with a simple explanation."""

    term: str = Field(..., min_length=1)
    simple_definition: str = Field(..., min_length=1)

    @field_validator("term", "simple_definition")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Definition term and explanation must not be empty.")
        return cleaned


class SubheadingBlock(BaseModel):
    """Subtopic section inside a major heading."""

    subheading: str = Field(..., min_length=1)
    explanation: str = Field(default="")
    key_points: list[str] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)

    @field_validator("subheading")
    @classmethod
    def _strip_subheading(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Subheading must not be empty.")
        return cleaned

    @field_validator("key_points", "examples")
    @classmethod
    def _clean_items(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item and item.strip()]


class NoteSection(BaseModel):
    """Major section in the simplified study notes."""

    heading: str = Field(..., min_length=1)
    summary: str = Field(..., min_length=1)
    subheadings: list[SubheadingBlock] = Field(default_factory=list)
    key_points: list[str] = Field(default_factory=list)
    important_definitions: list[DefinitionItem] = Field(default_factory=list)
    examples: list[str] = Field(default_factory=list)

    @field_validator("heading", "summary")
    @classmethod
    def _strip_required(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Section heading and summary must not be empty.")
        return cleaned

    @field_validator("key_points", "examples")
    @classmethod
    def _clean_bullets(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item and item.strip()]


class SimplifiedNotes(BaseModel):
    """Validated structured representation of simplified study notes."""

    title: str = Field(..., min_length=1)
    overview: str = Field(..., min_length=1)
    sections: list[NoteSection] = Field(..., min_length=1)
    key_takeaways: list[str] = Field(default_factory=list)

    @field_validator("title", "overview")
    @classmethod
    def _strip_top_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Title and overview must not be empty.")
        return cleaned

    @field_validator("key_takeaways")
    @classmethod
    def _clean_takeaways(cls, items: list[str]) -> list[str]:
        return [item.strip() for item in items if item and item.strip()]


_NOTES_SCHEMA_DESC = (
    "JSON object with keys: title (str), overview (str), sections (non-empty list of objects "
    "each having heading, summary, subheadings, key_points, important_definitions, examples), "
    "and key_takeaways (list[str])."
)


def _merge_notes_deterministically(partials: list[SimplifiedNotes]) -> SimplifiedNotes:
    """Fallback deterministic merge when combining multi-chunk notes."""
    first = partials[0]
    seen_headings: set[str] = set()
    merged_sections: list[NoteSection] = []
    merged_takeaways: list[str] = []
    seen_takeaways: set[str] = set()

    for note in partials:
        for sec in note.sections:
            key = sec.heading.lower()
            if key not in seen_headings:
                seen_headings.add(key)
                merged_sections.append(sec)
            else:
                # Append unique content to matching heading
                existing = next(s for s in merged_sections if s.heading.lower() == key)
                existing.subheadings.extend(sec.subheadings)
                existing.key_points.extend(
                    p for p in sec.key_points if p not in existing.key_points
                )
                existing.important_definitions.extend(sec.important_definitions)
                existing.examples.extend(e for e in sec.examples if e not in existing.examples)

        for item in note.key_takeaways:
            if item.lower() not in seen_takeaways:
                seen_takeaways.add(item.lower())
                merged_takeaways.append(item)

    return SimplifiedNotes(
        title=first.title,
        overview=first.overview,
        sections=merged_sections,
        key_takeaways=merged_takeaways,
    )


def generate_simplified_notes(
    processed: ProcessedText,
    llm_client: Any,
    analysis: ContentAnalysis | None = None,
    detail_level: str = "Balanced",
) -> SimplifiedNotes:
    """Generate validated simplified notes from processed study text."""
    analysis_context = format_analysis_context(analysis)
    chunks = processed.chunks

    if len(chunks) == 1:
        prompt = build_notes_prompt(
            text=chunks[0],
            analysis_context=analysis_context,
            detail_level=detail_level,
        )
        return llm_client.generate_structured(
            prompt=prompt,
            schema_model=SimplifiedNotes,
            schema_description=_NOTES_SCHEMA_DESC,
            temperature=0.25,
        )

    partial_notes: list[SimplifiedNotes] = []
    # Cap multi-chunk pass cleanly while preserving coverage
    for idx, chunk in enumerate(chunks[:6], start=1):
        chunk_info = f"Part {idx} of {min(len(chunks), 6)}"
        prompt = build_notes_prompt(
            text=chunk,
            analysis_context=analysis_context,
            detail_level=detail_level,
            chunk_info=chunk_info,
        )
        partial = llm_client.generate_structured(
            prompt=prompt,
            schema_model=SimplifiedNotes,
            schema_description=_NOTES_SCHEMA_DESC,
            temperature=0.25,
        )
        partial_notes.append(partial)

    if len(partial_notes) == 1:
        return partial_notes[0]

    serialized_partials = json.dumps(
        [part.model_dump() for part in partial_notes],
        indent=2,
    )
    if len(serialized_partials) <= 24000:
        try:
            merge_prompt = build_notes_merge_prompt(
                partial_notes_json=serialized_partials,
                analysis_context=analysis_context,
                detail_level=detail_level,
            )
            return llm_client.generate_structured(
                prompt=merge_prompt,
                schema_model=SimplifiedNotes,
                schema_description=_NOTES_SCHEMA_DESC,
                temperature=0.2,
            )
        except Exception:
            return _merge_notes_deterministically(partial_notes)

    return _merge_notes_deterministically(partial_notes)


def format_section_heading(idx: int, heading: str) -> str:
    """Prefix section index cleanly without duplicating existing numbering."""
    stripped = heading.strip()
    if re.match(r"^\d+[\.\)]\s+", stripped):
        return stripped
    return f"{idx}. {stripped}"


def notes_to_markdown(notes: SimplifiedNotes) -> str:
    """Render SimplifiedNotes into clean, readable Markdown."""
    lines: list[str] = [f"# {notes.title}", "", "## Overview", notes.overview, ""]

    for idx, section in enumerate(notes.sections, start=1):
        lines.append(f"## {format_section_heading(idx, section.heading)}")
        lines.append(section.summary)
        lines.append("")

        if section.important_definitions:
            lines.append("**Key Definitions:**")
            for item in section.important_definitions:
                lines.append(f"- **{item.term}**: {item.simple_definition}")
            lines.append("")

        if section.key_points:
            lines.append("**Key Points:**")
            for point in section.key_points:
                lines.append(f"- {point}")
            lines.append("")

        for sub in section.subheadings:
            lines.append(f"### {sub.subheading}")
            if sub.explanation:
                lines.append(sub.explanation)
            if sub.key_points:
                for point in sub.key_points:
                    lines.append(f"- {point}")
            if sub.examples:
                lines.append("*Examples:*")
                for example in sub.examples:
                    lines.append(f"- {example}")
            lines.append("")

        if section.examples:
            lines.append("**Examples:**")
            for example in section.examples:
                lines.append(f"- {example}")
            lines.append("")

    if notes.key_takeaways:
        lines.append("## Key Takeaways")
        for takeaway in notes.key_takeaways:
            lines.append(f"- {takeaway}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def notes_to_plain_text(notes: SimplifiedNotes) -> str:
    """Render SimplifiedNotes into clean plain text suitable for `.txt` downloads."""
    lines: list[str] = [
        notes.title.upper(),
        "=" * max(len(notes.title), 24),
        "",
        "OVERVIEW",
        "--------",
        notes.overview,
        "",
    ]

    for idx, section in enumerate(notes.sections, start=1):
        header = format_section_heading(idx, section.heading)
        lines.append(header)
        lines.append("-" * len(header))
        lines.append(section.summary)
        lines.append("")

        if section.important_definitions:
            lines.append("Key Definitions:")
            for item in section.important_definitions:
                lines.append(f"  * {item.term}: {item.simple_definition}")
            lines.append("")

        if section.key_points:
            lines.append("Key Points:")
            for point in section.key_points:
                lines.append(f"  - {point}")
            lines.append("")

        for sub in section.subheadings:
            lines.append(f"  [{sub.subheading}]")
            if sub.explanation:
                lines.append(f"  {sub.explanation}")
            for point in sub.key_points:
                lines.append(f"    - {point}")
            for example in sub.examples:
                lines.append(f"    Example: {example}")
            lines.append("")

        if section.examples:
            lines.append("Examples:")
            for example in section.examples:
                lines.append(f"  * {example}")
            lines.append("")

    if notes.key_takeaways:
        lines.append("KEY TAKEAWAYS")
        lines.append("-------------")
        for takeaway in notes.key_takeaways:
            lines.append(f"  - {takeaway}")
        lines.append("")

    return "\n".join(lines).strip() + "\n"
