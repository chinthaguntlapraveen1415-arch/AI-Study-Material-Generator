"""Export utilities for saving and downloading study notes, flashcards, and MCQs."""

from __future__ import annotations

import csv
import html
import io
import json
from datetime import datetime
from pathlib import Path

try:
    import pymupdf
except ImportError:  # Fallback for older PyMuPDF installations
    import fitz as pymupdf  # type: ignore[no-redef]

from modules.flashcard_generator import FlashcardSet
from modules.notes_generator import SimplifiedNotes, format_section_heading, notes_to_plain_text
from modules.pdf_reader import sanitize_filename
from modules.quiz_generator import QuizSet
from modules.text_processor import ContentAnalysis


_PDF_CSS = """
body {
    font-family: sans-serif;
    font-size: 10.5pt;
    line-height: 1.5;
    color: #1e293b;
}
h1 {
    font-size: 18pt;
    color: #0f172a;
    border-bottom: 2px solid #2563eb;
    padding-bottom: 6px;
    margin-bottom: 10px;
}
h2 {
    font-size: 13.5pt;
    color: #1d4ed8;
    margin-top: 16px;
    margin-bottom: 6px;
}
h3 {
    font-size: 11.5pt;
    color: #0f172a;
    margin-top: 10px;
    margin-bottom: 4px;
}
p {
    margin-top: 4px;
    margin-bottom: 8px;
}
ul {
    margin-top: 4px;
    margin-bottom: 8px;
    padding-left: 18px;
}
li {
    margin-bottom: 4px;
}
.overview-box {
    background-color: #eff6ff;
    border-left: 4px solid #2563eb;
    padding: 10px 12px;
    margin-bottom: 14px;
}
.def-box {
    background-color: #f8fafc;
    border-left: 3px solid #0ea5e9;
    padding: 8px 10px;
    margin: 6px 0 10px 0;
}
.example-box {
    background-color: #fefce8;
    border-left: 3px solid #eab308;
    padding: 8px 10px;
    margin: 6px 0 10px 0;
}
.takeaways-box {
    background-color: #f0fdf4;
    border-left: 4px solid #16a34a;
    padding: 10px 12px;
    margin-top: 14px;
}
.label {
    font-weight: bold;
    color: #0f172a;
}
"""


def _esc(text: str) -> str:
    return html.escape(text, quote=True)


def _notes_to_html(notes: SimplifiedNotes) -> str:
    """Convert SimplifiedNotes into clean HTML for multi-page PyMuPDF rendering."""
    parts: list[str] = [
        "<html><body>",
        f"<h1>{_esc(notes.title)}</h1>",
        '<div class="overview-box">',
        f'<p><span class="label">Overview:</span> {_esc(notes.overview)}</p>',
        "</div>",
    ]

    for idx, section in enumerate(notes.sections, start=1):
        parts.append(f"<h2>{_esc(format_section_heading(idx, section.heading))}</h2>")
        parts.append(f"<p>{_esc(section.summary)}</p>")

        if section.important_definitions:
            parts.append('<div class="def-box"><p class="label">Key Definitions</p><ul>')
            for item in section.important_definitions:
                parts.append(
                    f"<li><strong>{_esc(item.term)}:</strong> {_esc(item.simple_definition)}</li>"
                )
            parts.append("</ul></div>")

        if section.key_points:
            parts.append("<p class='label'>Key Points</p><ul>")
            for point in section.key_points:
                parts.append(f"<li>{_esc(point)}</li>")
            parts.append("</ul>")

        for sub in section.subheadings:
            parts.append(f"<h3>{_esc(sub.subheading)}</h3>")
            if sub.explanation:
                parts.append(f"<p>{_esc(sub.explanation)}</p>")
            if sub.key_points:
                parts.append("<ul>")
                for point in sub.key_points:
                    parts.append(f"<li>{_esc(point)}</li>")
                parts.append("</ul>")
            if sub.examples:
                parts.append('<div class="example-box"><p class="label">Examples</p><ul>')
                for ex in sub.examples:
                    parts.append(f"<li>{_esc(ex)}</li>")
                parts.append("</ul></div>")

        if section.examples:
            parts.append('<div class="example-box"><p class="label">Examples</p><ul>')
            for ex in section.examples:
                parts.append(f"<li>{_esc(ex)}</li>")
            parts.append("</ul></div>")

    if notes.key_takeaways:
        parts.append('<div class="takeaways-box"><p class="label">Key Takeaways</p><ul>')
        for takeaway in notes.key_takeaways:
            parts.append(f"<li>{_esc(takeaway)}</li>")
        parts.append("</ul></div>")

    parts.append("</body></html>")
    return "\n".join(parts)


def export_notes_txt(notes: SimplifiedNotes) -> bytes:
    """Export simplified study notes as UTF-8 plain text bytes."""
    return notes_to_plain_text(notes).encode("utf-8")


def export_notes_pdf(notes: SimplifiedNotes) -> bytes:
    """Render simplified study notes into a multi-page PDF using PyMuPDF Story."""
    html_content = _notes_to_html(notes)
    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    story = pymupdf.Story(html=html_content, user_css=_PDF_CSS)
    mediabox = pymupdf.paper_rect("letter")
    content_rect = mediabox + (50, 50, -50, -50)

    def _rect_fn(rect_num: int, filled: bool):
        return mediabox, content_rect, None

    try:
        story.write(writer, _rect_fn)
    finally:
        writer.close()

    return buffer.getvalue()


def export_flashcards_json(flashcard_set: FlashcardSet) -> bytes:
    """Export flashcards as formatted UTF-8 JSON bytes."""
    payload = flashcard_set.model_dump()
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def export_flashcards_csv(flashcard_set: FlashcardSet) -> bytes:
    """Export flashcards as UTF-8-SIG CSV bytes for Excel and Anki imports."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=["id", "question", "answer", "related_topic"],
    )
    writer.writeheader()
    for card in flashcard_set.flashcards:
        writer.writerow(card.model_dump())
    return buffer.getvalue().encode("utf-8-sig")


def export_mcqs_json(quiz_set: QuizSet) -> bytes:
    """Export multiple-choice questions as formatted UTF-8 JSON bytes."""
    payload = quiz_set.model_dump()
    return json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")


def export_mcqs_txt(quiz_set: QuizSet) -> bytes:
    """Export multiple-choice questions plus an answer key as plain text bytes."""
    labels = ["A", "B", "C", "D"]
    lines: list[str] = [
        "MULTIPLE-CHOICE PRACTICE QUIZ",
        "============================",
        "",
    ]
    answer_key_lines: list[str] = [
        "",
        "ANSWER KEY & EXPLANATIONS",
        "=========================",
        "",
    ]

    for idx, q in enumerate(quiz_set.questions, start=1):
        lines.append(f"Q{idx}. [{q.related_topic}] {q.question}")
        correct_label = "?"
        for opt_idx, opt in enumerate(q.options):
            label = labels[opt_idx]
            lines.append(f"   {label}) {opt}")
            if opt == q.correct_answer:
                correct_label = label
        lines.append("")

        answer_key_lines.append(f"Q{idx}. Correct Answer: {correct_label}) {q.correct_answer}")
        answer_key_lines.append(f"    Explanation: {q.explanation}")
        answer_key_lines.append("")

    full_text = "\n".join(lines + answer_key_lines).strip() + "\n"
    return full_text.encode("utf-8")


def save_outputs_bundle(
    output_root: Path | str,
    source_name: str,
    notes: SimplifiedNotes,
    flashcards: FlashcardSet,
    quiz: QuizSet,
    analysis: ContentAnalysis | None = None,
) -> Path:
    """Save all generated study materials to a timestamped folder inside `outputs/`."""
    stem = sanitize_filename(Path(source_name).stem or "study_material")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_dir = Path(output_root) / f"{stem}_{timestamp}"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    (bundle_dir / "simplified_notes.txt").write_bytes(export_notes_txt(notes))
    (bundle_dir / "simplified_notes.pdf").write_bytes(export_notes_pdf(notes))
    (bundle_dir / "flashcards.json").write_bytes(export_flashcards_json(flashcards))
    (bundle_dir / "flashcards.csv").write_bytes(export_flashcards_csv(flashcards))
    (bundle_dir / "mcqs.json").write_bytes(export_mcqs_json(quiz))
    (bundle_dir / "mcqs.txt").write_bytes(export_mcqs_txt(quiz))

    if analysis is not None:
        (bundle_dir / "content_analysis.json").write_text(
            json.dumps(analysis.model_dump(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return bundle_dir
