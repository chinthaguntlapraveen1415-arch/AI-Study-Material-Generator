"""Comprehensive automated test suite for AI Study Material Generator."""

from __future__ import annotations

import csv
import io
import json
import sys
from pathlib import Path

import pymupdf
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.exporters import (
    export_flashcards_csv,
    export_flashcards_json,
    export_mcqs_json,
    export_mcqs_txt,
    export_notes_pdf,
    export_notes_txt,
    save_outputs_bundle,
)
from modules.flashcard_generator import Flashcard, FlashcardSet, generate_flashcards
from modules.llm_client import (
    LLMAPIError,
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    LLMResponseValidationError,
    extract_json_payload,
    is_api_key_configured,
)
from modules.notes_generator import (
    DefinitionItem,
    NoteSection,
    SimplifiedNotes,
    format_section_heading,
    generate_simplified_notes,
    notes_to_markdown,
)
from modules.pdf_reader import (
    EmptyFileError,
    EncryptedDocumentError,
    NoExtractableTextError,
    UnsupportedFileTypeError,
    extract_text_from_pdf_bytes,
    read_uploaded_document,
)
from modules.quiz_generator import MCQQuestion, QuizSet, generate_mcqs
from modules.text_processor import (
    ContentAnalysis,
    InsufficientTextError,
    analyze_content,
    clean_text,
    split_into_chunks,
)


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Helper to generate an in-memory PDF with given text pages using PyMuPDF."""
    doc = pymupdf.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    data = doc.tobytes()
    doc.close()
    return data


def _build_image_only_pdf_bytes() -> bytes:
    """Helper to create a PDF containing only a raster image and zero text layer."""
    doc = pymupdf.open()
    page = doc.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 100, 100), False)
    pix.clear_with(200)
    page.insert_image(pymupdf.Rect(50, 50, 250, 250), pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def _build_encrypted_pdf_bytes(password: str = "secret123") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Protected lecture content that requires a password.")
    data = doc.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        user_pw=password,
        owner_pw="owner123",
    )
    doc.close()
    return data


class _FakeLLMClient:
    """Deterministic fake LLM client for testing structured pipeline flows."""

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[str] = []

    def generate_raw(self, prompt: str, **kwargs) -> str:
        self.calls.append(prompt)
        if not self._responses:
            raise AssertionError("No fake LLM responses remaining.")
        return self._responses.pop(0)

    def generate_structured(self, prompt, schema_model, schema_description, **kwargs):
        raw = self.generate_raw(prompt)
        parsed = extract_json_payload(raw)
        return schema_model.model_validate(parsed)


class _DummyUpload:
    def __init__(self, name: str, payload: bytes) -> None:
        self.name = name
        self._payload = payload

    def getvalue(self) -> bytes:
        return self._payload


def test_pdf_extraction_success_and_partial_empty_warning(tmp_path: Path) -> None:
    pdf_bytes = _build_pdf_bytes(
        [
            "Machine Learning enables systems to learn patterns from data.",
            "",
        ]
    )
    upload = _DummyUpload("lecture_notes.pdf", pdf_bytes)
    extracted = read_uploaded_document(upload, upload_dir=tmp_path)

    assert extracted.filename == "lecture_notes.pdf"
    assert extracted.page_count == 2
    assert extracted.pages_with_text == 1
    assert extracted.empty_pages == 1
    assert "Machine Learning enables systems" in extracted.raw_text
    assert extracted.saved_path is not None and Path(extracted.saved_path).exists()
    assert len(extracted.warnings) == 1


def test_pdf_extraction_error_cases(tmp_path: Path) -> None:
    with pytest.raises(EmptyFileError):
        extract_text_from_pdf_bytes(b"", filename="empty.pdf")

    with pytest.raises(UnsupportedFileTypeError):
        read_uploaded_document(_DummyUpload("slides.docx", b"abc"), upload_dir=tmp_path)

    with pytest.raises(NoExtractableTextError):
        extract_text_from_pdf_bytes(_build_image_only_pdf_bytes(), filename="scanned.pdf")

    with pytest.raises(EncryptedDocumentError):
        extract_text_from_pdf_bytes(_build_encrypted_pdf_bytes(), filename="locked.pdf")


def test_txt_extraction_handles_cp1252_and_empty() -> None:
    cp1252_bytes = "Supervised learning — key concepts & examples for students.".encode("cp1252")
    extracted = read_uploaded_document(_DummyUpload("notes.txt", cp1252_bytes))
    assert "Supervised learning" in extracted.raw_text

    with pytest.raises(EmptyFileError):
        read_uploaded_document(_DummyUpload("blank.txt", b"   \n\t  "))


def test_text_cleaning_and_chunking() -> None:
    messy = (
        "CS101 Header\n"
        "Page 1 of 3\n"
        "Machine learn-\ning uses ﬁltered data to train models.\n\n"
        "CS101 Header\n"
        "Page 2\n"
        "Supervised learning maps labeled inputs to known outputs.\n\n"
        "CS101 Header\n"
        "- 3 -\n"
        "Unsupervised learning discovers hidden clusters in unlabeled data."
    )
    processed = clean_text(messy, max_chunk_chars=90)
    assert "learning" in processed.cleaned_text
    assert "filtered" in processed.cleaned_text
    assert "CS101 Header" not in processed.cleaned_text
    assert "Page 1 of 3" not in processed.cleaned_text
    assert len(processed.chunks) >= 2
    assert processed.removed_noise_lines >= 4

    with pytest.raises(InsufficientTextError):
        clean_text("Too short")

    chunks = split_into_chunks("A" * 250, max_chars=100, overlap_chars=20)
    assert len(chunks) >= 3


def test_llm_config_placeholder_detection_and_json_repair() -> None:
    bad_cfg = LLMConfig(provider="gemini", api_key="your_gemini_api_key_here")
    assert not is_api_key_configured(bad_cfg)
    with pytest.raises(LLMConfigurationError):
        LLMClient(bad_cfg)

    # Verify JSON extraction handles markdown fences and surrounding text
    fenced = 'Sure, here is the JSON:\n```json\n{"key": "value"}\n```\nHope that helps!'
    assert extract_json_payload(fenced) == {"key": "value"}

    # Verify LLMClient.generate_structured automatically repairs malformed JSON on retry
    client = LLMClient(LLMConfig(provider="gemini", api_key="test-key-123"))
    calls = iter(
        [
            "{not valid json",
            json.dumps(
                {
                    "flashcards": [
                        {
                            "id": 1,
                            "question": "What is ML?",
                            "answer": "Learning patterns from data.",
                            "related_topic": "Basics",
                        }
                    ]
                }
            ),
        ]
    )
    client.generate_raw = lambda *args, **kwargs: next(calls)  # type: ignore[method-assign]
    result = client.generate_structured(
        prompt="Generate cards",
        schema_model=FlashcardSet,
        schema_description="Flashcards JSON",
        max_retries=1,
    )
    assert len(result.flashcards) == 1
    assert result.flashcards[0].question == "What is ML?"

    # Verify transient LLMAPIError retries cleanly before succeeding
    retry_client = LLMClient(LLMConfig(provider="gemini", api_key="test-key-123"))
    attempts = {"count": 0}

    def _flaky_call(*args, **kwargs) -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise LLMAPIError("Gemini is temporarily experiencing high demand (503).")
        return '{"ok": true}'

    retry_client._call_gemini = _flaky_call  # type: ignore[method-assign]
    import modules.llm_client as llm_client_mod
    orig_sleep = llm_client_mod.time.sleep
    llm_client_mod.time.sleep = lambda _s: None
    try:
        assert retry_client.generate_raw("test", transient_retries=1) == '{"ok": true}'
        assert attempts["count"] == 2
    finally:
        llm_client_mod.time.sleep = orig_sleep

    # Verify persistent failure raises LLMResponseValidationError
    failing_client = LLMClient(LLMConfig(provider="gemini", api_key="test-key-123"))
    failing_client.generate_raw = lambda *args, **kwargs: "still invalid"  # type: ignore[method-assign]
    with pytest.raises(LLMResponseValidationError):
        failing_client.generate_structured(
            prompt="Generate cards",
            schema_model=FlashcardSet,
            schema_description="Flashcards JSON",
            max_retries=1,
        )


def test_mcq_validation_and_deduplication() -> None:
    # Letter answer ("B") resolves cleanly to exact option text
    q = MCQQuestion(
        id=1,
        question="Which technique reduces overfitting?",
        options=["Data deletion", "Regularization", "Ignoring validation", "Adding noise labels"],
        correct_answer="B",
        explanation="Regularization penalizes excessive complexity.",
        related_topic="Generalization",
    )
    assert q.correct_answer == "Regularization"

    # Duplicate options must fail validation
    with pytest.raises(ValueError):
        MCQQuestion(
            id=2,
            question="Duplicate option test?",
            options=["Same", "same", "Other", "Another"],
            correct_answer="Other",
            explanation="Invalid options.",
        )

    # Non-matching correct_answer must fail validation
    with pytest.raises(ValueError):
        MCQQuestion(
            id=3,
            question="Missing answer match?",
            options=["Opt 1", "Opt 2", "Opt 3", "Opt 4"],
            correct_answer="Opt 5",
            explanation="Invalid answer.",
        )

    # Duplicate questions in QuizSet are deduplicated cleanly
    quiz = QuizSet(
        questions=[
            q,
            MCQQuestion(
                id=2,
                question="Which technique reduces overfitting?",
                options=["A", "Regularization", "C", "D"],
                correct_answer="Regularization",
                explanation="Duplicate prompt.",
            ),
        ]
    )
    assert len(quiz.questions) == 1


def test_sample_pdf_document_is_readable() -> None:
    sample_pdf = PROJECT_ROOT / "sample_docs" / "sample_machine_learning.pdf"
    assert sample_pdf.exists()
    extracted = read_uploaded_document(sample_pdf)
    assert extracted.page_count >= 1
    processed = clean_text(extracted.raw_text)
    assert processed.word_count > 100
    assert "Supervised Learning" in processed.cleaned_text


def test_end_to_end_generators_and_exporters(tmp_path: Path) -> None:
    sample_path = PROJECT_ROOT / "sample_docs" / "sample_machine_learning.txt"
    processed = clean_text(sample_path.read_text(encoding="utf-8"))

    analysis_json = json.dumps(
        {
            "document_title": "Introduction to Machine Learning",
            "subject_area": "Computer Science",
            "difficulty_level": "Introductory",
            "summary_overview": "Covers ML definitions, learning paradigms, overfitting, and evaluation.",
            "key_topics": ["Supervised Learning", "Unsupervised Learning", "Overfitting"],
            "important_terms": [
                {"term": "Overfitting", "definition": "Memorizing noise in training data."}
            ],
        }
    )
    notes_json = json.dumps(
        {
            "title": "Introduction to Machine Learning",
            "overview": "Simple guide to machine learning types and evaluation.",
            "sections": [
                {
                    "heading": "What is Machine Learning?",
                    "summary": "ML allows computers to learn patterns from data.",
                    "subheadings": [
                        {
                            "subheading": "Supervised vs Unsupervised",
                            "explanation": "Supervised uses labels; unsupervised finds hidden structure.",
                            "key_points": ["Classification predicts categories", "Clustering groups data"],
                            "examples": ["Spam detection"],
                        }
                    ],
                    "key_points": ["Learns from historical data"],
                    "important_definitions": [
                        {
                            "term": "Machine Learning",
                            "simple_definition": "Learning patterns from data without explicit rules.",
                        }
                    ],
                    "examples": ["House price regression"],
                }
            ],
            "key_takeaways": ["Split data into train, validation, and test sets."],
        }
    )
    flashcards_json = json.dumps(
        {
            "flashcards": [
                {
                    "id": 1,
                    "question": "What is Machine Learning?",
                    "answer": "A subfield of AI where computers learn patterns from data.",
                    "related_topic": "Basics",
                },
                {
                    "id": 2,
                    "question": "What is Machine Learning?",
                    "answer": "Duplicate question should be removed.",
                    "related_topic": "Basics",
                },
                {
                    "id": 3,
                    "question": "What is Overfitting?",
                    "answer": "Memorizing noise in training data so generalization drops.",
                    "related_topic": "Generalization",
                },
            ]
        }
    )
    quiz_json = json.dumps(
        {
            "questions": [
                {
                    "id": 1,
                    "question": "Which ML type uses labeled training examples?",
                    "options": [
                        "Supervised learning",
                        "Unsupervised learning",
                        "Clustering",
                        "Dimensionality reduction",
                    ],
                    "correct_answer": "Supervised learning",
                    "explanation": "Supervised learning trains on labeled input-output pairs.",
                    "related_topic": "Types of ML",
                }
            ]
        }
    )

    fake_llm = _FakeLLMClient([analysis_json, notes_json, flashcards_json, quiz_json])

    analysis = analyze_content(processed, fake_llm)
    assert isinstance(analysis, ContentAnalysis)

    notes = generate_simplified_notes(processed, fake_llm, analysis=analysis)
    assert isinstance(notes, SimplifiedNotes)
    assert format_section_heading(1, "1. Intro") == "1. Intro"
    assert format_section_heading(2, "Types") == "2. Types"
    md_output = notes_to_markdown(notes)
    assert "## 1. What is Machine Learning?" in md_output
    assert "1. 1." not in md_output

    flashcards = generate_flashcards(processed, fake_llm, analysis=analysis, num_flashcards=5)
    assert isinstance(flashcards, FlashcardSet)
    assert len(flashcards.flashcards) == 2  # duplicate removed

    quiz = generate_mcqs(processed, fake_llm, analysis=analysis, num_questions=5)
    assert isinstance(quiz, QuizSet)
    assert len(quiz.questions) == 1

    # Verify all 6 export formats + bundle saving
    txt_bytes = export_notes_txt(notes)
    assert b"OVERVIEW" in txt_bytes

    pdf_bytes = export_notes_pdf(notes)
    pdf_doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    assert pdf_doc.page_count >= 1
    extracted_pdf_text = pdf_doc[0].get_text()
    pdf_doc.close()
    assert "Introduction to Machine Learning" in extracted_pdf_text

    fc_json = json.loads(export_flashcards_json(flashcards).decode("utf-8"))
    assert len(fc_json["flashcards"]) == 2

    fc_csv_text = export_flashcards_csv(flashcards).decode("utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(fc_csv_text)))
    assert len(rows) == 2
    assert set(rows[0].keys()) == {"id", "question", "answer", "related_topic"}

    mcq_json = json.loads(export_mcqs_json(quiz).decode("utf-8"))
    assert len(mcq_json["questions"]) == 1

    mcq_txt = export_mcqs_txt(quiz).decode("utf-8")
    assert "ANSWER KEY & EXPLANATIONS" in mcq_txt

    saved_dir = save_outputs_bundle(
        output_root=tmp_path,
        source_name="sample_machine_learning.txt",
        notes=notes,
        flashcards=flashcards,
        quiz=quiz,
        analysis=analysis,
    )
    expected_files = {
        "simplified_notes.txt",
        "simplified_notes.pdf",
        "flashcards.json",
        "flashcards.csv",
        "mcqs.json",
        "mcqs.txt",
        "content_analysis.json",
    }
    assert expected_files.issubset({p.name for p in saved_dir.iterdir()})
