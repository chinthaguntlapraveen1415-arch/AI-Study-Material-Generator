"""Flashcard generator producing validated Q&A study flashcards."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, field_validator

from modules.text_processor import (
    ContentAnalysis,
    ProcessedText,
    distribute_item_counts,
    format_analysis_context,
)
from prompts.study_prompts import build_flashcards_prompt


class Flashcard(BaseModel):
    """Single Q&A flashcard linked to a topic."""

    id: int = Field(default=1, ge=1)
    question: str = Field(..., min_length=3)
    answer: str = Field(..., min_length=2)
    related_topic: str = Field(default="General", min_length=1)

    @field_validator("question", "answer", "related_topic")
    @classmethod
    def _strip_fields(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Flashcard question, answer, and related_topic must not be empty.")
        return cleaned


class FlashcardSet(BaseModel):
    """Validated collection of non-duplicate flashcards."""

    flashcards: list[Flashcard] = Field(..., min_length=1)


_FLASHCARD_SCHEMA_DESC = (
    "JSON object with key 'flashcards': non-empty list of objects, each containing "
    "id (int >= 1), question (str), answer (str), and related_topic (str)."
)


def _normalize_question(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def deduplicate_flashcards(cards: list[Flashcard]) -> list[Flashcard]:
    """Remove duplicate flashcards based on normalized question text and re-index IDs."""
    seen: set[str] = set()
    unique: list[Flashcard] = []
    for card in cards:
        norm = _normalize_question(card.question)
        if not norm or norm in seen:
            continue
        seen.add(norm)
        unique.append(
            Flashcard(
                id=len(unique) + 1,
                question=card.question,
                answer=card.answer,
                related_topic=card.related_topic,
            )
        )
    return unique


def generate_flashcards(
    processed: ProcessedText,
    llm_client: Any,
    analysis: ContentAnalysis | None = None,
    num_flashcards: int = 10,
) -> FlashcardSet:
    """Generate validated, deduplicated Q&A flashcards grounded in the source text."""
    target_count = max(1, min(30, int(num_flashcards)))
    analysis_context = format_analysis_context(analysis)
    chunks = processed.chunks[:6]

    if len(chunks) == 1:
        prompt = build_flashcards_prompt(
            text=chunks[0],
            num_flashcards=target_count,
            analysis_context=analysis_context,
        )
        result = llm_client.generate_structured(
            prompt=prompt,
            schema_model=FlashcardSet,
            schema_description=_FLASHCARD_SCHEMA_DESC,
            temperature=0.3,
        )
        deduped = deduplicate_flashcards(result.flashcards)
        return FlashcardSet(flashcards=deduped[:target_count])

    per_chunk_targets = distribute_item_counts(target_count, len(chunks))
    collected: list[Flashcard] = []
    asked_questions: list[str] = []

    for chunk, chunk_count in zip(chunks, per_chunk_targets):
        prompt = build_flashcards_prompt(
            text=chunk,
            num_flashcards=chunk_count,
            analysis_context=analysis_context,
            existing_questions=asked_questions,
        )
        batch = llm_client.generate_structured(
            prompt=prompt,
            schema_model=FlashcardSet,
            schema_description=_FLASHCARD_SCHEMA_DESC,
            temperature=0.3,
        )
        for card in batch.flashcards:
            collected.append(card)
            asked_questions.append(card.question)

    deduped = deduplicate_flashcards(collected)
    if not deduped:
        raise ValueError("No valid flashcards were generated.")
    return FlashcardSet(flashcards=deduped[:target_count])
