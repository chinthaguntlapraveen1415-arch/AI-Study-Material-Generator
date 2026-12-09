"""Multiple-choice question (MCQ) generator with strict single-answer validation."""

from __future__ import annotations

import random
import re
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator

from modules.text_processor import (
    ContentAnalysis,
    ProcessedText,
    distribute_item_counts,
    format_analysis_context,
)
from prompts.study_prompts import build_mcq_prompt


_LETTER_INDEX_MAP = {"a": 0, "b": 1, "c": 2, "d": 3}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).lower()


def _normalize_question_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _strip_option_prefix(option: str) -> str:
    """Remove accidental prefixes like 'A) ' or '1. ' if present consistently."""
    return re.sub(r"^\s*(?:[A-Da-d]|[1-4])[\)\.\:]\s+", "", option.strip()).strip()


class MCQQuestion(BaseModel):
    """Single-answer multiple-choice question with four distinct options."""

    id: int = Field(default=1, ge=1)
    question: str = Field(..., min_length=5)
    options: list[str] = Field(..., min_length=4, max_length=4)
    correct_answer: str = Field(..., min_length=1)
    explanation: str = Field(..., min_length=3)
    related_topic: str = Field(default="General", min_length=1)

    @field_validator("question", "correct_answer", "explanation", "related_topic")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("MCQ text fields must not be empty.")
        return cleaned

    @field_validator("options")
    @classmethod
    def _validate_options(cls, options: list[str]) -> list[str]:
        if len(options) != 4:
            raise ValueError(f"MCQ must have exactly 4 options, got {len(options)}.")
        cleaned = [opt.strip() for opt in options]
        if any(not opt for opt in cleaned):
            raise ValueError("All 4 MCQ options must be non-empty.")

        # Strip optional leading 'A) ' markers if every option carries them
        if all(re.match(r"^\s*[A-Da-d][\)\.\:]\s+", opt) for opt in cleaned):
            cleaned = [_strip_option_prefix(opt) for opt in cleaned]

        normalized = [_normalize_text(opt) for opt in cleaned]
        if len(set(normalized)) != 4:
            raise ValueError("All 4 MCQ options must be distinct.")
        return cleaned

    @model_validator(mode="after")
    def _validate_single_correct_answer(self) -> "MCQQuestion":
        ans = self.correct_answer.strip()
        norm_ans = _normalize_text(ans)

        # 1. Exact or normalized match against one of the 4 options
        matches = [opt for opt in self.options if _normalize_text(opt) == norm_ans]
        if len(matches) == 1:
            self.correct_answer = matches[0]
            return self

        # 2. Match if LLM stripped/added an 'A) ' prefix
        stripped_ans = _normalize_text(_strip_option_prefix(ans))
        prefix_matches = [
            opt for opt in self.options
            if _normalize_text(_strip_option_prefix(opt)) == stripped_ans
        ]
        if len(prefix_matches) == 1:
            self.correct_answer = prefix_matches[0]
            return self

        # 3. Match if LLM returned a single option letter ('A', 'B', 'C', 'D' or 'Option A')
        letter_match = re.match(r"^(?:option\s+)?([a-d])[\)\.]?$", norm_ans)
        if letter_match:
            idx = _LETTER_INDEX_MAP[letter_match.group(1)]
            self.correct_answer = self.options[idx]
            return self

        raise ValueError(
            f"correct_answer '{self.correct_answer}' does not match any of the 4 options: {self.options}"
        )


class QuizSet(BaseModel):
    """Validated collection of unique single-answer MCQs."""

    questions: list[MCQQuestion] = Field(..., min_length=1)

    @model_validator(mode="after")
    def _ensure_unique_questions(self) -> "QuizSet":
        self.questions = deduplicate_questions(self.questions)
        if not self.questions:
            raise ValueError("Quiz must contain at least one valid question.")
        return self


_MCQ_SCHEMA_DESC = (
    "JSON object with key 'questions': non-empty list of MCQ objects each with "
    "id (int >= 1), question (str), options (list of exactly 4 distinct str), "
    "correct_answer (str matching verbatim one of the 4 options), "
    "explanation (str), and related_topic (str)."
)


def deduplicate_questions(questions: list[MCQQuestion]) -> list[MCQQuestion]:
    """Remove duplicate questions by normalized prompt text and re-index IDs."""
    seen: set[str] = set()
    unique: list[MCQQuestion] = []
    for item in questions:
        key = _normalize_question_key(item.question)
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(
            MCQQuestion(
                id=len(unique) + 1,
                question=item.question,
                options=list(item.options),
                correct_answer=item.correct_answer,
                explanation=item.explanation,
                related_topic=item.related_topic,
            )
        )
    return unique


def shuffle_question_options(
    questions: list[MCQQuestion],
    seed: int = 42,
) -> list[MCQQuestion]:
    """Shuffle option positions fairly while preserving correct_answer alignment."""
    rng = random.Random(seed)
    shuffled_list: list[MCQQuestion] = []
    for q in questions:
        options_copy = list(q.options)
        rng.shuffle(options_copy)
        shuffled_list.append(
            MCQQuestion(
                id=q.id,
                question=q.question,
                options=options_copy,
                correct_answer=q.correct_answer,
                explanation=q.explanation,
                related_topic=q.related_topic,
            )
        )
    return shuffled_list


def generate_mcqs(
    processed: ProcessedText,
    llm_client: Any,
    analysis: ContentAnalysis | None = None,
    num_questions: int = 8,
    shuffle_options: bool = True,
) -> QuizSet:
    """Generate validated, deduplicated single-answer MCQs grounded in the source text."""
    target_count = max(1, min(25, int(num_questions)))
    analysis_context = format_analysis_context(analysis)
    chunks = processed.chunks[:6]

    if len(chunks) == 1:
        prompt = build_mcq_prompt(
            text=chunks[0],
            num_questions=target_count,
            analysis_context=analysis_context,
        )
        result = llm_client.generate_structured(
            prompt=prompt,
            schema_model=QuizSet,
            schema_description=_MCQ_SCHEMA_DESC,
            temperature=0.3,
        )
        questions = result.questions[:target_count]
    else:
        per_chunk_targets = distribute_item_counts(target_count, len(chunks))
        collected: list[MCQQuestion] = []
        asked_questions: list[str] = []

        for chunk, chunk_count in zip(chunks, per_chunk_targets):
            prompt = build_mcq_prompt(
                text=chunk,
                num_questions=chunk_count,
                analysis_context=analysis_context,
                existing_questions=asked_questions,
            )
            batch = llm_client.generate_structured(
                prompt=prompt,
                schema_model=QuizSet,
                schema_description=_MCQ_SCHEMA_DESC,
                temperature=0.3,
            )
            for item in batch.questions:
                collected.append(item)
                asked_questions.append(item.question)

        questions = deduplicate_questions(collected)[:target_count]

    if shuffle_options:
        questions = shuffle_question_options(questions)

    return QuizSet(questions=questions)
