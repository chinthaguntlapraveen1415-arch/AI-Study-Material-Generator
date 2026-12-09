"""Prompt templates and structured JSON schemas for the AI Study Material Generator."""

from __future__ import annotations

import json
from typing import Iterable


STUDY_AGENT_SYSTEM_PROMPT = """You are an expert AI Study Material Generator, educator, and technical writer.

Your core mission is to convert uploaded learning documents into accurate, well-structured, student-friendly study resources.

STRICT RULES:
1. Grounded Accuracy (Zero Hallucination): Rely strictly on the provided source text. Do NOT invent unsupported facts, external numbers, unmentioned historical dates, or outside claims.
2. Student-Friendly Simplification: Explain complex concepts in clear, plain English while preserving important technical terms.
3. Context Fidelity: Keep definitions, relationships, cause-and-effect explanations, and distinctions true to the source material.
4. Valid JSON Output: Return ONLY valid JSON matching the exact schema requested in the prompt. Do not wrap the response in prose or commentary.
"""


DETAIL_GUIDANCE = {
    "Concise": "Keep explanations brief and high-yield (2-3 sentences per section, 3-4 crisp bullets).",
    "Balanced": "Provide clear, thorough explanations with helpful definitions, organized subheadings, and concrete examples where supported by the text.",
    "Detailed": "Provide comprehensive explanations breaking down every major concept, step-by-step intuition, subheadings, definitions, and all relevant examples from the text.",
}


def build_content_analysis_prompt(text: str) -> str:
    """Build the prompt for analyzing extracted text into topics, terms, and overview."""
    schema = {
        "document_title": "Short descriptive title inferred from the text",
        "subject_area": "Academic subject or domain (e.g., Computer Science, Biology)",
        "difficulty_level": "Introductory | Intermediate | Advanced",
        "summary_overview": "2-4 sentence plain-English summary of what the document teaches.",
        "key_topics": ["Main Topic 1", "Main Topic 2"],
        "important_terms": [
            {
                "term": "Technical Term",
                "definition": "Clear, accurate definition strictly from the text.",
            }
        ],
    }
    return f"""Analyze the following study material and extract its core structure.

Requirements:
- Identify the main topics, core concepts, and essential technical terms with their definitions.
- Base every item strictly on the provided text.
- Keep definitions concise and easy for a student to understand while preserving exact technical terminology.
- Return valid JSON matching this exact structure:
{json.dumps(schema, indent=2)}

SOURCE MATERIAL:
\"\"\"
{text}
\"\"\"
"""


def build_notes_prompt(
    text: str,
    analysis_context: str = "",
    detail_level: str = "Balanced",
    chunk_info: str = "",
) -> str:
    """Build the prompt for generating simplified, well-organized study notes."""
    guidance = DETAIL_GUIDANCE.get(detail_level, DETAIL_GUIDANCE["Balanced"])
    context_block = (
        f"\nDOCUMENT CONTEXT SUMMARY:\n{analysis_context}\n" if analysis_context else ""
    )
    chunk_note = f"\nSECTION SCOPE: {chunk_info}\n" if chunk_info else ""

    schema = {
        "title": "Clear Study Notes Title",
        "overview": "2-4 sentence summary of the document in simple English.",
        "sections": [
            {
                "heading": "Major Section Heading",
                "summary": "Plain-English explanation of the main concept.",
                "subheadings": [
                    {
                        "subheading": "Subtopic Title",
                        "explanation": "Clear explanation preserving technical terms.",
                        "key_points": ["Important point 1", "Important point 2"],
                        "examples": ["Grounded example from the material (if present)"],
                    }
                ],
                "key_points": ["Key bullet point 1", "Key bullet point 2"],
                "important_definitions": [
                    {
                        "term": "Key Technical Term",
                        "simple_definition": "Student-friendly definition.",
                    }
                ],
                "examples": ["Concrete example supported by the text (or empty list if none)"],
            }
        ],
        "key_takeaways": [
            "High-yield takeaway 1",
            "High-yield takeaway 2",
        ],
    }

    return f"""Convert the study material below into Simplified Study Notes for a student.
{context_block}{chunk_note}
STYLE & CONTENT REQUIREMENTS:
- {guidance}
- Summarize the content in simple, approachable English.
- Organize logically with clear headings and subheadings.
- Highlight important definitions and preserve key technical terms.
- Present key facts and processes as concise bullet lists.
- Include examples ONLY when present in or directly illustrated by the source text (do not fabricate outside statistics or facts).
- Do NOT omit important topics covered in the text.
- Return valid JSON matching this exact schema:
{json.dumps(schema, indent=2)}

SOURCE MATERIAL:
\"\"\"
{text}
\"\"\"
"""


def build_notes_merge_prompt(
    partial_notes_json: str,
    analysis_context: str = "",
    detail_level: str = "Balanced",
) -> str:
    """Build a prompt to unify multi-chunk section notes without dropping content."""
    guidance = DETAIL_GUIDANCE.get(detail_level, DETAIL_GUIDANCE["Balanced"])
    context_block = (
        f"\nDOCUMENT CONTEXT SUMMARY:\n{analysis_context}\n" if analysis_context else ""
    )
    return f"""You are given partial study notes extracted from sequential sections of one document.
Merge them into a single cohesive, non-redundant Simplified Study Notes JSON object.
{context_block}
REQUIREMENTS:
- {guidance}
- Preserve all distinct topics, technical terms, definitions, examples, and subheadings from the partial notes.
- Merge duplicate headings smoothly without repeating identical bullets.
- Do NOT introduce any facts outside the partial notes.
- Return valid JSON matching the exact same schema (`title`, `overview`, `sections`, `key_takeaways`).

PARTIAL NOTES JSON:
{partial_notes_json}
"""


def build_flashcards_prompt(
    text: str,
    num_flashcards: int = 10,
    analysis_context: str = "",
    existing_questions: Iterable[str] | None = None,
) -> str:
    """Build the prompt for generating Q&A study flashcards."""
    context_block = (
        f"\nDOCUMENT CONTEXT SUMMARY:\n{analysis_context}\n" if analysis_context else ""
    )
    existing_list = [q.strip() for q in (existing_questions or []) if q and q.strip()]
    dedup_block = ""
    if existing_list:
        joined = "\n".join(f"- {q}" for q in existing_list[:40])
        dedup_block = (
            "\nALREADY GENERATED QUESTIONS (DO NOT DUPLICATE OR REPHRASE THESE):\n"
            f"{joined}\n"
        )

    schema = {
        "flashcards": [
            {
                "id": 1,
                "question": "What is Machine Learning?",
                "answer": "Machine Learning is a branch of AI that enables computers to learn patterns from data.",
                "related_topic": "Introduction to Machine Learning",
            }
        ]
    }

    return f"""Create exactly {num_flashcards} high-yield question-and-answer flashcards based strictly on the study material below.
{context_block}{dedup_block}
REQUIREMENTS:
- Each flashcard must test one clear concept, definition, mechanism, comparison, or key takeaway.
- Keep questions specific and unambiguous.
- Keep answers concise, accurate, and easy to memorize while preserving important technical terms.
- Assign a descriptive `related_topic` to every flashcard.
- Do NOT include duplicate questions or facts unsupported by the source text.
- Return valid JSON matching this exact schema:
{json.dumps(schema, indent=2)}

SOURCE MATERIAL:
\"\"\"
{text}
\"\"\"
"""


def build_mcq_prompt(
    text: str,
    num_questions: int = 8,
    analysis_context: str = "",
    existing_questions: Iterable[str] | None = None,
) -> str:
    """Build the prompt for generating single-answer multiple-choice questions."""
    context_block = (
        f"\nDOCUMENT CONTEXT SUMMARY:\n{analysis_context}\n" if analysis_context else ""
    )
    existing_list = [q.strip() for q in (existing_questions or []) if q and q.strip()]
    dedup_block = ""
    if existing_list:
        joined = "\n".join(f"- {q}" for q in existing_list[:40])
        dedup_block = (
            "\nALREADY GENERATED QUESTIONS (DO NOT DUPLICATE OR REPHRASE THESE):\n"
            f"{joined}\n"
        )

    schema = {
        "questions": [
            {
                "id": 1,
                "question": "Which statement best describes Supervised Learning?",
                "options": [
                    "Learning from labeled input-output pairs to predict outcomes",
                    "Grouping unlabeled data without predefined outputs",
                    "Training an agent solely through trial-and-error rewards",
                    "Compressing images without using any training data",
                ],
                "correct_answer": "Learning from labeled input-output pairs to predict outcomes",
                "explanation": "Supervised learning trains models using labeled datasets containing known input-output pairs.",
                "related_topic": "Types of Machine Learning",
            }
        ]
    }

    return f"""Create exactly {num_questions} single-answer multiple-choice questions (MCQs) strictly from the study material below.
{context_block}{dedup_block}
STRICT QUIZ RULES:
1. Every question must have EXACTLY 4 distinct options in `options`.
2. ONLY ONE option may be correct. The other 3 options must be plausible, domain-relevant distractors that are clearly incorrect according to the text.
3. Avoid "All of the above" or "None of the above" options.
4. `correct_answer` MUST match one of the 4 strings in `options` character-for-character (do not return only "A", "B", "C", or "D").
5. Provide a clear 1-2 sentence `explanation` grounded in the source material.
6. Avoid duplicate or trivially rephrased questions.
7. Never use information outside the source text.
8. Return valid JSON matching this exact schema:
{json.dumps(schema, indent=2)}

SOURCE MATERIAL:
\"\"\"
{text}
\"\"\"
"""


def build_json_repair_prompt(
    raw_output: str,
    expected_schema_description: str,
    validation_error: str,
) -> str:
    """Build a repair prompt when an LLM returns malformed or schema-invalid JSON."""
    return f"""Your previous output could not be validated against the required JSON schema.

VALIDATION ERROR:
{validation_error}

EXPECTED SCHEMA REQUIREMENTS:
{expected_schema_description}

Fix the JSON structure so it strictly satisfies the schema and contains ONLY valid JSON (no markdown fences, no extra text). Preserve the valid content from your previous output.

PREVIOUS OUTPUT:
\"\"\"
{raw_output}
\"\"\"
"""
