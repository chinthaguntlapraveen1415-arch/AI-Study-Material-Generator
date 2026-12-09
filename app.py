"""Streamlit web application for the AI Study Material Generator Agent."""

from __future__ import annotations

import html
import random
from pathlib import Path
from typing import Any

import streamlit as st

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
    DEFAULT_MODELS,
    LLMAPIError,
    LLMClient,
    LLMConfig,
    LLMConfigurationError,
    LLMResponseValidationError,
    is_api_key_configured,
    load_llm_config_from_env,
)
from modules.notes_generator import SimplifiedNotes, format_section_heading, generate_simplified_notes
from modules.pdf_reader import (
    DocumentExtractionError,
    ExtractedDocument,
    read_uploaded_document,
)
from modules.quiz_generator import QuizSet, generate_mcqs
from modules.text_processor import (
    ContentAnalysis,
    InsufficientTextError,
    ProcessedText,
    analyze_content,
    clean_text,
)

BASE_DIR = Path(__file__).resolve().parent
ENV_PATH = BASE_DIR / ".env"
UPLOADS_DIR = BASE_DIR / "uploads"
OUTPUTS_DIR = BASE_DIR / "outputs"
SAMPLE_DOC_PATH = BASE_DIR / "sample_docs" / "sample_machine_learning.txt"


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .hero-banner {
            background: linear-gradient(135deg, #1d4ed8 0%, #0f766e 100%);
            padding: 1.4rem 1.8rem;
            border-radius: 14px;
            color: #ffffff;
            margin-bottom: 1.25rem;
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.9rem;
            color: #ffffff;
        }
        .hero-banner p {
            margin: 0;
            font-size: 1rem;
            color: #e2e8f0;
        }
        .workflow-strip {
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 0.65rem 1rem;
            font-size: 0.9rem;
            color: #334155;
            margin-bottom: 1rem;
        }
        .flashcard-box {
            border-radius: 14px;
            padding: 1.75rem 1.5rem;
            min-height: 200px;
            display: flex;
            flex-direction: column;
            justify-content: center;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
            margin: 0.75rem 0 1rem 0;
        }
        .flashcard-front {
            background: linear-gradient(180deg, #ffffff 0%, #f8fafc 100%);
            border: 2px solid #bfdbfe;
            color: #0f172a;
        }
        .flashcard-back {
            background: linear-gradient(180deg, #f0fdf4 0%, #dcfce7 100%);
            border: 2px solid #86efac;
            color: #064e3b;
        }
        .topic-pill {
            display: inline-block;
            background: #dbeafe;
            color: #1e40af;
            font-weight: 600;
            font-size: 0.78rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
            width: fit-content;
        }
        .card-side-label {
            font-size: 0.76rem;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            font-weight: 700;
            opacity: 0.75;
            margin-bottom: 0.4rem;
        }
        .card-main-text {
            font-size: 1.2rem;
            line-height: 1.5;
            font-weight: 600;
        }
        .def-card {
            background: #f8fafc;
            border-left: 4px solid #2563eb;
            padding: 0.7rem 0.95rem;
            border-radius: 0 8px 8px 0;
            margin-bottom: 0.5rem;
            color: #0f172a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "input_mode": "Upload PDF or TXT",
        "pasted_text_input": "",
        "extracted_doc": None,
        "processed_text": None,
        "content_analysis": None,
        "simplified_notes": None,
        "flashcard_set": None,
        "quiz_set": None,
        "saved_output_dir": None,
        "source_label": "",
        "flashcard_order": [],
        "flashcard_index": 0,
        "flashcard_flipped": False,
        "mastered_card_ids": set(),
        "quiz_submitted": False,
        "quiz_run_id": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _load_sample_into_editor() -> None:
    if SAMPLE_DOC_PATH.exists():
        st.session_state["input_mode"] = "Paste Text Notes"
        st.session_state["pasted_text_input"] = SAMPLE_DOC_PATH.read_text(encoding="utf-8")


def _clear_workspace() -> None:
    st.session_state["pasted_text_input"] = ""
    for key in (
        "extracted_doc",
        "processed_text",
        "content_analysis",
        "simplified_notes",
        "flashcard_set",
        "quiz_set",
        "saved_output_dir",
        "source_label",
    ):
        st.session_state[key] = None if key != "source_label" else ""
    st.session_state["flashcard_order"] = []
    st.session_state["flashcard_index"] = 0
    st.session_state["flashcard_flipped"] = False
    st.session_state["mastered_card_ids"] = set()
    st.session_state["quiz_submitted"] = False
    st.session_state["quiz_run_id"] += 1


def _reset_flashcard_view(cards: list[Flashcard]) -> None:
    st.session_state["flashcard_order"] = [c.id for c in cards]
    st.session_state["flashcard_index"] = 0
    st.session_state["flashcard_flipped"] = False
    st.session_state["mastered_card_ids"] = set()


def _render_sidebar() -> tuple[LLMConfig, dict[str, Any]]:
    env_config = load_llm_config_from_env(ENV_PATH)

    with st.sidebar:
        st.header("⚙️ AI & Study Settings")

        provider_options = ["gemini", "openai", "openai_compatible"]
        default_idx = (
            provider_options.index(env_config.provider)
            if env_config.provider in provider_options
            else 0
        )
        provider = st.selectbox(
            "LLM Provider",
            options=provider_options,
            index=default_idx,
            format_func=lambda p: {
                "gemini": "Google Gemini",
                "openai": "OpenAI",
                "openai_compatible": "OpenAI-Compatible (Groq / Ollama / OpenRouter)",
            }[p],
        )

        # Resolve provider-specific env defaults dynamically when user switches selector
        provider_env = load_llm_config_from_env(ENV_PATH, provider_override=provider)
        env_key_ready = is_api_key_configured(provider_env)

        if env_key_ready:
            st.success("API key loaded from `.env`", icon="🔑")
        else:
            key_name = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
            st.info(
                f"Add `{key_name}` in `.env` or paste a key below for this session."
            )

        session_api_key = st.text_input(
            "Session API Key (optional override)",
            value="",
            type="password",
            help="Leave blank to use the key configured in your .env file.",
        )

        model_name = st.text_input(
            "Model Name",
            value=provider_env.model or DEFAULT_MODELS[provider],
            help="Recommended: gemini-3.5-flash for Gemini, gpt-4o-mini for OpenAI.",
        )

        base_url = ""
        if provider == "openai_compatible":
            base_url = st.text_input(
                "Base URL",
                value=provider_env.base_url or "https://api.groq.com/openai/v1",
                help="Examples: https://api.groq.com/openai/v1 or http://localhost:11434/v1",
            )

        effective_config = load_llm_config_from_env(
            env_path=ENV_PATH,
            provider_override=provider,
            api_key_override=session_api_key.strip() or None,
            model_override=model_name.strip() or None,
            base_url_override=base_url.strip() or None,
        )

        st.divider()
        st.subheader("🎛️ Output Preferences")
        detail_level = st.select_slider(
            "Notes Detail Level",
            options=["Concise", "Balanced", "Detailed"],
            value="Balanced",
        )
        num_flashcards = st.slider(
            "Number of Flashcards",
            min_value=4,
            max_value=20,
            value=8,
        )
        num_mcqs = st.slider(
            "Number of MCQs",
            min_value=3,
            max_value=15,
            value=6,
        )
        shuffle_mcqs = st.checkbox("Shuffle MCQ answer order", value=True)

        st.divider()
        st.subheader("🧪 Try a Sample Document")
        st.caption(
            "Load built-in Machine Learning lecture notes to test extraction, "
            "notes, flashcards, and quiz generation right away."
        )
        st.button(
            "Load Sample Study Notes",
            on_click=_load_sample_into_editor,
            use_container_width=True,
        )

    options = {
        "detail_level": detail_level,
        "num_flashcards": num_flashcards,
        "num_mcqs": num_mcqs,
        "shuffle_mcqs": shuffle_mcqs,
    }
    return effective_config, options


def _run_generation_pipeline(
    input_mode: str,
    uploaded_file: Any,
    pasted_text: str,
    llm_config: LLMConfig,
    options: dict[str, Any],
) -> None:
    """Execute the full workflow from extraction through export saving."""
    with st.status("Running AI Study Material Generator...", expanded=True) as status:
        # 1. Extract Text
        st.write("1️⃣ Extracting document text...")
        extracted_doc: ExtractedDocument | None = None
        if input_mode == "Upload PDF or TXT":
            if uploaded_file is None:
                status.update(label="No file uploaded", state="error")
                st.error("Please upload a `.pdf` or `.txt` file before generating.")
                return
            extracted_doc = read_uploaded_document(uploaded_file, upload_dir=UPLOADS_DIR)
            raw_text = extracted_doc.raw_text
            source_label = extracted_doc.filename
        else:
            if not pasted_text or not pasted_text.strip():
                status.update(label="No study text provided", state="error")
                st.error("Please paste your study notes (or click 'Load Sample Study Notes').")
                return
            raw_text = pasted_text
            source_label = "pasted_study_notes.txt"

        # 2. Clean and Organize Text
        st.write("2️⃣ Cleaning and chunking extracted content...")
        processed: ProcessedText = clean_text(raw_text)

        # Initialize LLM Client (validates API key early before spending steps)
        llm_client = LLMClient(llm_config)

        # 3. Analyze Content
        st.write("3️⃣ Identifying key topics, concepts, and definitions...")
        analysis: ContentAnalysis = analyze_content(processed, llm_client)

        # 4. Generate Simplified Notes
        st.write("4️⃣ Generating simplified study notes...")
        notes: SimplifiedNotes = generate_simplified_notes(
            processed=processed,
            llm_client=llm_client,
            analysis=analysis,
            detail_level=options["detail_level"],
        )

        # 5. Generate Flashcards
        st.write("5️⃣ Generating Q&A flashcards...")
        flashcards: FlashcardSet = generate_flashcards(
            processed=processed,
            llm_client=llm_client,
            analysis=analysis,
            num_flashcards=options["num_flashcards"],
        )

        # 6. Generate MCQs
        st.write("6️⃣ Generating multiple-choice quiz questions...")
        quiz: QuizSet = generate_mcqs(
            processed=processed,
            llm_client=llm_client,
            analysis=analysis,
            num_questions=options["num_mcqs"],
            shuffle_options=options["shuffle_mcqs"],
        )

        # 7. Save validated outputs locally
        st.write("7️⃣ Saving validated study pack to `outputs/`...")
        saved_dir = save_outputs_bundle(
            output_root=OUTPUTS_DIR,
            source_name=source_label,
            notes=notes,
            flashcards=flashcards,
            quiz=quiz,
            analysis=analysis,
        )

        st.session_state["extracted_doc"] = extracted_doc
        st.session_state["processed_text"] = processed
        st.session_state["content_analysis"] = analysis
        st.session_state["simplified_notes"] = notes
        st.session_state["flashcard_set"] = flashcards
        st.session_state["quiz_set"] = quiz
        st.session_state["saved_output_dir"] = str(saved_dir)
        st.session_state["source_label"] = source_label
        _reset_flashcard_view(flashcards.flashcards)
        st.session_state["quiz_submitted"] = False
        st.session_state["quiz_run_id"] += 1

        status.update(label="Study materials generated successfully!", state="complete")


def _render_analysis_tab(analysis: ContentAnalysis, processed: ProcessedText) -> None:
    st.subheader(analysis.document_title)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Subject Area", analysis.subject_area)
    col2.metric("Level", analysis.difficulty_level)
    col3.metric("Source Words", f"{processed.word_count:,}")
    col4.metric("Chunks Analyzed", str(len(processed.chunks)))

    st.markdown("### Document Overview")
    st.info(analysis.summary_overview)

    if analysis.key_topics:
        st.markdown("### Key Topics Identified")
        topic_cols = st.columns(min(3, len(analysis.key_topics)))
        for idx, topic in enumerate(analysis.key_topics):
            topic_cols[idx % len(topic_cols)].markdown(f"- **{topic}**")

    if analysis.important_terms:
        st.markdown("### Core Terms & Definitions")
        for term_item in analysis.important_terms:
            safe_term = html.escape(term_item.term)
            safe_def = html.escape(term_item.definition)
            st.markdown(
                f'<div class="def-card"><strong>{safe_term}:</strong> {safe_def}</div>',
                unsafe_allow_html=True,
            )


def _render_notes_tab(notes: SimplifiedNotes, source_stem: str) -> None:
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        st.download_button(
            "⬇️ Download Notes (.txt)",
            data=export_notes_txt(notes),
            file_name=f"{source_stem}_notes.txt",
            mime="text/plain",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "⬇️ Download Notes (.pdf)",
            data=export_notes_pdf(notes),
            file_name=f"{source_stem}_notes.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.markdown(f"## {notes.title}")
    st.info(f"**Overview:** {notes.overview}")

    for idx, section in enumerate(notes.sections, start=1):
        with st.expander(format_section_heading(idx, section.heading), expanded=(idx <= 3)):
            st.write(section.summary)

            if section.important_definitions:
                st.markdown("**Important Definitions**")
                for defn in section.important_definitions:
                    safe_term = html.escape(defn.term)
                    safe_desc = html.escape(defn.simple_definition)
                    st.markdown(
                        f'<div class="def-card"><strong>{safe_term}:</strong> {safe_desc}</div>',
                        unsafe_allow_html=True,
                    )

            if section.key_points:
                st.markdown("**Key Points**")
                for point in section.key_points:
                    st.markdown(f"- {point}")

            for sub in section.subheadings:
                st.markdown(f"#### {sub.subheading}")
                if sub.explanation:
                    st.write(sub.explanation)
                for point in sub.key_points:
                    st.markdown(f"- {point}")
                if sub.examples:
                    st.caption("Examples:")
                    for ex in sub.examples:
                        st.markdown(f"> {ex}")

            if section.examples:
                st.markdown("**Examples**")
                for ex in section.examples:
                    st.markdown(f"> {ex}")

    if notes.key_takeaways:
        st.markdown("### Key Takeaways")
        for item in notes.key_takeaways:
            st.success(item, icon="✅")


def _render_flashcards_tab(flashcard_set: FlashcardSet, source_stem: str) -> None:
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        st.download_button(
            "⬇️ Download Flashcards (.json)",
            data=export_flashcards_json(flashcard_set),
            file_name=f"{source_stem}_flashcards.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "⬇️ Download Flashcards (.csv)",
            data=export_flashcards_csv(flashcard_set),
            file_name=f"{source_stem}_flashcards.csv",
            mime="text/csv",
            use_container_width=True,
        )

    cards_by_id = {c.id: c for c in flashcard_set.flashcards}
    topics = sorted({c.related_topic for c in flashcard_set.flashcards})

    ctl1, ctl2 = st.columns([1.5, 1.5])
    with ctl1:
        selected_topic = st.selectbox(
            "Filter by Topic",
            options=["All Topics", *topics],
        )
    with ctl2:
        study_mode = st.radio(
            "View Mode",
            options=["Interactive Card Deck", "All Cards Table"],
            horizontal=True,
        )

    filtered_cards = [
        cards_by_id[cid]
        for cid in st.session_state["flashcard_order"]
        if cid in cards_by_id
        and (selected_topic == "All Topics" or cards_by_id[cid].related_topic == selected_topic)
    ]
    if not filtered_cards:
        filtered_cards = [
            c
            for c in flashcard_set.flashcards
            if selected_topic == "All Topics" or c.related_topic == selected_topic
        ]

    if study_mode == "All Cards Table":
        for card in filtered_cards:
            with st.expander(f"Card {card.id} [{card.related_topic}] — {card.question}"):
                st.write(f"**Answer:** {card.answer}")
        return

    total = len(filtered_cards)
    current_idx = min(st.session_state["flashcard_index"], total - 1)
    st.session_state["flashcard_index"] = current_idx
    active_card = filtered_cards[current_idx]

    mastered_ids: set[int] = st.session_state["mastered_card_ids"]
    mastered_in_filter = sum(1 for c in filtered_cards if c.id in mastered_ids)

    prog_col1, prog_col2 = st.columns([3, 1])
    with prog_col1:
        st.progress((current_idx + 1) / total, text=f"Card {current_idx + 1} of {total}")
    with prog_col2:
        st.caption(f"Mastered: **{mastered_in_filter} / {total}**")

    is_flipped = st.session_state["flashcard_flipped"]
    card_class = "flashcard-back" if is_flipped else "flashcard-front"
    side_label = "Answer" if is_flipped else "Question"
    card_text = html.escape(active_card.answer if is_flipped else active_card.question)
    topic_label = html.escape(active_card.related_topic)
    mastered_tag = " • ✅ Mastered" if active_card.id in mastered_ids else ""

    st.markdown(
        f"""
        <div class="flashcard-box {card_class}">
            <span class="topic-pill">{topic_label}{mastered_tag}</span>
            <div class="card-side-label">{side_label}</div>
            <div class="card-main-text">{card_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3, b4, b5 = st.columns(5)
    with b1:
        if st.button("⬅️ Previous", use_container_width=True):
            st.session_state["flashcard_index"] = (current_idx - 1) % total
            st.session_state["flashcard_flipped"] = False
            st.rerun()
    with b2:
        flip_label = "🔄 Show Question" if is_flipped else "🔄 Flip to Answer"
        if st.button(flip_label, type="primary", use_container_width=True):
            st.session_state["flashcard_flipped"] = not is_flipped
            st.rerun()
    with b3:
        if st.button("➡️ Next", use_container_width=True):
            st.session_state["flashcard_index"] = (current_idx + 1) % total
            st.session_state["flashcard_flipped"] = False
            st.rerun()
    with b4:
        if st.button("🔀 Shuffle", use_container_width=True):
            order = list(st.session_state["flashcard_order"])
            random.shuffle(order)
            st.session_state["flashcard_order"] = order
            st.session_state["flashcard_index"] = 0
            st.session_state["flashcard_flipped"] = False
            st.rerun()
    with b5:
        is_mastered = active_card.id in mastered_ids
        mastered_btn_label = "🔁 Unmark" if is_mastered else "✅ Mastered"
        if st.button(mastered_btn_label, use_container_width=True):
            if is_mastered:
                mastered_ids.discard(active_card.id)
            else:
                mastered_ids.add(active_card.id)
            st.rerun()


def _render_quiz_tab(quiz_set: QuizSet, source_stem: str) -> None:
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        st.download_button(
            "⬇️ Download MCQs (.json)",
            data=export_mcqs_json(quiz_set),
            file_name=f"{source_stem}_mcqs.json",
            mime="application/json",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            "⬇️ Download MCQs (.txt)",
            data=export_mcqs_txt(quiz_set),
            file_name=f"{source_stem}_mcqs.txt",
            mime="text/plain",
            use_container_width=True,
        )

    run_id = st.session_state["quiz_run_id"]
    submitted = st.session_state["quiz_submitted"]
    user_selections: dict[int, str | None] = {}

    for idx, q in enumerate(quiz_set.questions, start=1):
        st.markdown(f"#### Q{idx}. {q.question}")
        st.caption(f"Topic: {q.related_topic}")
        choice = st.radio(
            f"Select an answer for Question {idx}",
            options=q.options,
            index=None,
            key=f"quiz_{run_id}_q_{q.id}",
            label_visibility="collapsed",
            disabled=submitted,
        )
        user_selections[q.id] = choice

        if submitted:
            if choice == q.correct_answer:
                st.success(f"Correct! — {q.explanation}", icon="✅")
            elif choice is None:
                st.warning(
                    f"No answer selected. Correct answer: **{q.correct_answer}** — {q.explanation}"
                )
            else:
                st.error(
                    f"Incorrect (you chose '{choice}'). Correct answer: **{q.correct_answer}** — {q.explanation}",
                    icon="❌",
                )
        st.divider()

    act1, act2, _ = st.columns([1.2, 1.2, 2.6])
    with act1:
        if not submitted:
            if st.button("✅ Submit Quiz", type="primary", use_container_width=True):
                st.session_state["quiz_submitted"] = True
                st.rerun()
    with act2:
        if submitted:
            if st.button("🔁 Retake Quiz", type="primary", use_container_width=True):
                st.session_state["quiz_submitted"] = False
                st.session_state["quiz_run_id"] += 1
                st.rerun()

    if submitted:
        total = len(quiz_set.questions)
        correct_count = sum(
            1
            for q in quiz_set.questions
            if user_selections.get(q.id) == q.correct_answer
        )
        pct = round((correct_count / total) * 100) if total else 0
        st.toast(f"Quiz Score: {correct_count}/{total} ({pct}%)")
        st.metric("Final Quiz Score", f"{correct_count} / {total} ({pct}%)")


def main() -> None:
    st.set_page_config(
        page_title="AI Study Material Generator",
        page_icon="📚",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    llm_config, options = _render_sidebar()

    st.markdown(
        """
        <div class="hero-banner">
            <h1>📚 AI Study Material Generator Agent</h1>
            <p>
                Transform PDFs, text files, and lecture notes into simplified study notes,
                interactive flashcards, and grounded multiple-choice quizzes.
            </p>
        </div>
        <div class="workflow-strip">
            <strong>Workflow:</strong> Upload or Paste → Extract &amp; Clean → Analyze Content →
            Generate Notes, Flashcards &amp; MCQs → Practice &amp; Download
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("1. Provide Your Learning Material")
    input_mode = st.radio(
        "Choose Input Method",
        options=["Upload PDF or TXT", "Paste Text Notes"],
        horizontal=True,
        key="input_mode",
    )

    uploaded_file = None
    if input_mode == "Upload PDF or TXT":
        uploaded_file = st.file_uploader(
            "Upload a PDF or TXT study document",
            type=["pdf", "txt"],
            help="Text-based PDFs and UTF-8/standard TXT files are supported.",
        )
    else:
        st.text_area(
            "Paste your study notes, lecture transcript, or textbook excerpt",
            height=220,
            key="pasted_text_input",
            placeholder="Paste at least a few sentences or paragraphs of study material here...",
        )

    btn_col1, btn_col2, _ = st.columns([1.6, 1.2, 3.2])
    with btn_col1:
        generate_clicked = st.button(
            "✨ Generate Study Material",
            type="primary",
            use_container_width=True,
        )
    with btn_col2:
        st.button(
            "🗑️ Clear Results",
            on_click=_clear_workspace,
            use_container_width=True,
        )

    if generate_clicked:
        try:
            _run_generation_pipeline(
                input_mode=input_mode,
                uploaded_file=uploaded_file,
                pasted_text=st.session_state["pasted_text_input"],
                llm_config=llm_config,
                options=options,
            )
        except (
            DocumentExtractionError,
            InsufficientTextError,
            LLMConfigurationError,
            LLMAPIError,
            LLMResponseValidationError,
            ValueError,
        ) as exc:
            st.error(str(exc))

    # Display persisted study materials
    notes: SimplifiedNotes | None = st.session_state.get("simplified_notes")
    flashcards: FlashcardSet | None = st.session_state.get("flashcard_set")
    quiz: QuizSet | None = st.session_state.get("quiz_set")
    analysis: ContentAnalysis | None = st.session_state.get("content_analysis")
    processed: ProcessedText | None = st.session_state.get("processed_text")
    extracted_doc: ExtractedDocument | None = st.session_state.get("extracted_doc")

    if notes and flashcards and quiz and analysis and processed:
        st.divider()
        st.subheader("2. Generated Study Resources")

        if extracted_doc and extracted_doc.warnings:
            for warn in extracted_doc.warnings:
                st.warning(warn)

        saved_dir = st.session_state.get("saved_output_dir")
        if saved_dir:
            st.caption(f"Saved full study pack locally to: `{saved_dir}`")

        with st.expander("📄 Preview Extracted & Cleaned Source Text", expanded=False):
            meta_cols = st.columns(4)
            meta_cols[0].metric("Words", f"{processed.word_count:,}")
            meta_cols[1].metric("Characters", f"{processed.char_count:,}")
            meta_cols[2].metric(
                "Pages",
                str(extracted_doc.page_count if extracted_doc else 1),
            )
            meta_cols[3].metric("Est. Read Time", f"{processed.estimated_read_minutes} min")
            st.text_area(
                "Cleaned Text Preview",
                value=processed.cleaned_text[:6000]
                + ("\n\n...[truncated preview]..." if len(processed.cleaned_text) > 6000 else ""),
                height=200,
                disabled=True,
                label_visibility="collapsed",
            )

        source_stem = Path(st.session_state.get("source_label") or "study_material").stem

        tab1, tab2, tab3, tab4 = st.tabs(
            [
                "🧠 Content Analysis",
                "📝 Simplified Notes",
                f"🗂️ Flashcards ({len(flashcards.flashcards)})",
                f"✅ MCQ Quiz ({len(quiz.questions)})",
            ]
        )
        with tab1:
            _render_analysis_tab(analysis, processed)
        with tab2:
            _render_notes_tab(notes, source_stem)
        with tab3:
            _render_flashcards_tab(flashcards, source_stem)
        with tab4:
            _render_quiz_tab(quiz, source_stem)


if __name__ == "__main__":
    main()
