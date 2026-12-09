# AI Study Material Generator Agent

An AI-powered study assistant built with **Python**, **Streamlit**, **PyMuPDF**, **Pydantic**, and **LLM APIs** (Google Gemini, OpenAI, or OpenAI-compatible endpoints such as Groq, OpenRouter, or Ollama). Upload PDFs, TXT files, or pasted lecture notes and convert them into:

- **Content Analysis**: Subject summary, key topics, and core technical definitions.
- **Simplified Notes**: Student-friendly structured notes with headings, subheadings, highlighted definitions, bullet points, and grounded examples (downloadable as `.txt` and `.pdf`).
- **Interactive Flashcards**: Flip-card study deck with topic filtering, shuffle, and mastery tracking (downloadable as `.json` and `.csv`).
- **Multiple-Choice Quiz (MCQs)**: Single-answer 4-option questions with scoring, explanations, and duplicate prevention (downloadable as `.json` and `.txt`).

---

## Project Structure

```text
AI_Study_Material_Generator/
├── app.py                        # Streamlit web UI and workflow orchestrator
├── requirements.txt              # Python package dependencies
├── .env                          # Local API keys and model configuration (ignored by git)
├── .env.example                  # Template environment file with placeholders
├── README.md                     # Documentation, setup, usage, and troubleshooting
├── modules/
│   ├── __init__.py               # Package marker
│   ├── pdf_reader.py             # PyMuPDF PDF extraction, TXT decoding, upload saving & validation
│   ├── text_processor.py         # Text cleaning, chunking, and LLM content analysis
│   ├── llm_client.py             # Unified LLM client (Gemini / OpenAI / Compatible) & JSON repair
│   ├── notes_generator.py        # Simplified structured notes generator & Markdown/TXT formatters
│   ├── flashcard_generator.py    # Q&A flashcard generator with deduplication
│   ├── quiz_generator.py         # Single-answer MCQ generator with strict 4-option validation
│   └── exporters.py              # TXT, PyMuPDF HTML-to-PDF, JSON, CSV export & bundle saver
├── prompts/
│   ├── __init__.py               # Package marker
│   └── study_prompts.py          # Grounded prompt templates and JSON schema instructions
├── sample_docs/
│   ├── sample_machine_learning.txt  # Sample lecture notes (TXT)
│   └── sample_machine_learning.pdf  # Sample lecture notes (PDF)
├── tests/
│   └── test_study_generator.py   # Automated pytest suite
├── uploads/                      # Persisted uploaded documents
└── outputs/                      # Saved study material bundles
```

---

## Prerequisites

- **Windows 10 / 11** (or macOS / Linux)
- **Python 3.10+** installed (verified on Python 3.14.7)
- An API key for **Google Gemini** (`GEMINI_API_KEY`), **OpenAI** (`OPENAI_API_KEY`), or a compatible provider (Groq, OpenRouter, or local Ollama).

---

## Installation & Setup (Windows Command Prompt)

Open **Command Prompt (`cmd.exe`)** and run the following commands step by step:

1. **Navigate to the project folder:**
   ```bat
   cd "AI_Study_Material_Generator"
   ```

2. **Create a virtual environment (if not already created):**
   ```bat
   python -m venv .venv
   ```

3. **Activate the virtual environment:**
   ```bat
   .venv\Scripts\activate.bat
   ```

4. **Install required dependencies:**
   > Use `python -m pip` instead of `pip` directly so Windows Application Control policies do not block `pip.exe`.
   ```bat
   python -m pip install -r requirements.txt
   ```

5. **Configure your API key in `.env`:**
   - Copy `.env.example` to `.env` (already provided in the project folder):
     ```bat
     copy .env.example .env
     ```
   - Open `.env` in Notepad or your editor and replace the placeholder key:
     ```env
     LLM_PROVIDER=gemini
     GEMINI_API_KEY=your_real_gemini_api_key_here
     GEMINI_MODEL=gemini-3.5-flash
     ```
     Or for OpenAI:
     ```env
     LLM_PROVIDER=openai
     OPENAI_API_KEY=your_real_openai_api_key_here
     OPENAI_MODEL=gpt-4o-mini
     ```

---

## Running the Application Locally (Windows Command Prompt)

From inside `AI_Study_Material_Generator` with `.venv` activated:

```bat
python -m streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

### Running Automated Tests

```bat
python -m pytest tests\test_study_generator.py -v
```

---

## Workflow Overview

1. **Upload or Paste Material**: Upload a `.pdf` or `.txt` file, paste raw notes, or click **Load Sample Study Notes** in the sidebar.
2. **Extract & Clean**: `pdf_reader.py` extracts text page-by-page using PyMuPDF and validates against empty, encrypted, or image-only PDFs; `text_processor.py` fixes PDF hyphenation, removes repeated headers/page numbers, and splits long documents into chunks.
3. **Analyze Content**: Identifies subject area, difficulty level, key topics, and technical definitions.
4. **Generate Study Pack**: Produces validated JSON for Simplified Notes, Flashcards, and Single-Answer MCQs.
5. **Study & Download**: Explore interactive flashcards and take the graded MCQ quiz in the browser, or download notes (`.txt`/`.pdf`), flashcards (`.json`/`.csv`), and MCQs (`.json`/`.txt`). Every generated pack is also archived inside `outputs/`.

---

## Troubleshooting

- **Windows blocks `pip.exe` or `streamlit.exe` ("An Application Control policy has blocked this file"):**
  - Always launch tools through the Python interpreter module runner:
    - `python -m pip install -r requirements.txt`
    - `python -m streamlit run app.py`
    - `python -m pytest`
- **"No valid API key configured":**
  - Ensure `.env` exists in `AI_Study_Material_Generator\.env` and does not still contain the placeholder `your_gemini_api_key_here`.
  - Alternatively, paste an API key into the **Session API Key** box in the Streamlit sidebar.
- **"No extractable text was found in PDF":**
  - The PDF is likely scanned images without a selectable text layer. Run OCR on the PDF first, export as a text-based PDF, or copy-paste the text directly into **Paste Text Notes**.
- **Rate limit or quota errors (HTTP 429):**
  - Wait 30–60 seconds and retry, reduce the number of chunks/questions, or switch providers/models in the sidebar.
- **Port 8501 already in use:**
  ```bat
  python -m streamlit run app.py --server.port 8502
  ```
