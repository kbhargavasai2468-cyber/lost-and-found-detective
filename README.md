# The Lost & Found Detective

An AI-powered Lost & Found platform built with **FastAPI**, **SQLite**, **Semantic HTML5 + Tailwind CDN + Vanilla JS**, and the official **`google-genai` SDK (`gemini-3.5-flash-lite`)** using structured JSON outputs.

## Architecture: 3-Agent Gemini Pipeline

1. **Agent A — Intake & Vision Agent** (`app/agents.py`):
   Analyzes item descriptions and optional photos (`types.Part.from_bytes`) into structured `IntakeAnalysis` metadata (category, label, primary colors, brand/model, distinctive features, condition, summary, and search keywords).
2. **Agent B — Detective Matcher Agent** (`app/agents.py`):
   Correlates images, descriptions, locations, and event timestamps across active `lost` and `found` reports into structured `MatchEvaluation` scores and detective reasoning.
3. **Agent C — Verification & Recovery Agent** (`app/agents.py`):
   Generates non-leaking ownership verification questions (`VerificationChallenge`) from stored private secret details, evaluates claimant answers (`VerificationVerdict`), and issues persisted recovery notifications with safe handoff instructions and recovery codes.

## Security & Accessibility Highlights

- **Environment Isolation**: `GEMINI_API_KEY` loaded from `.env` via `python-dotenv`.
- **Strict Validation**: All inputs validated with Pydantic v2 (`app/models.py`). Image uploads restricted to JPEG/PNG/WEBP strictly under 4 MB with extension, `Content-Type`, and binary magic-byte checks (`app/main.py`).
- **Secret Protection**: `private_details` and `contact_info` are stored in SQLite (`app/database.py`) and never returned in public API responses (`/api/items`, `/api/matches`, `/api/notifications`).
- **XSS Prevention**: Vanilla JS frontend (`static/app.js`) constructs DOM nodes exclusively via `document.createElement` and `textContent` (no `innerHTML`).
- **Accessibility**: Semantic landmarks (`<header>`, `<nav>`, `<main>`, `<section>`, `<article>`, `<footer>`), skip link, explicit `<label>` elements, `aria-live` polite/assertive status regions, high-contrast color palette, and keyboard-accessible `<dialog>` focus management.

## Quickstart

1. Create and activate a virtual environment, then install dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

2. Configure environment variables:
   ```bash
   cp .env.example .env
   # Edit .env and set your GEMINI_API_KEY
   ```

3. Run the application:
   ```bash
   uvicorn app.main:app --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Running Tests

```bash
pytest -v
```
