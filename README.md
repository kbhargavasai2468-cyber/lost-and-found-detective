# The Lost & Found Detective

An AI-powered Lost & Found platform built with **FastAPI**, **SQLite**, **Semantic HTML5 + Tailwind CDN + Vanilla JS**, and the official **`google-genai` SDK (`gemini-3.5-flash-lite`)** using structured JSON outputs.

## Chosen Vertical

**Campus Life | Automation | Image Intelligence | Multi-Agent Collaboration**

Lost and found desks across university campuses face high report volume, vague text descriptions, mismatched terminology, and ownership fraud risks. This application automates multimodal item intake, cross-report visual/contextual matching, and private-detail ownership verification via three collaborating Gemini agents.

## Approach and Logic

The system separates public evidence from private verification secrets and runs a deterministic 3-agent structured JSON pipeline using `gemini-3.5-flash-lite` via the official `google-genai` SDK:

1. **Agent A — Intake & Vision Agent (`app/agents.py`)**:
   Analyzes public report text alongside optional uploaded images (`types.Part.from_bytes`) into a strict `IntakeAnalysis` Pydantic schema (category, normalized item label, primary colors, brand/model, distinctive features, physical condition, visual summary, and search keywords). Private secret details are deliberately excluded from Agent A.
2. **Agent B — Detective Matcher Agent (`app/agents.py`)**:
   Evaluates pairs of opposite-type active reports (`lost` vs. `found`) across multimodal photos, descriptions, locations, and event timestamps to produce a structured `MatchEvaluation` (overall confidence score `0–100`, visual similarity, location proximity, temporal plausibility, matching signals, conflicting signals, and detective reasoning). Pairs meeting `is_potential_match=True` and `confidence_score >= 55` are persisted as candidate matches.
3. **Agent C — Verification & Recovery Agent (`app/agents.py`)**:
   - **Challenge Generation**: Reads server-only `private_details` stored on the matched items to craft 2–3 targeted, non-leaking ownership questions (`VerificationChallenge`).
   - **Validation & Recovery**: Evaluates claimant answers against the private secrets (`VerificationVerdict`). Failed attempts never disclose the hidden answer; verified claims transition the match to `verified`, mark both items `recovered`, and emit a recovery notification containing a unique `REC-XXXXXX` reference code and public handoff guidance.

## How the Solution Works

1. **Report Submission & Validation (`POST /api/items`)**:
   Users submit a `lost` or `found` report through the accessible HTML5 form (`static/index.html`) with optional evidence photo (`JPEG`, `PNG`, or `WEBP` strictly under `4 MB`) and optional hidden `private_details`. FastAPI validates all fields with Pydantic (`ReportItemInput`), verifies image extension, MIME header, and binary magic bytes, runs Agent A, and stores the report and image BLOB in SQLite (`app/database.py`).
2. **Autonomous Matching (`POST /api/items` & `POST /api/matches/scan`)**:
   Immediately upon saving a report, the backend runs Agent B against active opposite-type reports (up to `MAX_CANDIDATES_PER_SCAN = 12`) and records qualifying matches in SQLite without exposing any `private_details` or `contact_info`.
3. **Ownership Verification Q&A (`POST /api/matches/{match_id}/verify/questions` & `/verify/submit`)**:
   A claimant opens the accessible `<dialog>` verification flow, receives Agent C's private-detail challenge questions, and submits answers with contact info. When Agent C confirms ownership, the system issues a persisted recovery notification (`GET /api/notifications`) with a `REC-XXXXXX` code.
4. **XSS-Safe & Accessible UI (`static/index.html`, `static/app.js`)**:
   All dynamic DOM nodes in `static/app.js` are built with `document.createElement` and `textContent` (no `innerHTML`), paired with semantic HTML landmarks, explicit `<label for="...">` tags, `aria-live` status regions, keyboard focus management, and high-contrast Tailwind colors.

## Assumptions Made

- **Localized Campus / Venue Context**: Location proximity and temporal plausibility assume reports originate within a shared campus or local district where venue names (e.g., *"Central Library 2nd Floor"*) are comparable without GPS coordinates.
- **Serverless Ephemeral Storage on Vercel**: On Vercel (`VERCEL` environment variable set), SQLite writes to `/tmp/detective.db`, which persists only for the lifetime of a warm serverless container. Multi-instance durable persistence in production would use a managed external database.
- **Private Secret Availability**: Ownership verification works best when at least one party (finder or owner) enters hidden `private_details` (e.g., interior contents, engravings, lock-screen descriptions).
- **Candidate Scan Cap**: Autonomous matching checks up to `12` active opposite-type candidates per new report to keep serverless request latency bounded.
- **Offline Test Stubs**: Automated tests in `tests/test_detective.py` stub the `google-genai` client (`FakeGenAIClient`) to verify pipeline contracts, Pydantic validation, upload security, and SQLite state transitions deterministically without external network calls.

## Security & Accessibility Highlights

- **Environment Isolation**: `GEMINI_API_KEY` loaded from `.env` via `python-dotenv`; `.env`, `.venv/`, `__pycache__/`, and `*.db` excluded via `.gitignore`.
- **Strict Validation**: Pydantic v2 input schemas (`app/models.py`) and magic-byte + `< 4 MB` image upload enforcement (`app/main.py`).
- **Secret Protection**: `private_details` and `contact_info` are stored server-side in SQLite and omitted from public API response models (`/api/items`, `/api/matches`, `/api/notifications`).
- **XSS & Accessibility**: Zero `innerHTML` in `static/app.js`, `<html lang="en">`, semantic landmarks, explicit `for` attributes on all `<label>` elements, `aria-live` announcements, and high-contrast styling.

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

3. Run locally:
   ```bash
   uvicorn app.main:app --reload
   ```
   Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in your browser.

## Vercel Deployment

`vercel.json` routes `/(.*)` to `app/main.py` via `@vercel/python`. Set `GEMINI_API_KEY` in Vercel Project Environment Variables before deploying.

## Running Tests

```bash
pytest -v
```
