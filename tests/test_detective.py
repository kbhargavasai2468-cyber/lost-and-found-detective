"""End-to-end tests for The Lost & Found Detective API, 3-agent pipeline, and security rules."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.agents import DetectiveAgentPipeline
from app.database import Database
from app.main import MAX_IMAGE_SIZE_BYTES, app, get_agent_pipeline, get_database
from app.models import (
    IntakeAnalysis,
    MatchEvaluation,
    VerificationChallenge,
    VerificationQuestionItem,
    VerificationVerdict,
)

# Minimal valid image byte headers/payloads for JPEG, PNG, and WEBP
VALID_PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
    b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?"
    b"\x00\x05\xfe\x02\xfe\xa75\x81\x84\x00\x00\x00\x00IEND\xaeB`\x82"
)
VALID_JPEG_BYTES = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
VALID_WEBP_BYTES = b"RIFF\x1a\x00\x00\x00WEBPVP8 \x0e\x00\x00\x00\x10\x00\x00\x9d\x01*\x01\x00\x01\x00"


class FakeModelsAPI:
    """Deterministic stub mimicking google.genai.Client().models.generate_content."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self,
        *,
        model: str,
        contents: list[Any],
        config: Any,
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        assert model == "gemini-3.5-flash-lite"
        assert config.response_mime_type == "application/json"

        schema = config.response_schema
        text_prompt = "\n".join(part for part in contents if isinstance(part, str))

        if schema is IntakeAnalysis:
            if "Keys" in text_prompt or "Silver Car Key" in text_prompt:
                parsed = IntakeAnalysis(
                    category="Keys",
                    item_label="Silver Keychain with Car Fob",
                    primary_colors=["Silver", "Black"],
                    brand_or_model="Honda",
                    distinctive_features=["Single brass house key"],
                    condition="Good",
                    visual_summary="Silver metal key ring holding a black key fob.",
                    search_keywords=["key", "fob", "silver", "honda"],
                )
            else:
                parsed = IntakeAnalysis(
                    category="Bag & Luggage",
                    item_label="Navy Canvas Backpack",
                    primary_colors=["Navy", "Brass"],
                    brand_or_model="Herschel",
                    distinctive_features=["Brass buckle", "Canvas front pocket"],
                    condition="Good - light scuffing",
                    visual_summary="Navy blue canvas backpack with brass clasp hardware.",
                    search_keywords=["backpack", "navy", "canvas", "library", "herschel"],
                )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        if schema is MatchEvaluation:
            lost_section, _, found_section = text_prompt.partition("FOUND REPORT:")
            is_backpack_pair = ("backpack" in lost_section.lower()) and ("backpack" in found_section.lower())
            if is_backpack_pair:
                parsed = MatchEvaluation(
                    is_potential_match=True,
                    confidence_score=93,
                    visual_similarity_score=95,
                    location_proximity_score=92,
                    temporal_plausibility_score=90,
                    matching_signals=[
                        "Both describe a navy canvas backpack with brass hardware",
                        "Found at Central Library shortly after reported loss",
                    ],
                    conflicting_signals=[],
                    detective_reasoning=(
                        "High-confidence match: visual attributes, location, and timeline align."
                    ),
                )
            else:
                parsed = MatchEvaluation(
                    is_potential_match=False,
                    confidence_score=12,
                    visual_similarity_score=10,
                    location_proximity_score=20,
                    temporal_plausibility_score=50,
                    matching_signals=[],
                    conflicting_signals=["Different item categories (Keys vs Backpack)"],
                    detective_reasoning="No match: item categories and visuals do not correspond.",
                )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        if schema is VerificationChallenge:
            parsed = VerificationChallenge(
                questions=[
                    VerificationQuestionItem(
                        question_id="q1",
                        question="What small musician accessory is stored inside the front zipper pocket?",
                        focus_area="Interior Contents",
                    ),
                    VerificationQuestionItem(
                        question_id="q2",
                        question="What alphanumeric code or sticker is placed underneath the inner flap?",
                        focus_area="Hidden Marking",
                    ),
                ],
                instructions="Answer each question based on private item details known only to the owner.",
            )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        if schema is VerificationVerdict:
            json_start = text_prompt.find("{")
            payload = json.loads(text_prompt[json_start:])
            claimant_answers = " ".join(
                str(qa.get("claimant_answer", "")) for qa in payload.get("qa_pairs", [])
            ).lower()
            has_secret_pick = "guitar pick" in claimant_answers
            has_secret_code = "zeta-9" in claimant_answers
            if has_secret_pick and has_secret_code:
                parsed = VerificationVerdict(
                    verified=True,
                    confidence_score=96,
                    evaluation_summary="Claimant accurately identified the hidden pocket item and code.",
                    recovery_message="Ownership confirmed! You may arrange safe pickup with the finder.",
                    handoff_instructions="Meet at Central Library Security Desk and confirm your recovery code.",
                )
            else:
                parsed = VerificationVerdict(
                    verified=False,
                    confidence_score=18,
                    evaluation_summary="Submitted answers did not match the private verification records.",
                    recovery_message=None,
                    handoff_instructions=None,
                )
            return SimpleNamespace(parsed=parsed, text=parsed.model_dump_json())

        raise AssertionError(f"Unexpected schema requested: {schema}")


class FakeGenAIClient:
    """Stub google-genai client wrapping FakeModelsAPI."""

    def __init__(self) -> None:
        self._models = FakeModelsAPI()

    @property
    def models(self) -> FakeModelsAPI:
        return self._models


@pytest.fixture()
def test_context(tmp_path: Path):
    """Provide isolated SQLite DB, FakeGenAIClient, and FastAPI TestClient."""
    db_file = tmp_path / "test_detective.db"
    test_db = Database(db_path=db_file)
    fake_client = FakeGenAIClient()
    test_pipeline = DetectiveAgentPipeline(client=fake_client, model_name="gemini-3.5-flash-lite")

    app.dependency_overrides[get_database] = lambda: test_db
    app.dependency_overrides[get_agent_pipeline] = lambda: test_pipeline

    with TestClient(app) as client:
        yield client, fake_client, test_db

    app.dependency_overrides.clear()


def test_full_lost_found_match_verify_workflow(test_context) -> None:
    """Exercise full lost -> found -> match -> verify -> recovery notification workflow."""
    client, fake_client, _ = test_context

    secret_phrase_lost = "Red guitar pick in front pocket and ZETA-9 sticker"
    secret_phrase_found = "Red guitar pick in pocket, inner flap sticker ZETA-9"
    private_contact = "alice.secret@example.edu"

    # 1. Report LOST item with PNG image and private verification details
    lost_resp = client.post(
        "/api/items",
        data={
            "report_type": "lost",
            "title": "Navy Canvas Backpack",
            "description": "Lost my navy canvas backpack with brass clasp near Central Library.",
            "location": "Central Library 2nd Floor",
            "event_time": "2026-12-09T09:30:00",
            "reporter_name": "Alice",
            "contact_info": private_contact,
            "private_details": secret_phrase_lost,
        },
        files={"image": ("backpack.png", VALID_PNG_BYTES, "image/png")},
    )
    assert lost_resp.status_code == 201
    lost_data = lost_resp.json()
    lost_id = lost_data["item"]["id"]
    assert lost_data["item"]["report_type"] == "lost"
    assert lost_data["item"]["has_image"] is True
    assert lost_data["item"]["has_private_details"] is True
    assert lost_data["new_matches"] == []

    # Ensure private details & contact_info are NEVER exposed in public API responses
    dumped_lost = json.dumps(lost_data)
    assert "ZETA-9" not in dumped_lost
    assert "guitar pick" not in dumped_lost
    assert private_contact not in dumped_lost

    # Verify stored image endpoint serves valid PNG securely
    img_resp = client.get(f"/api/items/{lost_id}/image")
    assert img_resp.status_code == 200
    assert img_resp.content == VALID_PNG_BYTES
    assert img_resp.headers["content-type"] == "image/png"
    assert img_resp.headers["x-content-type-options"] == "nosniff"

    # 2. Report FOUND item with JPEG image -> triggers autonomous Detective Matcher Agent
    found_resp = client.post(
        "/api/items",
        data={
            "report_type": "found",
            "title": "Found Navy Canvas Backpack",
            "description": "Found a navy canvas backpack with brass buckle by reading tables.",
            "location": "Central Library Reading Room",
            "event_time": "2026-12-09T11:00:00",
            "reporter_name": "Bob",
            "contact_info": "bob.finder@example.edu",
            "private_details": secret_phrase_found,
        },
        files={"image": ("found_bag.jpg", VALID_JPEG_BYTES, "image/jpeg")},
    )
    assert found_resp.status_code == 201
    found_data = found_resp.json()
    found_id = found_data["item"]["id"]
    assert len(found_data["new_matches"]) == 1

    match_obj = found_data["new_matches"][0]
    match_id = match_obj["id"]
    assert match_obj["confidence_score"] == 93
    assert match_obj["lost_item"]["id"] == lost_id
    assert match_obj["found_item"]["id"] == found_id
    assert match_obj["status"] == "pending"

    # Public listings & matches must never leak private details
    public_items_json = json.dumps(client.get("/api/items").json())
    public_matches_json = json.dumps(client.get("/api/matches").json())
    assert "ZETA-9" not in public_items_json
    assert "ZETA-9" not in public_matches_json
    assert "bob.finder@example.edu" not in public_items_json

    # 3. Verification Step 1: Generate non-leaking questions from Agent C
    q_resp = client.post(f"/api/matches/{match_id}/verify/questions")
    assert q_resp.status_code == 200
    challenge = q_resp.json()
    session_id = challenge["session_id"]
    assert len(challenge["questions"]) == 2
    assert "ZETA-9" not in json.dumps(challenge)
    assert "guitar pick" not in json.dumps(challenge).lower()

    # 4. Verification Step 2 (Failure): Wrong answers must fail without leaking secrets
    fail_resp = client.post(
        f"/api/matches/{match_id}/verify/submit",
        json={
            "session_id": session_id,
            "claimant_name": "Impostor",
            "claimant_contact": "fake@example.com",
            "answers": [
                {"question_id": "q1", "answer": "A blue pen"},
                {"question_id": "q2", "answer": "Sticker 1234"},
            ],
        },
    )
    assert fail_resp.status_code == 200
    fail_data = fail_resp.json()
    assert fail_data["verified"] is False
    assert fail_data["status"] == "failed"
    assert fail_data["notification"] is None
    assert "ZETA-9" not in fail_data["evaluation_summary"]

    # 5. Verification Step 2 (Success): Correct owner answers issue recovery notification
    ok_resp = client.post(
        f"/api/matches/{match_id}/verify/submit",
        json={
            "session_id": session_id,
            "claimant_name": "Alice",
            "claimant_contact": private_contact,
            "answers": [
                {"question_id": "q1", "answer": "A red guitar pick"},
                {"question_id": "q2", "answer": "ZETA-9"},
            ],
        },
    )
    assert ok_resp.status_code == 200
    ok_data = ok_resp.json()
    assert ok_data["verified"] is True
    assert ok_data["status"] == "verified"
    assert ok_data["notification"] is not None
    assert ok_data["notification"]["recovery_code"].startswith("REC-")

    notif_id = ok_data["notification"]["id"]
    notifs = client.get("/api/notifications").json()
    assert len(notifs) == 1
    assert notifs[0]["is_read"] is False

    read_resp = client.post(f"/api/notifications/{notif_id}/read")
    assert read_resp.status_code == 200
    assert read_resp.json()["is_read"] is True

    # Items and match are now recovered/verified
    assert client.get(f"/api/items/{lost_id}").json()["status"] == "recovered"
    assert client.get(f"/api/items/{found_id}").json()["status"] == "recovered"
    assert client.get("/api/matches").json()[0]["status"] == "verified"

    # Re-verifying an already-verified match is blocked with 409
    repeat_resp = client.post(f"/api/matches/{match_id}/verify/questions")
    assert repeat_resp.status_code == 409

    # Confirm Gemini SDK pipeline saw multimodal Part bytes on image submissions
    intake_calls = [c for c in fake_client.models.calls if c["config"].response_schema is IntakeAnalysis]
    assert len(intake_calls) == 2
    assert any(hasattr(part, "inline_data") for part in intake_calls[0]["contents"])


def test_webp_upload_and_non_matching_scan(test_context) -> None:
    """Ensure WEBP images work and unrelated categories do not create false matches."""
    client, _, _ = test_context

    r1 = client.post(
        "/api/items",
        data={
            "report_type": "lost",
            "title": "Navy Canvas Backpack",
            "description": "Navy canvas backpack lost near the campus bookstore.",
            "location": "Campus Bookstore",
            "event_time": "2026-12-09T08:00",
            "reporter_name": "Sam",
        },
        files={"image": ("pack.webp", VALID_WEBP_BYTES, "image/webp")},
    )
    assert r1.status_code == 201
    assert r1.json()["item"]["has_image"] is True

    r2 = client.post(
        "/api/items",
        data={
            "report_type": "found",
            "title": "Silver Car Key Fob",
            "description": "Found a silver car key with a black fob near the gym.",
            "location": "Recreation Gym",
            "event_time": "2026-12-09T10:00",
            "reporter_name": "Taylor",
        },
    )
    assert r2.status_code == 201
    assert r2.json()["new_matches"] == []

    scan_resp = client.post("/api/matches/scan")
    assert scan_resp.status_code == 200
    assert scan_resp.json()["matches_found"] == 0


def test_pydantic_input_validation(test_context) -> None:
    """Verify Pydantic rejects invalid report fields and verification payloads."""
    client, _, _ = test_context

    # Invalid report_type
    bad_type = client.post(
        "/api/items",
        data={
            "report_type": "stolen",
            "title": "Valid Title",
            "description": "Valid detailed description for testing.",
            "location": "Library",
            "event_time": "2026-12-09T10:00",
            "reporter_name": "Alice",
        },
    )
    assert bad_type.status_code == 422

    # Whitespace-only title
    blank_title = client.post(
        "/api/items",
        data={
            "report_type": "lost",
            "title": "   ",
            "description": "Valid detailed description for testing.",
            "location": "Library",
            "event_time": "2026-12-09T10:00",
            "reporter_name": "Alice",
        },
    )
    assert blank_title.status_code == 422

    # Short description (< 10 chars)
    short_desc = client.post(
        "/api/items",
        data={
            "report_type": "lost",
            "title": "Blue Wallet",
            "description": "Too short",
            "location": "Library",
            "event_time": "2026-12-09T10:00",
            "reporter_name": "Alice",
        },
    )
    assert short_desc.status_code == 422

    # Invalid timestamp
    bad_time = client.post(
        "/api/items",
        data={
            "report_type": "lost",
            "title": "Blue Wallet",
            "description": "Lost blue leather wallet near exit.",
            "location": "Library",
            "event_time": "yesterday afternoon",
            "reporter_name": "Alice",
        },
    )
    assert bad_time.status_code == 422

    # Invalid verification submission payload (empty answers list)
    bad_verify = client.post(
        "/api/matches/1/verify/submit",
        json={
            "session_id": 1,
            "claimant_name": "Alice",
            "claimant_contact": "alice@example.edu",
            "answers": [],
        },
    )
    assert bad_verify.status_code == 422


def test_image_upload_security_validation(test_context) -> None:
    """Verify strict JPEG/PNG/WEBP magic-byte and < 4 MB enforcement."""
    client, _, _ = test_context

    base_data = {
        "report_type": "lost",
        "title": "Camera Lens",
        "description": "Black camera lens lost near auditorium seating.",
        "location": "Main Auditorium",
        "event_time": "2026-12-09T10:00",
        "reporter_name": "Jordan",
    }

    # Disallowed extension / MIME (SVG XSS attempt)
    svg_resp = client.post(
        "/api/items",
        data=base_data,
        files={"image": ("xss.svg", b"<svg onload=alert(1)></svg>", "image/svg+xml")},
    )
    assert svg_resp.status_code == 400

    # Spoofed image/png header with script content
    spoof_resp = client.post(
        "/api/items",
        data=base_data,
        files={"image": ("fake.png", b"<script>alert(1)</script>", "image/png")},
    )
    assert spoof_resp.status_code == 400

    # Declared MIME mismatch (image/png header with JPEG bytes)
    mismatch_resp = client.post(
        "/api/items",
        data=base_data,
        files={"image": ("wrong.png", VALID_JPEG_BYTES, "image/png")},
    )
    assert mismatch_resp.status_code == 400

    # Empty named upload
    empty_resp = client.post(
        "/api/items",
        data=base_data,
        files={"image": ("empty.png", b"", "image/png")},
    )
    assert empty_resp.status_code == 400

    # Oversized >= 4 MB upload rejected with 413
    oversized_bytes = VALID_PNG_BYTES + (b"\x00" * (MAX_IMAGE_SIZE_BYTES - len(VALID_PNG_BYTES)))
    assert len(oversized_bytes) == MAX_IMAGE_SIZE_BYTES
    large_resp = client.post(
        "/api/items",
        data=base_data,
        files={"image": ("huge.png", oversized_bytes, "image/png")},
    )
    assert large_resp.status_code == 413


def test_missing_api_key_reports_unconfigured(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify clear 503 error and health status when GEMINI_API_KEY is absent."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    test_db = Database(db_path=tmp_path / "nokey.db")
    unconfigured_pipeline = DetectiveAgentPipeline(client=None, model_name="gemini-3.5-flash-lite")

    app.dependency_overrides[get_database] = lambda: test_db
    app.dependency_overrides[get_agent_pipeline] = lambda: unconfigured_pipeline
    try:
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            assert health.json()["gemini_configured"] is False

            resp = client.post(
                "/api/items",
                data={
                    "report_type": "lost",
                    "title": "Red Umbrella",
                    "description": "Compact red umbrella left by cafe entrance.",
                    "location": "Student Cafe",
                    "event_time": "2026-12-09T12:00",
                    "reporter_name": "Casey",
                },
            )
            assert resp.status_code == 503
    finally:
        app.dependency_overrides.clear()


def test_frontend_serving_and_404_routes(test_context) -> None:
    """Verify semantic HTML/JS endpoints, absence of innerHTML XSS sinks, and clean 404 responses."""
    client, _, _ = test_context

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "<main" in html_resp.text
    assert 'aria-live="polite"' in html_resp.text
    assert 'aria-live="assertive"' in html_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "textContent" in js_resp.text
    assert "innerHTML" not in js_resp.text
    assert "insertAdjacentHTML" not in js_resp.text

    assert client.get("/api/items/9999").status_code == 404
    assert client.get("/api/items/9999/image").status_code == 404
    assert client.post("/api/matches/9999/verify/questions").status_code == 404
    assert client.post("/api/notifications/9999/read").status_code == 404


def test_vercel_config_and_db_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vercel.json routing and Vercel /tmp DB_PATH resolution."""
    import importlib.util
    import sys

    vercel_cfg = json.loads((Path(__file__).resolve().parent.parent / "vercel.json").read_text(encoding="utf-8"))
    assert vercel_cfg["version"] == 2
    assert any(
        b.get("src") == "app/main.py" and b.get("use") == "@vercel/python"
        for b in vercel_cfg.get("builds", [])
    )
    assert any(
        r.get("src") == "/(.*)" and r.get("dest") == "app/main.py"
        for r in vercel_cfg.get("routes", [])
    )

    monkeypatch.setenv("VERCEL", "1")
    db_file = Path(__file__).resolve().parent.parent / "app" / "database.py"
    spec = importlib.util.spec_from_file_location("_test_vercel_database", db_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_vercel_database"] = mod
    try:
        spec.loader.exec_module(mod)
        assert mod.DB_PATH == Path("/tmp/detective.db")
    finally:
        sys.modules.pop("_test_vercel_database", None)


