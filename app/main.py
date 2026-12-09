"""FastAPI application entrypoint for The Lost & Found Detective."""

from __future__ import annotations

import logging
import os
import secrets
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, status
from fastapi.encoders import jsonable_encoder
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.agents import (
    MATCH_CONFIDENCE_THRESHOLD,
    AgentExecutionError,
    DetectiveAgentPipeline,
    GeminiNotConfiguredError,
    get_configured_api_key,
    get_configured_model_name,
)
from app.database import Database, InternalItemRecord
from app.models import (
    CreateItemResponse,
    HealthResponse,
    ItemStatus,
    MatchPublicResponse,
    MatchStatus,
    NotificationResponse,
    PublicItemResponse,
    ReportItemInput,
    ReportType,
    ScanMatchesResponse,
    VerificationChallengeResponse,
    VerificationResultResponse,
    VerificationSubmissionRequest,
)

load_dotenv()

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

MAX_IMAGE_SIZE_BYTES = 4 * 1024 * 1024  # Strictly under 4 MB
MAX_CANDIDATES_PER_SCAN = 12

ALLOWED_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@lru_cache(maxsize=1)
def get_database() -> Database:
    """Provide singleton SQLite Database instance configured from environment."""
    db_path = os.getenv("DATABASE_PATH", "detective.db").strip() or "detective.db"
    return Database(db_path=db_path)


@lru_cache(maxsize=1)
def get_agent_pipeline() -> DetectiveAgentPipeline:
    """Provide singleton 3-agent Gemini pipeline instance."""
    return DetectiveAgentPipeline()


def _detect_image_mime(raw_bytes: bytes) -> str | None:
    """Identify image MIME type strictly from file magic bytes."""
    if raw_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        return "image/webp"
    return None


async def _validate_and_read_image(
    image: UploadFile | None,
) -> tuple[bytes | None, str | None]:
    """Validate uploaded image type, extension, magic bytes, and < 4 MB size limit."""
    if image is None:
        return None, None

    # Read up to MAX_IMAGE_SIZE_BYTES to reject >= 4 MB uploads without buffering oversized files.
    raw_bytes = await image.read(MAX_IMAGE_SIZE_BYTES)
    if not image.filename and len(raw_bytes) == 0:
        return None, None

    if image.filename:
        ext = Path(image.filename).suffix.lower()
        if ext not in ALLOWED_IMAGE_EXTENSIONS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported image extension. Only JPEG, PNG, and WEBP images are allowed.",
            )

    declared_mime = (image.content_type or "").lower().strip()
    if declared_mime == "image/jpg":
        declared_mime = "image/jpeg"
    if declared_mime and declared_mime not in ALLOWED_IMAGE_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsupported image MIME type. Only image/jpeg, image/png, and image/webp are allowed.",
        )

    if len(raw_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )
    if len(raw_bytes) >= MAX_IMAGE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Image upload must be strictly under 4 MB.",
        )

    detected_mime = _detect_image_mime(raw_bytes)
    if detected_mime is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid image file signature. Upload a valid JPEG, PNG, or WEBP image.",
        )

    if declared_mime and declared_mime != detected_mime:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image Content-Type header does not match actual image file signature.",
        )

    return raw_bytes, detected_mime


def _correlate_pair(
    lost_item: InternalItemRecord,
    found_item: InternalItemRecord,
    db: Database,
    pipeline: DetectiveAgentPipeline,
) -> MatchPublicResponse | None:
    """Run Agent (b) on a lost/found pair and persist match if above confidence threshold."""
    evaluation = pipeline.run_detective_matcher_agent(lost_item, found_item)
    if evaluation.is_potential_match and evaluation.confidence_score >= MATCH_CONFIDENCE_THRESHOLD:
        return db.upsert_match(
            lost_item_id=lost_item.public.id,
            found_item_id=found_item.public.id,
            evaluation=evaluation,
        )
    return None


app = FastAPI(
    title="The Lost & Found Detective",
    description="AI-powered Lost & Found platform with a 3-agent Google Gemini pipeline.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    """Serve the semantic HTML5 frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Check service status and Gemini configuration readiness."""
    api_key = get_configured_api_key()
    configured = bool(api_key and api_key != "your_gemini_api_key_here")
    return HealthResponse(
        status="ok",
        gemini_configured=configured,
        model=get_configured_model_name(),
    )


@app.post(
    "/api/items",
    response_model=CreateItemResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_item_report(
    report_type: str = Form(...),
    title: str = Form(...),
    description: str = Form(...),
    location: str = Form(...),
    event_time: str = Form(...),
    reporter_name: str = Form(...),
    contact_info: str | None = Form(default=None),
    private_details: str = Form(default=""),
    image: UploadFile | None = File(default=None),
    db: Database = Depends(get_database),
    pipeline: DetectiveAgentPipeline = Depends(get_agent_pipeline),
) -> CreateItemResponse:
    """Submit a lost/found report, run Intake & Vision Agent, and match autonomously."""
    try:
        payload = ReportItemInput(
            report_type=report_type,  # type: ignore[arg-type]
            title=title,
            description=description,
            location=location,
            event_time=event_time,  # type: ignore[arg-type]
            reporter_name=reporter_name,
            contact_info=contact_info,
            private_details=private_details,
        )
    except ValidationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=jsonable_encoder(exc.errors()),
        ) from exc

    image_bytes, image_mime = await _validate_and_read_image(image)

    try:
        intake_analysis = pipeline.run_intake_vision_agent(
            payload=payload,
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    created_record = db.create_item(
        payload=payload,
        intake=intake_analysis,
        image_bytes=image_bytes,
        image_mime=image_mime,
    )

    candidates = db.list_active_opposite_items(payload.report_type)[:MAX_CANDIDATES_PER_SCAN]
    new_matches: list[MatchPublicResponse] = []

    for candidate in candidates:
        lost_item = created_record if payload.report_type == "lost" else candidate
        found_item = candidate if payload.report_type == "lost" else created_record
        try:
            match = _correlate_pair(lost_item, found_item, db, pipeline)
            if match is not None:
                new_matches.append(match)
        except GeminiNotConfiguredError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        except AgentExecutionError as exc:
            logger.warning(
                "Matcher agent failed for pair lost=%s found=%s: %s",
                lost_item.public.id,
                found_item.public.id,
                exc,
            )

    refreshed_item = db.get_public_item(created_record.public.id) or created_record.public
    summary_msg = (
        f"Report #{refreshed_item.id} logged. Detective found {len(new_matches)} potential match(es)."
        if new_matches
        else f"Report #{refreshed_item.id} logged and indexed. No immediate matches yet."
    )

    return CreateItemResponse(
        item=refreshed_item,
        new_matches=new_matches,
        message=summary_msg,
    )


@app.get("/api/items", response_model=list[PublicItemResponse])
def list_items(
    report_type: ReportType | None = Query(default=None),
    item_status: ItemStatus | None = Query(default=None, alias="status"),
    db: Database = Depends(get_database),
) -> list[PublicItemResponse]:
    """List public lost/found item reports (private details are never returned)."""
    return db.list_public_items(report_type=report_type, status=item_status)


@app.get("/api/items/{item_id}", response_model=PublicItemResponse)
def get_item(
    item_id: int,
    db: Database = Depends(get_database),
) -> PublicItemResponse:
    """Get public details for a single item report."""
    item = db.get_public_item(item_id)
    if item is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item report not found.")
    return item


@app.get("/api/items/{item_id}/image")
def get_item_image(
    item_id: int,
    db: Database = Depends(get_database),
) -> Response:
    """Serve stored JPEG/PNG/WEBP evidence image safely."""
    image_data = db.get_item_image(item_id)
    if image_data is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Item image not found.")
    raw_bytes, mime_type = image_data
    return Response(
        content=raw_bytes,
        media_type=mime_type,
        headers={
            "X-Content-Type-Options": "nosniff",
            "Cache-Control": "no-store",
        },
    )


@app.get("/api/matches", response_model=list[MatchPublicResponse])
def list_matches(
    match_status: MatchStatus | None = Query(default=None, alias="status"),
    db: Database = Depends(get_database),
) -> list[MatchPublicResponse]:
    """List detective correlations between lost and found items."""
    return db.list_matches(status=match_status)


@app.post("/api/matches/scan", response_model=ScanMatchesResponse)
def scan_all_matches(
    db: Database = Depends(get_database),
    pipeline: DetectiveAgentPipeline = Depends(get_agent_pipeline),
) -> ScanMatchesResponse:
    """Re-run Detective Matcher Agent across active lost and found items."""
    lost_items = db.list_active_items_by_type("lost")[:MAX_CANDIDATES_PER_SCAN]
    found_items = db.list_active_items_by_type("found")[:MAX_CANDIDATES_PER_SCAN]

    discovered: list[MatchPublicResponse] = []
    for lost_item in lost_items:
        for found_item in found_items:
            try:
                match = _correlate_pair(lost_item, found_item, db, pipeline)
                if match is not None:
                    discovered.append(match)
            except GeminiNotConfiguredError as exc:
                raise HTTPException(
                    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                    detail=str(exc),
                ) from exc
            except AgentExecutionError as exc:
                logger.warning(
                    "Scan matcher failed for lost=%s found=%s: %s",
                    lost_item.public.id,
                    found_item.public.id,
                    exc,
                )

    return ScanMatchesResponse(matches_found=len(discovered), matches=discovered)


@app.post(
    "/api/matches/{match_id}/verify/questions",
    response_model=VerificationChallengeResponse,
)
def start_verification(
    match_id: int,
    db: Database = Depends(get_database),
    pipeline: DetectiveAgentPipeline = Depends(get_agent_pipeline),
) -> VerificationChallengeResponse:
    """Invoke Verification & Recovery Agent to generate ownership questions for a match."""
    record = db.get_match_internal(match_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")

    match_public, lost_internal, found_internal = record
    if match_public.status == "verified":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ownership for this match has already been verified.",
        )

    try:
        challenge = pipeline.generate_verification_challenge(
            lost_item=lost_internal,
            found_item=found_internal,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    return db.create_verification_session(match_id=match_id, challenge=challenge)


@app.post(
    "/api/matches/{match_id}/verify/submit",
    response_model=VerificationResultResponse,
)
def submit_verification_answers(
    match_id: int,
    submission: VerificationSubmissionRequest,
    db: Database = Depends(get_database),
    pipeline: DetectiveAgentPipeline = Depends(get_agent_pipeline),
) -> VerificationResultResponse:
    """Validate claimant answers against private details and emit recovery notifications."""
    record = db.get_match_internal(match_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Match not found.")

    match_public, lost_internal, found_internal = record
    if match_public.status == "verified":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Ownership for this match has already been verified.",
        )

    session = (
        db.get_verification_session(submission.session_id, match_id)
        if submission.session_id is not None
        else db.get_latest_verification_session_for_match(match_id)
    )
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="No active verification question session found for this match.",
        )
    if session.status == "verified":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="This verification session is already verified.",
        )

    try:
        verdict = pipeline.validate_verification_answers(
            lost_item=lost_internal,
            found_item=found_internal,
            questions=session.questions,
            claimant_name=submission.claimant_name,
            answers=submission.answers,
        )
    except GeminiNotConfiguredError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except AgentExecutionError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    recovery_code = f"REC-{secrets.token_hex(3).upper()}" if verdict.verified else None
    ver_status, notification = db.record_verification_outcome(
        session_id=session.id,
        match_id=match_id,
        lost_item_id=lost_internal.public.id,
        found_item_id=found_internal.public.id,
        claimant_name=submission.claimant_name,
        claimant_contact=submission.claimant_contact,
        answers_payload=[a.model_dump() for a in submission.answers],
        verified=verdict.verified,
        confidence_score=verdict.confidence_score,
        evaluation_summary=verdict.evaluation_summary,
        finder_name=found_internal.public.reporter_name,
        recovery_message=verdict.recovery_message,
        handoff_instructions=verdict.handoff_instructions,
        recovery_code=recovery_code,
    )

    return VerificationResultResponse(
        session_id=session.id,
        match_id=match_id,
        verified=verdict.verified,
        confidence_score=verdict.confidence_score,
        evaluation_summary=verdict.evaluation_summary,
        status=ver_status,
        notification=notification,
    )


@app.get("/api/notifications", response_model=list[NotificationResponse])
def list_notifications(
    db: Database = Depends(get_database),
) -> list[NotificationResponse]:
    """List recovery notifications issued after verified ownership matches."""
    return db.list_notifications()


@app.post("/api/notifications/{notification_id}/read", response_model=NotificationResponse)
def mark_notification_read(
    notification_id: int,
    db: Database = Depends(get_database),
) -> NotificationResponse:
    """Mark a recovery notification as read."""
    updated = db.mark_notification_read(notification_id)
    if updated is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Notification not found.",
        )
    return updated
