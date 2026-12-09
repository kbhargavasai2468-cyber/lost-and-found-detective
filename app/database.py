"""Lightweight SQLite persistence layer for Lost & Found Detective."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from app.models import (
    IntakeAnalysis,
    ItemStatus,
    MatchEvaluation,
    MatchPublicResponse,
    MatchStatus,
    NotificationResponse,
    PublicItemResponse,
    ReportItemInput,
    ReportType,
    VerificationChallenge,
    VerificationChallengeResponse,
    VerificationQuestionItem,
    VerificationStatus,
)

DB_PATH = Path("/tmp/detective.db") if os.getenv("VERCEL") else Path("detective.db")


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class InternalItemRecord:
    """Server-only record containing private verification details and raw image bytes."""

    public: PublicItemResponse
    private_details: str
    contact_info: str | None
    image_bytes: bytes | None
    image_mime: str | None


@dataclass(slots=True)
class InternalVerificationSession:
    """Server-only verification session record."""

    id: int
    match_id: int
    questions: list[VerificationQuestionItem]
    instructions: str
    status: VerificationStatus
    created_at: str


class Database:
    """Thread-safe SQLite repository with strict public/private field separation."""

    def __init__(self, db_path: str | Path = DB_PATH) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_schema(self) -> None:
        """Create database tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    report_type TEXT NOT NULL CHECK (report_type IN ('lost', 'found')),
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    location TEXT NOT NULL,
                    event_time TEXT NOT NULL,
                    reporter_name TEXT NOT NULL,
                    contact_info TEXT,
                    private_details TEXT NOT NULL DEFAULT '',
                    image_bytes BLOB,
                    image_mime TEXT,
                    intake_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'matched', 'recovered')),
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    lost_item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                    found_item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                    confidence_score INTEGER NOT NULL,
                    visual_similarity_score INTEGER NOT NULL,
                    location_proximity_score INTEGER NOT NULL,
                    temporal_plausibility_score INTEGER NOT NULL,
                    matching_signals_json TEXT NOT NULL,
                    conflicting_signals_json TEXT NOT NULL,
                    detective_reasoning TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'verifying', 'verified', 'rejected')),
                    created_at TEXT NOT NULL,
                    UNIQUE(lost_item_id, found_item_id)
                );

                CREATE TABLE IF NOT EXISTS verification_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
                    questions_json TEXT NOT NULL,
                    instructions TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'verified', 'failed')),
                    claimant_name TEXT,
                    claimant_contact TEXT,
                    answers_json TEXT,
                    confidence_score INTEGER,
                    evaluation_summary TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notifications (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    match_id INTEGER NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
                    lost_item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                    found_item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    handoff_instructions TEXT NOT NULL,
                    recovery_code TEXT NOT NULL,
                    claimant_name TEXT NOT NULL,
                    finder_name TEXT NOT NULL,
                    is_read INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def _row_to_public_item(row: sqlite3.Row) -> PublicItemResponse:
        item_id = int(row["id"])
        has_image = row["image_bytes"] is not None
        intake = IntakeAnalysis.model_validate_json(row["intake_json"])
        return PublicItemResponse(
            id=item_id,
            report_type=row["report_type"],
            title=row["title"],
            description=row["description"],
            location=row["location"],
            event_time=row["event_time"],
            reporter_name=row["reporter_name"],
            status=row["status"],
            has_image=has_image,
            image_url=f"/api/items/{item_id}/image" if has_image else None,
            has_private_details=bool(row["private_details"].strip()),
            intake_analysis=intake,
            created_at=row["created_at"],
        )

    def _row_to_internal_item(self, row: sqlite3.Row) -> InternalItemRecord:
        return InternalItemRecord(
            public=self._row_to_public_item(row),
            private_details=row["private_details"],
            contact_info=row["contact_info"],
            image_bytes=bytes(row["image_bytes"]) if row["image_bytes"] is not None else None,
            image_mime=row["image_mime"],
        )

    def _row_to_match_public(self, conn: sqlite3.Connection, row: sqlite3.Row) -> MatchPublicResponse:
        lost_row = conn.execute("SELECT * FROM items WHERE id = ?", (row["lost_item_id"],)).fetchone()
        found_row = conn.execute("SELECT * FROM items WHERE id = ?", (row["found_item_id"],)).fetchone()
        if lost_row is None or found_row is None:
            raise ValueError("Match references a missing item.")
        return MatchPublicResponse(
            id=int(row["id"]),
            lost_item=self._row_to_public_item(lost_row),
            found_item=self._row_to_public_item(found_row),
            confidence_score=int(row["confidence_score"]),
            visual_similarity_score=int(row["visual_similarity_score"]),
            location_proximity_score=int(row["location_proximity_score"]),
            temporal_plausibility_score=int(row["temporal_plausibility_score"]),
            matching_signals=json.loads(row["matching_signals_json"]),
            conflicting_signals=json.loads(row["conflicting_signals_json"]),
            detective_reasoning=row["detective_reasoning"],
            status=row["status"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_notification(row: sqlite3.Row) -> NotificationResponse:
        return NotificationResponse(
            id=int(row["id"]),
            match_id=int(row["match_id"]),
            lost_item_id=int(row["lost_item_id"]),
            found_item_id=int(row["found_item_id"]),
            title=row["title"],
            message=row["message"],
            handoff_instructions=row["handoff_instructions"],
            recovery_code=row["recovery_code"],
            claimant_name=row["claimant_name"],
            finder_name=row["finder_name"],
            is_read=bool(row["is_read"]),
            created_at=row["created_at"],
        )

    def create_item(
        self,
        payload: ReportItemInput,
        intake: IntakeAnalysis,
        image_bytes: bytes | None,
        image_mime: str | None,
    ) -> InternalItemRecord:
        """Persist a validated lost or found item report."""
        now = utc_now_iso()
        event_time_iso = payload.event_time.isoformat()
        intake_json = intake.model_dump_json()

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO items (
                    report_type, title, description, location, event_time,
                    reporter_name, contact_info, private_details,
                    image_bytes, image_mime, intake_json, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)
                """,
                (
                    payload.report_type,
                    payload.title,
                    payload.description,
                    payload.location,
                    event_time_iso,
                    payload.reporter_name,
                    payload.contact_info,
                    payload.private_details,
                    sqlite3.Binary(image_bytes) if image_bytes is not None else None,
                    image_mime,
                    intake_json,
                    now,
                ),
            )
            item_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            assert row is not None
            return self._row_to_internal_item(row)

    def list_public_items(
        self,
        report_type: ReportType | None = None,
        status: ItemStatus | None = None,
    ) -> list[PublicItemResponse]:
        """List public lost/found item reports ordered newest-first."""
        query = "SELECT * FROM items WHERE 1=1"
        params: list[str] = []
        if report_type is not None:
            query += " AND report_type = ?"
            params.append(report_type)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_public_item(row) for row in rows]

    def get_public_item(self, item_id: int) -> PublicItemResponse | None:
        """Return public view of a single item without private verification fields."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            return self._row_to_public_item(row) if row is not None else None

    def get_item_image(self, item_id: int) -> tuple[bytes, str] | None:
        """Fetch raw image bytes and MIME type for an item."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT image_bytes, image_mime FROM items WHERE id = ?",
                (item_id,),
            ).fetchone()
            if row is None or row["image_bytes"] is None or row["image_mime"] is None:
                return None
            return bytes(row["image_bytes"]), str(row["image_mime"])

    def list_active_opposite_items(self, report_type: ReportType) -> list[InternalItemRecord]:
        """Return opposite-type items not yet recovered for detective matching."""
        opposite: ReportType = "found" if report_type == "lost" else "lost"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM items
                WHERE report_type = ? AND status != 'recovered'
                ORDER BY id DESC
                """,
                (opposite,),
            ).fetchall()
            return [self._row_to_internal_item(row) for row in rows]

    def list_active_items_by_type(self, report_type: ReportType) -> list[InternalItemRecord]:
        """Return all non-recovered items of a given report type."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM items
                WHERE report_type = ? AND status != 'recovered'
                ORDER BY id DESC
                """,
                (report_type,),
            ).fetchall()
            return [self._row_to_internal_item(row) for row in rows]

    def upsert_match(
        self,
        lost_item_id: int,
        found_item_id: int,
        evaluation: MatchEvaluation,
    ) -> MatchPublicResponse:
        """Insert or update a detective match and mark open items as matched."""
        now = utc_now_iso()
        matching_json = json.dumps(evaluation.matching_signals)
        conflicting_json = json.dumps(evaluation.conflicting_signals)

        with self._connect() as conn:
            existing = conn.execute(
                "SELECT id, status FROM matches WHERE lost_item_id = ? AND found_item_id = ?",
                (lost_item_id, found_item_id),
            ).fetchone()

            if existing is None:
                cursor = conn.execute(
                    """
                    INSERT INTO matches (
                        lost_item_id, found_item_id,
                        confidence_score, visual_similarity_score,
                        location_proximity_score, temporal_plausibility_score,
                        matching_signals_json, conflicting_signals_json,
                        detective_reasoning, status, created_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        lost_item_id,
                        found_item_id,
                        evaluation.confidence_score,
                        evaluation.visual_similarity_score,
                        evaluation.location_proximity_score,
                        evaluation.temporal_plausibility_score,
                        matching_json,
                        conflicting_json,
                        evaluation.detective_reasoning,
                        now,
                    ),
                )
                match_id = cursor.lastrowid
            else:
                match_id = int(existing["id"])
                if existing["status"] != "verified":
                    conn.execute(
                        """
                        UPDATE matches
                        SET confidence_score = ?,
                            visual_similarity_score = ?,
                            location_proximity_score = ?,
                            temporal_plausibility_score = ?,
                            matching_signals_json = ?,
                            conflicting_signals_json = ?,
                            detective_reasoning = ?
                        WHERE id = ?
                        """,
                        (
                            evaluation.confidence_score,
                            evaluation.visual_similarity_score,
                            evaluation.location_proximity_score,
                            evaluation.temporal_plausibility_score,
                            matching_json,
                            conflicting_json,
                            evaluation.detective_reasoning,
                            match_id,
                        ),
                    )

            conn.execute(
                "UPDATE items SET status = 'matched' WHERE id IN (?, ?) AND status = 'open'",
                (lost_item_id, found_item_id),
            )

            row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            assert row is not None
            return self._row_to_match_public(conn, row)

    def list_matches(self, status: MatchStatus | None = None) -> list[MatchPublicResponse]:
        """List detective matches ordered by confidence and recency."""
        query = "SELECT * FROM matches"
        params: list[str] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY confidence_score DESC, id DESC"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [self._row_to_match_public(conn, row) for row in rows]

    def get_match_internal(
        self, match_id: int
    ) -> tuple[MatchPublicResponse, InternalItemRecord, InternalItemRecord] | None:
        """Fetch public match alongside server-only lost & found internal item records."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM matches WHERE id = ?", (match_id,)).fetchone()
            if row is None:
                return None
            lost_row = conn.execute("SELECT * FROM items WHERE id = ?", (row["lost_item_id"],)).fetchone()
            found_row = conn.execute("SELECT * FROM items WHERE id = ?", (row["found_item_id"],)).fetchone()
            if lost_row is None or found_row is None:
                return None
            return (
                self._row_to_match_public(conn, row),
                self._row_to_internal_item(lost_row),
                self._row_to_internal_item(found_row),
            )

    def create_verification_session(
        self,
        match_id: int,
        challenge: VerificationChallenge,
    ) -> VerificationChallengeResponse:
        """Store newly generated ownership verification questions for a match."""
        now = utc_now_iso()
        questions_json = json.dumps([q.model_dump() for q in challenge.questions])

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO verification_sessions (
                    match_id, questions_json, instructions, status, created_at, updated_at
                )
                VALUES (?, ?, ?, 'pending', ?, ?)
                """,
                (match_id, questions_json, challenge.instructions, now, now),
            )
            conn.execute(
                "UPDATE matches SET status = 'verifying' WHERE id = ? AND status = 'pending'",
                (match_id,),
            )
            session_id = int(cursor.lastrowid)
            return VerificationChallengeResponse(
                session_id=session_id,
                match_id=match_id,
                questions=challenge.questions,
                instructions=challenge.instructions,
                status="pending",
                created_at=now,
            )

    def get_verification_session(
        self, session_id: int, match_id: int
    ) -> InternalVerificationSession | None:
        """Retrieve a verification session belonging to a specific match."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM verification_sessions WHERE id = ? AND match_id = ?",
                (session_id, match_id),
            ).fetchone()
            return self._row_to_verification_session(row) if row is not None else None

    def get_latest_verification_session_for_match(
        self, match_id: int
    ) -> InternalVerificationSession | None:
        """Retrieve the latest verification session for a match."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM verification_sessions
                WHERE match_id = ?
                ORDER BY id DESC LIMIT 1
                """,
                (match_id,),
            ).fetchone()
            return self._row_to_verification_session(row) if row is not None else None

    @staticmethod
    def _row_to_verification_session(row: sqlite3.Row) -> InternalVerificationSession:
        raw_questions = json.loads(row["questions_json"])
        questions = [VerificationQuestionItem.model_validate(item) for item in raw_questions]
        return InternalVerificationSession(
            id=int(row["id"]),
            match_id=int(row["match_id"]),
            questions=questions,
            instructions=row["instructions"],
            status=row["status"],
            created_at=row["created_at"],
        )

    def record_verification_outcome(
        self,
        session_id: int,
        match_id: int,
        lost_item_id: int,
        found_item_id: int,
        claimant_name: str,
        claimant_contact: str,
        answers_payload: list[dict[str, str]],
        verified: bool,
        confidence_score: int,
        evaluation_summary: str,
        finder_name: str,
        recovery_message: str | None,
        handoff_instructions: str | None,
        recovery_code: str | None,
    ) -> tuple[VerificationStatus, NotificationResponse | None]:
        """Persist verification evaluation, update match/item statuses, and issue recovery notification."""
        now = utc_now_iso()
        ver_status: VerificationStatus = "verified" if verified else "failed"

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE verification_sessions
                SET status = ?,
                    claimant_name = ?,
                    claimant_contact = ?,
                    answers_json = ?,
                    confidence_score = ?,
                    evaluation_summary = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    ver_status,
                    claimant_name,
                    claimant_contact,
                    json.dumps(answers_payload),
                    confidence_score,
                    evaluation_summary,
                    now,
                    session_id,
                ),
            )

            if not verified:
                return ver_status, None

            conn.execute(
                "UPDATE matches SET status = 'verified' WHERE id = ?",
                (match_id,),
            )
            conn.execute(
                """
                UPDATE matches
                SET status = 'rejected'
                WHERE id != ?
                  AND status IN ('pending', 'verifying')
                  AND (lost_item_id = ? OR found_item_id = ?)
                """,
                (match_id, lost_item_id, found_item_id),
            )
            conn.execute(
                "UPDATE items SET status = 'recovered' WHERE id IN (?, ?)",
                (lost_item_id, found_item_id),
            )

            notif_cursor = conn.execute(
                """
                INSERT INTO notifications (
                    match_id, lost_item_id, found_item_id,
                    title, message, handoff_instructions, recovery_code,
                    claimant_name, finder_name, is_read, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    match_id,
                    lost_item_id,
                    found_item_id,
                    "Ownership Verified — Ready for Recovery",
                    recovery_message
                    or "Ownership has been verified by the Detective Verification Agent.",
                    handoff_instructions
                    or "Coordinate pickup at a well-lit public location and confirm the recovery code before handoff.",
                    recovery_code or "REC-0000",
                    claimant_name,
                    finder_name,
                    now,
                ),
            )
            notif_row = conn.execute(
                "SELECT * FROM notifications WHERE id = ?",
                (notif_cursor.lastrowid,),
            ).fetchone()
            assert notif_row is not None
            return ver_status, self._row_to_notification(notif_row)

    def list_notifications(self) -> list[NotificationResponse]:
        """List recovery notifications ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM notifications ORDER BY id DESC"
            ).fetchall()
            return [self._row_to_notification(row) for row in rows]

    def mark_notification_read(self, notification_id: int) -> NotificationResponse | None:
        """Mark a recovery notification as read."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE notifications SET is_read = 1 WHERE id = ?",
                (notification_id,),
            )
            row = conn.execute(
                "SELECT * FROM notifications WHERE id = ?",
                (notification_id,),
            ).fetchone()
            return self._row_to_notification(row) if row is not None else None
