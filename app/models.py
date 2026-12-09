"""Pydantic data models for API validation, persistence DTOs, and Gemini structured outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator


ReportType = Literal["lost", "found"]
ItemStatus = Literal["open", "matched", "recovered"]
MatchStatus = Literal["pending", "verifying", "verified", "rejected"]
VerificationStatus = Literal["pending", "verified", "failed"]


def _clean_non_empty(value: str, field_name: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank or whitespace only.")
    return cleaned


class ReportItemInput(BaseModel):
    """Validated user submission payload for reporting a lost or found item."""

    model_config = ConfigDict(str_strip_whitespace=True)

    report_type: ReportType
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    location: str = Field(min_length=2, max_length=200)
    event_time: datetime
    reporter_name: str = Field(min_length=2, max_length=80)
    contact_info: str | None = Field(default=None, max_length=120)
    private_details: str = Field(default="", max_length=1000)

    @field_validator("title", "description", "location", "reporter_name")
    @classmethod
    def validate_required_text(cls, value: str, info: ValidationInfo) -> str:
        return _clean_non_empty(value, info.field_name or "field")

    @field_validator("contact_info")
    @classmethod
    def normalize_contact_info(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned or None


# ---------------------------------------------------------------------------
# Gemini Structured Output Schemas (3-Agent Pipeline)
# ---------------------------------------------------------------------------


class IntakeAnalysis(BaseModel):
    """Structured output returned by Agent (a): Intake & Vision Agent."""

    category: str = Field(
        description="High-level item category such as Electronics, Wallet & ID, Keys, Bag & Luggage, Jewelry & Watch, Clothing, Documents, or Other."
    )
    item_label: str = Field(
        description="Normalized concise label for the item based on text and image."
    )
    primary_colors: list[str] = Field(
        default_factory=list,
        description="1 to 4 dominant colors observed or described.",
    )
    brand_or_model: str | None = Field(
        default=None,
        description="Visible or stated brand/model name, or null if unknown.",
    )
    distinctive_features: list[str] = Field(
        default_factory=list,
        description="Publicly observable markings, materials, stickers, damage, or accessories.",
    )
    condition: str = Field(
        description="Estimated physical condition of the item."
    )
    visual_summary: str = Field(
        description="Concise 1-2 sentence objective summary combining visual and text evidence."
    )
    search_keywords: list[str] = Field(
        default_factory=list,
        description="5 to 10 normalized keywords useful for detective correlation.",
    )


class MatchEvaluation(BaseModel):
    """Structured output returned by Agent (b): Detective Matcher Agent."""

    is_potential_match: bool = Field(
        description="True if the lost and found reports likely refer to the same physical item."
    )
    confidence_score: int = Field(
        ge=0,
        le=100,
        description="Overall confidence score from 0 to 100.",
    )
    visual_similarity_score: int = Field(
        ge=0,
        le=100,
        description="Visual and feature similarity score from 0 to 100.",
    )
    location_proximity_score: int = Field(
        ge=0,
        le=100,
        description="Geographic or venue plausibility score from 0 to 100.",
    )
    temporal_plausibility_score: int = Field(
        ge=0,
        le=100,
        description="Timeline plausibility score from 0 to 100 (found generally occurs at or after lost).",
    )
    matching_signals: list[str] = Field(
        default_factory=list,
        description="Key shared attributes supporting the match.",
    )
    conflicting_signals: list[str] = Field(
        default_factory=list,
        description="Notable discrepancies or uncertainties between the reports.",
    )
    detective_reasoning: str = Field(
        description="Concise public detective explanation summarizing why the items do or do not match."
    )


class VerificationQuestionItem(BaseModel):
    """Single non-leaking ownership verification question."""

    question_id: str = Field(description="Short stable identifier like q1, q2, q3.")
    question: str = Field(
        description="Ownership verification question that never reveals private secret details."
    )
    focus_area: str = Field(
        description="General topic probed, e.g. Interior Contents, Hidden Markings, or Identifying Detail."
    )


class VerificationChallenge(BaseModel):
    """Structured output returned by Agent (c) step 1: generate verification questions."""

    questions: list[VerificationQuestionItem] = Field(
        min_length=1,
        max_length=4,
        description="1 to 4 targeted ownership questions derived from private details without leaking answers.",
    )
    instructions: str = Field(
        description="Brief instructions guiding the claimant on how to respond."
    )


class VerificationVerdict(BaseModel):
    """Structured output returned by Agent (c) step 2: validate claimant answers."""

    verified: bool = Field(
        description="True only when the claimant accurately confirms private secret details."
    )
    confidence_score: int = Field(
        ge=0,
        le=100,
        description="Confidence from 0 to 100 that the claimant is the rightful owner.",
    )
    evaluation_summary: str = Field(
        description="Clear assessment of the submitted answers. Must NEVER reveal hidden secret details if verified is false."
    )
    recovery_message: str | None = Field(
        default=None,
        description="Congratulatory recovery confirmation message when verified is true, else null.",
    )
    handoff_instructions: str | None = Field(
        default=None,
        description="Safe public-venue handoff instructions when verified is true, else null.",
    )


# ---------------------------------------------------------------------------
# Public API Request & Response Models (Never Expose private_details)
# ---------------------------------------------------------------------------


class PublicItemResponse(BaseModel):
    """Public representation of a lost/found report (private_details & contact_info omitted)."""

    id: int
    report_type: ReportType
    title: str
    description: str
    location: str
    event_time: str
    reporter_name: str
    status: ItemStatus
    has_image: bool
    image_url: str | None
    has_private_details: bool
    intake_analysis: IntakeAnalysis
    created_at: str


class MatchPublicResponse(BaseModel):
    """Public representation of a detective correlation between a lost item and a found item."""

    id: int
    lost_item: PublicItemResponse
    found_item: PublicItemResponse
    confidence_score: int
    visual_similarity_score: int
    location_proximity_score: int
    temporal_plausibility_score: int
    matching_signals: list[str]
    conflicting_signals: list[str]
    detective_reasoning: str
    status: MatchStatus
    created_at: str


class CreateItemResponse(BaseModel):
    """Response returned after reporting an item and running intake + autonomous matching."""

    item: PublicItemResponse
    new_matches: list[MatchPublicResponse]
    message: str


class VerificationAnswerInput(BaseModel):
    """Single answer submitted by a claimant during ownership verification."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question_id: str = Field(min_length=1, max_length=32)
    answer: str = Field(min_length=1, max_length=500)

    @field_validator("question_id", "answer")
    @classmethod
    def validate_answer_text(cls, value: str, info: ValidationInfo) -> str:
        return _clean_non_empty(value, info.field_name or "field")


class VerificationSubmissionRequest(BaseModel):
    """Claimant submission payload to verify ownership for a match."""

    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: int | None = Field(default=None, ge=1)
    claimant_name: str = Field(min_length=2, max_length=80)
    claimant_contact: str = Field(min_length=3, max_length=120)
    answers: list[VerificationAnswerInput] = Field(min_length=1, max_length=5)

    @field_validator("claimant_name", "claimant_contact")
    @classmethod
    def validate_claimant_fields(cls, value: str, info: ValidationInfo) -> str:
        return _clean_non_empty(value, info.field_name or "field")


class VerificationChallengeResponse(BaseModel):
    """Public verification challenge delivered to the claimant."""

    session_id: int
    match_id: int
    questions: list[VerificationQuestionItem]
    instructions: str
    status: VerificationStatus
    created_at: str


class NotificationResponse(BaseModel):
    """Recovery notification generated when ownership is verified."""

    id: int
    match_id: int
    lost_item_id: int
    found_item_id: int
    title: str
    message: str
    handoff_instructions: str
    recovery_code: str
    claimant_name: str
    finder_name: str
    is_read: bool
    created_at: str


class VerificationResultResponse(BaseModel):
    """Result returned after evaluating claimant answers."""

    session_id: int
    match_id: int
    verified: bool
    confidence_score: int
    evaluation_summary: str
    status: VerificationStatus
    notification: NotificationResponse | None = None


class ScanMatchesResponse(BaseModel):
    """Response for manual detective re-scan."""

    matches_found: int
    matches: list[MatchPublicResponse]


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    gemini_configured: bool
    model: str
