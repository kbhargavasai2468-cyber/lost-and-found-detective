"""3-agent Gemini pipeline using the official google-genai SDK with structured JSON outputs."""

from __future__ import annotations

import json
import os
from typing import Any, Protocol, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.database import InternalItemRecord
from app.models import (
    IntakeAnalysis,
    MatchEvaluation,
    ReportItemInput,
    VerificationAnswerInput,
    VerificationChallenge,
    VerificationQuestionItem,
    VerificationVerdict,
)

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
MATCH_CONFIDENCE_THRESHOLD = 55

TModel = TypeVar("TModel", bound=BaseModel)


class GeminiNotConfiguredError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing from environment / .env."""


class AgentExecutionError(RuntimeError):
    """Raised when a Gemini agent call fails or returns invalid structured JSON."""


class GenAIClientProtocol(Protocol):
    """Minimal protocol for google.genai.Client (simplifies dependency injection in tests)."""

    @property
    def models(self) -> Any: ...


def get_configured_model_name() -> str:
    """Return configured Gemini model name (defaults to gemini-3.5-flash-lite)."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_configured_api_key() -> str:
    """Return GEMINI_API_KEY loaded via python-dotenv."""
    load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def _parse_structured_response(response: Any, schema_cls: type[TModel]) -> TModel:
    """Extract and validate a Pydantic model from a google-genai response."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema_cls):
        return parsed
    if isinstance(parsed, dict):
        return schema_cls.model_validate(parsed)

    raw_text = getattr(response, "text", None)
    if isinstance(raw_text, str) and raw_text.strip():
        return schema_cls.model_validate_json(raw_text)

    raise AgentExecutionError(
        f"Gemini returned an empty or unparseable structured response for {schema_cls.__name__}."
    )


class DetectiveAgentPipeline:
    """Coordinates the 3-agent Lost & Found Detective Gemini workflow."""

    def __init__(
        self,
        client: GenAIClientProtocol | None = None,
        model_name: str | None = None,
    ) -> None:
        self._client = client
        self.model_name = model_name or get_configured_model_name()

    def _require_client(self) -> GenAIClientProtocol:
        if self._client is not None:
            return self._client

        api_key = get_configured_api_key()
        if not api_key or api_key == "your_gemini_api_key_here":
            raise GeminiNotConfiguredError(
                "GEMINI_API_KEY is not configured. Copy .env.example to .env and set a valid API key."
            )
        self._client = genai.Client(api_key=api_key)
        return self._client

    def _generate_structured(
        self,
        *,
        system_instruction: str,
        contents: list[Any],
        schema_cls: type[TModel],
        temperature: float = 0.1,
    ) -> TModel:
        client = self._require_client()
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=temperature,
                ),
            )
            return _parse_structured_response(response, schema_cls)
        except GeminiNotConfiguredError:
            raise
        except AgentExecutionError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise AgentExecutionError(
                f"Gemini agent execution failed for {schema_cls.__name__}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Agent (a): Intake & Vision Agent
    # ------------------------------------------------------------------
    def run_intake_vision_agent(
        self,
        payload: ReportItemInput,
        image_bytes: bytes | None = None,
        image_mime: str | None = None,
    ) -> IntakeAnalysis:
        """Analyze item text and optional photo into standardized intake metadata."""
        system_instruction = (
            "You are Agent A (Intake & Vision Agent) for The Lost & Found Detective. "
            "Analyze the submitted public item report and attached photo (if provided) to extract "
            "accurate, objective structured attributes for matching. "
            "Do not invent brands or damage not supported by evidence."
        )

        report_context = {
            "report_type": payload.report_type,
            "title": payload.title,
            "description": payload.description,
            "location": payload.location,
            "event_time": payload.event_time.isoformat(),
        }

        contents: list[Any] = []
        if image_bytes is not None and image_mime is not None:
            contents.append(types.Part.from_bytes(data=image_bytes, mime_type=image_mime))
        contents.append(
            "Analyze this lost/found item report and produce the structured IntakeAnalysis JSON:\n"
            + json.dumps(report_context, indent=2)
        )

        return self._generate_structured(
            system_instruction=system_instruction,
            contents=contents,
            schema_cls=IntakeAnalysis,
            temperature=0.1,
        )

    # ------------------------------------------------------------------
    # Agent (b): Detective Matcher Agent
    # ------------------------------------------------------------------
    def run_detective_matcher_agent(
        self,
        lost_item: InternalItemRecord,
        found_item: InternalItemRecord,
    ) -> MatchEvaluation:
        """Correlate images, descriptions, timestamps, and locations across lost & found items."""
        system_instruction = (
            "You are Agent B (Detective Matcher Agent) for The Lost & Found Detective. "
            "Compare a LOST item report with a FOUND item report across visual appearance, "
            "item category/features, description, location proximity, and event timestamps. "
            "Note that a found timestamp is typically at or after the lost timestamp, though minor "
            "reporting approximations can occur. Be rigorous and avoid false positives across "
            "completely different item categories or incompatible colors/models."
        )

        lost_payload = {
            "id": lost_item.public.id,
            "title": lost_item.public.title,
            "description": lost_item.public.description,
            "location": lost_item.public.location,
            "event_time": lost_item.public.event_time,
            "intake_analysis": lost_item.public.intake_analysis.model_dump(),
        }
        found_payload = {
            "id": found_item.public.id,
            "title": found_item.public.title,
            "description": found_item.public.description,
            "location": found_item.public.location,
            "event_time": found_item.public.event_time,
            "intake_analysis": found_item.public.intake_analysis.model_dump(),
        }

        contents: list[Any] = []
        if lost_item.image_bytes is not None and lost_item.image_mime is not None:
            contents.append("LOST ITEM PHOTO:")
            contents.append(
                types.Part.from_bytes(
                    data=lost_item.image_bytes,
                    mime_type=lost_item.image_mime,
                )
            )
        if found_item.image_bytes is not None and found_item.image_mime is not None:
            contents.append("FOUND ITEM PHOTO:")
            contents.append(
                types.Part.from_bytes(
                    data=found_item.image_bytes,
                    mime_type=found_item.image_mime,
                )
            )

        contents.append(
            "Evaluate whether these two reports refer to the same physical item.\n"
            f"LOST REPORT:\n{json.dumps(lost_payload, indent=2)}\n\n"
            f"FOUND REPORT:\n{json.dumps(found_payload, indent=2)}"
        )

        return self._generate_structured(
            system_instruction=system_instruction,
            contents=contents,
            schema_cls=MatchEvaluation,
            temperature=0.1,
        )

    # ------------------------------------------------------------------
    # Agent (c): Verification & Recovery Agent
    # ------------------------------------------------------------------
    def generate_verification_challenge(
        self,
        lost_item: InternalItemRecord,
        found_item: InternalItemRecord,
    ) -> VerificationChallenge:
        """Generate non-leaking ownership verification questions from private secret details."""
        system_instruction = (
            "You are Agent C (Verification & Recovery Agent) for The Lost & Found Detective. "
            "Your job is to craft 2 to 3 specific ownership verification questions to test whether "
            "a claimant truly owns the found item. "
            "CRITICAL SECURITY RULE: You MUST NEVER reveal, quote, hint at, or leak any private "
            "secret details inside the questions. Ask open-ended factual questions whose answers "
            "only the rightful owner would know."
        )

        context_payload = {
            "lost_item_public": {
                "title": lost_item.public.title,
                "description": lost_item.public.description,
                "location": lost_item.public.location,
                "event_time": lost_item.public.event_time,
            },
            "found_item_public": {
                "title": found_item.public.title,
                "description": found_item.public.description,
                "location": found_item.public.location,
                "event_time": found_item.public.event_time,
            },
            "found_item_private_secrets": found_item.private_details or "(none provided)",
            "lost_item_private_secrets": lost_item.private_details or "(none provided)",
        }

        contents: list[Any] = []
        if found_item.image_bytes is not None and found_item.image_mime is not None:
            contents.append("FOUND ITEM REFERENCE PHOTO:")
            contents.append(
                types.Part.from_bytes(
                    data=found_item.image_bytes,
                    mime_type=found_item.image_mime,
                )
            )
        contents.append(
            "Generate 2 to 3 targeted ownership verification questions based on the private "
            "secret details (prioritizing found_item_private_secrets when provided). "
            "Do NOT leak answers in the question text.\n"
            + json.dumps(context_payload, indent=2)
        )

        return self._generate_structured(
            system_instruction=system_instruction,
            contents=contents,
            schema_cls=VerificationChallenge,
            temperature=0.2,
        )

    def validate_verification_answers(
        self,
        lost_item: InternalItemRecord,
        found_item: InternalItemRecord,
        questions: list[VerificationQuestionItem],
        claimant_name: str,
        answers: list[VerificationAnswerInput],
    ) -> VerificationVerdict:
        """Validate claimant answers against private secret details and issue recovery output."""
        system_instruction = (
            "You are Agent C (Verification & Recovery Agent) for The Lost & Found Detective. "
            "Evaluate whether the claimant's answers accurately match the private secret details "
            "stored on the matched items. Accept reasonable phrasing or spelling variations when "
            "the core secret fact matches, and reject vague guesses or contradictions. "
            "CRITICAL SECURITY RULE: If verified is false, NEVER reveal, hint at, or disclose "
            "the private secret details in evaluation_summary. When verified is true, provide a "
            "warm recovery_message and practical safe public-handoff instructions without quoting raw secrets."
        )

        answer_map = {a.question_id: a.answer for a in answers}
        qa_pairs = [
            {
                "question_id": q.question_id,
                "focus_area": q.focus_area,
                "question": q.question,
                "claimant_answer": answer_map.get(q.question_id, "(no answer provided)"),
            }
            for q in questions
        ]

        verification_payload = {
            "claimant_name": claimant_name,
            "lost_item_title": lost_item.public.title,
            "found_item_title": found_item.public.title,
            "found_item_private_secrets": found_item.private_details or "(none provided)",
            "lost_item_private_secrets": lost_item.private_details or "(none provided)",
            "qa_pairs": qa_pairs,
        }

        contents: list[Any] = []
        if found_item.image_bytes is not None and found_item.image_mime is not None:
            contents.append("FOUND ITEM REFERENCE PHOTO:")
            contents.append(
                types.Part.from_bytes(
                    data=found_item.image_bytes,
                    mime_type=found_item.image_mime,
                )
            )
        contents.append(
            "Evaluate the claimant's ownership verification answers and produce VerificationVerdict JSON:\n"
            + json.dumps(verification_payload, indent=2)
        )

        return self._generate_structured(
            system_instruction=system_instruction,
            contents=contents,
            schema_cls=VerificationVerdict,
            temperature=0.1,
        )
