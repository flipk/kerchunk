"""Single-phase and two-phase VLM image transcription orchestration."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass

from pdf2md.prompts import (
    CLASSIFICATION_JSON_SCHEMA,
    VALID_FIGURE_TYPES,
    DocType,
    ItemKind,
    get_classification_prompts,
    get_figure_prompts,
    get_prompts,
)
from pdf2md.vlm_client import VLMClient

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?```\s*$", re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)

CLASSIFICATION_MAX_TOKENS = 512


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Aggregated result of a single-phase or two-phase VLM transcription."""

    content: str
    model: str
    latency_sec: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning: str | None = None
    system_prompt: str = ""
    user_prompt: str = ""
    figure_type: str | None = None
    classification_reason: str | None = None


def _sum_optional(a: int | None, b: int | None) -> int | None:
    if a is None and b is None:
        return None
    return (a or 0) + (b or 0)


def parse_classification(raw_text: str) -> tuple[str, str]:
    """Parse Phase 1 JSON classification output into (figure_type, reason).

    Falls back to ("other", "") if the model output is not valid JSON or has an
    unrecognized figure type.
    """
    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    data: object = None
    try:
        data = json.loads(cleaned)
    except ValueError:
        obj_match = _JSON_OBJECT_RE.search(cleaned)
        if obj_match:
            try:
                data = json.loads(obj_match.group(0))
            except ValueError:
                data = None

    if not isinstance(data, dict):
        logger.warning(
            "Phase 1 classification returned non-JSON output (%r); falling back to 'other'",
            raw_text[:200],
        )
        return "other", ""

    raw_type = data.get("type")
    raw_reason = data.get("reason")
    reason = str(raw_reason).strip() if isinstance(raw_reason, str) else ""

    if isinstance(raw_type, str):
        figure_type = raw_type.strip().lower()
        if figure_type in VALID_FIGURE_TYPES:
            return figure_type, reason

    logger.warning(
        "Phase 1 classification returned unknown type %r; falling back to 'other'",
        raw_type,
    )
    return "other", reason


def transcribe_item(
    client: VLMClient,
    image_bytes: bytes,
    *,
    doc_type: DocType,
    kind: ItemKind,
    section_heading: str | None = None,
    caption: str | None = None,
    surrounding_text: str = "",
    two_stage: bool = True,
) -> TranscriptionResult:
    """Transcribe an image using two-phase decoding for hardware figures (when enabled) or single-phase otherwise."""
    if doc_type == "hardware" and kind == "figure" and two_stage:
        cls_sys, cls_usr = get_classification_prompts(
            section_heading=section_heading,
            caption=caption,
            surrounding_text=surrounding_text,
        )
        cls_resp = client.transcribe_image(
            image_bytes,
            system_prompt=cls_sys,
            user_prompt=cls_usr,
            max_tokens=CLASSIFICATION_MAX_TOKENS,
            json_schema=CLASSIFICATION_JSON_SCHEMA,
            json_schema_name="figure_classification",
        )
        figure_type, reason = parse_classification(cls_resp.content)

        if figure_type == "noise_or_empty":
            return TranscriptionResult(
                content="",
                model=cls_resp.model,
                latency_sec=cls_resp.latency_sec,
                prompt_tokens=cls_resp.prompt_tokens,
                completion_tokens=cls_resp.completion_tokens,
                reasoning=cls_resp.reasoning,
                system_prompt=cls_sys,
                user_prompt=cls_usr,
                figure_type=figure_type,
                classification_reason=reason or None,
            )

        fig_sys, fig_usr = get_figure_prompts(
            figure_type,
            section_heading=section_heading,
            caption=caption,
            surrounding_text=surrounding_text,
        )
        fig_resp = client.transcribe_image(
            image_bytes,
            system_prompt=fig_sys,
            user_prompt=fig_usr,
        )
        final_content = f"{reason}\n\n{fig_resp.content}" if reason else fig_resp.content
        return TranscriptionResult(
            content=final_content,
            model=fig_resp.model,
            latency_sec=cls_resp.latency_sec + fig_resp.latency_sec,
            prompt_tokens=_sum_optional(cls_resp.prompt_tokens, fig_resp.prompt_tokens),
            completion_tokens=_sum_optional(cls_resp.completion_tokens, fig_resp.completion_tokens),
            reasoning=fig_resp.reasoning or cls_resp.reasoning,
            system_prompt=fig_sys,
            user_prompt=fig_usr,
            figure_type=figure_type,
            classification_reason=reason or None,
        )

    sys_prompt, usr_prompt = get_prompts(
        doc_type,
        kind,
        section_heading=section_heading,
        caption=caption,
        surrounding_text=surrounding_text,
        two_stage=False,
    )
    resp = client.transcribe_image(
        image_bytes,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
    )
    stripped = resp.content.strip()
    if doc_type == "hardware" and kind == "figure" and stripped.startswith("[noise_or_empty]"):
        reason = stripped[len("[noise_or_empty]") :].strip() or None
        return TranscriptionResult(
            content="",
            model=resp.model,
            latency_sec=resp.latency_sec,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            reasoning=resp.reasoning,
            system_prompt=sys_prompt,
            user_prompt=usr_prompt,
            figure_type="noise_or_empty",
            classification_reason=reason,
        )
    return TranscriptionResult(
        content=resp.content,
        model=resp.model,
        latency_sec=resp.latency_sec,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        reasoning=resp.reasoning,
        system_prompt=sys_prompt,
        user_prompt=usr_prompt,
    )
