"""
Pipeline orchestration.

process_claim(claim, provider, mode) runs one claim through the pipeline
and returns a validated output dict.

Two modes:
  "two_stage" (default) — Stage 1 perception call + Stage 2 text-only decision call
  "single_call" — Option A fallback, single multimodal call

Both paths go through the same deterministic validator before returning.
"""

import json
import logging
import os
from typing import Literal

from config import OBJECT_PARTS
from data_loader import Claim
from image_utils import normalize_image
from prompts import (
    STAGE1_SYSTEM, STAGE2_SYSTEM, SINGLE_CALL_SYSTEM,
    build_stage1_user_prompt,
    build_stage2_user_prompt,
    build_single_call_user_prompt,
)
from validator import parse_and_validate, SAFE_DEFAULT

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Image preparation helper
# ──────────────────────────────────────────────────────────────────────────────

def _prepare_images(
    image_paths: list[str],
) -> tuple[list[tuple[bytes, str]], list[str], list[str]]:
    """
    Normalise all images for this claim.
    Returns:
      - images_for_api: [(jpeg_bytes, image_id), ...]
      - image_ids: ["img_1", "img_2", ...]  (just the stem)
      - cv_hints: aggregated quality hints from all images
    """
    images_for_api = []
    image_ids = []
    cv_hints = []

    for path in image_paths:
        stem = os.path.splitext(os.path.basename(path))[0]  # e.g. "img_1"
        result = normalize_image(path)
        if not result.ok:
            logger.warning("Skipping unreadable image %s: %s", path, result.error)
            cv_hints.append(f"unreadable_image:{stem}")
            continue
        images_for_api.append((result.jpeg_bytes, stem))
        image_ids.append(stem)
        cv_hints.extend(result.quality_hints)

    return images_for_api, image_ids, list(dict.fromkeys(cv_hints))  # dedup


# ──────────────────────────────────────────────────────────────────────────────
# Retry-with-repair helper
# ──────────────────────────────────────────────────────────────────────────────

def _call_with_repair(
    call_fn,
    system_prompt: str,
    user_prompt: str,
    claim_object: str,
    image_ids: list[str],
    images_for_api=None,   # None for text-only calls
    user_claim: str = "",
    stage1_json: dict | None = None,
) -> dict:
    """
    Make one LLM call; if JSON parse/schema validation fails,
    make one repair attempt with the error message appended.
    Returns validated dict, or SAFE_DEFAULT on double failure.
    """
    for attempt in range(2):
        try:
            if images_for_api is not None:
                raw = call_fn(system_prompt, user_prompt, images_for_api)
            else:
                raw = call_fn(system_prompt, user_prompt)
            return parse_and_validate(
                raw, claim_object, image_ids,
                user_claim=user_claim, stage1_json=stage1_json,
            )
        except (ValueError, json.JSONDecodeError) as exc:
            if attempt == 0:
                repair_suffix = (
                    f"\n\nYour previous response caused a parse error: {exc}\n"
                    "Please return ONLY a valid JSON object matching the schema. "
                    "No prose, no markdown, no code fences."
                )
                user_prompt = user_prompt + repair_suffix
                logger.warning("JSON parse error, attempting repair: %s", exc)
            else:
                logger.error(
                    "Double failure for claim, using safe default. Last error: %s", exc
                )
                result = dict(SAFE_DEFAULT)
                result["claim_status_justification"] += f" Error detail: {exc}"
                return result
        except Exception as exc:
            logger.error("Unexpected LLM error: %s", exc)
            result = dict(SAFE_DEFAULT)
            result["claim_status_justification"] += f" Error: {exc}"
            return result

    return dict(SAFE_DEFAULT)  # shouldn't reach here but makes type checker happy


# ──────────────────────────────────────────────────────────────────────────────
# Two-stage pipeline
# ──────────────────────────────────────────────────────────────────────────────

def _run_two_stage(claim: Claim, provider) -> dict:
    images_for_api, image_ids, cv_hints = _prepare_images(claim.image_paths)

    if not images_for_api:
        logger.warning("No usable images for %s, using safe default", claim.user_id)
        result = dict(SAFE_DEFAULT)
        result["risk_flags"] = "manual_review_required"
        result["claim_status_justification"] = "No readable images provided."
        return result

    allowed_parts = sorted(OBJECT_PARTS.get(claim.claim_object, {"unknown"}))

    # ── Stage 1: Visual perception ──────────────────────────────────────────
    s1_user = build_stage1_user_prompt(image_ids, claim.claim_object)
    try:
        s1_raw = provider.call_vision(STAGE1_SYSTEM, s1_user, images_for_api)
        # Stage 1 output is nested JSON — try to parse for stage 2 input
        try:
            s1_parsed = json.loads(s1_raw)
        except json.JSONDecodeError:
            # Non-fatal: pass the raw text to stage 2 as a string fallback
            logger.warning("Stage 1 JSON parse failed, passing raw text to Stage 2")
            s1_parsed = {"raw_observations": s1_raw}
    except Exception as exc:
        logger.error("Stage 1 call failed: %s", exc)
        s1_parsed = {"error": f"Stage 1 failed: {exc}"}

    # ── Stage 2: Decision ────────────────────────────────────────────────────
    s2_user = build_stage2_user_prompt(
        stage1_json=s1_parsed,
        user_claim=claim.user_claim,
        claim_object=claim.claim_object,
        history=claim.history,
        evidence_requirements=claim.evidence_requirements,
        cv_hints=cv_hints,
        object_parts_enum=allowed_parts,
    )

    return _call_with_repair(
        call_fn=provider.call_text,
        system_prompt=STAGE2_SYSTEM,
        user_prompt=s2_user,
        claim_object=claim.claim_object,
        image_ids=image_ids,
        user_claim=claim.user_claim,
        stage1_json=s1_parsed if isinstance(s1_parsed, dict) else None,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Single-call pipeline (Option A — MVP fallback)
# ──────────────────────────────────────────────────────────────────────────────

def _run_single_call(claim: Claim, provider) -> dict:
    images_for_api, image_ids, cv_hints = _prepare_images(claim.image_paths)

    if not images_for_api:
        result = dict(SAFE_DEFAULT)
        result["claim_status_justification"] = "No readable images provided."
        return result

    allowed_parts = sorted(OBJECT_PARTS.get(claim.claim_object, {"unknown"}))
    user_prompt = build_single_call_user_prompt(
        image_ids=image_ids,
        user_claim=claim.user_claim,
        claim_object=claim.claim_object,
        history=claim.history,
        evidence_requirements=claim.evidence_requirements,
        cv_hints=cv_hints,
        object_parts_enum=allowed_parts,
    )

    return _call_with_repair(
        call_fn=provider.call_vision,
        system_prompt=SINGLE_CALL_SYSTEM,
        user_prompt=user_prompt,
        claim_object=claim.claim_object,
        image_ids=image_ids,
        images_for_api=images_for_api,
        user_claim=claim.user_claim,
    )


# ──────────────────────────────────────────────────────────────────────────────
# Public entry point
# ──────────────────────────────────────────────────────────────────────────────

def process_claim(
    claim: Claim,
    provider,
    mode: Literal["two_stage", "single_call"] = "two_stage",
) -> dict:
    """
    Run one claim through the pipeline.

    Returns a validated dict with all 10 output fields.
    Never raises — on unrecoverable error returns SAFE_DEFAULT.
    """
    logger.info(
        "Processing %s | user=%s | object=%s | images=%d | mode=%s",
        claim.case_id, claim.user_id, claim.claim_object,
        len(claim.image_paths), mode
    )

    if mode == "two_stage":
        return _run_two_stage(claim, provider)
    elif mode == "single_call":
        return _run_single_call(claim, provider)
    else:
        raise ValueError(f"Unknown mode: {mode}")
