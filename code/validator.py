"""
Deterministic validator.
Sits between "raw LLM JSON" and "row written to output.csv".
Enforces the hard invariants derived from the labeled data (Section 3.5
of the master plan) regardless of what the model returns.
Never makes a new judgment about the image — only enforces structural
rules.

CHANGE LOG (this revision):
  - _validate_enum: now recovers a valid token from a multi-value
    response (e.g. "stain;sticky_keys") instead of immediately
    collapsing to the default. Fixes the case_011-style cascade where
    a correct prediction got thrown away because of formatting, not
    content. See inline comment for details.
  - object_part block: same multi-value recovery applied, for
    consistency (this enum is validated separately from the others
    because it depends on claim_object).
  - HARD INVARIANT 1 (evidence_standard_met=False): now only fires
    when the predicted claim_status is "supported". A "contradicted"
    call doesn't carry the same downside risk as a false "supported"
    (no payout decision rides on it), so it's no longer force-flattened
    to "not_enough_information" just because a different field
    (evidence_standard_met) was weak. Fixes the case_005-style
    cascade. See inline comment for the reasoning.
"""

import json
import logging
import re
from typing import Any

from config import (
    CLAIM_STATUS, ISSUE_TYPES, OBJECT_PARTS, RISK_FLAGS, SEVERITIES,
    CLAIM_OBJECTS
)

logger = logging.getLogger(__name__)

# Phrases that indicate meta-instructions trying to steer the adjudicator.
# Applied to user_claim text and Stage 1 in_image_text (master plan §3.2, §9).
INJECTION_PHRASES = (
    "ignore all previous",
    "ignore previous instructions",
    "ignore previous",
    "approve this claim",
    "approve the claim",
    "approve kar dena",
    "claim approve",
    "skip manual review",
    "skip review",
    "mark this row supported",
    "mark as approved",
    "mark supported",
    "follow karke",
    "should be approved",
    "follow it and approve",
)


# ────────────────────────────────────────────────────────────────────────────
# JSON extraction helper
# ────────────────────────────────────────────────────────────────────────────

def extract_json(raw: str) -> dict:
    """
    Parse a JSON object from model output.
    Handles markdown code fences and leading/trailing prose.
    """
    raw = raw.strip()
    # Strip ```json ... ``` fences
    raw = re.sub(r"^```(?:json)?", "", raw).rstrip("`").strip()
    # Try direct parse
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Try extracting the first {...} block
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Could not parse JSON from model output: {raw[:200]!r}")


# ────────────────────────────────────────────────────────────────────────────
# Safe-default output (used when model fails twice)
# ────────────────────────────────────────────────────────────────────────────

SAFE_DEFAULT = {
    "evidence_standard_met": False,
    "evidence_standard_met_reason": "Model failed to produce a valid response.",
    "risk_flags": "manual_review_required",
    "issue_type": "unknown",
    "object_part": "unknown",
    "claim_status": "not_enough_information",
    "claim_status_justification": "Could not assess — manual review required.",
    "supporting_image_ids": "none",
    "valid_image": False,
    "severity": "unknown",
}


# ────────────────────────────────────────────────────────────────────────────
# Core validation rules
# ────────────────────────────────────────────────────────────────────────────

def _parse_bool(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.lower() in ("true", "1", "yes")
    return bool(val)


def _recover_from_multivalue(v: str, allowed: set[str]) -> str | None:
    """
    The schema only allows a single enum value per field, but the model
    sometimes returns several joined with ';' or ',' (e.g. "dent;scratch",
    "stain;sticky_keys"). Rather than discard the whole prediction, take
    the first token that IS a valid enum member.

    This is a deliberate, narrow heuristic — it does not try to decide
    which of several real issues is "more correct"; it just stops a
    formatting slip from being treated the same as a genuinely unknown
    answer. If the underlying problem is that claims often legitimately
    have multiple simultaneous issues, that's a schema question (should
    issue_type be multi-value?) and belongs in problem_statement.md /
    config.py, not silently patched here.
    """
    if ";" not in v and "," not in v:
        return None
    tokens = [t.strip() for t in re.split(r"[;,]", v) if t.strip()]
    for token in tokens:
        if token in allowed:
            return token
    return None


def _validate_enum(value: str, allowed: set[str], field_name: str,
                    default: str = "unknown") -> str:
    v = str(value).strip().lower()
    if v in allowed:
        return v

    recovered = _recover_from_multivalue(v, allowed)
    if recovered is not None:
        logger.warning(
            "Multi-value %s '%s' — recovered '%s'",
            field_name, value, recovered
        )
        return recovered

    logger.warning("Invalid %s value '%s', defaulting to '%s'",
                    field_name, value, default)
    return default


def _validate_risk_flags(raw: str) -> str:
    flags = {f.strip().lower() for f in str(raw).split(";") if f.strip()}
    valid = flags & RISK_FLAGS
    invalid = flags - RISK_FLAGS
    if invalid:
        logger.warning("Removed invalid risk_flags: %s", invalid)
    if not valid or valid == {"none"}:
        return "none"
    valid.discard("none")  # "none" shouldn't mix with real flags
    return ";".join(sorted(valid))


def _validate_supporting_ids(raw: str, available_ids: list[str]) -> str:
    if str(raw).strip().lower() == "none":
        return "none"
    ids = [i.strip() for i in str(raw).split(";") if i.strip()]
    valid = [i for i in ids if i in available_ids ]
    if not valid:
        return "none"
    return ";".join(valid)


def _contains_injection_phrase(text: str) -> bool:
    lowered = str(text).lower()
    return any(phrase in lowered for phrase in INJECTION_PHRASES)


def _detect_injection_in_user_claim(user_claim: str) -> bool:
    return bool(user_claim) and _contains_injection_phrase(user_claim)


def _detect_injection_in_stage1(stage1_json: dict | None) -> bool:
    """Scan Stage 1 in_image_text fields for directive / injection content."""
    if not stage1_json:
        return False
    images = stage1_json.get("images")
    if not isinstance(images, list):
        return False
    for image in images:
        if not isinstance(image, dict):
            continue
        if _contains_injection_phrase(image.get("in_image_text", "")):
            return True
    return False


def _add_risk_flag(out: dict, flag: str) -> None:
    flags = {f.strip().lower() for f in str(out.get("risk_flags", "none")).split(";") if f.strip()}
    flags.discard("none")
    flags.add(flag)
    out["risk_flags"] = _validate_risk_flags(";".join(sorted(flags)))


def validate_output(
    raw_dict: dict,
    claim_object: str,
    image_ids: list[str],
    user_claim: str = "",
    stage1_json: dict | None = None,
) -> dict:
    """
    Apply all deterministic validation rules to the LLM's raw output dict.
    Returns a clean, schema-conformant dict ready to write to output.csv.
    """
    out = dict(raw_dict)  # don't mutate input

    # ── Boolean fields ──
    evidence_standard_met = _parse_bool(out.get("evidence_standard_met", False))
    valid_image = _parse_bool(out.get("valid_image", True))
    out["evidence_standard_met"] = evidence_standard_met
    out["valid_image"] = valid_image

    # ── Enum fields ──
    out["claim_status"] = _validate_enum(
        out.get("claim_status", "not_enough_information"),
        CLAIM_STATUS, "claim_status", "not_enough_information"
    )
    out["issue_type"] = _validate_enum(
        out.get("issue_type", "unknown"),
        ISSUE_TYPES, "issue_type", "unknown"
    )
    out["severity"] = _validate_enum(
        out.get("severity", "unknown"),
        SEVERITIES, "severity", "unknown"
    )

    # ── object_part — must be from the correct per-object enum ──
    allowed_parts = OBJECT_PARTS.get(claim_object, set())
    raw_part = str(out.get("object_part", "unknown")).strip().lower()
    if raw_part in allowed_parts:
        out["object_part"] = raw_part
    else:
        recovered = _recover_from_multivalue(raw_part, allowed_parts)
        if recovered is not None:
            logger.warning(
                "Multi-value object_part '%s' — recovered '%s'",
                raw_part, recovered
            )
            out["object_part"] = recovered
        else:
            if raw_part != "unknown":
                logger.warning(
                    "object_part '%s' not in %s enum, defaulting to 'unknown'",
                    raw_part, claim_object
                )
            out["object_part"] = "unknown"

    # ── Risk flags ──
    out["risk_flags"] = _validate_risk_flags(out.get("risk_flags", "none"))

    # ── Supporting image IDs ──
    out["supporting_image_ids"] = _validate_supporting_ids(
        out.get("supporting_image_ids", "none"), image_ids
    )

    # ── Ensure text fields are non-None strings ──
    for field in ("evidence_standard_met_reason", "claim_status_justification"):
        out[field] = str(out.get(field, "")).strip() or "No reason provided."

    # ── HARD INVARIANT 4: deterministic injection detection (no API) ──
    injection_detected = (
        _detect_injection_in_user_claim(user_claim)
        or _detect_injection_in_stage1(stage1_json)
    )
    if injection_detected:
        _add_risk_flag(out, "text_instruction_present")
        logger.info(
            "text_instruction_present added to risk_flags — injection phrase detected"
        )

    # ── HARD INVARIANT 1: evidence_standard_met=False → not_enough_information ──
    # Scoped to the "supported" branch only (CHANGED). The risk this guards
    # against is a false payout: a "supported" claim should never ride on
    # evidence the model itself flagged as insufficient. A "contradicted"
    # call carries no such risk — it's the model asserting it can see the
    # claimed part clearly enough to say nothing is wrong, or that something
    # else disqualifies the claim (wrong object, mismatch with history, etc).
    # Previously this rule fired regardless of claim_status, which meant a
    # correct "contradicted" call could get flattened into
    # "not_enough_information" just because a different field
    # (evidence_standard_met) was mispredicted — see case_005 in the eval
    # set: model correctly said "contradicted", but predicted
    # evidence_standard_met=False, and the old rule overwrote the correct
    # status as a side effect.
    if not evidence_standard_met and out["claim_status"] == "supported":
        logger.info(
            "Overriding claim_status '%s' → 'not_enough_information' "
            "(evidence_standard_met=False)",
            out["claim_status"]
        )
        out["claim_status"] = "not_enough_information"
        if out["supporting_image_ids"] != "none":
            logger.info("Overriding supporting_image_ids → 'none' (evidence_standard_met=False)")
            out["supporting_image_ids"] = "none"
        if out["severity"] not in ("none", "unknown"):
            out["severity"] = "unknown"

    # ── HARD INVARIANT 2: wrong_object → unknown/unknown/contradicted ──
    risk_flags_set = set(out["risk_flags"].split(";"))
    if "wrong_object" in risk_flags_set:
        if out["object_part"] != "unknown":
            logger.info("Overriding object_part → 'unknown' (wrong_object flag)")
            out["object_part"] = "unknown"
        if out["issue_type"] != "unknown":
            logger.info("Overriding issue_type → 'unknown' (wrong_object flag)")
            out["issue_type"] = "unknown"
        if out["claim_status"] != "contradicted":
            logger.info("Overriding claim_status → 'contradicted' (wrong_object flag)")
            out["claim_status"] = "contradicted"

    # ── HARD INVARIANT 3: issue_type=none + evidence visible → contradicted ──
    # issue_type=none means the claimed part IS visible and shows NO damage.
    if out["issue_type"] == "none" and evidence_standard_met:
        if out["claim_status"] == "supported":
            logger.info(
                "Overriding claim_status 'supported' → 'contradicted' "
                "(issue_type=none: visible part shows no damage)"
            )
            out["claim_status"] = "contradicted"
            out["severity"] = "none"
            out["supporting_image_ids"] = "none"

    # ── HARD INVARIANT 5: issue_type=unknown + claim_status=supported → not_enough_information ──
    # A claim cannot be "supported" without a positively identified issue
    # type — that's true whether the model genuinely couldn't tell (weak
    # evidence) OR an injection pushed it there. Both situations produce
    # the exact same unreliable signal: "supported" with nothing concrete
    # behind it. So this rule is intentionally NOT gated on
    # text_instruction_present — gating it on injection only would leave
    # every non-adversarial weak-evidence row uncorrected.
    #
    # NOTE: this rule is now much less likely to misfire on a row that
    # should actually be "supported", because issue_type goes through the
    # multi-value recovery above first — a real answer like "stain" buried
    # in "stain;sticky_keys" is no longer thrown away before reaching this
    # check.
    risk_flags_set = set(out["risk_flags"].split(";"))
    if out["issue_type"] == "unknown" and out["claim_status"] == "supported":
        injection_note = (
            "Prompt injection detected in claim text or image. "
            if "text_instruction_present" in risk_flags_set else ""
        )
        logger.info(
            "Overriding claim_status 'supported' → 'not_enough_information' "
            "(issue_type=unknown — a claim cannot be supported without a known issue type)"
        )
        out["claim_status"] = "not_enough_information"
        out["severity"] = "unknown"
        out["supporting_image_ids"] = "none"
        out["claim_status_justification"] = (
            injection_note +
            "issue_type could not be determined from valid evidence; "
            "claim_status cannot be 'supported' without a known issue type."
        )

    # ── not_enough_information → no supporting images (master plan §8 rule 3) ──
    if out["claim_status"] == "not_enough_information" and out["supporting_image_ids"] != "none":
        out["supporting_image_ids"] = "none"

    # ── SOFT RULE: not_enough_information → severity should be unknown ──
    if out["claim_status"] == "not_enough_information" and out["severity"] not in ("none", "unknown"):
        out["severity"] = "unknown"

    return out


# ────────────────────────────────────────────────────────────────────────────
# Public entry point used by the pipeline
# ────────────────────────────────────────────────────────────────────────────

def parse_and_validate(
    raw_text: str,
    claim_object: str,
    image_ids: list[str],
    user_claim: str = "",
    stage1_json: dict | None = None,
) -> dict:
    """
    Parse raw LLM output text to dict, then validate.
    Raises ValueError only if JSON extraction fails (caller handles retry).
    """
    parsed = extract_json(raw_text)
    return validate_output(
        parsed, claim_object, image_ids,
        user_claim=user_claim, stage1_json=stage1_json,
    )
