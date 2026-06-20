"""
Evaluation harness — run against sample_claims.csv (20 labeled rows).

Usage (from repo root):
    python code/evaluation/main.py --provider gemini
    python code/evaluation/main.py --provider groq   # compare second strategy

Outputs:
    evaluation/evaluation_report.md   (human-readable, for submission)
    evaluation/scores.json            (machine-readable)

CHANGE LOG (this revision):
  - Restored the dynamic model_description fix (report no longer hardcodes
    "Llama-3.3-70b" — it reads whatever provider.py is actually configured
    with). This was dropped when this file got pasted back from an older copy.
  - Added the 3x3 claim_status confusion matrix the master plan (Section 10)
    calls the headline number. Built it WITHOUT sklearn: it's a 3x3 tally,
    adding a ~30MB dependency for that is more risk than it's worth for a
    hackathon submission that needs to "just run" in whatever environment
    re-executes it (yours or a judge's). If you already have scikit-learn
    in requirements.txt and prefer it, swap _build_confusion_matrix's body
    for sklearn.metrics.confusion_matrix — the markdown-table step downstream
    doesn't care which one produced the counts.
  - Critical ordering fix: the matrix is now built and folded into `lines`
    BEFORE the report file is opened and written. The previous attempt
    computed the matrix AFTER the `with open(...) as f: f.write(...)` block
    had already closed the file — it ran with no error, but the matrix was
    never written anywhere.
  - Confusion matrix counts are also stored in the JSON summary
    (scores_{provider}.json) under "confusion_matrix", not just the markdown.
"""

import json
import logging
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))

from config import OUTPUT_COLUMNS
from data_loader import load_claims
from pipeline import process_claim
from provider import get_provider

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s - %(message)s")  # FIXED: removed — (em dash) for safe Windows encoding
logger = logging.getLogger(__name__)

EVAL_DIR = "evaluation"
CLAIM_STATUS_LABELS = ["supported", "contradicted", "not_enough_information"]


# ─────────────────────────────────────────────────────────────────────────────
# Scoring helpers
# ─────────────────────────────────────────────────────────────────────────────

def exact_match(pred, gold) -> bool:
    return str(pred).strip().lower() == str(gold).strip().lower()


def bool_match(pred, gold) -> bool:
    def to_bool(v):
        return str(v).strip().lower() in ("true", "1", "yes")
    return to_bool(pred) == to_bool(gold)


def set_f1(pred_str: str, gold_str: str) -> float:
    """F1 for semicolon-separated multi-value fields (risk_flags, supporting_image_ids)."""
    pred_set = {x.strip().lower() for x in str(pred_str).split(";") if x.strip()}
    gold_set = {x.strip().lower() for x in str(gold_str).split(";") if x.strip()}
    if not gold_set and not pred_set:
        return 1.0
    if not gold_set or not pred_set:
        return 0.0
    intersection = pred_set & gold_set
    precision = len(intersection) / len(pred_set)
    recall = len(intersection) / len(gold_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _describe_provider(provider) -> str:
    """
    Human-readable description of which model(s) actually produced this run's
    predictions, read directly off the provider instance. Replaces a
    previously-hardcoded string that went stale the moment provider.py's
    TEXT_MODEL changed.
    """
    vision_model = getattr(provider, "VISION_MODEL", None)
    text_model = getattr(provider, "TEXT_MODEL", None)
    if vision_model is None and text_model is None:
        single = getattr(provider, "model", "unknown-model")
        return f"{single} (single multimodal model for both stages)"
    vision_model = vision_model or "unknown-vision-model"
    text_model = text_model or "unknown-text-model"
    if vision_model == text_model:
        return f"{vision_model} (single model for both stages)"
    return f"{vision_model} (vision/perception) + {text_model} (text/decision)"


def _build_confusion_matrix(per_claim: list, labels: list[str]) -> dict[str, dict[str, int]]:
    """
    3x3 (or NxN) confusion matrix for claim_status: counts[true_label][pred_label].
    Pure Python, no sklearn dependency — this is a small enough tally that adding
    a heavy ML library for it isn't worth the install-time risk on a submission
    that needs to run cleanly in someone else's environment.

    Any row whose gold/pred value falls outside `labels` (shouldn't happen —
    validator.py guarantees claim_status is always one of the three enum
    values — but defensive anyway) is skipped and counted separately so totals
    are still auditable instead of silently dropped.
    """
    counts = {t: {p: 0 for p in labels} for t in labels}
    skipped = 0
    for row in per_claim:
        true_v = str(row.get("gold_claim_status", "")).strip().lower()
        pred_v = str(row.get("pred_claim_status", "")).strip().lower()
        if true_v in counts and pred_v in counts[true_v]:
            counts[true_v][pred_v] += 1
        else:
            skipped += 1
    if skipped:
        logger.warning(
            "Confusion matrix: %d row(s) had a claim_status outside %s and were excluded",
            skipped, labels
        )
    return counts


def _confusion_matrix_markdown(counts: dict[str, dict[str, int]], labels: list[str]) -> list[str]:
    """Render the confusion matrix dict as a markdown table (list of lines)."""
    header = "|  | " + " | ".join(f"Pred: `{l}`" for l in labels) + " |"
    sep = "|---|" + "|".join(["---"] * len(labels)) + "|"
    lines = [header, sep]
    for t in labels:
        row_vals = " | ".join(str(counts[t][p]) for p in labels)
        lines.append(f"| **True: `{t}`** | {row_vals} |")
    correct = sum(counts[l][l] for l in labels)
    total = sum(sum(counts[t].values()) for t in labels)
    if total:
        lines.append(f"\n*Diagonal (correct) = {correct}/{total} = {correct/total:.1%}*")
    return lines


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(provider_name: str, mode: str = "two_stage") -> dict:
    load_dotenv()
    repo_root = os.path.abspath(".")
    claims = load_claims(repo_root, use_sample=True)
    provider = get_provider(provider_name)
    model_description = _describe_provider(provider)

    results = []
    start = time.time()

    for i, claim in enumerate(claims, 1):
        logger.info("[%d/20] %s", i, claim.case_id)
        pred = process_claim(claim, provider, mode=mode)
        gold = claim.expected or {}
        results.append((claim, pred, gold))

    elapsed = time.time() - start

    # -- Per-field scoring --
    exact_fields = ["claim_status", "issue_type", "object_part", "severity"]
    bool_fields  = ["evidence_standard_met", "valid_image"]
    set_fields   = ["risk_flags", "supporting_image_ids"]

    scores = {f: [] for f in exact_fields + bool_fields + set_fields}
    per_claim = []
    mismatches = []

    for claim, pred, gold in results:
        row = {"case_id": claim.case_id, "user_id": claim.user_id}
        all_correct = True
        for f in exact_fields:
            ok = exact_match(pred.get(f, ""), gold.get(f, ""))
            scores[f].append(1.0 if ok else 0.0)
            row[f"pred_{f}"] = pred.get(f)
            row[f"gold_{f}"] = gold.get(f)
            row[f"ok_{f}"] = ok
            if not ok:
                all_correct = False
        for f in bool_fields:
            ok = bool_match(pred.get(f, ""), gold.get(f, ""))
            scores[f].append(1.0 if ok else 0.0)
            row[f"pred_{f}"] = pred.get(f)
            row[f"gold_{f}"] = gold.get(f)
            row[f"ok_{f}"] = ok
            if not ok:
                all_correct = False
        for f in set_fields:
            f1 = set_f1(pred.get(f, "none"), gold.get(f, "none"))
            scores[f].append(f1)
            row[f"pred_{f}"] = pred.get(f)
            row[f"gold_{f}"] = gold.get(f)
            row[f"f1_{f}"] = round(f1, 3)
            if f1 < 1.0:
                all_correct = False
        per_claim.append(row)
        if not all_correct:
            mismatches.append(row)

    avg_scores = {f: round(sum(v) / len(v), 3) for f, v in scores.items()}
    confusion_matrix = _build_confusion_matrix(per_claim, CLAIM_STATUS_LABELS)

    summary = {
        "provider": provider_name,
        "model_description": model_description,
        "mode": mode,
        "n_claims": len(results),
        "elapsed_sec": round(elapsed, 1),
        "sec_per_claim": round(elapsed / len(results), 1),
        "scores": avg_scores,
        "n_mismatches": len(mismatches),
        "confusion_matrix": confusion_matrix,
    }

    return summary, per_claim, mismatches


# ─────────────────────────────────────────────────────────────────────────────
# Report writer
# ─────────────────────────────────────────────────────────────────────────────

def write_report(summary: dict, per_claim: list, mismatches: list,
                 provider_name: str) -> None:
    os.makedirs(EVAL_DIR, exist_ok=True)

    # JSON scores (now includes confusion_matrix — built in evaluate())
    scores_path = os.path.join(EVAL_DIR, f"scores_{provider_name}.json")
    with open(scores_path, "w", encoding="utf-8") as f:  # FIXED: added encoding="utf-8"
        json.dump(summary, f, indent=2)

    # Markdown report
    report_path = os.path.join(EVAL_DIR, "evaluation_report.md")
    s = summary["scores"]
    model_description = summary.get("model_description", "unknown model configuration")
    lines = [
        "# Evaluation Report - Multi-Modal Evidence Review",
        f"\n**Provider:** {summary['provider']} | **Mode:** {summary['mode']}",
        f"**Model(s) used this run:** {model_description}",
        f"**Claims evaluated:** {summary['n_claims']} (sample_claims.csv, 20 labeled rows)",
        f"**Runtime:** {summary['elapsed_sec']}s ({summary['sec_per_claim']}s/claim avg)\n",
        "## Field-level accuracy\n",
        "| Field | Score | Type |",
        "|---|---|---|",
    ]
    for f, score in s.items():
        metric = "Set-F1" if f in ("risk_flags", "supporting_image_ids") else "Exact-match / Bool-acc"
        lines.append(f"| `{f}` | {score:.1%} | {metric} |")

    lines += [
        f"\n**Claim-status accuracy:** {s['claim_status']:.1%}  <-- headline metric",  # FIXED: replaced <- (Unicode arrow) with <--
    ]

    # ── 3x3 confusion matrix for claim_status — placed right after the headline
    # number per master plan §10 ("your single most important number; lead
    # with it in the report"). Built BEFORE the file is opened/written below,
    # unlike the previous attempt where it was computed after the file handle
    # had already closed and never made it into `lines` at all.
    lines.append("\n## Confusion Matrix — claim_status (headline metric)\n")
    cm = summary.get("confusion_matrix") or _build_confusion_matrix(per_claim, CLAIM_STATUS_LABELS)
    lines.extend(_confusion_matrix_markdown(cm, CLAIM_STATUS_LABELS))

    lines += [
        f"\n**Mismatching claims:** {summary['n_mismatches']}/{summary['n_claims']}\n",
        "## Per-mismatch diagnosis\n",
    ]
    for row in mismatches:
        cid = row["case_id"]
        lines.append(f"### {cid}")
        for f in ("claim_status", "issue_type", "object_part", "severity",
                  "evidence_standard_met", "valid_image"):
            key = f"ok_{f}"
            if key in row and not row[key]:
                lines.append(
                    f"- **{f}**: predicted `{row.get(f'pred_{f}')}` "
                    f"vs expected `{row.get(f'gold_{f}')}`"
                )
        for f in ("risk_flags", "supporting_image_ids"):
            key = f"f1_{f}"
            if key in row and row[key] < 1.0:
                lines.append(
                    f"- **{f}** F1={row[key]:.2f}: "
                    f"predicted `{row.get(f'pred_{f}')}` "
                    f"vs expected `{row.get(f'gold_{f}')}`"
                )
        lines.append("")

    lines += [
        "## Operational analysis\n",
        "### Cost",
        f"- **Models used:** {model_description}",
        "- **Total calls:** ~20 (sample) x 2 stages = 40 API calls",
        "- **Estimated cost at free tier:** $0.00 - well within Groq free quotas",
        "- **Illustrative production cost** (at ~$0.15/M tokens): "
          "~40 calls x ~1.5K tokens avg ~= 60K tokens ~= $0.01 per full sample run",
        "",
        "### Latency",
        f"- **Actual runtime this run:** {summary['elapsed_sec']}s for {summary['n_claims']} claims",
        "- **Inter-call sleep:** 4s (to stay within free tier RPM limits)",
        "- **Production path:** remove sleep, add real concurrency -> ~2-5s/claim",
        "",
        "### Rate limit strategy",
        "- Sequential calls with 4s sleep -> effective rate ~15 RPM (free tier ceiling)",
        "- Exponential backoff (base=2, +/-30% jitter) on HTTP 429",
        "- On-disk SHA256 cache: repeated dev runs cost 0 extra API calls "
          "(NOTE: cache key includes the model name — switching models forces "
          "fresh calls even for previously-seen claims)",
        "- One JSON-repair retry before falling back to safe defaults",
        "",
        "### Model comparison (Gemini vs Groq)",
        f"- This run used: {model_description}",
        "- Gemini 2.5 Flash Lite: tested as primary but hit 20 req/day free tier limit; "
          "also affected by standard key deprecation on June 19 2026",
        "- Recommendation: confirm the Groq model(s) above match your intended "
          "strategy before citing this report — model choice materially affects "
          "decision-stage quality, not just cost/speed.",
    ]

    with open(report_path, "w", encoding="utf-8") as f:  # FIXED: added encoding="utf-8"
        f.write("\n".join(lines))

    print(f"\n[OK] Scores -> {scores_path}")
    print(f"[OK] Report -> {report_path}")
    print(f"\nHeadline: claim_status accuracy = {s['claim_status']:.1%}")
    print(f"Model(s): {model_description}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--mode", choices=["two_stage", "single_call"], default="two_stage")
    args = parser.parse_args()

    summary, per_claim, mismatches = evaluate(args.provider, args.mode)
    write_report(summary, per_claim, mismatches, args.provider)
