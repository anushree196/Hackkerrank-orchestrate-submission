"""
Main entry point.

Usage (from repo root):
    python code/main.py                          # run on test set, Gemini two-stage
    python code/main.py --mode single_call       # Option A fallback
    python code/main.py --provider groq          # use Groq instead
    python code/main.py --sample                 # run on sample set (calibration)
    python code/main.py --dry-run                # load data only, no API calls

Output: dataset/output.csv
"""

import argparse
import logging
import os
import sys
import time

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(__file__))

from config import OUTPUT_COLUMNS, OUTPUT_CSV
from data_loader import load_claims
from pipeline import process_claim
from provider import get_provider

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)


def _restore_rel_path(abs_path: str, repo_root: str) -> str:
    """Convert absolute image path back to CSV-relative form (images/...)."""
    dataset_prefix = os.path.join(repo_root, "dataset") + os.sep
    rel = abs_path.replace(dataset_prefix, "")
    return rel.replace("\\", "/")


def build_output_row(claim, result: dict, repo_root: str) -> dict:
    rel_paths = ";".join(_restore_rel_path(p, repo_root) for p in claim.image_paths)
    return {
        "user_id": claim.user_id,
        "image_paths": rel_paths,
        "user_claim": claim.user_claim,
        "claim_object": claim.claim_object,
        "evidence_standard_met": result["evidence_standard_met"],
        "evidence_standard_met_reason": result["evidence_standard_met_reason"],
        "risk_flags": result["risk_flags"],
        "issue_type": result["issue_type"],
        "object_part": result["object_part"],
        "claim_status": result["claim_status"],
        "claim_status_justification": result["claim_status_justification"],
        "supporting_image_ids": result["supporting_image_ids"],
        "valid_image": result["valid_image"],
        "severity": result["severity"],
    }


def main():
    load_dotenv()

    parser = argparse.ArgumentParser(description="Multi-Modal Evidence Review Pipeline")
    parser.add_argument("--provider", choices=["gemini", "groq"], default="gemini")
    parser.add_argument("--mode", choices=["two_stage", "single_call"], default="two_stage")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = os.path.abspath(".")
    claims = load_claims(repo_root, use_sample=args.sample)
    logger.info("Loaded %d claims | provider=%s | mode=%s",
                len(claims), args.provider, args.mode)

    if args.dry_run:
        for c in claims:
            print(f"  {c.case_id:20s} | user={c.user_id} | obj={c.claim_object} "
                  f"| imgs={len(c.image_paths)}")
        print(f"\nTotal: {len(claims)} claims  (no API calls made)")
        return

    provider = get_provider(args.provider)
    rows = []
    start = time.time()

    for i, claim in enumerate(claims, 1):
        logger.info("[%d/%d] %s", i, len(claims), claim.case_id)
        result = process_claim(claim, provider, mode=args.mode)
        rows.append(build_output_row(claim, result, repo_root))

    df = pd.DataFrame(rows, columns=OUTPUT_COLUMNS)
    out_path = os.path.join(repo_root, OUTPUT_CSV)
    df.to_csv(out_path, index=False)

    elapsed = time.time() - start
    logger.info("Done! %d rows → %s in %.0fs (%.1fs/claim)",
                len(rows), out_path, elapsed, elapsed / len(rows))
    print(f"\n✓ output.csv → {out_path}")
    print(f"  {len(rows)} claims | {elapsed:.0f}s | {elapsed/len(rows):.1f}s/claim avg")


if __name__ == "__main__":
    main()
