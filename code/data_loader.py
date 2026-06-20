"""
Data loading layer.

Reads the four CSVs, joins them, and produces a list of Claim dataclasses
that the rest of the pipeline consumes.

Design choices:
- All paths in image_paths fields are relative to the repo root; callers
  pass repo_root so this module never cares about working directory.
- Defensive: missing files / unknown user_ids log a warning and add a
  risk hint, but never crash the batch (industry-ready behaviour).
- evidence_requirements.csv is loaded once as a list of dicts so Stage 2
  can look up the relevant rule(s) by (claim_object, issue_type/applies_to).
"""

import logging
import os
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from config import (
    CLAIMS_CSV, SAMPLE_CLAIMS_CSV, USER_HISTORY_CSV, EVIDENCE_REQ_CSV,
    CLAIM_OBJECTS,
)

logger = logging.getLogger(__name__)


@dataclass
class Claim:
    # Original input fields
    user_id: str
    image_paths: list[str]          # absolute paths, validated to exist
    user_claim: str
    claim_object: str               # "car" | "laptop" | "package"

    # Joined from user_history.csv
    history: dict = field(default_factory=dict)

    # Pre-resolved evidence requirements for this claim_object
    evidence_requirements: list[dict] = field(default_factory=list)

    # Pre-flight warnings that pre-date any LLM call
    preflight_warnings: list[str] = field(default_factory=list)

    # For sample set only: expected output (used by evaluator, None on test set)
    expected: Optional[dict] = None

    @property
    def case_id(self) -> str:
        """Derive the case folder name from the first image path."""
        if self.image_paths:
            parts = self.image_paths[0].replace("\\", "/").split("/")
            # Typical path: dataset/images/test/case_003/img_1.jpg
            for i, p in enumerate(parts):
                if p.startswith("case_"):
                    return p
        return self.user_id


def _parse_image_paths(raw: str, repo_root: str) -> tuple[list[str], list[str]]:
    """
    Split semicolon-delimited relative paths, resolve to absolute, and
    return (valid_paths, warnings).
    """
    valid, warnings = [], []
    for rel in raw.split(";"):
        rel = rel.strip()
        if not rel:
            continue
        # CSV paths are relative to dataset/ (e.g. "images/sample/case_001/img_1.jpg")
        abs_path = os.path.join(repo_root, "dataset", rel)
        if not os.path.exists(abs_path):
            warnings.append(f"image_not_found:{rel}")
            logger.warning("Image file not found: %s", abs_path)
        else:
            valid.append(abs_path)
    return valid, warnings


def load_claims(
    repo_root: str,
    use_sample: bool = False,
) -> list[Claim]:
    """
    Load claims.csv (or sample_claims.csv), join with user_history and
    evidence_requirements, return a list of Claim objects.

    Args:
        repo_root: absolute path to the cloned repo root.
        use_sample: if True, load sample_claims.csv (has expected output cols);
                    if False, load claims.csv (input only).
    """
    csv_path = os.path.join(
        repo_root,
        SAMPLE_CLAIMS_CSV if use_sample else CLAIMS_CSV
    )
    claims_df = pd.read_csv(csv_path)

    # Load user history — index by user_id for O(1) lookup
    history_df = pd.read_csv(os.path.join(repo_root, USER_HISTORY_CSV))
    history_df = history_df.set_index("user_id")
    history_map = history_df.to_dict(orient="index")

    # Load evidence requirements
    evidence_df = pd.read_csv(os.path.join(repo_root, EVIDENCE_REQ_CSV))
    evidence_records = evidence_df.to_dict(orient="records")

    # Columns that are part of "expected output" in sample_claims.csv
    input_cols = {"user_id", "image_paths", "user_claim", "claim_object"}
    expected_cols = [c for c in claims_df.columns if c not in input_cols]

    result = []
    for _, row in claims_df.iterrows():
        user_id = str(row["user_id"])
        raw_paths = str(row.get("image_paths", ""))
        user_claim = str(row.get("user_claim", ""))
        claim_object = str(row.get("claim_object", "")).lower().strip()

        warnings = []

        # Validate claim_object
        if claim_object not in CLAIM_OBJECTS:
            warnings.append(f"unknown_claim_object:{claim_object}")
            logger.warning("Unknown claim_object '%s' for user %s", claim_object, user_id)

        # Resolve image paths
        image_paths, path_warnings = _parse_image_paths(raw_paths, repo_root)
        warnings.extend(path_warnings)

        # Look up user history
        history = {}
        if user_id in history_map:
            history = {k: v for k, v in history_map[user_id].items()
                       if pd.notna(v)}
        else:
            warnings.append("user_id_not_in_history")
            logger.warning("user_id %s not found in user_history.csv", user_id)

        # Filter evidence requirements for this object type
        obj_requirements = [
            r for r in evidence_records
            if str(r.get("claim_object", "")).lower() == claim_object
            or str(r.get("claim_object", "")).lower() == "all"
        ]

        # Build expected output dict for sample set
        expected = None
        if use_sample and expected_cols:
            expected = {c: row.get(c) for c in expected_cols}

        result.append(Claim(
            user_id=user_id,
            image_paths=image_paths,
            user_claim=user_claim,
            claim_object=claim_object,
            history=history,
            evidence_requirements=obj_requirements,
            preflight_warnings=warnings,
            expected=expected,
        ))

    logger.info("Loaded %d claims from %s", len(result), csv_path)
    return result


if __name__ == "__main__":
    # Quick smoke-test: python -m code.data_loader (from repo root)
    import sys
    logging.basicConfig(level=logging.INFO)
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    sample = load_claims(repo, use_sample=True)
    test = load_claims(repo, use_sample=False)
    print(f"Sample claims: {len(sample)}")
    print(f"Test claims:   {len(test)}")
    print("\nFirst sample claim:")
    c = sample[0]
    print(f"  user_id={c.user_id}  object={c.claim_object}  case={c.case_id}")
    print(f"  images={[os.path.basename(p) for p in c.image_paths]}")
    print(f"  history keys={list(c.history.keys())}")
    print(f"  evidence rules={len(c.evidence_requirements)}")
    print(f"  preflight_warnings={c.preflight_warnings}")
    if c.expected:
        print(f"  expected claim_status={c.expected.get('claim_status')}")
