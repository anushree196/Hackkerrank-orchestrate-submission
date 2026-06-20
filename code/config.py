"""
Schema constants and enums derived from problem_statement.md.
Single source of truth — import from here, never hardcode these strings elsewhere.
"""

CLAIM_OBJECTS = {"car", "laptop", "package"}

CLAIM_STATUS = {"supported", "contradicted", "not_enough_information"}

ISSUE_TYPES = {
    "dent", "scratch", "crack", "glass_shatter", "broken_part",
    "missing_part", "torn_packaging", "crushed_packaging",
    "water_damage", "stain", "none", "unknown"
}

OBJECT_PARTS = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender",
        "quarter_panel", "body", "unknown"
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid",
        "corner", "port", "base", "body", "unknown"
    },
    "package": {
        "box", "package_corner", "package_side", "seal",
        "label", "contents", "item", "unknown"
    },
}

RISK_FLAGS = {
    "none", "blurry_image", "cropped_or_obstructed", "low_light_or_glare",
    "wrong_angle", "wrong_object", "wrong_object_part", "damage_not_visible",
    "claim_mismatch", "possible_manipulation", "non_original_image",
    "text_instruction_present", "user_history_risk", "manual_review_required"
}

SEVERITIES = {"none", "low", "medium", "high", "unknown"}

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity"
]

# Repo-relative paths
DATASET_DIR = "dataset"
IMAGES_DIR = "dataset/images"
CLAIMS_CSV = "dataset/claims.csv"
SAMPLE_CLAIMS_CSV = "dataset/sample_claims.csv"
USER_HISTORY_CSV = "dataset/user_history.csv"
EVIDENCE_REQ_CSV = "dataset/evidence_requirements.csv"
OUTPUT_CSV = "dataset/output.csv"

# Image preprocessing settings
IMAGE_MAX_EDGE_PX = 1280
IMAGE_JPEG_QUALITY = 85

# LLM settings
DEFAULT_MAX_TOKENS = 350
INTER_CALL_SLEEP_SEC = 4      # keeps well under free-tier RPM limits
MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2        # exponential backoff multiplier
