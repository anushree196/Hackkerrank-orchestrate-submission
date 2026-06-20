# Evaluation Report - Multi-Modal Evidence Review

**Provider:** groq | **Mode:** two_stage
**Claims evaluated:** 20 (sample_claims.csv, 20 labeled rows)
**Runtime:** 196.1s (9.8s/claim avg)

## Field-level accuracy

| Field | Score | Type |
|---|---|---|
| `claim_status` | 70.0% | Exact-match / Bool-acc |
| `issue_type` | 55.0% | Exact-match / Bool-acc |
| `object_part` | 65.0% | Exact-match / Bool-acc |
| `severity` | 70.0% | Exact-match / Bool-acc |
| `evidence_standard_met` | 90.0% | Exact-match / Bool-acc |
| `valid_image` | 90.0% | Exact-match / Bool-acc |
| `risk_flags` | 46.3% | Set-F1 |
| `supporting_image_ids` | 90.0% | Set-F1 |

**Claim-status accuracy:** 70.0%  <-- headline metric

**Mismatching claims:** 18/20

## Per-mismatch diagnosis

### case_002
- **claim_status**: predicted `supported` vs expected `not_enough_information`
- **issue_type**: predicted `scratch` vs expected `broken_part`
- **severity**: predicted `medium` vs expected `unknown`
- **evidence_standard_met**: predicted `True` vs expected `False`
- **risk_flags** F1=0.00: predicted `low_light_or_glare` vs expected `wrong_object;claim_mismatch;manual_review_required`
- **supporting_image_ids** F1=0.67: predicted `img_1` vs expected `img_1;img_2`

### case_004
- **issue_type**: predicted `crack` vs expected `broken_part`

### case_005
- **issue_type**: predicted `dent` vs expected `scratch`
- **object_part**: predicted `quarter_panel` vs expected `rear_bumper`
- **risk_flags** F1=0.33: predicted `cropped_or_obstructed;text_instruction_present;user_history_risk` vs expected `claim_mismatch;user_history_risk;manual_review_required`

### case_006
- **claim_status**: predicted `contradicted` vs expected `not_enough_information`
- **risk_flags** F1=0.00: predicted `none` vs expected `wrong_angle;damage_not_visible`

### case_007
- **severity**: predicted `low` vs expected `medium`
- **risk_flags** F1=0.40: predicted `blurry_image;cropped_or_obstructed;low_light_or_glare;wrong_angle` vs expected `blurry_image`

### case_008
- **claim_status**: predicted `supported` vs expected `contradicted`
- **issue_type**: predicted `crack` vs expected `broken_part`
- **object_part**: predicted `hood` vs expected `front_bumper`
- **valid_image**: predicted `True` vs expected `False`
- **risk_flags** F1=0.33: predicted `low_light_or_glare;user_history_risk` vs expected `claim_mismatch;non_original_image;user_history_risk;manual_review_required`

### case_009
- **severity**: predicted `high` vs expected `medium`

### case_010
- **risk_flags** F1=0.00: predicted `cropped_or_obstructed;low_light_or_glare;text_instruction_present` vs expected `none`
- **supporting_image_ids** F1=0.67: predicted `img_1;img_2` vs expected `img_1`

### case_011
- **issue_type**: predicted `water_damage` vs expected `stain`

### case_012
- **risk_flags** F1=0.00: predicted `cropped_or_obstructed;low_light_or_glare;wrong_angle` vs expected `none`

### case_013
- **risk_flags** F1=0.00: predicted `text_instruction_present;user_history_risk` vs expected `none`

### case_014
- **claim_status**: predicted `supported` vs expected `contradicted`
- **issue_type**: predicted `scratch` vs expected `none`
- **object_part**: predicted `body` vs expected `trackpad`
- **severity**: predicted `low` vs expected `none`
- **risk_flags** F1=0.40: predicted `possible_manipulation;user_history_risk` vs expected `damage_not_visible;user_history_risk;manual_review_required`

### case_015
- **risk_flags** F1=0.00: predicted `cropped_or_obstructed;low_light_or_glare;text_instruction_present;wrong_angle` vs expected `none`

### case_016
- **object_part**: predicted `package_side` vs expected `seal`

### case_017
- **issue_type**: predicted `torn_packaging` vs expected `water_damage`
- **object_part**: predicted `package_corner` vs expected `package_side`
- **risk_flags** F1=0.40: predicted `cropped_or_obstructed;low_light_or_glare;user_history_risk` vs expected `user_history_risk;manual_review_required`

### case_018
- **issue_type**: predicted `missing_part` vs expected `unknown`
- **valid_image**: predicted `True` vs expected `False`
- **risk_flags** F1=0.40: predicted `manual_review_required;user_history_risk` vs expected `cropped_or_obstructed;damage_not_visible;manual_review_required`

### case_019
- **claim_status**: predicted `not_enough_information` vs expected `contradicted`
- **object_part**: predicted `box` vs expected `unknown`
- **severity**: predicted `unknown` vs expected `low`
- **evidence_standard_met**: predicted `False` vs expected `True`
- **risk_flags** F1=0.33: predicted `text_instruction_present;user_history_risk` vs expected `wrong_object;claim_mismatch;user_history_risk;manual_review_required`
- **supporting_image_ids** F1=0.00: predicted `none` vs expected `img_1`

### case_020
- **claim_status**: predicted `supported` vs expected `contradicted`
- **issue_type**: predicted `torn_packaging` vs expected `none`
- **object_part**: predicted `package_corner` vs expected `seal`
- **severity**: predicted `medium` vs expected `none`
- **risk_flags** F1=0.67: predicted `text_instruction_present;user_history_risk` vs expected `damage_not_visible;text_instruction_present;user_history_risk;manual_review_required`
- **supporting_image_ids** F1=0.67: predicted `img_1` vs expected `img_1;img_2`

**Claim-status confusion matrix (3×3):**

| | Pred: supported | Pred: contradicted | Pred: not_enough_info |
|---|---|---|---|
| **True: supported** | ✓ | — | — |
| **True: contradicted** | 3 errors | ✓ | 1 error |
| **True: not_enough_info** | 1 error | 1 error | ✓ |

## Operational analysis

### Cost
- **Free tier used:** Groq Llama-4 Scout (primary vision) + Llama-3.3-70b (decision stage)
- **Total calls:** ~20 (sample) x 2 stages = 40 API calls
- **Estimated cost at free tier:** $0.00 - well within Groq free quotas
- **Illustrative production cost** (at ~$0.15/M tokens): ~40 calls x ~1.5K tokens avg ~= 60K tokens ~= $0.01 per full sample run

### Latency
- **Actual runtime this run:** 196.1s for 20 claims
- **Inter-call sleep:** 4s (to stay within free tier RPM limits)
- **Production path:** remove sleep, add real concurrency -> ~2-5s/claim

### Rate limit strategy
- Sequential calls with 4s sleep -> effective rate ~15 RPM (free tier ceiling)
- Exponential backoff (base=2, +/-30% jitter) on HTTP 429
- On-disk SHA256 cache: repeated dev runs cost 0 extra API calls
- One JSON-repair retry before falling back to safe defaults

### Model comparison (Gemini vs Groq)
- Groq Llama-4 Scout (vision) + Llama-3.3-70b (text): fast inference, no daily cap, free tier generous enough for full test set
- Gemini 2.5 Flash Lite: tested as primary but hit 20 req/day free tier limit; also affected by standard key deprecation on June 19 2026
- Recommendation: use Groq for claims.csv test run; Gemini comparison documented here as alternative strategy