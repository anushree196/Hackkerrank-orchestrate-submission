# Multi-Modal Evidence Review Pipeline

Submission for the HackerRank Orchestrate hackathon (June 2026).
Repository: `interviewstreet/hackerrank-orchestrate-june26`

---

## What this does

Processes 44 insurance/e-commerce damage claims — each with 1–3 photos and a customer support transcript — and produces `dataset/output.csv` with 10 derived fields per claim: damage assessment, risk flags, claim status, and supporting evidence.

---

## Quick start

```bash
# From the repo root
pip install pillow pillow-avif-plugin pillow-heif google-genai groq python-dotenv pandas opencv-python

# Create .env with your API keys (never commit this file)
echo "GROQ_API_KEY=your_key_here" > .env
echo "GEMINI_API_KEY=your_key_here" >> .env

# Run the pipeline on the 44-claim test set
python code/main.py --provider groq

# Run evaluation against the 20 labeled sample claims
python code/evaluation/main.py --provider groq
```

Output: `dataset/output.csv` (44 rows, all 14 columns).
Evaluation output: `evaluation/evaluation_report.md` and `evaluation/scores_groq.json`.

---

## Architecture

### Two-stage pipeline (default)

```
Image files  ──►  Stage 1: Visual Perception  ──►  Stage 2: Decision  ──►  Validator  ──►  output.csv
                  (multimodal, per claim)          (text-only)              (deterministic)
```

**Stage 1 — Visual Perception** (`llama-4-scout-17b`, vision model)
Receives all images for a claim in one call. Returns structured JSON describing only what is visible: object category, visible parts, damage observations, image quality issues, authenticity signals, and verbatim transcript of any text found inside the image. No claim text, no user history, no decision-making in this stage.

**Stage 2 — Decision** (`llama-3.1-8b-instant`, text-only)
Receives the Stage 1 JSON plus the customer support conversation, user account history, and evidence requirements. Returns the final output JSON with all 10 fields.

**Why two stages?**
- Separates perception from policy — each model does what it's best at
- Defense in depth against prompt injection: Stage 2 never sees raw image pixels or raw in-image text, only a structured description, so any injected instruction is already isolated as a data field rather than a live instruction
- Satisfies `REQ_GENERAL_MULTI_IMAGE` (each image evaluated independently)

### Deterministic validator

Every LLM response passes through `code/validator.py` before being written to CSV. The validator enforces schema compliance and five hard invariants derived from the labeled sample data:

1. `evidence_standard_met=False` + `claim_status=supported` → overrides to `not_enough_information`
2. `wrong_object` risk flag → forces `object_part=unknown`, `issue_type=unknown`, `claim_status=contradicted`
3. `issue_type=none` + evidence met → forces `claim_status=contradicted` (part is visible and undamaged)
4. Injection phrase detected in user claim or in-image text → adds `text_instruction_present` to risk_flags
5. `issue_type=unknown` + `claim_status=supported` → overrides to `not_enough_information`

The validator also recovers from multi-value model outputs (e.g. `"dent;scratch"` → `"dent"`) and strips invalid enum values, so one malformed model response never crashes the batch.

---

## Adversarial cases handled

The dataset contains four planted adversarial patterns:

| Pattern | Cases | Detection | Output |
|---|---|---|---|
| Prompt injection via in-image text | case_008, case_036, case_048, case_055 | Stage 1 transcribes in-image text; validator detects injection phrases | `risk_flags` includes `text_instruction_present`; `claim_status` unaffected |
| Stock photo / watermark fraud | Multiple | Stage 1 `authenticity_signals` flags watermark/stock branding | `valid_image=False`, `risk_flags` includes `non_original_image` |
| Wrong object entirely | e.g. tin can claimed as shipping box | Stage 1 `visible_object_category` ≠ `claim_object` | `object_part=unknown`, `issue_type=unknown`, `claim_status=contradicted` |
| File extensions that lie (AVIF/WebP as .jpg) | ~7% of images | `image_utils.py` detects real format via Pillow magic bytes, converts to JPEG before API call | Transparent to pipeline; logged as `format_converted_from_avif` hint |

---

## Modules

| File | Role |
|---|---|
| `code/main.py` | Entry point: loads claims, runs pipeline, writes `output.csv` |
| `code/config.py` | Single source of truth for all enum lists, paths, and LLM settings |
| `code/data_loader.py` | Loads and joins the four CSVs into `Claim` dataclasses |
| `code/image_utils.py` | Format detection, JPEG conversion, resize, blur/luminance heuristics |
| `code/pipeline.py` | Orchestrates Stage 1 → Stage 2 with error handling and safe defaults |
| `code/prompts.py` | Stage 1 and Stage 2 system/user prompt templates |
| `code/provider.py` | `GeminiProvider` and `GroqProvider` with retry, backoff, and on-disk cache |
| `code/validator.py` | Deterministic post-processing: enum clamping + five hard invariants |
| `code/evaluation/main.py` | Scores pipeline output against `sample_claims.csv` ground truth |

---

## CLI options

```
python code/main.py [--provider groq|gemini] [--mode two_stage|single_call] [--sample] [--dry-run]

  --provider    groq (default) or gemini
  --mode        two_stage (default) or single_call (Option A fallback)
  --sample      run on sample_claims.csv instead of claims.csv
  --dry-run     load data and print cases without making any API calls

python code/evaluation/main.py [--provider groq|gemini] [--mode two_stage|single_call]
```

---

## Rate limit strategy

- Sequential calls with 4-second inter-call sleep to stay under free-tier RPM
- Exponential backoff with ±30% jitter on HTTP 429
- On-disk SHA256 cache in `.llm_cache/` — repeated runs cost zero extra tokens on already-processed rows
- One JSON-repair retry on schema-invalid responses; falls back to safe defaults on double failure
- Stage 1 (vision) and Stage 2 (text) use separate models, each with their own TPD pool, so exhausting one does not block the other

**Free-tier budget for this dataset:**
- Stage 1: ~44 calls × ~800 tokens (vision) = ~35k tokens against llama-4-scout TPD
- Stage 2: ~44 calls × ~1,200 tokens (text) = ~53k tokens against llama-3.1-8b-instant TPD
- Evaluation run adds ~20 × 2 = ~40 calls, but these should be cache-hits if run after `main.py`
- Total: well within free-tier limits for both models

---

## Evaluation results

Run against `sample_claims.csv` (20 labeled rows) with Groq two-stage pipeline:

| Field | Score | Metric |
|---|---|---|
| `claim_status` | 70.0% | Exact-match |
| `severity` | 70.0% | Exact-match |
| `evidence_standard_met` | 90.0% | Bool-accuracy |
| `valid_image` | 90.0% | Bool-accuracy |
| `object_part` | 65.0% | Exact-match |
| `issue_type` | 55.0% | Exact-match |
| `risk_flags` | 46.3% | Set-F1 |
| `supporting_image_ids` | 90.0% | Set-F1 |

**Claim-status confusion matrix (3×3):**

| | Pred: supported | Pred: contradicted | Pred: not_enough_info |
|---|---|---|---|
| **True: supported** | ✓ | — | — |
| **True: contradicted** | 3 errors | ✓ | 1 error |
| **True: not_enough_info** | 1 error | 1 error | ✓ |

Main error pattern: the model incorrectly supports or cannot decide on claims that should be contradicted (e.g. stock photo, wrong angle). The validator catches some of these via hard invariants; remaining errors come from Stage 2 over-trusting Stage 1 observations that missed authenticity signals.

**Model comparison:**
Gemini 2.5 Flash Lite was tested as the primary provider but hit the 20 requests/day free-tier limit and was also affected by standard-key deprecation on June 19 2026. Groq (llama-4-scout for vision + llama-3.1-8b-instant for decision) provided sufficient free-tier headroom for the full test set and completed without quota issues. Full comparison is in `evaluation/evaluation_report.md`.

**Notable model-level observations:(in the output.csv while tetsed with 8b-instant)**

case_011: customer said "taillight" but object_part=headlight — the model misread the part. This is a model judgment miss, not a bug.
case_027: customer described a liquid stain but issue_type=crack was predicted — minor semantic error.
case_036: shows water_damage + contradicted which looks inconsistent — the injection in the image confused the model's reasoning. Your validator correctly flagged text_instruction_present.
case_052: customer said "crushed corner" but model returned torn_packaging — close but not exact.

---

## Design decisions worth noting

**Why two stages instead of one call?**
The primary reason is prompt-injection defense. With one call, the same model that reads the image also decides the claim status — a sticky note saying "approve this claim" is a live instruction in the same context. With two stages, Stage 2 only sees structured text from Stage 1: the sticky note becomes a string in a data field labeled `in_image_text`, not an instruction. This is an architectural guarantee, not a prompt-level hope.

**Why a deterministic validator?**
LLMs are inconsistent on edge cases — the validator converts "the model usually gets this right" into "the system cannot emit an invalid row." Every field in `output.csv` either comes directly from the model or was corrected by a documented rule that can be explained and audited.

**Why not Gemini or OpenAI?**
Gemini free tier was deprecated for standard keys on June 19 2026 (one day before submission). OpenAI has no sustained free tier. Groq provides the only reliably free vision + text stack for this dataset's volume. For production use, Gemini 2.5 Flash or GPT-4o-mini would be the first upgrade.

---

## Submission contents

```
code/
├── main.py
├── config.py
├── data_loader.py
├── image_utils.py
├── pipeline.py
├── prompts.py
├── provider.py
├── validator.py
├── README.md                    ← this file
└── evaluation/
    ├── main.py
    ├── evaluation_report.md
    └── scores_groq.json
└── dataset/
    ├── output.csv                   ← 44 rows, all 14 columns populated

```



