# CMUL8 Invoice Understanding & Extraction (INV-CDIP)

End-to-end, reproducible invoice field extraction and human-in-the-loop review pipeline on the 350-document **INV-CDIP** dataset (`salesforce/inv-cdip`), built strictly within the single-T4 GPU and <= 4B parameter constraints.

## 1. Split Discipline & Chosen Fields
- **Frozen Split ([`artifacts/split_manifest.json`](artifacts/split_manifest.json) | [Rationale](artifacts/split_rationale.md)):** 200 dev / 150 test / 350 total, stratified by metadata near-duplicate clusters without inspecting test annotations, frozen on Day 1 (commit `cee6890`, untouched through test).
- **Manifest SHA-256:** `591ee76a6c5dc27aa0b03c62da88243420f87493035e39b9cefe4ddd707941ab`
- **Split Enforcement:** `load_frozen_split()` and `assert_only_split()` in [`src/invoice_extract/split.py`](src/invoice_extract/split.py) block any cross-split IDs and verify counts (200 dev, 150 test, 350 unique, zero overlap) on every run.
- **Pre-Test Freeze Commit:** `2b62935` (all code, dev outputs, and Label Studio review committed and pushed strictly before evaluating the 150-doc test split).
- **Chosen Fields (6 of 7 — [`artifacts/chosen_fields.json`](artifacts/chosen_fields.json)):** `invoice_number`, `purchase_order_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax` — selected to cover high-frequency header identifiers, dates, and financial totals while avoiding redundant `amount_due`/`total_amount` ambiguity.

## 2. Hardware, Prerequisites & Model Cards
- **Python & Environment:** Python `>=3.11,<3.13` managed via `uv` ([`pyproject.toml`](pyproject.toml) + [`uv.lock`](uv.lock)).
- **System Dependencies:** `tesseract-ocr` (`sudo apt-get install -y tesseract-ocr`).
- **Hardware:** CPU only for Baseline & Improved v2; single NVIDIA Tesla T4 (16 GB VRAM, `CUDA_VISIBLE_DEVICES=0`, `float16`) for `Qwen/Qwen2.5-VL-3B-Instruct`. No paid APIs or credits used.

| System | Architecture / Version | Total Parameters | License | Hardware & Precision |
|---|---|---:|---|---|
| **Baseline** | `baseline_tesseract_rules_v1` (Tesseract OCR + regex/anchor heuristics) | 0 | Apache-2.0 | CPU only |
| **Improved v2 (Dev)** | `improved_layout_reranker_v2` (14 layout/proximity features + LogisticRegression + 5-fold CV per-field thresholds) | 90 | BSD-3-Clause + Apache-2.0 | CPU only |
| **Final VLM** | `Qwen/Qwen2.5-VL-3B-Instruct` + Tesseract OCR pixel-box grounding (`qwen2_5_vl_3b_tesseract_grounded_v1`) | **3,754,622,976** (<= 4B cap) | **Apache-2.0** | Single Tesla T4 (`CUDA_VISIBLE_DEVICES=0`), `float16`, ~7.47 GB peak VRAM |

## 3. Results Summary

### Development Set (200 / 200 Docs, 0 Failures)
| Model | Value P | Value R | **Value F1** | Joint Value+Box F1 (`IoU >= 0.50`) | Runtime | Peak CPU / GPU |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (`baseline_tesseract_rules_v1`) | 0.4250 | 0.3748 | **0.3983** | 0.2053 | 318.5s | 37.9 MB / 0 MB |
| Improved v2 (`improved_layout_reranker_v2`) | 0.5705 | 0.4322 | **0.4918** | 0.3230 | 21.6s (cached OCR) | 17.5 MB / 0 MB |
| **Final VLM (`Qwen2.5-VL-3B-Instruct`)** | 0.6300 | 0.8772 | **0.7333** | **0.4298** | 1017.7s | - / 7,480.7 MB |

### Held-Out Test Set (150 / 150 Docs, 0 Failures — Evaluated Once on Frozen Commit `2b62935`)
| Model | Value P | Value R | **Value F1** | Joint Value+Box P | Joint Value+Box R | **Joint F1 (`IoU >= 0.50`)** | Runtime | Peak CPU / GPU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`baseline_tesseract_rules_v1`) | 0.4192 | 0.3423 | **0.3768** | 0.1812 | 0.3210 | **0.2316** | 278.3s | 33.1 MB / 0 MB |
| **Final VLM (`Qwen2.5-VL-3B-Instruct`)** | 0.6305 | 0.8866 | **0.7369** (+36.0 pts) | 0.3461 | 0.4280 | **0.3827** (+15.1 pts) | 1362.2s | 97.3 MB / 7,466.4 MB |

### Per-Field Held-Out Test Breakdown (Baseline vs. Final Qwen2.5-VL-3B)
| Field | Baseline Val F1 | **Qwen Val F1** | Qwen Val P / R | Baseline Joint F1 | **Qwen Joint F1** |
|---|---:|---:|---:|---:|---:|
| `invoice_date` | 0.5089 | **0.9360** | 0.9267 / 0.9456 | 0.3817 | **0.6042** |
| `invoice_number` | 0.3897 | **0.8288** | 0.8067 / 0.8521 | 0.2410 | **0.3768** |
| `total_tax` | 0.5106 | **0.7606** | 0.6429 / 0.9310 | 0.2817 | **0.3478** |
| `total_amount` | 0.3277 | **0.7429** | 0.6276 / 0.9100 | 0.1390 | **0.2194** |
| `due_date` | 0.3922 | **0.4737** | 0.3103 / 1.0000 | 0.3279 | **0.4038** |
| `purchase_order_number` | 0.0909 | **0.3378** | 0.2315 / 0.6250 | 0.0816 | **0.1770** |

### Error Analysis, Recommendations & Next Steps
- **Generalization:** Held-out test Value F1 (`0.7369`) matches dev (`0.7333`), confirming zero overfitting or split leakage.
- **Where proposals work well vs. where manual review is needed:** `invoice_date` (`0.9360`), `invoice_number` (`0.8288`), `total_tax` (`0.7606`), and `total_amount` value (`0.7429`) are strong pre-fill candidates; `purchase_order_number` (`0.3378`) and `due_date` (`0.4737`) still need human verification because high recall (`1.0000` on `due_date`) trades off against lower precision on blank optional fields.
- **Box grounding gap on `total_amount` (`0.7429` Val F1 vs. `0.2194` Joint F1):** When the same amount appears in a line item/paragraph and on the bottom `Total` row, fuzzy OCR span matching can anchor onto the first occurrence rather than the bottom total—a failure mode directly fixed in Label Studio review.
- **Next steps:** Prompt Qwen2.5-VL for native `[x1, y1, x2, y2]` coordinates alongside values, and calibrate per-field confidence thresholds to suppress false positives on optional fields.

## 4. Human-in-the-Loop Label Studio Review
- Offline proposals ([`artifacts/dev_qwen_proposals.jsonl`](artifacts/dev_qwen_proposals.jsonl)) were converted via `inv-ls-import` into [`artifacts/ls_import_dev.json`](artifacts/ls_import_dev.json) (15 dev tasks) and imported into an isolated local Label Studio instance using [`evidence/label_studio_config.xml`](evidence/label_studio_config.xml).
- Human review across 6 tasks (`fflb0108`, `fgwd0023`, `fhfy0085`, `fhhh0144`, `fjmp0115`, `fqxk0189`) was exported to [`artifacts/ls_reviewed_dev.json`](artifacts/ls_reviewed_dev.json) and diffed via `inv-ls-diff` into [`artifacts/review_changes.jsonl`](artifacts/review_changes.jsonl) (**24 schema-validated records**: `16 accepted`, `4 corrected`, `3 added`, `1 rejected`).
- See [`evidence/REVIEW_NOTES.md`](evidence/REVIEW_NOTES.md) for captioned screenshots identifying each task and review action.

## 5. Reproduction Commands
```bash
# 1. Install locked environment & run tests + split verification
uv sync --locked
uv run pytest
uv run inv-verify-split

# 2. Download PDFs from official UCSF AWS Open Data S3 mirror
uv run inv-download --split dev
uv run inv-download --split test

# 3. Run Baseline & Final Qwen2.5-VL-3B (single T4 GPU)
uv run inv-run-baseline --split test --save-ocr-cache
CUDA_VISIBLE_DEVICES=0 uv run python -m invoice_extract.qwen_vlm --split test --use-ocr-cache data/test_ocr_cache.json

# 4. Score saved predictions without rerunning inference
uv run inv-evaluate --split test   --extractions artifacts/test_qwen_extractions.jsonl   --proposals artifacts/test_qwen_proposals.jsonl   --anno-dir data/inv_cdip/annotation   --out-metrics artifacts/test_qwen_metrics.json   --out-disagreements artifacts/test_qwen_disagreements.jsonl

# 5. Label Studio offline import & review diff
uv run inv-ls-import --proposals artifacts/dev_qwen_proposals.jsonl --out artifacts/ls_import_dev.json --limit-docs 15
uv run inv-ls-diff --import-json artifacts/ls_import_dev.json --reviewed-export artifacts/ls_reviewed_dev.json --out artifacts/review_changes.jsonl

# 6. Validate all JSON Schema contracts
uv run inv-validate-contracts   --extractions artifacts/test_qwen_extractions.jsonl   --proposals artifacts/test_qwen_proposals.jsonl   --changes artifacts/review_changes.jsonl
```

## 6. Deliverables & Repository Map
- **Source Code:** [`src/invoice_extract/`](src/invoice_extract/) (`split.py`, `download.py`, `ocr.py`, `normalize.py`, `baseline.py`, `improved.py`, `qwen_vlm.py`, `pipeline.py`, `evaluate.py`, `label_studio.py`, `contracts.py`).
- **Exploration Notebooks (Jupytext `.py`):** [`notebooks/01_split_and_metadata_audit.py`](notebooks/01_split_and_metadata_audit.py), [`notebooks/02_dev_error_analysis_and_ocr.py`](notebooks/02_dev_error_analysis_and_ocr.py), [`notebooks/03_improved_extractor_experiments.py`](notebooks/03_improved_extractor_experiments.py).
- **Data Contracts & Schemas:** [`DATA_CONTRACTS.md`](DATA_CONTRACTS.md) and [`schemas/`](schemas/).
- **Saved Outputs (`artifacts/`):** Dev outputs (`dev_baseline_*`, `dev_improved_*`, `dev_qwen_*`), held-out test outputs (`test_baseline_*`, `test_qwen_*`), frozen split (`split_manifest.json`, `chosen_fields.json`), dev reranker (`models/`), and Label Studio logs (`ls_import_dev.json`, `ls_reviewed_dev.json`, `review_changes.jsonl`).
- **Evidence & Demo:** [`evidence/REVIEW_NOTES.md`](evidence/REVIEW_NOTES.md), [`evidence/label_studio_config.xml`](evidence/label_studio_config.xml), and [`evidence/DEMO.md`](evidence/DEMO.md).
- **Daily Engineering Log:** [`PROCESS.md`](PROCESS.md).
- **Coding-Agent Traces:** [`agent_traces/README.md`](agent_traces/README.md) and [`agent_traces/gemini_web_session.jsonl`](agent_traces/gemini_web_session.jsonl).
