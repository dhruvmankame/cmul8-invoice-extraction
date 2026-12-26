# CMUL8 Invoice Understanding & Extraction (INV-CDIP)

End-to-end, reproducible invoice field extraction and human-in-the-loop review pipeline on the 350-document **INV-CDIP** dataset (`salesforce/inv-cdip`), built strictly within the single-T4 GPU and <= 4B parameter constraints.

## 1. Split Discipline & Chosen Fields
- **Frozen Split (`artifacts/split_manifest.json`):** 200 dev / 150 test / 350 total, stratified by near-duplicate metadata clusters and frozen on Day 1 (commit `cee6890`, untouched through test).
- **Manifest SHA-256:** `591ee76a6c5dc27aa0b03c62da88243420f87493035e39b9cefe4ddd707941ab`
- **Pre-Test Freeze Commit:** `2b62935` (all code, dev results, and Label Studio review committed and pushed strictly before touching the 150-doc test split).
- **Chosen Fields (6 of 7):** `invoice_number`, `purchase_order_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax` (`artifacts/chosen_fields.json`).

## 2. Model Cards & Compute Compliance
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

### Error Analysis & Key Findings
- **Strong generalization:** Held-out test Value F1 (`0.7369`) matches dev (`0.7333`), confirming zero test leakage or overfitting.
- **High recall, precision bottleneck on optional fields:** Qwen2.5-VL-3B achieves `0.8866` micro recall (`1.0000` on `due_date`, `0.9456` on `invoice_date`), while precision is lower on sparsely populated fields (`purchase_order_number`, `due_date`) where the VLM sometimes extracts payment terms or reference numbers when the ground-truth annotation omits them.
- **Value vs. Joint Box gap on `total_amount` (`0.7429` vs. `0.2194`):** When the same dollar figure appears both in a line item (or paragraph text) and on the bottom `Total Invoice Amount` row, fuzzy OCR span grounding can anchor onto the first occurrence rather than the bottom total line—a failure mode directly caught and corrected during Label Studio human review.

## 4. Human-in-the-Loop Label Studio Review
- Offline proposals (`artifacts/dev_qwen_proposals.jsonl`) were converted via `inv-ls-import` into `artifacts/ls_import_dev.json` (15 dev tasks) and imported into local Label Studio (`evidence/label_studio_config.xml`).
- Human review exported to `artifacts/ls_reviewed_dev.json` and diffed via `inv-ls-diff` into `artifacts/review_changes.jsonl` (**24 schema-validated records**: `16 accepted`, `4 corrected`, `3 added`, `1 rejected`).
- See `evidence/REVIEW_NOTES.md` for captioned screenshots demonstrating all four review actions.

## 5. Reproduction Commands
```bash
uv sync --locked
uv run pytest
uv run inv-verify-split

# Download PDFs from official UCSF AWS Open Data S3 mirror
uv run inv-download --split dev
uv run inv-download --split test

# Run Baseline & Qwen2.5-VL-3B (single T4 GPU)
uv run inv-run-baseline --split test --save-ocr-cache
CUDA_VISIBLE_DEVICES=0 uv run python -m invoice_extract.qwen_vlm --split test --use-ocr-cache data/test_ocr_cache.json

# Validate all JSON Schema contracts
uv run inv-validate-contracts --extractions artifacts/test_qwen_extractions.jsonl --proposals artifacts/test_qwen_proposals.jsonl --changes artifacts/review_changes.jsonl
```

## 6. Repository Map
- `src/invoice_extract/`: Package source (`split.py`, `download.py`, `ocr.py`, `normalize.py`, `baseline.py`, `improved.py`, `qwen_vlm.py`, `pipeline.py`, `evaluate.py`, `label_studio.py`, `contracts.py`).
- `schemas/` & `DATA_CONTRACTS.md`: JSON Schemas and validator for extractions, grounded proposals, and review changes.
- `artifacts/`: Frozen split manifest, chosen fields, all 200-doc dev outputs, all 150-doc test outputs (baseline + final), trained dev reranker, and Label Studio import/export/diff logs.
- `evidence/`: Label Studio XML config, captioned screenshots (`REVIEW_NOTES.md`), and demo outline (`DEMO.md`).
- `PROCESS.md`: Daily engineering log.
- `agent_traces/`: Exported coding-agent JSONL traces.
