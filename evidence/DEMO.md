# 15-Minute Walkthrough Demo (Unscripted)

- **Zoom Recording Link:** *(Add link after recording — both camera and shared screen visible)*
- **Target Duration:** <= 15 minutes

## Timestamped Topic Outline
- **0:00 - 2:00 | Problem Setup & Frozen Split Discipline**
  - INV-CDIP 350-doc corpus, 6 chosen fields, Day 1 freeze commit (`cee6890`), manifest SHA-256 (`591ee76a...`), and `inv-verify-split` leakage guard.
- **2:00 - 5:30 | Pipeline Architecture & Model Progression**
  - UCSF AWS Open Data S3 mirror (`download.py`), JSON Schema contracts (`DATA_CONTRACTS.md`, `inv-validate-contracts`), and 3-stage progression: Baseline (`baseline_tesseract_rules_v1`) -> Improved v2 (`improved_layout_reranker_v2`) -> Final `Qwen/Qwen2.5-VL-3B-Instruct` (`3.75B` params <= 4B, Apache-2.0, single T4 `CUDA_VISIBLE_DEVICES=0`) + Tesseract OCR pixel-box grounding.
- **5:30 - 9:00 | Quantitative Results & Error Analysis (Dev + Held-Out Test)**
  - Dev 200-doc progression (`0.3983` -> `0.4918` -> `0.7333` Val F1) and one-time held-out 150-doc test jump on frozen commit `2b62935` (`0.3768` -> `0.7369` Val F1; `0.2316` -> `0.3827` Joint F1; 0 failures).
  - Per-field strengths (`invoice_date` `0.9360`, `invoice_number` `0.8288`) vs. remaining failure modes (`total_amount` box grounding on duplicate dollar amounts, precision on optional `purchase_order_number`/`due_date`).
- **9:00 - 13:00 | Live Human-in-the-Loop Label Studio Walkthrough**
  - Show `evidence/REVIEW_NOTES.md`, `ls_import_dev.json`, `ls_reviewed_dev.json`, and `artifacts/review_changes.jsonl` (`16 accepted`, `4 corrected`, `3 added`, `1 rejected`).
- **13:00 - 15:00 | Reproducibility, Agent Traces & Next Steps**
  - Run `uv run pytest` and `uv run inv-verify-split` live, show `PROCESS.md` and `agent_traces/`, and summarize next steps (native VLM bounding-box grounding + confidence calibration for optional fields).
