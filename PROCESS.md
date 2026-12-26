# Process Log

## Day 1 — 2026-12-22
- **Plan:** Inspect `salesforce/inv-cdip` structure, choose ≥ 5 extraction fields, initialize `uv` environment (`pyproject.toml` + `uv.lock`), run a leak-free metadata grouping pass, freeze and commit the 200-dev / 150-test split manifest, define JSON Schemas and data contracts, and verify invariants with automated tests.
- **Time spent:** ~1.5 hours (repo scaffolding, metadata fetch, split freezing, schema validation, unit tests).
- **Key decisions:**
  - Selected **6 fields** (`invoice_number`, `purchase_order_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax`) in `artifacts/chosen_fields.json`, excluding `amount_due` because it frequently duplicates `total_amount` on single-page historical invoices.
  - Queried public UCSF Industry Documents Library Solr metadata (`collectioncode`, `pages`, `documentdate`, `title`, `author`) for all 350 document IDs **without opening any ground-truth annotation files**.
  - Grouped near-duplicate documents upfront by `(collectioncode, normalized specific title >= 12 chars, documentdate)` or `(collectioncode, normalized author, documentdate)` and stratified groups by `(collectioncode, page_bucket)` with `seed=42` to freeze exact 200 dev / 150 test splits.
  - Locked Python environment with `uv` (`pyproject.toml` + `uv.lock`) and created Jupytext percent-format `.py` exploration script (`notebooks/01_split_and_metadata_audit.py`).
- **Milestones recorded:**
  - **Frozen split created:** 2026-12-22 (`artifacts/split_manifest.json`)
  - **Frozen solution commit:** *Pending (Day 4)*
  - **First test-set evaluation:** *Pending (Day 4 — strictly after solution freeze)*
- **Blockers / Notes:** Raw UCSF PDF download URLs are kept gitignored (`data/pdfs/`) to avoid redistributing scans without permission; `inv-download --split dev` fetches PDFs locally on demand.
- **Next steps (Day 2):** Download the 200 development PDFs + dev annotations locally, inspect scan quality and failure modes in a `# %%` exploration notebook, and run the OCR + coordinate/regex baseline on all 200 dev documents.

## Day 2 — 2026-12-25
- **Plan:** Audit dev-only INV-CDIP annotation schema, implement normalization, Tesseract OCR wrapper, baseline extractor, improved layout + dev-trained candidate reranker, offline evaluator (value F1 + joint IoU >= 0.50), Label Studio import/diff tools, Jupytext `# %%` notebooks, and end-to-end tests.
- **Key observations & fixes:**
  - Auditing the 200 dev annotations revealed exact INV-CDIP label casing (`Invoice_date`, `Invoice_number`, `Purchase_order`, `total_tax_amount`) and `image_dims` formatted as string `"[H, W, C]"`. Updated `artifacts/chosen_fields.json` and `normalize.py` accordingly.
  - Built `baseline_tesseract_rules_v1` (preserved for test comparison) and `improved_layout_reranker_v1` (enhanced OCR contrast, multi-word date/currency span grouping, negative-keyword suppression, spatial priors, arithmetic/date consistency, plus optional per-field scikit-learn LogisticRegression reranker << 1M params trained strictly on dev).
  - Verified full end-to-end pipeline with real Tesseract OCR + Label Studio Accept/Reject/Correct/Add diffing + JSON Schema validation via `uv run pytest -v`.
- **Next steps (Days 3–4):** Download the 200 dev PDFs + copy `salesforce/inv-cdip/annotation/` locally, run `inv-run-baseline --split dev --save-ocr-cache`, `inv-train-improved`, `inv-run-improved --split dev`, import dev proposals into local Label Studio for human review screenshots + change log, freeze the solution commit, and run final evaluation on the 150 test documents.

## Day 2-3 (Dec 23-25, 2026) — Baseline, Improved v2 Reranker, & UCSF S3 Mirror
- Fixed regex lookbehind error in `normalize.py` and implemented `baseline_tesseract_rules_v1` + `improved_layout_reranker_v2` (14 layout/proximity features, 90 parameters, 5-fold CV per-field F1 thresholds, OCR caching).
- Hit expired TLS certificate and HTTP 403 on `download.industrydocuments.ucsf.edu`; switched `download.py` to the official UCSF AWS Open Data S3 mirror (`ucsf-idl-dataset.s3.amazonaws.com`), achieving 200/200 dev PDF downloads with 0 errors.
- Dev results on 200 docs: Baseline `0.3983` Val F1 / `0.2053` Joint F1 -> Improved v2 `0.4918` Val F1 / `0.3230` Joint F1.

## Day 4-5 (Dec 26, 2026) — Qwen2.5-VL-3B Upgrade, Label Studio Review, Freeze, & Held-Out Test
- Upgraded extraction on dev to `Qwen/Qwen2.5-VL-3B-Instruct` (`3,754,622,976` params <= 4B cap, Apache-2.0, `float16`, single T4 GPU `CUDA_VISIBLE_DEVICES=0`, `7,480.7 MB` peak VRAM) paired with Tesseract OCR pixel-box grounding: jumped dev Value F1 from `0.4918` to `0.7333` (`0.4298` Joint F1, 200/200 docs, 0 failures).
- Ran local Label Studio `1.23.2` in isolated `~/.ls-venv`, imported `artifacts/ls_import_dev.json` with Local Files storage, completed human review across Accept, Reject, Correct (value + box), and Add actions, saved 4 screenshots in `evidence/`, patched `label_studio.py` for Label Studio 1.23+ integer prediction IDs + `IoU >= 0.30` fallback matching, and validated 24 records in `artifacts/review_changes.jsonl` (`accepted: 16`, `corrected: 4`, `added: 3`, `rejected: 1`).
- Verified `6/6 pytest` and untouched Day 1 `split_manifest.json` (`591ee76a...`), then pushed pre-test freeze commit `2b62935` strictly before running the 150-doc test split.
- Executed one-time held-out test evaluation on Kaggle single T4 (`CUDA_VISIBLE_DEVICES=0`, 150/150 docs, 0 failures): Baseline `0.3768` Val F1 (`0.2316` Joint F1) vs. Final Qwen2.5-VL-3B `0.7369` Val F1 (`0.3827` Joint F1). All outputs passed JSON Schema validation.
