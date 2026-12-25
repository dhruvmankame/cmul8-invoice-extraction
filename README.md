# CMUL8 · Invoice Understanding and Extraction (INV-CDIP)

AI Engineering Interview Assignment: offline invoice field extraction, grounded proposals, Label Studio human review, and leak-free evaluation on the 350 labeled documents from [INV-CDIP](https://github.com/salesforce/inv-cdip).

## Chosen Fields (`artifacts/chosen_fields.json`)
We extract **6 fields** (exceeding the 5-field minimum):
1. `invoice_number` (`Invoice_number`) — Primary document identifier.
2. `purchase_order_number` (`Purchase_order`) — Secondary reference ID; tests spatial disambiguation from `invoice_number`.
3. `invoice_date` (`Invoice_date`) — Normalized to `YYYY-MM-DD`.
4. `due_date` (`due_date`) — Normalized to `YYYY-MM-DD` (`null` when absent).
5. `total_amount` (`total_amount`) — Normalized decimal string (`"110.00"`).
6. `total_tax` (`total_tax_amount`) — Normalized decimal string (`"10.00"` or `null`).

## Hardware, System Dependencies & Setup (`uv`)
- **Hardware:** Runs locally on CPU (or 1x T4 GPU); zero paid APIs; all models strictly ≤ 4B parameters (`improved_layout_reranker_v1` uses Tesseract OCR [Apache-2.0] + per-field `scikit-learn` LogisticRegression [BSD-3-Clause, < 100 parameters]).
- **System dependencies:** `tesseract-ocr` (`sudo apt-get install -y tesseract-ocr`).
- **Python environment:** Python 3.11–3.12 via `uv`:

```sh
uv sync --locked --extra dev
uv run inv-verify-split
uv run inv-validate-contracts
uv run pytest -v
```

## End-to-End Commands (Enforcing Frozen 200 Dev / 150 Test Split)

```sh
# 1. Download dev PDFs locally (and copy salesforce/inv-cdip/annotation/*.json -> data/annotations/)
uv run inv-download --split dev

# 2. Run OCR baseline on all 200 dev docs + cache OCR tokens for dev-only reranker training
uv run inv-run-baseline --split dev --save-ocr-cache
uv run inv-evaluate --split dev \
  --extractions artifacts/dev_baseline_extractions.jsonl \
  --proposals artifacts/dev_baseline_proposals.jsonl \
  --out-metrics reports/dev_baseline_metrics.json \
  --out-disagreements reports/dev_baseline_disagreements.jsonl

# 3. Train dev-only candidate reranker and run improved extractor on 200 dev docs
uv run inv-train-improved
uv run inv-run-improved --split dev
uv run inv-evaluate --split dev \
  --extractions artifacts/dev_improved_extractions.jsonl \
  --proposals artifacts/dev_improved_proposals.jsonl \
  --out-metrics reports/dev_improved_metrics.json \
  --out-disagreements reports/dev_improved_disagreements.jsonl

# 4. Export dev proposals for Label Studio review & compute review change log after export
uv run inv-ls-import --proposals artifacts/dev_improved_proposals.jsonl --limit-docs 15 --out artifacts/label_studio_import.json
# (Import into Label Studio with evidence/label_studio_config.xml, review Accept/Reject/Correct/Add, export JSON)
uv run inv-ls-diff --reviewed-export artifacts/label_studio_reviewed_export.json --out artifacts/review_changes.jsonl

# 5. AFTER freezing the solution Git commit: download test PDFs, run frozen baseline & final, then score
uv run inv-download --split test
uv run inv-run-baseline --split test
uv run inv-run-improved --split test
uv run inv-evaluate --split test \
  --extractions artifacts/test_baseline_extractions.jsonl \
  --proposals artifacts/test_baseline_proposals.jsonl \
  --out-metrics reports/test_baseline_metrics.json \
  --out-disagreements reports/test_baseline_disagreements.jsonl
uv run inv-evaluate --split test \
  --extractions artifacts/test_improved_extractions.jsonl \
  --proposals artifacts/test_improved_proposals.jsonl \
  --out-metrics reports/test_improved_metrics.json \
  --out-disagreements reports/test_improved_disagreements.jsonl
```

## Deliverable Index
- [`README.md`](README.md) · [`PROCESS.md`](PROCESS.md) · [`DATA_CONTRACTS.md`](DATA_CONTRACTS.md)
- [`artifacts/split_manifest.json`](artifacts/split_manifest.json) & [`artifacts/split_rationale.md`](artifacts/split_rationale.md) — Frozen 200/150 split manifest & coverage report
- [`artifacts/chosen_fields.json`](artifacts/chosen_fields.json) — 6 chosen fields and normalization rules
- [`schemas/`](schemas/) — Draft 2020-12 JSON Schemas for all outputs
- [`notebooks/`](notebooks/) — Jupytext percent-format (`# %%`) exploration scripts (zero `.ipynb`)
- [`evidence/label_studio_config.xml`](evidence/label_studio_config.xml) — Label Studio XML configuration
- [`tests/`](tests/) — Automated split invariant, schema, OCR, evaluator, and Label Studio diff tests
