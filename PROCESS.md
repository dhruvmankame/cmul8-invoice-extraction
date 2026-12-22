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
