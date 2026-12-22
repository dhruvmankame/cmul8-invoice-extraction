# Data Contracts

All structured outputs in this repository follow explicit JSON Schemas under `schemas/` and can be validated offline with:

```sh
uv run inv-validate-contracts
```

## 1. Frozen Split Manifest (`artifacts/split_manifest.json`)
- **Schema:** `schemas/split_manifest.schema.json`
- **Invariants enforced in `src/invoice_extract/split.py`:**
  - Exactly 200 unique `dev_ids` and 150 unique `test_ids`
  - Zero overlap (`dev_ids ∩ test_ids = ∅`)
  - Exact coverage of all 350 canonical INV-CDIP IDs (`data/inv_cdip_350_ids.txt`)
  - Zero near-duplicate `group_id` leakage across `dev` and `test`
  - SHA-256 hash of the manifest and current Git commit recorded in run metadata

## 2. Extraction JSONL (`artifacts/<split>_extractions.jsonl`)
- **Schema:** `schemas/extraction_record.schema.json`
- One complete JSON object per line, one record per PDF (no wrapping array, no trailing commas).
- Required top-level keys: `id`, `filename`, `fileurl`, `fields`.
- `fields` always contains all 6 chosen keys (`invoice_number`, `purchase_order_number`, `invoice_date`, `due_date`, `total_amount`, `total_tax`), using normalized strings or `null` when absent.
- **Formatting rules:**
  - Dates (`invoice_date`, `due_date`): `YYYY-MM-DD` when unambiguous.
  - Amounts (`total_amount`, `total_tax`): decimal string with 2 fractional digits (e.g., `"110.00"`), no currency symbols or commas.
  - Multi-page / repeated occurrences: grounded proposals retain **all** candidate occurrences; document-level extraction selects the highest-confidence normalized candidate per field (with arithmetic/location tie-breakers documented in evaluation).

## 3. Grounded Proposals (`artifacts/<split>_proposals.jsonl`)
- **Schema:** `schemas/grounded_proposal.schema.json`
- Stored separately from document-level extractions so every candidate occurrence keeps its spatial grounding:
  - `proposal_id`, `document_id`, `field`, `value`, `normalized_value`, `page` (1-indexed), `box` (`[x1, y1, x2, y2]` in page-image pixels), `page_width`, `page_height`, `confidence`, `model_version`.

### Coordinate Conversion (Pixels ↔ Label Studio Percentage)
Given a pixel box `[x1, y1, x2, y2]` on a page image of width `W` and height `H`:
- **To Label Studio (`x`, `y`, `width`, `height` in `0..100`):**
  - `x = (x1 / W) * 100`
  - `y = (y1 / H) * 100`
  - `width = ((x2 - x1) / W) * 100`
  - `height = ((y2 - y1) / H) * 100`
- **From Label Studio back to pixel box:**
  - `x1 = (x / 100) * W`, `y1 = (y / 100) * H`
  - `x2 = ((x + width) / 100) * W`, `y2 = ((y + height) / 100) * H`

## 4. Label Studio Imports & Reviewed Exports
- **Import schema:** `schemas/label_studio_task.schema.json`
- Original generated proposals, Label Studio import payloads, and post-review exports are stored in separate files so nothing is overwritten in place.

## 5. Review Changes (`artifacts/review_changes.jsonl`)
- **Schema:** `schemas/review_change.schema.json`
- Links each reviewer decision (`accepted`, `rejected`, `corrected`, `added`) to `task_id`, `proposal_id`, `document_id`, `page`, `field`, plus `before` and `after` values and boxes.
