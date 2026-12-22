# CMUL8 · Invoice Understanding and Extraction (INV-CDIP)

AI Engineering Interview Assignment: offline invoice field extraction, grounded proposals, Label Studio human review, and leak-free evaluation on the 350 labeled documents from [INV-CDIP](https://github.com/salesforce/inv-cdip).

## Chosen Fields (`artifacts/chosen_fields.json`)
We extract **6 fields** (exceeding the 5-field minimum):
1. `invoice_number` — Primary unique document identifier.
2. `purchase_order_number` — Secondary reference ID; tests spatial disambiguation from `invoice_number`.
3. `invoice_date` — Normalized to `YYYY-MM-DD`.
4. `due_date` — Normalized to `YYYY-MM-DD` (`null` when absent).
5. `total_amount` — Normalized decimal string (`"110.00"`); tests repeated-amount disambiguation.
6. `total_tax` — Normalized decimal string (`"10.00"` or `null`); enables subtotal + tax = total consistency checks.

## Setup (`uv`)
Requires Python 3.11–3.12 and [`uv`](https://docs.astral.sh/uv/).

```sh
uv sync --locked --extra dev
```

## Frozen 200 / 150 Split Enforcement
- **Manifest:** [`artifacts/split_manifest.json`](artifacts/split_manifest.json)
- **Rationale & coverage:** [`artifacts/split_rationale.md`](artifacts/split_rationale.md)
- **Frozen solution commit:** *(to be recorded on Day 4 before touching the 150 test documents)*

Verify the frozen split and all JSON Schema contracts:
```sh
uv run inv-verify-split
uv run inv-validate-contracts
uv run pytest -v
```

Download only the 200 development PDFs locally (never touching the 150 test IDs during development):
```sh
uv run inv-download --split dev
```

## Repository Structure & Deliverables
- [`README.md`](README.md) — Project overview, setup, commands, and deliverable index.
- [`PROCESS.md`](PROCESS.md) — Daily engineering log (plans, experiments, decisions, blockers, timestamps).
- [`DATA_CONTRACTS.md`](DATA_CONTRACTS.md) — Extraction JSONL, grounded proposals, Label Studio coordinate math, and review change specs.
- [`pyproject.toml`](pyproject.toml) & [`uv.lock`](uv.lock) — Locked Python environment.
- [`notebooks/01_split_and_metadata_audit.py`](notebooks/01_split_and_metadata_audit.py) — Jupytext percent-format (`# %%`) exploration script.
- [`src/invoice_extract/`](src/invoice_extract/) — Split loader/enforcer, metadata split generator, contract validator, and split-aware downloader.
- [`schemas/`](schemas/) — JSON Schemas (Draft 2020-12) for manifest, chosen fields, extraction records, grounded proposals, Label Studio tasks, and review changes.
- [`artifacts/`](artifacts/) — Frozen split manifest, split rationale, and `chosen_fields.json` (dev/test extraction outputs added in Days 2–4).
- [`tests/test_day1_invariants.py`](tests/test_day1_invariants.py) — Automated tests enforcing split integrity, leakage blocking, and schema validity.
