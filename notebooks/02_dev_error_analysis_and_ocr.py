# %% [markdown]
# # 02 — Dev-Only Annotation Distribution & OCR Baseline Error Analysis
#
# Jupytext percent-format exploration script. Strictly reads ONLY the 200 development
# document IDs enforced by `load_frozen_split()`. Never touches the 150 test documents.

# %%
import json
from collections import Counter
from pathlib import Path
from invoice_extract.normalize import CHOSEN_FIELDS, load_inv_cdip_reference
from invoice_extract.split import load_frozen_split

split = load_frozen_split(Path("artifacts/split_manifest.json"))
anno_dir = Path("data/annotations")

if anno_dir.exists():
    field_presence = Counter()
    multi_occurrence = Counter()
    for doc_id in split.dev_ids:
        p = anno_dir / f"{doc_id}.json"
        if not p.exists():
            continue
        ref = load_inv_cdip_reference(p, doc_id)
        per_doc = Counter(o["field"] for o in ref["occurrences"])
        for f, cnt in per_doc.items():
            field_presence[f] += 1
            if cnt > 1:
                multi_occurrence[f] += 1

    print("Dev-only (200 docs) field presence and multi-occurrence counts:")
    for f in CHOSEN_FIELDS:
        print(f"  {f:24s} present={field_presence[f]:3d}  multi_occ={multi_occurrence[f]:2d}")
else:
    print("Annotations directory not found locally; copy salesforce/inv-cdip/annotation/ to data/annotations/.")

# %%
# Inspect baseline disagreements once dev baseline evaluation has run
dis_path = Path("reports/dev_baseline_disagreements.jsonl")
if dis_path.exists():
    rows = [json.loads(l) for l in dis_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_type = Counter((r["field"], r["type"]) for r in rows)
    print("\nTop baseline failure modes on dev:")
    for (field, etype), cnt in by_type.most_common(15):
        print(f"  {field:24s} {etype:16s} count={cnt}")
else:
    print("Run `uv run inv-run-baseline --split dev` and `uv run inv-evaluate` to inspect baseline failures.")
