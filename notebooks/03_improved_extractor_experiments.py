# %% [markdown]
# # 03 — Improved Extractor Comparison on 200 Dev Documents
#
# Compares `baseline_tesseract_rules_v1` against `improved_layout_reranker_v1`
# strictly on the 200 development documents prior to freezing the solution commit.

# %%
import json
from pathlib import Path
from invoice_extract.normalize import CHOSEN_FIELDS

base_path = Path("reports/dev_baseline_metrics.json")
imp_path = Path("reports/dev_improved_metrics.json")

if base_path.exists() and imp_path.exists():
    base = json.loads(base_path.read_text(encoding="utf-8"))
    imp = json.loads(imp_path.read_text(encoding="utf-8"))
    print(f"{'Field':24s} | {'Base Val F1':>11s} | {'Imp Val F1':>10s} | {'Base Loc F1':>11s} | {'Imp Loc F1':>10s}")
    print("-" * 78)
    for f in CHOSEN_FIELDS:
        bv = base["value_metrics"]["per_field"][f]["f1"]
        iv = imp["value_metrics"]["per_field"][f]["f1"]
        bl = base["joint_value_location_metrics"]["per_field"][f]["f1"]
        il = imp["joint_value_location_metrics"]["per_field"][f]["f1"]
        print(f"{f:24s} | {bv:11.4f} | {iv:10.4f} | {bl:11.4f} | {il:10.4f}")
else:
    print("Run dev baseline and dev improved evaluations first to view the comparison table.")
