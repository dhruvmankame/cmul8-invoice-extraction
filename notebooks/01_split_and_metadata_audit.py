# %% [markdown]
# # 01 — Frozen Split & UCSF Metadata Audit (No Test Labels Touched)
#
# Jupytext percent-format exploration script inspecting the frozen 200-dev / 150-test
# INV-CDIP split manifest and verifying vendor/collection, page-count, and duplicate-group coverage.

# %%
import json
from collections import Counter
from pathlib import Path
from invoice_extract.split import load_frozen_split

split = load_frozen_split(Path("artifacts/split_manifest.json"))
print("Manifest SHA-256:", split.manifest_sha256)
print("Dev docs:", len(split.dev_ids), "| Test docs:", len(split.test_ids))

# %%
# Audit collection coverage across dev vs. test
coll_dev = Counter()
coll_test = Counter()
pages_dev = Counter()
pages_test = Counter()

for doc in split.documents_by_id.values():
    bucket = doc["stratum"].split("|")[1]
    if doc["split"] == "dev":
        coll_dev[doc["collection"]] += 1
        pages_dev[bucket] += 1
    else:
        coll_test[doc["collection"]] += 1
        pages_test[bucket] += 1

print("Top collections (dev vs test):")
for coll, _ in (coll_dev + coll_test).most_common(10):
    print(f"  {coll:12s}  dev={coll_dev[coll]:3d}  test={coll_test[coll]:3d}")

print("\nPage buckets (dev vs test):")
for b in ["p1", "p2_3", "p4plus", "p_unk"]:
    if pages_dev[b] + pages_test[b]:
        print(f"  {b:8s}  dev={pages_dev[b]:3d}  test={pages_test[b]:3d}")
