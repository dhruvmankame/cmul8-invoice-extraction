"""Build and freeze the deterministic 200-dev / 150-test INV-CDIP split using public UCSF metadata only.

Zero annotation files or ground-truth field values are read by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import requests

SOLR_URL = "https://metadata.idl.ucsf.edu/solr/ltdl3/query"
USER_AGENT = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
RANDOM_SEED = 42


def canonical_fileurl(doc_id: str) -> str:
    prefix = "/".join(doc_id[:4])
    return f"https://download.industrydocuments.ucsf.edu/{prefix}/{doc_id}/{doc_id}.pdf"


def fetch_ucsf_metadata(doc_ids: list[str], batch_size: int = 25) -> dict[str, dict]:
    meta_by_id: dict[str, dict] = {}
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    for i in range(0, len(doc_ids), batch_size):
        batch = doc_ids[i : i + batch_size]
        query = "id:(" + " OR ".join(batch) + ")"
        resp = session.get(
            SOLR_URL,
            params={
                "q": query,
                "rows": len(batch),
                "wt": "json",
                "fl": "id,tid,collection,collectioncode,box,pages,documentdate,title,author,brand,documenttype",
            },
            timeout=20,
        )
        resp.raise_for_status()
        for doc in resp.json().get("response", {}).get("docs", []):
            meta_by_id[doc["id"]] = doc
    return meta_by_id


def normalize_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def first_str(val) -> str:
    if isinstance(val, list) and val:
        return str(val[0])
    if val is None:
        return ""
    return str(val)


def build_group_key(doc_id: str, meta: dict | None) -> tuple[str, str]:
    """Group exact/near-duplicate documents using metadata only (no annotation values).

    Documents sharing the same collection + normalized title (when title is specific, >= 12 chars)
    and same document date/author are placed in the same group so near-duplicates never leak
    across development and test splits.
    """
    if not meta:
        return f"singleton_{doc_id}", "no_metadata"

    coll = first_str(meta.get("collectioncode") or meta.get("collection")).lower() or "unknown"
    title = normalize_text(first_str(meta.get("title")))
    date = first_str(meta.get("documentdate")).strip()
    author = normalize_text(first_str(meta.get("author")))

    # Generic boilerplate titles (e.g. "invoice") should not collapse unrelated vendors together
    generic_titles = {"", "invoice", "invoices", "statement", "bill", "receipt", "billing", "no title"}
    if title and title not in generic_titles and len(title) >= 12:
        raw_key = f"{coll}|{title}|{date}"
        digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
        return f"grp_title_{digest}", "same_collection_title_date"

    if author and date:
        raw_key = f"{coll}|{author}|{date}"
        digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
        return f"grp_author_{digest}", "same_collection_author_date"

    return f"singleton_{doc_id}", "unique_singleton"


def compute_stratum(meta: dict | None) -> str:
    if not meta:
        return "unknown|p_unk"
    coll = first_str(meta.get("collectioncode")).lower() or "other"
    pages = meta.get("pages")
    if isinstance(pages, int):
        page_bucket = "p1" if pages <= 1 else ("p2_3" if pages <= 3 else "p4plus")
    else:
        page_bucket = "p_unk"
    return f"{coll}|{page_bucket}"


def assign_groups_to_split(
    groups: dict[str, list[str]],
    doc_strata: dict[str, str],
    target_dev: int = 200,
    seed: int = RANDOM_SEED,
) -> tuple[list[str], list[str]]:
    """Stratified group-level assignment hitting exact target_dev=200 and test=150."""
    rng = random.Random(seed)

    # Group each near-duplicate cluster by its dominant stratum
    stratum_to_groups: dict[str, list[str]] = defaultdict(list)
    for gid, members in sorted(groups.items()):
        dominant = Counter(doc_strata[m] for m in members).most_common(1)[0][0]
        stratum_to_groups[dominant].append(gid)

    dev_groups: set[str] = set()
    test_groups: set[str] = set()
    dev_count = 0

    # Round-robin across strata, shuffling group order deterministically within each stratum
    ordered_strata = sorted(stratum_to_groups.keys())
    for stratum in ordered_strata:
        gids = list(stratum_to_groups[stratum])
        rng.shuffle(gids)
        stratum_total = sum(len(groups[g]) for g in gids)
        stratum_target_dev = round(stratum_total * (target_dev / 350.0))
        stratum_dev = 0
        for g in gids:
            gsize = len(groups[g])
            if stratum_dev + gsize <= stratum_target_dev and dev_count + gsize <= target_dev:
                dev_groups.add(g)
                stratum_dev += gsize
                dev_count += gsize
            else:
                test_groups.add(g)

    # Exact-count adjustment using singleton groups only (preserves group integrity)
    if dev_count < target_dev:
        needed = target_dev - dev_count
        candidates = [g for g in sorted(test_groups) if len(groups[g]) == 1]
        rng.shuffle(candidates)
        for g in candidates[:needed]:
            test_groups.remove(g)
            dev_groups.add(g)
            dev_count += 1
    elif dev_count > target_dev:
        excess = dev_count - target_dev
        candidates = [g for g in sorted(dev_groups) if len(groups[g]) == 1]
        rng.shuffle(candidates)
        for g in candidates[:excess]:
            dev_groups.remove(g)
            test_groups.add(g)
            dev_count -= 1

    dev_ids = sorted(doc_id for g in dev_groups for doc_id in groups[g])
    test_ids = sorted(doc_id for g in test_groups for doc_id in groups[g])
    assert len(dev_ids) == target_dev, f"Expected {target_dev} dev docs, got {len(dev_ids)}"
    assert len(test_ids) == 350 - target_dev, f"Expected {350 - target_dev} test docs, got {len(test_ids)}"
    return dev_ids, test_ids


def main() -> None:
    parser = argparse.ArgumentParser(description="Create frozen 200/150 INV-CDIP split manifest.")
    parser.add_argument("--ids", type=Path, default=Path("data/inv_cdip_350_ids.txt"))
    parser.add_argument("--meta-out", type=Path, default=Path("data/ucsf_metadata_350.jsonl"))
    parser.add_argument("--manifest-out", type=Path, default=Path("artifacts/split_manifest.json"))
    parser.add_argument("--rationale-out", type=Path, default=Path("artifacts/split_rationale.md"))
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    doc_ids = [line.strip() for line in args.ids.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(doc_ids) == 350 and len(set(doc_ids)) == 350, "Expected 350 unique INV-CDIP IDs"

    meta_by_id = fetch_ucsf_metadata(doc_ids)

    # Persist fetched metadata (pure public metadata, zero annotations)
    args.meta_out.parent.mkdir(parents=True, exist_ok=True)
    with args.meta_out.open("w", encoding="utf-8") as fh:
        for d in doc_ids:
            fh.write(json.dumps({"id": d, "metadata": meta_by_id.get(d)}, sort_keys=True) + "\n")

    groups: dict[str, list[str]] = defaultdict(list)
    group_reasons: dict[str, str] = {}
    doc_group: dict[str, str] = {}
    doc_strata: dict[str, str] = {}

    for d in doc_ids:
        meta = meta_by_id.get(d)
        gid, reason = build_group_key(d, meta)
        groups[gid].append(d)
        group_reasons[gid] = reason
        doc_group[d] = gid
        doc_strata[d] = compute_stratum(meta)

    dev_ids, test_ids = assign_groups_to_split(groups, doc_strata, target_dev=200, seed=args.seed)
    dev_set = set(dev_ids)

    documents = []
    for d in sorted(doc_ids):
        meta = meta_by_id.get(d) or {}
        documents.append(
            {
                "id": d,
                "split": "dev" if d in dev_set else "test",
                "group_id": doc_group[d],
                "stratum": doc_strata[d],
                "collection": first_str(meta.get("collectioncode")).lower() or "unknown",
                "pages": meta.get("pages") if isinstance(meta.get("pages"), int) else None,
                "document_date": first_str(meta.get("documentdate")) or None,
                "fileurl": canonical_fileurl(d),
            }
        )

    dev_groups = {doc["group_id"] for doc in documents if doc["split"] == "dev"}
    test_groups = {doc["group_id"] for doc in documents if doc["split"] == "test"}
    multi_doc_groups = {g: ms for g, ms in groups.items() if len(ms) > 1}

    manifest = {
        "version": "1.0.0",
        "dataset": "INV-CDIP (350 labeled documents)",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "random_seed": args.seed,
        "selection_method": "Stratified group-level split by UCSF collectioncode and page-count bucket (p1 / p2_3 / p4plus) using fixed random seed 42, targeting exact 200 dev / 150 test.",
        "grouping_method": "Upfront metadata-only duplicate/near-duplicate grouping by (collectioncode, normalized specific title >=12 chars, documentdate) or (collectioncode, normalized author, documentdate). Zero annotation values inspected.",
        "counts": {
            "total": 350,
            "dev": len(dev_ids),
            "test": len(test_ids),
            "groups_total": len(groups),
            "groups_dev": len(dev_groups),
            "groups_test": len(test_groups),
        },
        "dev_ids": dev_ids,
        "test_ids": test_ids,
        "documents": documents,
    }

    args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
    args.manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    manifest_hash = hashlib.sha256(args.manifest_out.read_bytes()).hexdigest()

    # Write human-readable rationale report
    coll_dev = Counter(d["collection"] for d in documents if d["split"] == "dev")
    coll_test = Counter(d["collection"] for d in documents if d["split"] == "test")
    all_colls = sorted(set(coll_dev) | set(coll_test), key=lambda c: -(coll_dev[c] + coll_test[c]))

    page_dev = Counter(d["stratum"].split("|")[1] for d in documents if d["split"] == "dev")
    page_test = Counter(d["stratum"].split("|")[1] for d in documents if d["split"] == "test")

    lines = [
        "# Frozen Split Rationale (200 Development / 150 Test)",
        "",
        f"- **Manifest file:** `artifacts/split_manifest.json`",
        f"- **Manifest SHA-256:** `{manifest_hash}`",
        f"- **Created (UTC):** {manifest['created_at_utc']}",
        f"- **Random seed:** `{args.seed}`",
        f"- **Metadata fetched from UCSF Solr:** {len(meta_by_id)} / 350 documents (zero annotation files inspected)",
        f"- **Total groups:** {len(groups)} ({len(multi_doc_groups)} multi-document near-duplicate clusters kept intact in a single split)",
        "",
        "## Selection & Grouping Method",
        "",
        "1. **Leak-free metadata pass:** Before opening any INV-CDIP ground-truth annotation files, we queried UCSF Industry Documents Library public metadata (`collectioncode`, `pages`, `documentdate`, `title`, `author`) for all 350 document IDs.",
        "2. **Upfront near-duplicate grouping:** Documents sharing the same collection, specific normalized title (≥ 12 chars, excluding generic words like 'invoice'), and date—or the same collection, author, and date—were grouped under a shared `group_id` so near-duplicates cannot span development and test.",
        "3. **Stratified group assignment:** Groups were stratified by `(collectioncode, page_count_bucket)` and deterministically assigned with `seed=42` to preserve collection/vendor and single-vs-multi-page layout coverage across the 200 development and 150 test documents.",
        "",
        "## Collection / Archive Coverage",
        "",
        "| Collection Code | Total | Dev (200) | Test (150) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for c in all_colls:
        lines.append(f"| `{c}` | {coll_dev[c] + coll_test[c]} | {coll_dev[c]} | {coll_test[c]} |")

    lines += [
        "",
        "## Page-Count Coverage",
        "",
        "| Page Bucket | Total | Dev (200) | Test (150) |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for pb in ["p1", "p2_3", "p4plus", "p_unk"]:
        if page_dev[pb] + page_test[pb] > 0:
            lines.append(f"| `{pb}` | {page_dev[pb] + page_test[pb]} | {page_dev[pb]} | {page_test[pb]} |")

    if multi_doc_groups:
        lines += [
            "",
            "## Multi-Document Near-Duplicate Clusters Kept Together",
            "",
            "| Group ID | Size | Assigned Split | Document IDs |",
            "| :--- | ---: | :--- | :--- |",
        ]
        for gid, members in sorted(multi_doc_groups.items(), key=lambda kv: -len(kv[1])):
            sp = "dev" if members[0] in dev_set else "test"
            lines.append(f"| `{gid}` | {len(members)} | `{sp}` | {', '.join(sorted(members))} |")

    args.rationale_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Manifest written: {args.manifest_out} (sha256={manifest_hash})")
    print(f"Metadata found: {len(meta_by_id)}/350 | Multi-doc groups: {len(multi_doc_groups)}")


if __name__ == "__main__":
    main()
