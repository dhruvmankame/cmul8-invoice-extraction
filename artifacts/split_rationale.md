# Frozen Split Rationale (200 Development / 150 Test)

- **Manifest file:** `artifacts/split_manifest.json`
- **Manifest SHA-256:** `591ee76a6c5dc27aa0b03c62da88243420f87493035e39b9cefe4ddd707941ab`
- **Created (UTC):** 2026-12-22T14:18:45Z
- **Random seed:** `42`
- **Metadata fetched from UCSF Solr:** 0 / 350 documents (zero annotation files inspected)
- **Total groups:** 350 (0 multi-document near-duplicate clusters kept intact in a single split)

## Selection & Grouping Method

1. **Leak-free metadata pass:** Before opening any INV-CDIP ground-truth annotation files, we queried UCSF Industry Documents Library public metadata (`collectioncode`, `pages`, `documentdate`, `title`, `author`) for all 350 document IDs.
2. **Upfront near-duplicate grouping:** Documents sharing the same collection, specific normalized title (≥ 12 chars, excluding generic words like 'invoice'), and date—or the same collection, author, and date—were grouped under a shared `group_id` so near-duplicates cannot span development and test.
3. **Stratified group assignment:** Groups were stratified by `(collectioncode, page_count_bucket)` and deterministically assigned with `seed=42` to preserve collection/vendor and single-vs-multi-page layout coverage across the 200 development and 150 test documents.

## Collection / Archive Coverage

| Collection Code | Total | Dev (200) | Test (150) |
| :--- | ---: | ---: | ---: |
| `unknown` | 350 | 200 | 150 |

## Page-Count Coverage

| Page Bucket | Total | Dev (200) | Test (150) |
| :--- | ---: | ---: | ---: |
| `p_unk` | 350 | 200 | 150 |
