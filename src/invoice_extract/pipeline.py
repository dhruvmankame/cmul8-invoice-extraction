"""Run baseline or improved extraction offline across a frozen split (dev or test)."""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

from invoice_extract.baseline import MODEL_VERSION as BASELINE_VERSION, extract_baseline
from invoice_extract.improved import (
    MODEL_VERSION as IMPROVED_VERSION,
    extract_improved,
    load_optional_reranker,
)
from invoice_extract.normalize import CHOSEN_FIELDS
from invoice_extract.ocr import ocr_pdf
from invoice_extract.split import DEFAULT_MANIFEST, load_frozen_split


def run_extraction(
    mode: str,
    split_name: str,
    manifest_path: Path,
    pdf_dir: Path,
    out_extractions: Path,
    out_proposals: Path,
    out_run_meta: Path,
    save_ocr_cache: Path | None = None,
    limit: int = 0,
) -> dict:
    split = load_frozen_split(manifest_path)
    doc_ids = list(split.ids_for(split_name))
    if limit > 0:
        doc_ids = doc_ids[:limit]
    split.assert_only_split(doc_ids, split_name)

    reranker = load_optional_reranker() if mode == "improved" else None
    preprocess = "enhanced" if mode == "improved" else "raw"
    model_version = IMPROVED_VERSION if mode == "improved" else BASELINE_VERSION

    out_extractions.parent.mkdir(parents=True, exist_ok=True)
    out_proposals.parent.mkdir(parents=True, exist_ok=True)
    out_run_meta.parent.mkdir(parents=True, exist_ok=True)

    tracemalloc.start()
    t0 = time.perf_counter()

    attempted = 0
    completed = 0
    failed = 0
    errors: list[dict] = []
    ocr_cache: dict = {}

    with out_extractions.open("w", encoding="utf-8") as ext_fh, out_proposals.open("w", encoding="utf-8") as prop_fh:
        for doc_id in doc_ids:
            attempted += 1
            doc_meta = split.documents_by_id[doc_id]
            pdf_path = pdf_dir / f"{doc_id}.pdf"

            if not pdf_path.exists():
                failed += 1
                err_msg = f"Missing PDF: {pdf_path}"
                errors.append({"id": doc_id, "error": err_msg})
                ext_fh.write(
                    json.dumps(
                        {
                            "id": doc_id,
                            "filename": f"{doc_id}.pdf",
                            "fileurl": doc_meta["fileurl"],
                            "fields": {f: None for f in CHOSEN_FIELDS},
                            "error": err_msg,
                        }
                    )
                    + "\n"
                )
                continue

            try:
                pages = ocr_pdf(pdf_path, dpi=200, preprocess=preprocess)
                if save_ocr_cache is not None:
                    ocr_cache[doc_id] = [
                        {
                            "page": p.page,
                            "width": p.width,
                            "height": p.height,
                            "words": [
                                {
                                    "text": w.text,
                                    "box": list(w.box),
                                    "conf": w.conf,
                                    "line_num": w.line_num,
                                    "block_num": w.block_num,
                                }
                                for w in p.words
                            ],
                        }
                        for p in pages
                    ]

                if mode == "baseline":
                    fields, proposals = extract_baseline(doc_id, pages)
                else:
                    fields, proposals = extract_improved(doc_id, pages, reranker=reranker)

                ext_fh.write(
                    json.dumps(
                        {
                            "id": doc_id,
                            "filename": f"{doc_id}.pdf",
                            "fileurl": doc_meta["fileurl"],
                            "fields": fields,
                        }
                    )
                    + "\n"
                )
                for p in proposals:
                    prop_fh.write(json.dumps(p) + "\n")
                completed += 1
                if attempted == 1 or attempted % 10 == 0 or attempted == len(doc_ids):
                    print(f"[{mode}/{split_name}] {attempted}/{len(doc_ids)} ({doc_id}) - {time.perf_counter() - t0:.1f}s", flush=True)
            except Exception as exc:
                failed += 1
                err_msg = str(exc)
                errors.append({"id": doc_id, "error": err_msg})
                ext_fh.write(
                    json.dumps(
                        {
                            "id": doc_id,
                            "filename": f"{doc_id}.pdf",
                            "fileurl": doc_meta["fileurl"],
                            "fields": {f: None for f in CHOSEN_FIELDS},
                            "error": err_msg,
                        }
                    )
                    + "\n"
                )

    elapsed = round(time.perf_counter() - t0, 3)
    _current, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    if save_ocr_cache is not None:
        save_ocr_cache.parent.mkdir(parents=True, exist_ok=True)
        save_ocr_cache.write_text(json.dumps(ocr_cache), encoding="utf-8")

    meta = {
        "mode": mode,
        "model_version": model_version,
        "split": split_name,
        **split.run_metadata(),
        "attempted": attempted,
        "completed": completed,
        "failed": failed,
        "elapsed_seconds": elapsed,
        "peak_cpu_memory_mb": round(peak_bytes / (1024 * 1024), 2),
        "peak_gpu_memory_mb": 0.0,
        "outputs": {
            "extractions": str(out_extractions),
            "proposals": str(out_proposals),
        },
        "errors_sample": errors[:20],
    }
    out_run_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def _parse_and_run(mode: str) -> None:
    parser = argparse.ArgumentParser(description=f"Run {mode} invoice extractor on a frozen split.")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--save-ocr-cache", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    prefix = f"{args.split}_{mode}"
    meta = run_extraction(
        mode=mode,
        split_name=args.split,
        manifest_path=args.manifest,
        pdf_dir=args.pdf_dir,
        out_extractions=args.out_dir / f"{prefix}_extractions.jsonl",
        out_proposals=args.out_dir / f"{prefix}_proposals.jsonl",
        out_run_meta=args.out_dir / f"{prefix}_run_meta.json",
        save_ocr_cache=Path(f"data/{args.split}_ocr_cache.json") if args.save_ocr_cache else None,
        limit=args.limit,
    )
    print(json.dumps(meta, indent=2))


def main_baseline() -> None:
    _parse_and_run("baseline")


def main_improved() -> None:
    _parse_and_run("improved")
