"""Offline scorer: normalized value P/R/F1 and joint value+page+box (IoU >= 0.50) evaluation."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from invoice_extract.normalize import CHOSEN_FIELDS, load_inv_cdip_reference, normalize_field_value
from invoice_extract.split import DEFAULT_MANIFEST, load_frozen_split


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def scale_box(box: list[float], src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[float]:
    if src_w <= 0 or src_h <= 0 or (src_w == dst_w and src_h == dst_h):
        return list(box)
    sx, sy = dst_w / src_w, dst_h / src_h
    return [box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy]


def prf1(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "correct": tp,
        "incorrect": fp,
        "missed": fn,
    }


def score_predictions(
    split_name: str,
    extractions_path: Path,
    proposals_path: Path,
    anno_dir: Path,
    manifest_path: Path = DEFAULT_MANIFEST,
    iou_threshold: float = 0.50,
) -> tuple[dict, list[dict]]:
    split = load_frozen_split(manifest_path)
    allowed_ids = set(split.ids_for(split_name))

    extractions: dict[str, dict] = {}
    for line in extractions_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            extractions[rec["id"]] = rec
    split.assert_only_split(list(extractions.keys()), split_name)

    proposals_by_doc: dict[str, list[dict]] = defaultdict(list)
    if proposals_path.exists():
        for line in proposals_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                p = json.loads(line)
                proposals_by_doc[p["document_id"]].append(p)
        if proposals_by_doc:
            split.assert_only_split(list(proposals_by_doc.keys()), split_name)

    val_counts = {f: [0, 0, 0] for f in CHOSEN_FIELDS}  # tp, fp, fn
    loc_counts = {f: [0, 0, 0] for f in CHOSEN_FIELDS}
    coll_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])

    disagreements: list[dict] = []
    scored_docs = 0
    failed_docs = 0

    for doc_id in sorted(allowed_ids):
        rec = extractions.get(doc_id)
        if not rec or rec.get("error"):
            failed_docs += 1
        anno_path = anno_dir / f"{doc_id}.json"
        if not anno_path.exists():
            continue
        scored_docs += 1
        ref = load_inv_cdip_reference(anno_path, doc_id)
        coll = split.documents_by_id[doc_id].get("collection", "unknown")

        ref_by_field: dict[str, list[dict]] = defaultdict(list)
        for occ in ref["occurrences"]:
            if occ["normalized_value"] is not None:
                ref_by_field[occ["field"]].append(occ)

        pred_fields = (rec or {}).get("fields", {})
        doc_props = proposals_by_doc.get(doc_id, [])

        for field in CHOSEN_FIELDS:
            refs = ref_by_field.get(field, [])
            pred_val = normalize_field_value(field, pred_fields.get(field))

            # 1. Normalized document-level value scoring (match each reference at most once)
            if pred_val is None and not refs:
                pass  # True negative
            elif pred_val is not None and not refs:
                val_counts[field][1] += 1
                coll_counts[coll][1] += 1
                disagreements.append(
                    {"document_id": doc_id, "field": field, "type": "false_positive", "predicted": pred_val, "reference": None}
                )
            elif pred_val is None and refs:
                val_counts[field][2] += 1
                coll_counts[coll][2] += 1
                disagreements.append(
                    {
                        "document_id": doc_id,
                        "field": field,
                        "type": "missed",
                        "predicted": None,
                        "reference": refs[0]["normalized_value"],
                    }
                )
            else:
                ref_norm_set = {r["normalized_value"] for r in refs}
                if pred_val in ref_norm_set:
                    val_counts[field][0] += 1
                    coll_counts[coll][0] += 1
                else:
                    val_counts[field][1] += 1
                    val_counts[field][2] += 1
                    coll_counts[coll][1] += 1
                    coll_counts[coll][2] += 1
                    disagreements.append(
                        {
                            "document_id": doc_id,
                            "field": field,
                            "type": "value_mismatch",
                            "predicted": pred_val,
                            "reference": refs[0]["normalized_value"],
                        }
                    )

            # 2. Joint value + page + box (IoU >= 0.50) one-to-one greedy matching over proposals
            field_props = sorted(
                [p for p in doc_props if p["field"] == field],
                key=lambda p: -(p.get("confidence") or 0.0),
            )
            matched_ref_indices: set[int] = set()
            for p in field_props:
                p_norm = normalize_field_value(field, p.get("normalized_value") or p.get("value"))
                best_idx = -1
                best_iou = 0.0
                for r_idx, r in enumerate(refs):
                    if r_idx in matched_ref_indices:
                        continue
                    if p.get("page") != r["page"]:
                        continue
                    if p_norm != r["normalized_value"]:
                        continue
                    p_box_scaled = scale_box(
                        p["box"],
                        p["page_width"],
                        p["page_height"],
                        r["page_width"],
                        r["page_height"],
                    )
                    iou = compute_iou(p_box_scaled, r["box"])
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_idx = r_idx
                if best_idx >= 0:
                    matched_ref_indices.add(best_idx)
                    loc_counts[field][0] += 1
                else:
                    loc_counts[field][1] += 1

            loc_counts[field][2] += len(refs) - len(matched_ref_indices)

    val_per_field = {f: prf1(*val_counts[f]) for f in CHOSEN_FIELDS}
    loc_per_field = {f: prf1(*loc_counts[f]) for f in CHOSEN_FIELDS}
    val_micro = prf1(
        sum(c[0] for c in val_counts.values()),
        sum(c[1] for c in val_counts.values()),
        sum(c[2] for c in val_counts.values()),
    )
    loc_micro = prf1(
        sum(c[0] for c in loc_counts.values()),
        sum(c[1] for c in loc_counts.values()),
        sum(c[2] for c in loc_counts.values()),
    )

    report = {
        "split": split_name,
        **split.run_metadata(),
        "iou_threshold": iou_threshold,
        "documents": {
            "expected": len(allowed_ids),
            "present_in_extractions": len(extractions),
            "failed_or_missing_pdf": failed_docs,
            "scored_against_reference": scored_docs,
        },
        "value_metrics": {
            "micro": val_micro,
            "per_field": val_per_field,
        },
        "joint_value_location_metrics": {
            "micro": loc_micro,
            "per_field": loc_per_field,
        },
        "collection_breakdown": {
            coll: prf1(*counts) for coll, counts in sorted(coll_counts.items())
        },
    }
    return report, disagreements


def main() -> None:
    parser = argparse.ArgumentParser(description="Score invoice extractions and grounded proposals.")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--extractions", type=Path, required=True)
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--anno-dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out-metrics", type=Path, required=True)
    parser.add_argument("--out-disagreements", type=Path, required=True)
    args = parser.parse_args()

    report, disagreements = score_predictions(
        split_name=args.split,
        extractions_path=args.extractions,
        proposals_path=args.proposals,
        anno_dir=args.anno_dir,
        manifest_path=args.manifest,
    )
    args.out_metrics.parent.mkdir(parents=True, exist_ok=True)
    args.out_metrics.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    args.out_disagreements.parent.mkdir(parents=True, exist_ok=True)
    with args.out_disagreements.open("w", encoding="utf-8") as fh:
        for d in disagreements:
            fh.write(json.dumps(d) + "\n")

    print(json.dumps(report["value_metrics"]["micro"], indent=2))
    print(json.dumps(report["joint_value_location_metrics"]["micro"], indent=2))


if __name__ == "__main__":
    main()
