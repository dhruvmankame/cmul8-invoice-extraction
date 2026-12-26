"""Label Studio offline import builder and reviewed-export change-log generator."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from invoice_extract.evaluate import compute_iou


def pixel_box_to_ls_percent(box: list[float], width: int, height: int) -> dict[str, float]:
    x1, y1, x2, y2 = box
    return {
        "x": round((x1 / width) * 100.0, 4),
        "y": round((y1 / height) * 100.0, 4),
        "width": round(((x2 - x1) / width) * 100.0, 4),
        "height": round(((y2 - y1) / height) * 100.0, 4),
    }


def ls_percent_to_pixel_box(val: dict, width: int, height: int) -> list[float]:
    x1 = (val["x"] / 100.0) * width
    y1 = (val["y"] / 100.0) * height
    x2 = ((val["x"] + val["width"]) / 100.0) * width
    y2 = ((val["y"] + val["height"]) / 100.0) * height
    return [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]


def build_label_studio_tasks(
    proposals: list[dict],
    image_url_prefix: str = "/data/local-files/?d=pages",
    doc_ids: set[str] | None = None,
) -> list[dict]:
    by_doc_page: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for p in proposals:
        if doc_ids is not None and p["document_id"] not in doc_ids:
            continue
        by_doc_page[(p["document_id"], p["page"])].append(p)

    tasks: list[dict] = []
    for (doc_id, page), props in sorted(by_doc_page.items()):
        w, h = props[0]["page_width"], props[0]["page_height"]
        model_version = props[0]["model_version"]
        results = []
        for p in props:
            region_id = p["proposal_id"]
            pct = pixel_box_to_ls_percent(p["box"], w, h)
            results.append(
                {
                    "id": region_id,
                    "from_name": "label",
                    "to_name": "image",
                    "type": "rectanglelabels",
                    "original_width": w,
                    "original_height": h,
                    "value": {**pct, "rotation": 0, "rectanglelabels": [p["field"]]},
                }
            )
            results.append(
                {
                    "id": region_id,
                    "from_name": "transcription",
                    "to_name": "image",
                    "type": "textarea",
                    "original_width": w,
                    "original_height": h,
                    "value": {**pct, "rotation": 0, "text": [p.get("normalized_value") or p["value"]]},
                }
            )

        tasks.append(
            {
                "data": {
                    "document_id": doc_id,
                    "page": page,
                    "page_width": w,
                    "page_height": h,
                    "image": f"{image_url_prefix}/{doc_id}_p{page}.png",
                },
                "predictions": [
                    {
                        "model_version": model_version,
                        "result": results,
                    }
                ],
            }
        )
    return tasks


def parse_ls_regions(result_list: list[dict], width: int, height: int) -> dict[str, dict]:
    regions: dict[str, dict] = {}
    for item in result_list:
        rid = item.get("id")
        if not rid:
            continue
        reg = regions.setdefault(rid, {"id": rid, "field": None, "value": None, "box": None})
        val = item.get("value") or {}
        if item.get("type") == "rectanglelabels":
            labels = val.get("rectanglelabels") or []
            reg["field"] = labels[0] if labels else None
            reg["box"] = ls_percent_to_pixel_box(val, width, height)
        elif item.get("type") == "textarea":
            texts = val.get("text") or []
            reg["value"] = texts[0] if texts else ""
            if reg["box"] is None and "x" in val:
                reg["box"] = ls_percent_to_pixel_box(val, width, height)
    return regions


def diff_label_studio_review(
    reviewed_export: list[dict],
    iou_same: float = 0.95,
    import_tasks: list[dict] | None = None,
) -> list[dict]:
    """Compare original predictions vs. reviewer annotations to produce audit change records."""
    import_lookup: dict[tuple[str, int], list[dict]] = {}
    if import_tasks:
        for it in import_tasks:
            idata = it.get("data") or {}
            key = (idata.get("document_id", ""), int(idata.get("page", 1)))
            ipreds = it.get("predictions") or []
            if ipreds and isinstance(ipreds[0], dict):
                import_lookup[key] = ipreds[0].get("result", [])

    changes: list[dict] = []
    for task in reviewed_export:
        task_id = task.get("id", "unknown")
        data = task.get("data") or {}
        doc_id = data["document_id"]
        page = int(data.get("page", 1))
        w = int(data.get("page_width", 1000))
        h = int(data.get("page_height", 1000))

        preds = task.get("predictions") or []
        annos = task.get("annotations") or []
        if not annos:
            continue

        if preds and isinstance(preds[0], dict):
            raw_before = preds[0].get("result", [])
        else:
            raw_before = import_lookup.get((doc_id, page), [])

        before_regions = parse_ls_regions(raw_before, w, h)
        after_regions = parse_ls_regions(annos[-1].get("result", []), w, h)

        matched_after: set[str] = set()
        for rid, b in before_regions.items():
            a = after_regions.get(rid)
            matched_aid = rid if a is not None else None
            if a is None:
                # Fallback match if Label Studio regenerated region IDs on save
                best_score = -1.0
                for aid, cand in after_regions.items():
                    if aid in matched_after:
                        continue
                    if cand["field"] != b["field"]:
                        continue
                    iou = compute_iou(b["box"], cand["box"]) if (b["box"] and cand["box"]) else 0.0
                    same_v = (b["value"] or "").strip() == (cand["value"] or "").strip()
                    if iou >= 0.30 or same_v:
                        score = iou + (0.5 if same_v else 0.0)
                        if score > best_score:
                            best_score = score
                            a = cand
                            matched_aid = aid

            if a is None:
                changes.append(
                    {
                        "task_id": task_id,
                        "proposal_id": rid,
                        "document_id": doc_id,
                        "page": page,
                        "field": b["field"] or "unknown",
                        "action": "rejected",
                        "before": {"field": b["field"], "value": b["value"], "box": b["box"]},
                        "after": None,
                    }
                )
            else:
                assert matched_aid is not None
                matched_after.add(matched_aid)
                same_field = b["field"] == a["field"]
                same_val = (b["value"] or "").strip() == (a["value"] or "").strip()
                same_box = bool(b["box"] and a["box"] and compute_iou(b["box"], a["box"]) >= iou_same)
                action = "accepted" if (same_field and same_val and same_box) else "corrected"
                changes.append(
                    {
                        "task_id": task_id,
                        "proposal_id": rid,
                        "document_id": doc_id,
                        "page": page,
                        "field": a["field"] or b["field"] or "unknown",
                        "action": action,
                        "before": {"field": b["field"], "value": b["value"], "box": b["box"]},
                        "after": {"field": a["field"], "value": a["value"], "box": a["box"]},
                    }
                )

        for aid, a in after_regions.items():
            if aid not in matched_after:
                changes.append(
                    {
                        "task_id": task_id,
                        "proposal_id": None,
                        "document_id": doc_id,
                        "page": page,
                        "field": a["field"] or "unknown",
                        "action": "added",
                        "before": None,
                        "after": {"field": a["field"], "value": a["value"], "box": a["box"]},
                    }
                )
    return changes


def main_export_import() -> None:
    parser = argparse.ArgumentParser(description="Convert grounded proposals JSONL to Label Studio import JSON.")
    parser.add_argument("--proposals", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("artifacts/label_studio_import.json"))
    parser.add_argument("--image-prefix", type=str, default="/data/local-files/?d=pages")
    parser.add_argument("--limit-docs", type=int, default=0)
    args = parser.parse_args()

    proposals = [json.loads(line) for line in args.proposals.read_text(encoding="utf-8").splitlines() if line.strip()]
    doc_ids = None
    if args.limit_docs > 0:
        seen = []
        for p in proposals:
            if p["document_id"] not in seen:
                seen.append(p["document_id"])
            if len(seen) >= args.limit_docs:
                break
        doc_ids = set(seen)

    tasks = build_label_studio_tasks(proposals, image_url_prefix=args.image_prefix, doc_ids=doc_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(tasks, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(tasks)} Label Studio import task(s) -> {args.out}")


def main_diff() -> None:
    parser = argparse.ArgumentParser(description="Generate review_changes.jsonl from Label Studio reviewed export.")
    parser.add_argument("--reviewed-export", type=Path, required=True)
    parser.add_argument("--import-json", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("artifacts/review_changes.jsonl"))
    args = parser.parse_args()

    reviewed = json.loads(args.reviewed_export.read_text(encoding="utf-8"))
    import_tasks = (
        json.loads(args.import_json.read_text(encoding="utf-8"))
        if args.import_json and args.import_json.exists()
        else None
    )
    changes = diff_label_studio_review(reviewed, import_tasks=import_tasks)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for ch in changes:
            fh.write(json.dumps(ch) + "\n")
    print(f"Wrote {len(changes)} review change record(s) -> {args.out}")
