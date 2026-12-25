import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from invoice_extract.baseline import extract_baseline
from invoice_extract.contracts import validate_jsonl_file
from invoice_extract.evaluate import compute_iou, score_predictions
from invoice_extract.improved import extract_improved
from invoice_extract.label_studio import (
    build_label_studio_tasks,
    diff_label_studio_review,
    ls_percent_to_pixel_box,
    pixel_box_to_ls_percent,
)
from invoice_extract.normalize import normalize_field_value
from invoice_extract.ocr import ocr_pdf
from invoice_extract.split import load_frozen_split


def _make_synthetic_invoice_pdf(pdf_path: Path) -> dict:
    """Create a clean, realistic invoice PDF so real pypdfium2 + Tesseract OCR can be tested end-to-end."""
    w, h = 1650, 2200
    img = Image.new("RGB", (w, h), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
        bold = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
    except Exception:
        font = ImageFont.load_default()
        bold = font

    draw.text((120, 100), "ACME PAPER SUPPLY CO.", fill="black", font=bold)
    draw.text((120, 220), "Invoice No: INV-2026-884", fill="black", font=font)
    draw.text((120, 290), "Purchase Order: PO-99102", fill="black", font=font)
    draw.text((120, 360), "Invoice Date: 05/26/89", fill="black", font=font)
    draw.text((120, 430), "Due Date: 06/25/89", fill="black", font=font)
    draw.text((120, 700), "Subtotal: $100.00", fill="black", font=font)
    draw.text((120, 780), "Sales Tax: $10.00", fill="black", font=font)
    draw.text((120, 860), "Total Amount: $110.00", fill="black", font=bold)

    img.save(pdf_path, "PDF", resolution=200.0)
    return {
        "invoice_number": "INV-2026-884",
        "purchase_order_number": "PO-99102",
        "invoice_date": "1989-05-26",
        "due_date": "1989-06-25",
        "total_tax": "10.00",
        "total_amount": "110.00",
    }


def test_normalization_rules():
    assert normalize_field_value("invoice_number", "No. inv-1024 ") == "INV-1024"
    assert normalize_field_value("invoice_date", "05/26/89") == "1989-05-26"
    assert normalize_field_value("invoice_date", "May 26, 1989") == "1989-05-26"
    assert normalize_field_value("total_amount", "$1,250.50") == "1250.50"
    assert normalize_field_value("total_tax", "  ") is None


def test_label_studio_coordinate_roundtrip():
    box = [200.0, 400.0, 500.0, 460.0]
    pct = pixel_box_to_ls_percent(box, 2000, 3000)
    back = ls_percent_to_pixel_box(pct, 2000, 3000)
    assert compute_iou(box, back) > 0.999


def test_full_ocr_extraction_schema_eval_and_label_studio_diff(tmp_path: Path):
    split = load_frozen_split(Path("artifacts/split_manifest.json"))
    doc_id = split.dev_ids[0]

    pdf_path = tmp_path / f"{doc_id}.pdf"
    expected = _make_synthetic_invoice_pdf(pdf_path)

    # 1. Real PDF render + real Tesseract OCR
    pages = ocr_pdf(pdf_path, dpi=200, preprocess="raw")
    assert len(pages) == 1
    assert len(pages[0].words) >= 15

    # 2. Run both Baseline and Improved extractors
    base_fields, base_props = extract_baseline(doc_id, pages)
    imp_fields, imp_props = extract_improved(doc_id, pages)

    assert imp_fields["invoice_number"] == expected["invoice_number"]
    assert imp_fields["invoice_date"] == expected["invoice_date"]
    assert imp_fields["total_amount"] == expected["total_amount"]
    assert imp_fields["total_tax"] == expected["total_tax"]
    assert len(base_props) > 0 and len(imp_props) > 0

    # 3. Validate Extraction JSONL & Grounded Proposals against JSON Schemas
    ext_file = tmp_path / "dev_improved_extractions.jsonl"
    prop_file = tmp_path / "dev_improved_proposals.jsonl"
    ext_file.write_text(
        json.dumps(
            {
                "id": doc_id,
                "filename": f"{doc_id}.pdf",
                "fileurl": split.documents_by_id[doc_id]["fileurl"],
                "fields": imp_fields,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    prop_file.write_text("\n".join(json.dumps(p) for p in imp_props) + "\n", encoding="utf-8")

    assert validate_jsonl_file(ext_file, "extraction_record.schema.json") == 1
    assert validate_jsonl_file(prop_file, "grounded_proposal.schema.json") == len(imp_props)

    # 4. Run Evaluator against a matching reference annotation
    anno_dir = tmp_path / "annos"
    anno_dir.mkdir()
    ref_fields = []
    for p in imp_props:
        if p["field"] in ("invoice_number", "invoice_date", "total_amount", "total_tax"):
            ref_fields.append(
                {
                    "key": {"tag": p["field"], "bbox": {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 10}},
                    "value": {
                        "label": "total_tax_amount" if p["field"] == "total_tax" else p["field"],
                        "tag": p["value"],
                        "bbox": {
                            "xmin": p["box"][0],
                            "ymin": p["box"][1],
                            "xmax": p["box"][2],
                            "ymax": p["box"][3],
                        },
                    },
                }
            )
    (anno_dir / f"{doc_id}.json").write_text(
        json.dumps({"image_dims": f"[{pages[0].height}, {pages[0].width}, 1]", "Fields": ref_fields}),
        encoding="utf-8",
    )
    report, _dis = score_predictions("dev", ext_file, prop_file, anno_dir)
    assert report["value_metrics"]["micro"]["f1"] >= 0.8
    assert report["joint_value_location_metrics"]["micro"]["f1"] >= 0.8

    # 5. Label Studio import + simulated Accept / Reject / Correct / Add review diff
    tasks = build_label_studio_tasks(imp_props[:3])
    assert len(tasks) == 1
    task = tasks[0]
    task["id"] = 101
    pred_results = task["predictions"][0]["result"]

    # Keep region 0 unchanged (accepted), drop region 1 (rejected), edit region 2 text (corrected), add new region (added)
    r0_id = imp_props[0]["proposal_id"]
    r2_id = imp_props[2]["proposal_id"]
    reviewed_results = []
    for item in pred_results:
        if item["id"] == r0_id:
            reviewed_results.append(item)
        elif item["id"] == r2_id:
            edited = json.loads(json.dumps(item))
            if edited["type"] == "textarea":
                edited["value"]["text"] = ["CORRECTED-VAL"]
            reviewed_results.append(edited)
    reviewed_results.append(
        {
            "id": "manual_added_1",
            "from_name": "label",
            "to_name": "image",
            "type": "rectanglelabels",
            "value": {"x": 10, "y": 10, "width": 15, "height": 4, "rectanglelabels": ["due_date"]},
        }
    )
    reviewed_results.append(
        {
            "id": "manual_added_1",
            "from_name": "transcription",
            "to_name": "image",
            "type": "textarea",
            "value": {"x": 10, "y": 10, "width": 15, "height": 4, "text": ["1989-06-25"]},
        }
    )
    task["annotations"] = [{"id": 1, "result": reviewed_results}]

    changes = diff_label_studio_review([task])
    actions = {c["action"] for c in changes}
    assert actions == {"accepted", "rejected", "corrected", "added"}

    changes_file = tmp_path / "review_changes.jsonl"
    changes_file.write_text("\n".join(json.dumps(c) for c in changes) + "\n", encoding="utf-8")
    assert validate_jsonl_file(changes_file, "review_change.schema.json") == len(changes)
