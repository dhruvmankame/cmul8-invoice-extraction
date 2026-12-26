"""Qwen2.5-VL-3B-Instruct invoice field extractor with Tesseract OCR pixel-box grounding.

Model compliance:
- Model: Qwen/Qwen2.5-VL-3B-Instruct (3,754,622,976 total params <= 4B cap; Apache-2.0)
- Hardware: Single T4 GPU (16 GB VRAM) in float16 (CUDA_VISIBLE_DEVICES=0)
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import time
import tracemalloc
from pathlib import Path

from invoice_extract.normalize import CHOSEN_FIELDS, normalize_field_value
from invoice_extract.ocr import OcrWord, PageOcr, ocr_pdf
from invoice_extract.split import DEFAULT_MANIFEST, load_frozen_split

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_VERSION = "qwen2_5_vl_3b_tesseract_grounded_v1"
MODEL_LICENSE = "Apache-2.0"

PROMPT = (
    "Extract the following invoice fields from this scanned invoice image and return ONLY a valid JSON object "
    "with exact keys: invoice_number, purchase_order_number, invoice_date, due_date, total_amount, total_tax. "
    "Use null if a field is not present. Do not invent values or include explanations."
)


def _clean_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _parse_json_object(raw_text: str) -> dict[str, str | None]:
    text = (raw_text or "").strip()
    m = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not m:
        return {f: None for f in CHOSEN_FIELDS}
    try:
        parsed = json.loads(m.group(0))
        if not isinstance(parsed, dict):
            return {f: None for f in CHOSEN_FIELDS}
    except json.JSONDecodeError:
        return {f: None for f in CHOSEN_FIELDS}
    out: dict[str, str | None] = {}
    for f in CHOSEN_FIELDS:
        val = parsed.get(f)
        if val is None or str(val).strip().lower() in {"", "null", "none", "n/a"}:
            out[f] = None
        else:
            out[f] = str(val).strip()
    return out


def _ground_value_to_ocr_box(
    field: str,
    raw_value: str,
    norm_value: str,
    words: tuple[OcrWord, ...],
) -> tuple[list[float], float] | None:
    """Locate the best matching 1-to-4 token OCR span for a VLM-extracted value."""
    if not words:
        return None
    targets = [_clean_alnum(raw_value), _clean_alnum(norm_value)]
    targets = [t for t in targets if t]
    if not targets:
        return None

    best_score = 0.0
    best_box: list[float] | None = None
    n = len(words)
    max_span = 4 if "date" in field else 3

    for i in range(n):
        line_id = (words[i].block_num, words[i].line_num)
        for span in range(1, min(max_span, n - i) + 1):
            chunk = words[i : i + span]
            if any((w.block_num, w.line_num) != line_id for w in chunk):
                break
            joined = " ".join(w.text for w in chunk)
            cand_norm = normalize_field_value(field, joined) or ""
            cands = [_clean_alnum(joined), _clean_alnum(cand_norm)]
            score = 0.0
            for t in targets:
                for c in cands:
                    if not c:
                        continue
                    if c == t:
                        score = max(score, 1.0)
                    elif t in c or c in t:
                        ratio = min(len(t), len(c)) / max(len(t), len(c))
                        score = max(score, 0.75 * ratio)
                    else:
                        score = max(score, difflib.SequenceMatcher(None, t, c).ratio())
            if score > best_score:
                best_score = score
                x1 = min(w.box[0] for w in chunk)
                y1 = min(w.box[1] for w in chunk)
                x2 = max(w.box[2] for w in chunk)
                y2 = max(w.box[3] for w in chunk)
                best_box = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    if best_box is not None and best_score >= 0.55:
        return best_box, round(min(0.99, best_score), 4)
    return None


def run_qwen_vlm(
    split_name: str,
    manifest_path: Path,
    pdf_dir: Path,
    out_dir: Path,
    use_ocr_cache: Path | None = None,
    limit: int = 0,
) -> dict:
    import pypdfium2 as pdfium
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    assert torch.cuda.is_available(), "CUDA GPU required for Qwen2.5-VL-3B-Instruct."
    assert torch.cuda.device_count() == 1, (
        f"Expected single T4 GPU (CUDA_VISIBLE_DEVICES=0), saw {torch.cuda.device_count()} GPUs."
    )

    split = load_frozen_split(manifest_path)
    doc_ids = list(split.ids_for(split_name))
    if limit > 0:
        doc_ids = doc_ids[:limit]
    split.assert_only_split(doc_ids, split_name)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_extractions = out_dir / f"{split_name}_qwen_extractions.jsonl"
    out_proposals = out_dir / f"{split_name}_qwen_proposals.jsonl"
    out_run_meta = out_dir / f"{split_name}_qwen_run_meta.json"

    loaded_cache = (
        json.loads(use_ocr_cache.read_text(encoding="utf-8"))
        if (use_ocr_cache and use_ocr_cache.exists())
        else None
    )

    tracemalloc.start()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    processor = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=256 * 28 * 28, max_pixels=1024 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map="cuda:0",
    )
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    assert total_params <= 4_000_000_000, f"Model exceeds 4B cap: {total_params}"

    attempted = completed = failed = 0
    errors: list[dict] = []

    with out_extractions.open("w", encoding="utf-8") as ext_fh, out_proposals.open("w", encoding="utf-8") as prop_fh:
        for idx, doc_id in enumerate(doc_ids, start=1):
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
                pdf = pdfium.PdfDocument(str(pdf_path))
                pil_img = pdf[0].render(scale=200 / 72.0).to_pil().convert("RGB")
                pdf.close()

                if loaded_cache is not None and doc_id in loaded_cache:
                    pages = [
                        PageOcr(
                            page=pd["page"],
                            width=pd["width"],
                            height=pd["height"],
                            words=tuple(
                                OcrWord(w["text"], tuple(w["box"]), w["conf"], w["line_num"], w["block_num"])
                                for w in pd["words"]
                            ),
                        )
                        for pd in loaded_cache[doc_id]
                    ]
                else:
                    pages = ocr_pdf(pdf_path, dpi=200, preprocess="raw")
                p1 = pages[0]

                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": pil_img},
                            {"type": "text", "text": PROMPT},
                        ],
                    }
                ]
                text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = processor(text=[text_prompt], images=[pil_img], padding=True, return_tensors="pt").to("cuda:0")
                with torch.no_grad():
                    gen_ids = model.generate(**inputs, max_new_tokens=256, do_sample=False)
                trimmed = gen_ids[:, inputs.input_ids.shape[1] :]
                raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
                parsed = _parse_json_object(raw_out)

                fields_out: dict[str, str | None] = {}
                for field in CHOSEN_FIELDS:
                    raw_val = parsed.get(field)
                    norm_val = normalize_field_value(field, raw_val) if raw_val else None
                    fields_out[field] = norm_val
                    if raw_val and norm_val:
                        grounded = _ground_value_to_ocr_box(field, raw_val, norm_val, p1.words)
                        if grounded is not None:
                            box, conf = grounded
                            prop_fh.write(
                                json.dumps(
                                    {
                                        "proposal_id": f"{doc_id}_p1_{field}_0",
                                        "document_id": doc_id,
                                        "page": 1,
                                        "page_width": p1.width,
                                        "page_height": p1.height,
                                        "field": field,
                                        "value": raw_val,
                                        "normalized_value": norm_val,
                                        "box": box,
                                        "confidence": conf,
                                        "model_version": MODEL_VERSION,
                                    }
                                )
                                + "\n"
                            )

                ext_fh.write(
                    json.dumps(
                        {
                            "id": doc_id,
                            "filename": f"{doc_id}.pdf",
                            "fileurl": doc_meta["fileurl"],
                            "fields": fields_out,
                        }
                    )
                    + "\n"
                )
                completed += 1
                if idx % 25 == 0 or idx == len(doc_ids):
                    print(f"[{split_name} qwen] {idx}/{len(doc_ids)} completed ({time.perf_counter() - t0:.1f}s)", flush=True)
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
    _cur, peak_cpu = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_gpu_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    meta = {
        "mode": "qwen_vlm",
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "model_license": MODEL_LICENSE,
        "total_parameters": total_params,
        "split": split_name,
        **split.run_metadata(),
        "attempted": attempted,
        "completed": completed,
        "failed": failed,
        "elapsed_seconds": elapsed,
        "peak_cpu_memory_mb": round(peak_cpu / (1024 * 1024), 2),
        "peak_gpu_memory_mb": peak_gpu_mb,
        "outputs": {
            "extractions": str(out_extractions),
            "proposals": str(out_proposals),
        },
        "errors_sample": errors[:20],
    }
    out_run_meta.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qwen2.5-VL-3B-Instruct invoice extraction on a frozen split.")
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pdf-dir", type=Path, default=Path("data/pdfs"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--use-ocr-cache", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    meta = run_qwen_vlm(
        split_name=args.split,
        manifest_path=args.manifest,
        pdf_dir=args.pdf_dir,
        out_dir=args.out_dir,
        use_ocr_cache=args.use_ocr_cache,
        limit=args.limit,
    )
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
