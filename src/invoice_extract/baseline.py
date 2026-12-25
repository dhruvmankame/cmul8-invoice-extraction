"""Baseline OCR + keyword/regex/coordinate-proximity invoice extractor (v1.0).

Preserved unchanged for comparison against the improved approach on the 150-doc test set.
"""

from __future__ import annotations

import re
from invoice_extract.normalize import CHOSEN_FIELDS, normalize_field_value
from invoice_extract.ocr import OcrWord, PageOcr

MODEL_VERSION = "baseline_tesseract_rules_v1"

DATE_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{1,2},?\s+\d{2,4})\b",
    re.IGNORECASE,
)
AMOUNT_RE = re.compile(r"(?:[$€£]\s*)?\d{1,3}(?:,\d{3})*\.\d{2}\b|\b\d+\.\d{2}\b")
ID_TOKEN_RE = re.compile(r"^[A-Z0-9][A-Z0-9\-/]{2,}$", re.IGNORECASE)

FIELD_KEYWORDS = {
    "invoice_number": ("invoice", "inv", "inv.", "inv#", "bill", "number", "no", "no."),
    "purchase_order_number": ("purchase", "p.o.", "p.o", "po", "po#", "order"),
    "invoice_date": ("invoice", "date", "invoiced", "dated", "billing"),
    "due_date": ("due", "payable", "terms", "payment"),
    "total_amount": ("total", "amount", "grand", "balance", "net", "pay"),
    "total_tax": ("tax", "sales", "vat", "gst"),
}


def box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def merge_boxes(boxes: list[tuple[float, float, float, float]]) -> list[float]:
    return [
        round(min(b[0] for b in boxes), 2),
        round(min(b[1] for b in boxes), 2),
        round(max(b[2] for b in boxes), 2),
        round(max(b[3] for b in boxes), 2),
    ]


def group_lines(words: tuple[OcrWord, ...]) -> list[list[OcrWord]]:
    buckets: dict[tuple[int, int], list[OcrWord]] = {}
    for w in words:
        buckets.setdefault((w.block_num, w.line_num), []).append(w)
    lines = [sorted(ws, key=lambda x: x.box[0]) for ws in buckets.values()]
    lines.sort(key=lambda ln: (ln[0].box[1], ln[0].box[0]))
    return lines


def keyword_proximity_score(word: OcrWord, all_words: tuple[OcrWord, ...], field: str, width: int, height: int) -> float:
    """Simple spatial heuristic: reward words near a matching keyword to the left or directly above."""
    kws = FIELD_KEYWORDS[field]
    wx, wy = box_center(word.box)
    best = 0.0
    for other in all_words:
        if other is word:
            continue
        low = other.text.lower().strip(":#")
        if low not in kws:
            continue
        ox, oy = box_center(other.box)
        dx = (wx - ox) / max(width, 1)
        dy = (wy - oy) / max(height, 1)
        # Value should be to the right on same line (dx > 0, |dy| < 0.03) or directly below (|dx| < 0.12, 0 < dy < 0.08)
        if 0.0 <= dx <= 0.35 and abs(dy) <= 0.035:
            score = 1.0 - (dx / 0.40) - abs(dy) * 5.0
            best = max(best, score)
        elif abs(dx) <= 0.14 and 0.0 <= dy <= 0.09:
            score = 0.85 - (dy / 0.12) - abs(dx) * 2.5
            best = max(best, score)
    return max(0.0, min(1.0, best))


def extract_baseline(doc_id: str, pages: list[PageOcr]) -> tuple[dict[str, str | None], list[dict]]:
    """Run baseline OCR rules across all pages, returning (document_fields, grounded_proposals)."""
    proposals: list[dict] = []
    prop_idx = 0

    for page in pages:
        for w in page.words:
            txt = w.text.strip()
            if not txt:
                continue

            # Candidate type routing
            if DATE_RE.search(txt):
                for field in ("invoice_date", "due_date"):
                    prox = keyword_proximity_score(w, page.words, field, page.width, page.height)
                    if prox >= 0.25:
                        norm = normalize_field_value(field, txt)
                        if norm:
                            prop_idx += 1
                            proposals.append(
                                {
                                    "proposal_id": f"{doc_id}_base_{prop_idx:04d}",
                                    "document_id": doc_id,
                                    "field": field,
                                    "value": txt,
                                    "normalized_value": norm,
                                    "page": page.page,
                                    "box": [round(c, 2) for c in w.box],
                                    "page_width": page.width,
                                    "page_height": page.height,
                                    "confidence": round(0.5 * prox + 0.5 * w.conf, 4),
                                    "model_version": MODEL_VERSION,
                                }
                            )

            if AMOUNT_RE.search(txt):
                for field in ("total_amount", "total_tax"):
                    prox = keyword_proximity_score(w, page.words, field, page.width, page.height)
                    if prox >= 0.25:
                        norm = normalize_field_value(field, txt)
                        if norm:
                            prop_idx += 1
                            proposals.append(
                                {
                                    "proposal_id": f"{doc_id}_base_{prop_idx:04d}",
                                    "document_id": doc_id,
                                    "field": field,
                                    "value": txt,
                                    "normalized_value": norm,
                                    "page": page.page,
                                    "box": [round(c, 2) for c in w.box],
                                    "page_width": page.width,
                                    "page_height": page.height,
                                    "confidence": round(0.5 * prox + 0.5 * w.conf, 4),
                                    "model_version": MODEL_VERSION,
                                }
                            )

            if ID_TOKEN_RE.match(txt) and any(ch.isdigit() for ch in txt) and not DATE_RE.search(txt) and not AMOUNT_RE.search(txt):
                for field in ("invoice_number", "purchase_order_number"):
                    prox = keyword_proximity_score(w, page.words, field, page.width, page.height)
                    if prox >= 0.30:
                        norm = normalize_field_value(field, txt)
                        if norm:
                            prop_idx += 1
                            proposals.append(
                                {
                                    "proposal_id": f"{doc_id}_base_{prop_idx:04d}",
                                    "document_id": doc_id,
                                    "field": field,
                                    "value": txt,
                                    "normalized_value": norm,
                                    "page": page.page,
                                    "box": [round(c, 2) for c in w.box],
                                    "page_width": page.width,
                                    "page_height": page.height,
                                    "confidence": round(0.5 * prox + 0.5 * w.conf, 4),
                                    "model_version": MODEL_VERSION,
                                }
                            )

    # Document-level selection: highest confidence candidate per field
    fields: dict[str, str | None] = {f: None for f in CHOSEN_FIELDS}
    for f in CHOSEN_FIELDS:
        cands = [p for p in proposals if p["field"] == f]
        if cands:
            best = max(cands, key=lambda p: (p["confidence"] or 0.0, -p["page"]))
            fields[f] = best["normalized_value"]

    return fields, proposals
