"""Improved invoice extractor: enhanced OCR preprocessing, multi-token span matching,
negative-keyword disambiguation, spatial/arithmetic consistency, and optional lightweight
dev-trained scikit-learn candidate reranker (<< 1M parameters, BSD-3-Clause).
"""

from __future__ import annotations

import argparse
from decimal import Decimal, InvalidOperation
import json
import pickle
import re
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

from invoice_extract.baseline import (
    AMOUNT_RE,
    DATE_RE,
    ID_TOKEN_RE,
    box_center,
    group_lines,
    merge_boxes,
)
from invoice_extract.normalize import CHOSEN_FIELDS, load_inv_cdip_reference, normalize_field_value
from invoice_extract.ocr import OcrWord, PageOcr
from invoice_extract.split import DEFAULT_MANIFEST, load_frozen_split

MODEL_VERSION = "improved_layout_reranker_v1"
MODEL_ARTIFACT = Path("artifacts/models/candidate_reranker.pkl")
MODEL_CARD = Path("artifacts/models/model_card.json")

POSITIVE_PHRASES = {
    "invoice_number": ("invoice no", "invoice #", "invoice number", "inv no", "inv #", "bill no", "invoice"),
    "purchase_order_number": ("purchase order", "p.o. no", "po no", "po #", "p.o.#", "p.o.", "order no", "cust order"),
    "invoice_date": ("invoice date", "date invoiced", "billing date", "inv date", "date"),
    "due_date": ("due date", "payment due", "pay by", "net due", "due"),
    "total_amount": ("total amount", "grand total", "invoice total", "total due", "net total", "total"),
    "total_tax": ("sales tax", "total tax", "tax amount", "vat", "gst", "tax"),
}

NEGATIVE_KEYWORDS = {
    "invoice_number": ("purchase", "p.o.", "po", "order", "page", "phone", "fax", "zip", "account"),
    "purchase_order_number": ("invoice", "inv", "page", "phone", "fax"),
    "invoice_date": ("due", "received", "ship", "order"),
    "due_date": ("invoice", "invoiced", "ship", "order"),
    "total_amount": ("subtotal", "sub-total", "tax", "freight", "shipping", "discount", "unit", "qty"),
    "total_tax": ("subtotal", "grand", "invoice", "freight", "shipping"),
}

MONTH_DATE_RE = re.compile(
    r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z.]*\s+\d{1,2},?\s+\d{2,4}\b",
    re.IGNORECASE,
)


def extract_candidate_spans(page: PageOcr) -> list[tuple[str, tuple[float, float, float, float], float, str]]:
    """Build single-word and multi-word (month dates, '$ 110.00') candidate spans."""
    spans: list[tuple[str, tuple[float, float, float, float], float, str]] = []
    lines = group_lines(page.words)

    for line in lines:
        n = len(line)
        # Single-word spans
        for w in line:
            t = w.text.strip()
            if not t:
                continue
            if DATE_RE.search(t):
                spans.append((t, w.box, w.conf, "date"))
            if AMOUNT_RE.search(t):
                spans.append((t, w.box, w.conf, "amount"))
            if ID_TOKEN_RE.match(t) and any(c.isdigit() for c in t) and not DATE_RE.search(t) and not AMOUNT_RE.search(t):
                spans.append((t, w.box, w.conf, "id"))

        # Multi-word spans (2-3 consecutive tokens on same line: e.g. 'May 26, 1989' or '$ 110.00')
        for i in range(n - 1):
            pair_txt = f"{line[i].text} {line[i + 1].text}"
            if line[i].text.strip() in ("$", "€", "£") and AMOUNT_RE.fullmatch(line[i + 1].text.strip()):
                box = tuple(merge_boxes([line[i].box, line[i + 1].box]))
                spans.append((pair_txt, box, min(line[i].conf, line[i + 1].conf), "amount"))
            if i + 2 < n:
                tri_txt = f"{line[i].text} {line[i + 1].text} {line[i + 2].text}"
                if MONTH_DATE_RE.fullmatch(tri_txt.strip()):
                    box = tuple(merge_boxes([line[i].box, line[i + 1].box, line[i + 2].box]))
                    conf = sum(line[k].conf for k in range(i, i + 3)) / 3.0
                    spans.append((tri_txt, box, conf, "date"))

    return spans


def compute_context_features(
    span_box: tuple[float, float, float, float],
    span_conf: float,
    field: str,
    page: PageOcr,
) -> list[float]:
    """Compute interpretable geometric + lexical features for candidate reranking."""
    cx, cy = box_center(span_box)
    nx = cx / max(page.width, 1)
    ny = cy / max(page.height, 1)

    lines = group_lines(page.words)
    pos_phrases = POSITIVE_PHRASES[field]
    neg_kws = NEGATIVE_KEYWORDS[field]

    best_right_pos = 0.0
    best_below_pos = 0.0
    neg_penalty = 0.0

    for line in lines:
        line_text = " ".join(w.text for w in line).lower()
        line_box = tuple(merge_boxes([w.box for w in line]))
        lx, ly = box_center(line_box)
        dx = (cx - lx) / max(page.width, 1)
        dy = (cy - ly) / max(page.height, 1)

        # Check words strictly to the left on same line
        left_words = [w for w in line if w.box[2] <= span_box[0] + 5 and abs(box_center(w.box)[1] - cy) <= page.height * 0.03]
        left_text = " ".join(w.text for w in left_words).lower()

        if left_text:
            for p_idx, phrase in enumerate(pos_phrases):
                if phrase in left_text:
                    weight = 1.0 - (p_idx * 0.08)
                    best_right_pos = max(best_right_pos, weight)
            for nk in neg_kws:
                if re.search(rf"\b{re.escape(nk)}\b", left_text):
                    neg_penalty = max(neg_penalty, 1.0)

        # Check header line directly above (0 < dy < 0.08, horizontally aligned)
        if 0.005 <= dy <= 0.085 and abs(dx) <= 0.22:
            for p_idx, phrase in enumerate(pos_phrases):
                if phrase in line_text:
                    weight = (0.90 - p_idx * 0.07) * (1.0 - dy / 0.12)
                    best_below_pos = max(best_below_pos, weight)
            for nk in neg_kws:
                if re.search(rf"\b{re.escape(nk)}\b", line_text):
                    neg_penalty = max(neg_penalty, 0.7)

    # Spatial prior: header fields sit near top; financial totals sit in lower half
    if field in ("invoice_number", "purchase_order_number", "invoice_date", "due_date"):
        spatial_prior = max(0.0, 1.0 - ny)
    else:
        spatial_prior = ny

    is_first_page = 1.0 if page.page == 1 else 0.0
    return [best_right_pos, best_below_pos, neg_penalty, spatial_prior, span_conf, nx, ny, is_first_page]


def heuristic_score(features: list[float]) -> float:
    right_pos, below_pos, neg_pen, spatial_prior, conf, _nx, _ny, is_p1 = features
    raw = 0.45 * right_pos + 0.35 * below_pos + 0.12 * spatial_prior + 0.12 * conf + 0.05 * is_p1 - 0.55 * neg_pen
    return max(0.0, min(1.0, raw))


def load_optional_reranker(model_path: Path = MODEL_ARTIFACT):
    if model_path.exists():
        with model_path.open("rb") as fh:
            return pickle.load(fh)
    return None


def extract_improved(
    doc_id: str,
    pages: list[PageOcr],
    reranker: dict | None = None,
) -> tuple[dict[str, str | None], list[dict]]:
    """Run improved layout + disambiguation + arithmetic consistency extractor."""
    proposals: list[dict] = []
    prop_idx = 0

    type_to_fields = {
        "date": ("invoice_date", "due_date"),
        "amount": ("total_amount", "total_tax"),
        "id": ("invoice_number", "purchase_order_number"),
    }

    for page in pages:
        spans = extract_candidate_spans(page)
        for text, box, conf, span_type in spans:
            for field in type_to_fields[span_type]:
                feats = compute_context_features(box, conf, field, page)
                if feats[0] <= 0.0 and feats[1] <= 0.0:
                    continue
                if reranker and field in reranker:
                    prob = float(reranker[field].predict_proba(np.array([feats]))[0, 1])
                    score = 0.5 * prob + 0.5 * heuristic_score(feats)
                else:
                    score = heuristic_score(feats)

                if score < 0.25:
                    continue
                norm = normalize_field_value(field, text)
                if not norm:
                    continue
                prop_idx += 1
                proposals.append(
                    {
                        "proposal_id": f"{doc_id}_imp_{prop_idx:04d}",
                        "document_id": doc_id,
                        "field": field,
                        "value": text,
                        "normalized_value": norm,
                        "page": page.page,
                        "box": [round(c, 2) for c in box],
                        "page_width": page.width,
                        "page_height": page.height,
                        "confidence": round(score, 4),
                        "model_version": MODEL_VERSION,
                    }
                )

    # Cross-field consistency refinement for document-level selection
    fields: dict[str, str | None] = {f: None for f in CHOSEN_FIELDS}
    by_field = {f: [p for p in proposals if p["field"] == f] for f in CHOSEN_FIELDS}

    for f in ("invoice_number", "purchase_order_number", "invoice_date"):
        if by_field[f]:
            best = max(by_field[f], key=lambda p: (p["confidence"] or 0.0, -p["page"]))
            fields[f] = best["normalized_value"]

    # Due date should not precede invoice_date when both parse as YYYY-MM-DD
    if by_field["due_date"]:
        inv_dt = fields["invoice_date"]
        valid_due = [
            p for p in by_field["due_date"]
            if not (inv_dt and len(inv_dt) == 10 and len(p["normalized_value"] or "") == 10 and p["normalized_value"] < inv_dt)
        ] or by_field["due_date"]
        fields["due_date"] = max(valid_due, key=lambda p: (p["confidence"] or 0.0, -p["page"]))["normalized_value"]

    # Total amount & total tax: prefer total_amount >= total_tax and reward larger grand total on ties
    def to_dec(s: str | None) -> Decimal:
        try:
            return Decimal(s or "0")
        except InvalidOperation:
            return Decimal("0")

    if by_field["total_amount"]:
        best_tot = max(
            by_field["total_amount"],
            key=lambda p: (round(p["confidence"] or 0.0, 2), to_dec(p["normalized_value"])),
        )
        fields["total_amount"] = best_tot["normalized_value"]

    if by_field["total_tax"]:
        tot_val = to_dec(fields["total_amount"])
        valid_tax = [
            p for p in by_field["total_tax"]
            if tot_val <= 0 or to_dec(p["normalized_value"]) < tot_val
        ] or by_field["total_tax"]
        fields["total_tax"] = max(valid_tax, key=lambda p: (p["confidence"] or 0.0, -p["page"]))["normalized_value"]

    return fields, proposals


def main_train() -> None:
    """Train lightweight LogisticRegression candidate rerankers strictly on the 200 dev documents."""
    parser = argparse.ArgumentParser(description="Train dev-only candidate reranker (<= 4B params; ~54 params).")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ocr-cache", type=Path, default=Path("data/dev_ocr_cache.json"))
    parser.add_argument("--anno-dir", type=Path, default=Path("data/annotations"))
    parser.add_argument("--model-out", type=Path, default=MODEL_ARTIFACT)
    args = parser.parse_args()

    split = load_frozen_split(args.manifest)
    split.assert_only_split(list(split.dev_ids), "dev")

    if not args.ocr_cache.exists():
        raise FileNotFoundError(
            f"OCR cache not found at {args.ocr_cache}. Run `uv run inv-run-baseline --split dev --save-ocr-cache` first."
        )

    cache = json.loads(args.ocr_cache.read_text(encoding="utf-8"))
    X_by_field: dict[str, list[list[float]]] = {f: [] for f in CHOSEN_FIELDS}
    y_by_field: dict[str, list[int]] = {f: [] for f in CHOSEN_FIELDS}

    for doc_id in split.dev_ids:
        anno_path = args.anno_dir / f"{doc_id}.json"
        if doc_id not in cache or not anno_path.exists():
            continue
        ref = load_inv_cdip_reference(anno_path, doc_id)
        ref_vals = {f: {o["normalized_value"] for o in ref["occurrences"] if o["field"] == f} for f in CHOSEN_FIELDS}
        for page_dict in cache[doc_id]:
            page = PageOcr(
                page=page_dict["page"],
                width=page_dict["width"],
                height=page_dict["height"],
                words=tuple(
                    OcrWord(w["text"], tuple(w["box"]), w["conf"], w["line_num"], w["block_num"])
                    for w in page_dict["words"]
                ),
            )
            for text, box, conf, span_type in extract_candidate_spans(page):
                target_fields = (
                    ("invoice_date", "due_date") if span_type == "date"
                    else ("total_amount", "total_tax") if span_type == "amount"
                    else ("invoice_number", "purchase_order_number")
                )
                for field in target_fields:
                    feats = compute_context_features(box, conf, field, page)
                    if feats[0] <= 0.0 and feats[1] <= 0.0:
                        continue
                    norm = normalize_field_value(field, text)
                    label = 1 if (norm and norm in ref_vals[field]) else 0
                    X_by_field[field].append(feats)
                    y_by_field[field].append(label)

    models = {}
    total_params = 0
    for field in CHOSEN_FIELDS:
        ys = y_by_field[field]
        if len(set(ys)) == 2 and len(ys) >= 10:
            clf = LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
            clf.fit(np.array(X_by_field[field]), np.array(ys))
            models[field] = clf
            total_params += clf.coef_.size + clf.intercept_.size

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    with args.model_out.open("wb") as fh:
        pickle.dump(models, fh)

    MODEL_CARD.write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "architecture": "Per-field scikit-learn LogisticRegression candidate reranker over 8 spatial/lexical features",
                "total_parameters": int(total_params),
                "parameter_limit": 4_000_000_000,
                "license": "BSD-3-Clause (scikit-learn) + Apache-2.0 (Tesseract OCR)",
                "trained_split": "dev (strictly 200 dev IDs)",
                "manifest_sha256": split.manifest_sha256,
                "fields_trained": sorted(models.keys()),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Trained {len(models)} field rerankers ({total_params} parameters) -> {args.model_out}")
