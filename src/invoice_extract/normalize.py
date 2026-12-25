"""Field value normalization, INV-CDIP label mapping, and reference loading."""

from __future__ import annotations

import ast
import json
import re
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

CHOSEN_FIELDS = (
    "invoice_number",
    "purchase_order_number",
    "invoice_date",
    "due_date",
    "total_amount",
    "total_tax",
)

INV_CDIP_TO_CANONICAL = {
    "Invoice_number": "invoice_number",
    "invoice_number": "invoice_number",
    "Purchase_order": "purchase_order_number",
    "purchase_order": "purchase_order_number",
    "purchase_order_number": "purchase_order_number",
    "Invoice_date": "invoice_date",
    "invoice_date": "invoice_date",
    "due_date": "due_date",
    "Due_date": "due_date",
    "total_amount": "total_amount",
    "Total_amount": "total_amount",
    "total_tax_amount": "total_tax",
    "total_tax": "total_tax",
}

DATE_FORMATS = (
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%m/%d/%y",
    "%m-%d-%Y",
    "%m-%d-%y",
    "%d/%m/%Y",
    "%d-%b-%Y",
    "%d-%b-%y",
    "%b %d, %Y",
    "%B %d, %Y",
    "%b %d %Y",
    "%B %d %Y",
    "%b. %d, %Y",
    "%m.%d.%Y",
    "%m.%d.%y",
)


def normalize_id_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    s = re.sub(r"^(?:no\.?|num\.?|number|#|:|\s)+", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", "", s)
    s = s.strip(".,;:")
    if not s:
        return None
    return s.upper()


def normalize_date_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = re.sub(r"\s+", " ", raw.strip()).strip(".,;:")
    if not s:
        return None
    # Fix common OCR confusions in dates (O->0, l/I->1 when surrounded by digits/slashes)
    s_clean = re.sub(r"(?<=\d)[Oo](?=\d|/|-)", "0", s)
    s_clean = re.sub(r"(^|[/-])[Oo](?=\d)", r"\g<1>0", s_clean)

    for fmt in DATE_FORMATS:
        try:
            dt = datetime.strptime(s_clean, fmt)
            year = dt.year
            # Historical UCSF Tobacco invoices are mostly 1950s-2005; map 2-digit years >= 30 to 19xx
            if "%y" in fmt and year > 2029:
                year -= 100
            return f"{year:04d}-{dt.month:02d}-{dt.day:02d}"
        except ValueError:
            continue
    return s_clean


def normalize_currency_value(raw: str | None) -> str | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    # Remove currency symbols, spaces, trailing CR/DR
    s = re.sub(r"[$€£¥,\s]", "", s)
    s = re.sub(r"(?:USD|CR|DR)$", "", s, flags=re.IGNORECASE)
    # Handle OCR O -> 0 inside numeric tokens
    s = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", s)
    # Parentheses denote negative amounts
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    s = s.strip(".,;:")
    if not s:
        return None
    try:
        val = Decimal(s)
        if neg:
            val = -val
        return f"{val:.2f}"
    except InvalidOperation:
        return None


def normalize_field_value(field: str, raw: str | None) -> str | None:
    if raw is None or not str(raw).strip():
        return None
    if field in ("invoice_number", "purchase_order_number"):
        return normalize_id_value(str(raw))
    if field in ("invoice_date", "due_date"):
        return normalize_date_value(str(raw))
    if field in ("total_amount", "total_tax"):
        return normalize_currency_value(str(raw))
    return str(raw).strip() or None


def parse_image_dims(raw_dims) -> tuple[int, int]:
    """Return (width, height) from INV-CDIP image_dims string '[H, W, C]' or list."""
    if isinstance(raw_dims, str):
        parsed = ast.literal_eval(raw_dims)
    else:
        parsed = raw_dims
    height, width = int(parsed[0]), int(parsed[1])
    return width, height


def load_inv_cdip_reference(anno_path: Path, doc_id: str) -> dict:
    """Load a single INV-CDIP annotation JSON into canonical reference format."""
    data = json.loads(anno_path.read_text(encoding="utf-8"))
    width, height = parse_image_dims(data["image_dims"])
    occurrences = []
    for item in data.get("Fields", []):
        val = item.get("value") or {}
        raw_label = val.get("label")
        field = INV_CDIP_TO_CANONICAL.get(raw_label)
        if not field:
            continue
        raw_text = val.get("tag")
        bbox = val.get("bbox") or {}
        box = [
            float(bbox.get("xmin", 0)),
            float(bbox.get("ymin", 0)),
            float(bbox.get("xmax", 0)),
            float(bbox.get("ymax", 0)),
        ]
        occurrences.append(
            {
                "document_id": doc_id,
                "field": field,
                "raw_value": raw_text,
                "normalized_value": normalize_field_value(field, raw_text),
                "page": 1,
                "box": box,
                "page_width": width,
                "page_height": height,
            }
        )
    return {
        "document_id": doc_id,
        "page_width": width,
        "page_height": height,
        "occurrences": occurrences,
    }
