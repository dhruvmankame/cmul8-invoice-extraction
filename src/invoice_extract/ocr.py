"""PDF page rendering (pypdfium2) and word-level OCR (Tesseract TSV) with pixel boxes."""

from __future__ import annotations

import csv
import io
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from PIL import Image, ImageOps
import pypdfium2 as pdfium


@dataclass(frozen=True)
class OcrWord:
    text: str
    box: tuple[float, float, float, float]  # [x1, y1, x2, y2] in page pixels
    conf: float  # 0.0 .. 1.0
    line_num: int
    block_num: int


@dataclass(frozen=True)
class PageOcr:
    page: int  # 1-indexed
    width: int
    height: int
    words: tuple[OcrWord, ...]


def render_pdf_pages(pdf_path: Path, dpi: int = 200, max_pages: int | None = 1) -> list[Image.Image]:
    """Render every page of a PDF to PIL RGB images using pypdfium2."""
    doc = pdfium.PdfDocument(str(pdf_path))
    scale = dpi / 72.0
    images: list[Image.Image] = []
    try:
        n_pages = min(len(doc), max_pages) if max_pages else len(doc)
        for i in range(n_pages):
            page = doc[i]
            bitmap = page.render(scale=scale)
            images.append(bitmap.to_pil().convert("RGB"))
            page.close()
    finally:
        doc.close()
    return images


def preprocess_image(img: Image.Image, mode: str = "raw") -> Image.Image:
    """Optional lightweight preprocessing for degraded scans."""
    if mode == "enhanced":
        gray = ImageOps.grayscale(img)
        enhanced = ImageOps.autocontrast(gray, cutoff=1)
        return enhanced.convert("RGB")
    return img


def run_tesseract_on_image(img: Image.Image, page_num: int = 1, preprocess: str = "raw", psm: int = 6) -> PageOcr:
    """Run system tesseract CLI with TSV output to obtain word text, confidence, and pixel boxes."""
    proc_img = preprocess_image(img, mode=preprocess)
    width, height = proc_img.size

    with tempfile.NamedTemporaryFile(suffix=".png", delete=True) as tmp:
        proc_img.save(tmp.name, format="PNG")
        cmd = [
            "tesseract",
            tmp.name,
            "stdout",
            "--oem",
            "3",
            "--psm",
            str(psm),
            "tsv",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)

    words: list[OcrWord] = []
    reader = csv.DictReader(io.StringIO(result.stdout), delimiter="\t")
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            conf_raw = float(row.get("conf", -1))
            if conf_raw < 0:
                continue
            left = float(row["left"])
            top = float(row["top"])
            w = float(row["width"])
            h = float(row["height"])
            line_num = int(row.get("line_num", 0))
            block_num = int(row.get("block_num", 0))
        except (KeyError, ValueError):
            continue
        if w <= 0 or h <= 0:
            continue
        words.append(
            OcrWord(
                text=text,
                box=(left, top, left + w, top + h),
                conf=max(0.0, min(1.0, conf_raw / 100.0)),
                line_num=line_num,
                block_num=block_num,
            )
        )

    return PageOcr(page=page_num, width=width, height=height, words=tuple(words))


def ocr_pdf(pdf_path: Path, dpi: int = 200, preprocess: str = "raw", max_pages: int | None = 1) -> list[PageOcr]:
    pages = render_pdf_pages(pdf_path, dpi=dpi, max_pages=max_pages)
    return [
        run_tesseract_on_image(img, page_num=idx + 1, preprocess=preprocess)
        for idx, img in enumerate(pages)
    ]
