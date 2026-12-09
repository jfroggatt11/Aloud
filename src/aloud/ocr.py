"""Photo of a passage -> clean text (Tesseract, Italian)."""

from __future__ import annotations

import re
from pathlib import Path


def clean_ocr_text(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("«", '"').replace("»", '"')
    text = re.sub(r"(\w)[-¬]\s*\n\s*(\w)", r"\1\2", text)  # line-break hyphenation: "pro-\ngetto"
    text = re.sub(r"[|_~^`¦•]", " ", text)  # stray scanner characters
    text = re.sub(r"\s*\n\s*", " ", text)  # unwrap lines
    return re.sub(r"\s{2,}", " ", text).strip()


def ocr_image(path: str | Path) -> str:
    import pytesseract
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(path)).convert("L")
    return clean_ocr_text(pytesseract.image_to_string(img, lang="ita"))
