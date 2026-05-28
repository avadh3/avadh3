"""Convert PDF pages to PNG images in memory."""

import fitz  # pymupdf


def pdf_to_images(pdf_path: str, dpi: int = 200) -> list[bytes]:
    """Return one PNG bytes object per page of the PDF."""
    doc = fitz.open(pdf_path)
    images = []
    scale = dpi / 72  # fitz native resolution is 72 dpi
    mat = fitz.Matrix(scale, scale)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        images.append(pix.tobytes("png"))
    doc.close()
    return images
