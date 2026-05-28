#!/usr/bin/env python3
"""
Gujarati Handwritten Notes → Excel Pipeline

Usage:
    python main.py --input ./pdfs --output dataset.xlsx
    python main.py --input notes.pdf --output dataset.xlsx --dpi 250 --model claude-opus-4-7
"""

import argparse
import os
import sys
from pathlib import Path

import anthropic

from pipeline.ocr import extract_table
from pipeline.pdf_utils import pdf_to_images
from pipeline.writer import write_excel


def collect_pdfs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            sys.exit(f"Error: {input_path} is not a PDF file.")
        return [input_path]
    if input_path.is_dir():
        pdfs = sorted(input_path.glob("*.pdf"))
        if not pdfs:
            sys.exit(f"Error: No PDF files found in {input_path}")
        return pdfs
    sys.exit(f"Error: {input_path} does not exist.")


def run(args: argparse.Namespace) -> None:
    client = anthropic.Anthropic(api_key=args.api_key or os.environ.get("ANTHROPIC_API_KEY"))

    pdfs = collect_pdfs(Path(args.input))
    print(f"\nFound {len(pdfs)} PDF(s) to process.\n")

    all_headers: list[str] = []
    all_rows: list[list[str]] = []
    failed_pages: list[str] = []

    for pdf_path in pdfs:
        print(f"Processing: {pdf_path.name}")
        images = pdf_to_images(str(pdf_path), dpi=args.dpi)
        print(f"  {len(images)} page(s)")

        for page_num, image_bytes in enumerate(images, start=1):
            label = f"{pdf_path.name} page {page_num}"
            try:
                result = extract_table(
                    client=client,
                    image_bytes=image_bytes,
                    known_headers=all_headers or None,
                    model=args.model,
                )
            except Exception as exc:
                print(f"  [WARN] Failed to extract {label}: {exc}")
                failed_pages.append(label)
                continue

            # First page (or first page that returns headers) sets the schema
            if result["headers"] and not all_headers:
                all_headers = result["headers"]
                print(f"  Detected {len(all_headers)} column(s): {all_headers}")

            rows = result.get("rows", [])

            # Pad / truncate rows to match the header count
            ncols = len(all_headers) if all_headers else (len(rows[0]) if rows else 0)
            for row in rows:
                if len(row) < ncols:
                    row += [""] * (ncols - len(row))
                all_rows.append(row[:ncols])

            print(f"  Page {page_num}: {len(rows)} row(s) extracted")

    if not all_rows:
        sys.exit("No data was extracted. Check that your PDFs contain readable table content.")

    if not all_headers:
        # Fallback: generic column names
        ncols = max(len(r) for r in all_rows)
        all_headers = [f"Column {i+1}" for i in range(ncols)]
        print("[WARN] No headers detected — using generic column names.")

    output_path = Path(args.output)
    write_excel(all_headers, all_rows, output_path)

    print(f"\nDone. Total rows extracted: {len(all_rows)}")
    if failed_pages:
        print(f"Pages with errors ({len(failed_pages)}): {', '.join(failed_pages)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert handwritten Gujarati PDF notes to an Excel dataset."
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to a single PDF file or a folder of PDFs.",
    )
    parser.add_argument(
        "--output", "-o", default="gujarati_dataset.xlsx",
        help="Output Excel file path (default: gujarati_dataset.xlsx).",
    )
    parser.add_argument(
        "--dpi", type=int, default=200,
        help="Resolution for PDF-to-image conversion (default: 200). "
             "Higher = better OCR accuracy but slower.",
    )
    parser.add_argument(
        "--model", default="claude-opus-4-7",
        help="Claude model to use (default: claude-opus-4-7).",
    )
    parser.add_argument(
        "--api-key",
        help="Anthropic API key. Falls back to ANTHROPIC_API_KEY environment variable.",
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
