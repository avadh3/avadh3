#!/usr/bin/env python3
"""
Gujarati Handwritten Notes → Excel Pipeline

Usage (Gemini — free, no credit card):
    export GEMINI_API_KEY="AIza..."
    python main.py --input ./pdfs --output dataset.xlsx

Usage (Anthropic Claude):
    export ANTHROPIC_API_KEY="sk-ant-..."
    python main.py --input ./pdfs --output dataset.xlsx --backend anthropic

Options:
    --backend   gemini (default) | anthropic
    --model     override the default model for the chosen backend
    --dpi       image resolution for PDF conversion (default 200; try 250-300 for dense handwriting)
"""

import argparse
import os
import sys
from pathlib import Path

from pipeline.ocr import extract_table
from pipeline.pdf_utils import pdf_to_images
from pipeline.writer import write_excel


_BACKEND_DEFAULTS = {
    "gemini": "gemini-2.0-flash",
    "anthropic": "claude-opus-4-7",
}

_ENV_KEYS = {
    "gemini": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
    "anthropic": ["ANTHROPIC_API_KEY"],
}


def _resolve_api_key(backend: str, cli_key: str | None) -> str:
    if cli_key:
        return cli_key
    for var in _ENV_KEYS[backend]:
        val = os.environ.get(var)
        if val:
            return val
    env_names = " or ".join(_ENV_KEYS[backend])
    sys.exit(f"Error: No API key found. Set {env_names} or pass --api-key.")


def _build_client(backend: str, api_key: str, model: str):
    if backend == "gemini":
        from google import genai
        return genai.Client(api_key=api_key)
    else:
        import anthropic
        return anthropic.Anthropic(api_key=api_key)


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
    backend = args.backend
    model = args.model or _BACKEND_DEFAULTS[backend]
    api_key = _resolve_api_key(backend, args.api_key)
    client = _build_client(backend, api_key, model)

    print(f"\nBackend : {backend}  |  Model: {model}")

    pdfs = collect_pdfs(Path(args.input))
    print(f"PDFs    : {len(pdfs)} file(s)\n")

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
                    model=model,
                    backend=backend,
                )
            except Exception as exc:
                print(f"  [WARN] {label}: {exc}")
                failed_pages.append(label)
                continue

            if result["headers"] and not all_headers:
                all_headers = result["headers"]
                print(f"  Columns detected ({len(all_headers)}): {all_headers}")

            rows = result.get("rows", [])
            ncols = len(all_headers) if all_headers else (len(rows[0]) if rows else 0)
            for row in rows:
                if len(row) < ncols:
                    row += [""] * (ncols - len(row))
                all_rows.append(row[:ncols])

            print(f"  Page {page_num}: {len(rows)} row(s)")

    if not all_rows:
        sys.exit("No data was extracted. Check that your PDFs contain readable table content.")

    if not all_headers:
        ncols = max(len(r) for r in all_rows)
        all_headers = [f"Column {i + 1}" for i in range(ncols)]
        print("[WARN] No headers detected — using generic column names.")

    write_excel(all_headers, all_rows, Path(args.output))
    print(f"\nTotal rows: {len(all_rows)}")
    if failed_pages:
        print(f"Failed pages ({len(failed_pages)}): {', '.join(failed_pages)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert handwritten Gujarati PDF notes to an Excel dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input", "-i", required=True,
                        help="PDF file or folder of PDFs.")
    parser.add_argument("--output", "-o", default="gujarati_dataset.xlsx",
                        help="Output .xlsx file (default: gujarati_dataset.xlsx).")
    parser.add_argument("--backend", choices=["gemini", "anthropic"], default="gemini",
                        help="OCR backend to use (default: gemini).")
    parser.add_argument("--model", default=None,
                        help="Model name override. Defaults: gemini-2.0-flash / claude-opus-4-7.")
    parser.add_argument("--dpi", type=int, default=200,
                        help="PDF-to-image resolution (default: 200). Use 250-300 for dense handwriting.")
    parser.add_argument("--api-key",
                        help="API key. Falls back to GEMINI_API_KEY / ANTHROPIC_API_KEY env vars.")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
