"""Extract tabular data from scanned Gujarati handwriting.

Supports two backends:
  - "anthropic"  →  Claude Vision  (pass an anthropic.Anthropic client)
  - "gemini"     →  Gemini Vision  (pass a google.generativeai.GenerativeModel)
"""

import base64
import json
import re
import time


_EXTRACT_PROMPT = """\
You are reading a scanned page of handwritten Gujarati notes that are arranged as a \
table or ledger (rows and columns).

Your job:
1. Identify every column header visible on this page (Gujarati text at the top of the table).
2. Extract every data row exactly as written.
3. Return ONLY valid JSON — no explanation, no markdown fences — in this exact schema:

{{
  "headers": ["<col1>", "<col2>", ...],
  "rows": [
    ["<val1>", "<val2>", ...],
    ...
  ]
}}

Rules:
- Preserve Gujarati text exactly as written. Do NOT transliterate to English.
- Use an empty string "" for any cell that is blank or illegible.
- Include "headers" only when column titles are clearly visible on this page; \
  otherwise set "headers" to [].
- Every row must have the same number of values as the header (pad with "" if needed).
{hint}
Return ONLY the JSON object."""

_RETRY_PROMPT = """\
The previous response was not valid JSON. Please look at the image again and return \
ONLY the JSON object with "headers" and "rows" keys. No other text whatsoever."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_prompt(known_headers: list[str] | None) -> str:
    hint = ""
    if known_headers:
        hint = (
            f"\nThe table columns are known to be: {known_headers}. "
            "Use these to align values in each row even if the header row is not "
            "repeated on this page."
        )
    return _EXTRACT_PROMPT.format(hint=hint)


def _strip_fences(text: str) -> str:
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)```$", text)
    if fenced:
        return fenced.group(1).strip()
    return text


def _parse(raw: str, backend: str) -> dict:
    clean = _strip_fences(raw)
    data = json.loads(clean)
    if "headers" not in data or "rows" not in data:
        raise ValueError("Missing 'headers' or 'rows' key")
    return data


# ---------------------------------------------------------------------------
# Claude backend
# ---------------------------------------------------------------------------

def _extract_claude(client, image_bytes: bytes, prompt: str, model: str, max_retries: int) -> dict:
    image_block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": base64.standard_b64encode(image_bytes).decode(),
        },
    }
    messages = [
        {"role": "user", "content": [image_block, {"type": "text", "text": prompt}]}
    ]

    for attempt in range(1, max_retries + 1):
        response = client.messages.create(model=model, max_tokens=4096, messages=messages)
        raw = response.content[0].text
        try:
            return _parse(raw, "anthropic")
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Claude did not return valid JSON after {max_retries} attempts.\n{raw}"
                ) from exc
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": _RETRY_PROMPT})
            time.sleep(2 ** attempt)

    return {"headers": [], "rows": []}


# ---------------------------------------------------------------------------
# Gemini backend
# ---------------------------------------------------------------------------

def _extract_gemini(client, image_bytes: bytes, prompt: str, model: str, max_retries: int) -> dict:
    from google.genai import types

    image_part = types.Part.from_bytes(data=image_bytes, mime_type="image/png")
    chat = client.chats.create(model=model)

    for attempt in range(1, max_retries + 1):
        message = [image_part, prompt] if attempt == 1 else _RETRY_PROMPT
        response = chat.send_message(message)
        raw = response.text
        try:
            return _parse(raw, "gemini")
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Gemini did not return valid JSON after {max_retries} attempts.\n{raw}"
                ) from exc
            time.sleep(2 ** attempt)

    return {"headers": [], "rows": []}


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def extract_table(
    client,
    image_bytes: bytes,
    known_headers: list[str] | None = None,
    model: str = "gemini-2.0-flash",
    max_retries: int = 3,
    backend: str = "gemini",
) -> dict:
    """
    Extract a table from one page image and return:
        {"headers": [...], "rows": [[...], ...]}

    client:
        - backend="anthropic"  →  anthropic.Anthropic instance
        - backend="gemini"     →  google.generativeai.GenerativeModel instance
    known_headers:
        Headers found on an earlier page; passed so the model can align columns
        on continuation pages that lack a header row.
    """
    prompt = _build_prompt(known_headers)
    if backend == "gemini":
        return _extract_gemini(client, image_bytes, prompt, model, max_retries)
    return _extract_claude(client, image_bytes, prompt, model, max_retries)
