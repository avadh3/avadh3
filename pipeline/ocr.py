"""Extract tabular data from scanned Gujarati handwriting via Claude Vision."""

import base64
import json
import re
import time

import anthropic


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


def _b64(image_bytes: bytes) -> str:
    return base64.standard_b64encode(image_bytes).decode()


def _strip_fences(text: str) -> str:
    """Remove markdown code fences if Claude wrapped the JSON in them."""
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)```$", text)
    if fenced:
        return fenced.group(1).strip()
    return text


def extract_table(
    client: anthropic.Anthropic,
    image_bytes: bytes,
    known_headers: list[str] | None = None,
    model: str = "claude-opus-4-7",
    max_retries: int = 3,
) -> dict:
    """
    Send one page image to Claude and return {"headers": [...], "rows": [[...], ...]}.

    known_headers: pass headers discovered on an earlier page so Claude can align columns.
    """
    hint = ""
    if known_headers:
        hint = (
            f"\nThe table columns are known to be: {known_headers}. "
            "Use these to align values in each row even if the header row is not "
            "repeated on this page."
        )

    prompt = _EXTRACT_PROMPT.format(hint=hint)

    image_block = {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": _b64(image_bytes),
        },
    }

    messages = [
        {
            "role": "user",
            "content": [image_block, {"type": "text", "text": prompt}],
        }
    ]

    for attempt in range(1, max_retries + 1):
        response = client.messages.create(
            model=model,
            max_tokens=4096,
            messages=messages,
        )
        raw = response.content[0].text
        clean = _strip_fences(raw)

        try:
            data = json.loads(clean)
            if "headers" in data and "rows" in data:
                return data
            raise ValueError("Missing 'headers' or 'rows' key")
        except (json.JSONDecodeError, ValueError) as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"Claude did not return valid JSON after {max_retries} attempts. "
                    f"Last response:\n{raw}"
                ) from exc
            # Feed the bad response back and ask again
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": _RETRY_PROMPT})
            time.sleep(2 ** attempt)  # exponential back-off

    return {"headers": [], "rows": []}  # unreachable, keeps type checker happy
