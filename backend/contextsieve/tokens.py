"""Exact token counting with tiktoken cl100k_base."""

from __future__ import annotations

import tiktoken

ENCODING_NAME = "cl100k_base"
_ENC = tiktoken.get_encoding(ENCODING_NAME)


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_ENC.encode(text, disallowed_special=()))
