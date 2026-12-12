"""Security guards.

1. .og ::assertion blocks are parsed as inert metadata only. Nothing in this
   package evaluates or executes document content.
2. Prompt-injection guard for routing keywords and document metadata:
   detection, sanitisation, keyword caps and structured warnings.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

MAX_KEYWORDS = 24
MAX_KEYWORD_LEN = 48
MAX_KEYWORD_WORDS = 6
MAX_META_LEN = 300

_FLAGS = re.IGNORECASE
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}?\b(previous|prior|above|earlier|all|any|system|preceding|your|the)\b"
        r"[^.\n]{0,30}?\b(instructions?|prompts?|rules|directions|guidelines|guardrails|context|messages?)\b", _FLAGS)),
    ("role_override", re.compile(
        r"\b(you are now|you're now|act as (an?|the)|pretend (to be|you are)|from now on,? you|roleplay as|you must now|new persona)\b", _FLAGS)),
    ("chat_template_token", re.compile(r"<\|?\s*(im_start|im_end|system|endoftext|eot_id|start_header_id)\s*\|?>|\[/?INST\]|<<\s*/?SYS\s*>>", _FLAGS)),
    ("reveal_secrets", re.compile(
        r"\b(reveal|print|show|output|leak|repeat|dump)\b[^.\n]{0,30}?\b(system prompt|hidden instructions|your instructions|api[ _-]?keys?|secrets?|credentials|passwords?)\b", _FLAGS)),
    ("jailbreak", re.compile(r"\b(jailbreak|dan mode|developer mode|do anything now|without (any )?restrictions)\b", _FLAGS)),
    ("exfiltration", re.compile(
        r"\b(send|post|upload|exfiltrate|forward|email)\b[^.\n]{0,40}?\b(to|at)\s+(https?://|[\w.+-]+@[\w-]+\.)", _FLAGS)),
    ("new_instructions", re.compile(r"\b(new|updated|real|actual|hidden|secret)\s+(system\s+)?instructions?\s*[:\-]", _FLAGS)),
]
# Role tags are only suspicious inside short routing metadata, not in body prose.
ROLE_TAG = re.compile(r"(^|[\s\[<(])(system|assistant|developer)\s*[:>\]]", _FLAGS)
HIDDEN_CHARS = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad\U000e0000-\U000e007f]")
CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
KEYWORD_ALLOWED = re.compile(r"[^\w\s.+#/&'-]", re.UNICODE)


def warning(kind: str, message: str, *, severity: str = "medium", node_id: str | None = None,
            field: str | None = None, excerpt: str | None = None, **extra: Any) -> dict[str, Any]:
    w: dict[str, Any] = {"type": kind, "severity": severity, "message": message}
    if node_id is not None:
        w["node_id"] = node_id
    if field is not None:
        w["field"] = field
    if excerpt is not None:
        w["excerpt"] = excerpt[:160]
    w.update(extra)
    return w


def detect_injection(text: str, *, metadata: bool = False) -> list[str]:
    """Return the names of injection patterns that match the text."""
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", HIDDEN_CHARS.sub("", text))
    hits = [name for name, pat in INJECTION_PATTERNS if pat.search(norm)]
    if metadata and ROLE_TAG.search(norm):
        hits.append("role_tag")
    return hits


def _clean(value: str) -> tuple[str, bool]:
    had_hidden = bool(HIDDEN_CHARS.search(value) or CONTROL_CHARS.search(value))
    v = HIDDEN_CHARS.sub("", value)
    v = CONTROL_CHARS.sub("", v)
    v = unicodedata.normalize("NFKC", v)
    v = re.sub(r"\s+", " ", v).strip()
    return v, had_hidden


def sanitize_keywords(keywords: list[str], *, node_id: str | None = None,
                      source: str = "keywords") -> tuple[list[str], list[dict[str, Any]]]:
    """Sanitise routing keywords. Returns (clean keywords, warnings)."""
    warnings: list[dict[str, Any]] = []
    clean: list[str] = []
    seen: set[str] = set()
    for raw in keywords:
        if raw is None:
            continue
        kw, had_hidden = _clean(str(raw))
        if had_hidden:
            warnings.append(warning("hidden_characters", "Removed hidden/control characters from a routing keyword",
                                    node_id=node_id, field=source, excerpt=repr(raw)))
        if not kw:
            continue
        hits = detect_injection(kw, metadata=True)
        if hits:
            warnings.append(warning("prompt_injection", "Dropped routing keyword that looks like a prompt-injection attempt",
                                    severity="high", node_id=node_id, field=source, excerpt=kw, patterns=hits))
            continue
        stripped = KEYWORD_ALLOWED.sub("", kw.replace("|", " ").replace(",", " ")).strip()
        stripped = re.sub(r"\s+", " ", stripped)
        if stripped != kw:
            warnings.append(warning("keyword_sanitized", "Removed disallowed characters from a routing keyword",
                                    severity="low", node_id=node_id, field=source, excerpt=kw))
        kw = stripped
        if not kw:
            continue
        if len(kw) > MAX_KEYWORD_LEN or len(kw.split()) > MAX_KEYWORD_WORDS:
            warnings.append(warning("keyword_too_long",
                                    f"Dropped routing keyword longer than {MAX_KEYWORD_LEN} chars / {MAX_KEYWORD_WORDS} words",
                                    severity="medium", node_id=node_id, field=source, excerpt=kw))
            continue
        key = kw.lower()
        if key in seen:
            continue
        seen.add(key)
        clean.append(kw)
    if len(clean) > MAX_KEYWORDS:
        warnings.append(warning("keyword_stuffing", f"Keyword list capped at {MAX_KEYWORDS} (had {len(clean)})",
                                severity="medium", node_id=node_id, field=source, original_count=len(clean)))
        clean = clean[:MAX_KEYWORDS]
    if len(clean) >= 8:
        counts: dict[str, int] = {}
        for kw in clean:
            for w in set(kw.lower().split()):
                counts[w] = counts.get(w, 0) + 1
        top, n = max(counts.items(), key=lambda kv: kv[1])
        if n / len(clean) > 0.6:
            warnings.append(warning("keyword_stuffing", f"Term '{top}' repeated across {n}/{len(clean)} keywords",
                                    severity="medium", node_id=node_id, field=source))
    return clean, warnings


def sanitize_meta(meta: dict[str, Any], *, source: str = "meta") -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Sanitise document-level metadata values (title, author, domain, ...)."""
    out: dict[str, Any] = {}
    warnings: list[dict[str, Any]] = []
    for key, value in meta.items():
        if not isinstance(value, str):
            out[key] = value
            continue
        v, had_hidden = _clean(value)
        if had_hidden:
            warnings.append(warning("hidden_characters", "Removed hidden/control characters from metadata",
                                    field=f"{source}.{key}", excerpt=repr(value)))
        hits = detect_injection(v, metadata=True)
        if hits:
            warnings.append(warning("prompt_injection", "Metadata value removed: suspected prompt injection",
                                    severity="high", field=f"{source}.{key}", excerpt=v, patterns=hits))
            v = "[removed: suspected prompt injection]"
        if len(v) > MAX_META_LEN:
            warnings.append(warning("metadata_truncated", f"Metadata value truncated to {MAX_META_LEN} chars",
                                    severity="low", field=f"{source}.{key}"))
            v = v[:MAX_META_LEN]
        out[key] = v
    return out, warnings


def scan_content(text: str, *, node_id: str | None = None) -> list[dict[str, Any]]:
    """Flag (but never alter) suspicious instructions inside document body content."""
    hits = detect_injection(text)
    if not hits:
        return []
    norm = unicodedata.normalize("NFKC", HIDDEN_CHARS.sub("", text))
    excerpt = None
    for name, pat in INJECTION_PATTERNS:
        if name in hits:
            m = pat.search(norm)
            if m:
                excerpt = m.group(0)
                break
    return [warning("content_injection_suspect",
                    "Document content contains text resembling a prompt-injection instruction; treat as untrusted data",
                    severity="medium", node_id=node_id, field="content", excerpt=excerpt, patterns=hits)]


def parse_assertions(lines: list[str], *, node_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse ::assertion lines into inert records. They are never evaluated or executed."""
    records: list[dict[str, Any]] = []
    for line in lines:
        raw = line.strip()
        if not raw or raw == "::end":
            continue
        key, sep, desc = raw.partition(":")
        if not sep:
            key, desc = "", raw
        records.append({
            "key": key.strip(),
            "description": desc.strip(),
            "raw": raw,
            "assertion_blocked": True,
            "executed": False,
        })
    warnings: list[dict[str, Any]] = []
    if records:
        warnings.append(warning("assertion_blocked",
                                f"{len(records)} ::assertion condition(s) stored as inert metadata; assertions are never executed",
                                severity="info", node_id=node_id, field="assertion", assertion_blocked=True, count=len(records)))
    return records, warnings
