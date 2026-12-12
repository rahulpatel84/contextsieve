"""Format converters: PDF, DOCX, HTML, Markdown -> canonical Markdown text (+ page map)."""

from __future__ import annotations

import io
import re
from typing import Any

from ..security import detect_injection, warning

_PAGE_NUM_LINE = re.compile(r"^\s*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$", re.I)
_NUM_HEAD = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,4})\.?\s+([A-Z][^\n]{1,90})$")
_BULLET = re.compile(r"^\s*([\u2022\u25cf\u25aa\u2023\u2043*\-]|\(?[a-z0-9]\))\s+")


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def _title_case_ratio(text: str) -> float:
    ws = [w for w in re.findall(r"[A-Za-z][A-Za-z'-]*", text) if len(w) > 3]
    if not ws:
        return 1.0
    return sum(1 for w in ws if w[0].isupper()) / len(ws)


def _pdf_heading_level(line: str, outline: dict[str, int]) -> int | None:
    s = line.strip()
    if not s or len(s) > 100:
        return None
    n = _norm(s)
    if n in outline:
        return outline[n]
    m = _NUM_HEAD.match(s)
    if m and not s.endswith((".", ",", ";", ":")) and len(m.group(2).split()) <= 12:
        num = m.group(1)
        if "." in num or _title_case_ratio(m.group(2)) >= 0.6:
            return min(6, num.count(".") + 1)
    letters = re.sub(r"[^A-Za-z]", "", s)
    if len(letters) >= 4 and s.isupper() and 1 <= len(s.split()) <= 8 and not s.endswith("."):
        return 1
    return None


def _flatten_outline(reader: Any) -> dict[str, int]:
    out: dict[str, int] = {}

    def walk(items: Any, depth: int) -> None:
        for it in items:
            if isinstance(it, list):
                walk(it, depth + 1)
            else:
                title = getattr(it, "title", None)
                if title:
                    out.setdefault(_norm(str(title)), min(6, depth))
    try:
        walk(reader.outline, 1)
    except Exception:
        pass
    return out


def _garble_ratio(text: str) -> float:
    """Fraction of characters that typically indicate a broken font CMap decode
    (CJK/Hangul/private-use/replacement) or letter-spaced runs."""
    if not text:
        return 0.0
    bad = 0
    for ch in text:
        o = ord(ch)
        if 0x3400 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xE000 <= o <= 0xF8FF or o == 0xFFFD or (o < 32 and ch not in "\n\r\t"):
            bad += 1
    spaced = len(re.findall(r"(?:\b\w ){6,}", text))
    return (bad + spaced * 12) / max(1, len(text))


def _pdfium_pages(data: bytes) -> list[str] | None:
    try:
        import pypdfium2 as pdfium  # optional, used only as a fallback
    except Exception:
        return None
    try:
        doc = pdfium.PdfDocument(data)
        return [doc[i].get_textpage().get_text_range() for i in range(len(doc))]
    except Exception:
        return None


def pdf_to_markdown(data: bytes) -> tuple[str, list[tuple[int, int]], dict[str, Any], int]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    outline = _flatten_outline(reader)
    meta: dict[str, Any] = {}
    try:
        info = reader.metadata or {}
        if info.get("/Title"):
            meta["title"] = str(info.get("/Title"))
        if info.get("/Author"):
            meta["author"] = str(info.get("/Author"))
    except Exception:
        pass
    parts: list[str] = []
    page_map: list[tuple[int, int]] = []
    offset = 0
    alt_pages: list[str] | None = None
    fallback_pages = 0
    for pno, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        if _garble_ratio(raw) > 0.01:
            if alt_pages is None:
                alt_pages = _pdfium_pages(data) or []
            if pno - 1 < len(alt_pages) and _garble_ratio(alt_pages[pno - 1]) < _garble_ratio(raw):
                raw = alt_pages[pno - 1].replace("\r\n", "\n").replace("\r", "\n")
                fallback_pages += 1
        lines = [ln.rstrip() for ln in raw.splitlines()]
        lines = [ln for ln in lines if ln.strip() and not _PAGE_NUM_LINE.match(ln)]
        max_len = max((len(ln) for ln in lines), default=0)
        out_blocks: list[str] = []
        para: list[str] = []

        def flush() -> None:
            if para:
                txt = ""
                for seg in para:
                    if txt.endswith("-") and seg[:1].islower():
                        txt = txt[:-1] + seg
                    elif txt:
                        txt += " " + seg
                    else:
                        txt = seg
                out_blocks.append(txt.strip())
                para.clear()

        for ln in lines:
            s = ln.strip()
            lvl = _pdf_heading_level(s, outline)
            if lvl is not None:
                flush()
                out_blocks.append("#" * lvl + " " + s)
                continue
            if _BULLET.match(s):
                flush()
                para.append("- " + _BULLET.sub("", s, count=1))
                continue
            para.append(s)
            if s.endswith((".", "!", "?", ":")) and len(s) < 0.85 * max_len:
                flush()
        flush()
        page_text = "\n\n".join(b for b in out_blocks if b)
        page_map.append((offset, pno))
        parts.append(page_text)
        offset += len(page_text) + 2
    if fallback_pages:
        meta["pdf_text_fallback_pages"] = fallback_pages
    return "\n\n".join(parts), page_map, meta, len(reader.pages)


def docx_to_markdown(data: bytes) -> tuple[str, list[tuple[int, int]], dict[str, Any], int]:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(io.BytesIO(data))
    meta: dict[str, Any] = {}
    cp = d.core_properties
    if cp.title:
        meta["title"] = cp.title
    if cp.author:
        meta["author"] = cp.author
    if cp.keywords:
        meta["keywords"] = cp.keywords
    if cp.subject:
        meta["subject"] = cp.subject
    parts: list[str] = []
    offset = 0
    page = 1
    page_map: list[tuple[int, int]] = [(0, 1)]

    def append(block: str) -> None:
        nonlocal offset
        if not block.strip():
            return
        if parts:
            offset += 2
        parts.append(block)
        offset += len(block)

    for child in d.element.body.iterchildren():
        if child.tag == qn("w:p"):
            p = Paragraph(child, d)
            breaks = len(child.findall(".//" + qn("w:lastRenderedPageBreak")))
            breaks += sum(1 for br in child.iter(qn("w:br")) if br.get(qn("w:type")) == "page")
            if breaks:
                page += breaks
                page_map.append((offset + (2 if parts else 0), page))
            text = p.text.strip()
            if not text:
                continue
            style = (p.style.name if p.style is not None else "") or ""
            m = re.match(r"Heading\s*(\d)", style, re.I)
            if m:
                append("#" * min(6, int(m.group(1))) + " " + text)
            elif style.lower() == "title":
                append("# " + text)
                meta.setdefault("title", text)
            elif "list" in style.lower() or child.find(".//" + qn("w:numPr")) is not None:
                prefix = "1. " if "number" in style.lower() else "- "
                if parts and re.match(r"^(- |1\. )", parts[-1].splitlines()[-1]):
                    last = parts.pop()
                    offset -= len(last) + (2 if parts else 0)
                    append(last + "\n" + prefix + text)
                else:
                    append(prefix + text)
            else:
                append(text)
        elif child.tag == qn("w:tbl"):
            t = Table(child, d)
            rows = []
            for r in t.rows:
                cells = [c.text.strip().replace("|", "\\|").replace("\n", " ") for c in r.cells]
                rows.append("| " + " | ".join(cells) + " |")
            if rows:
                ncol = rows[0].count(" | ") + 1
                rows.insert(1, "|" + "---|" * ncol)
                append("\n".join(rows))
    return "\n\n".join(parts), page_map, meta, page


def _is_hidden(tag: Any) -> bool:
    if tag.has_attr("hidden") or str(tag.get("aria-hidden", "")).lower() == "true":
        return True
    style = str(tag.get("style", "")).replace(" ", "").lower()
    return any(s in style for s in ("display:none", "visibility:hidden", "font-size:0", "opacity:0"))


def html_to_markdown(data: bytes) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    from bs4 import BeautifulSoup, Comment
    from markdownify import markdownify

    html = data.decode("utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    warnings: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    if soup.title and soup.title.string:
        meta["title"] = soup.title.string.strip()
    for m in soup.find_all("meta"):
        name = (m.get("name") or m.get("property") or "").lower()
        if name in {"description", "keywords", "author", "og:title", "og:description"} and m.get("content"):
            meta[name.replace("og:", "og_")] = str(m.get("content"))
    for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
        if detect_injection(str(c)):
            warnings.append(warning("html_comment_injection", "Removed HTML comment containing an injection-like instruction",
                                    severity="high", field="html.comment", excerpt=str(c).strip()))
        c.extract()
    for tag in soup(["script", "style", "noscript", "template", "iframe", "svg", "form", "nav", "footer", "button"]):
        tag.decompose()
    hidden = [t for t in soup.find_all(True) if _is_hidden(t)]
    for t in hidden:
        if t.decomposed if hasattr(t, "decomposed") else False:
            continue
        txt = t.get_text(" ", strip=True)
        if txt:
            sev = "high" if detect_injection(txt) else "low"
            warnings.append(warning("hidden_html_removed", "Removed hidden HTML element (hidden text is a common injection vector)",
                                    severity=sev, field="html.hidden", excerpt=txt))
        t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    md = markdownify(str(root), heading_style="ATX", bullets="-", strip=["img"])
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"
    return md, meta, warnings
