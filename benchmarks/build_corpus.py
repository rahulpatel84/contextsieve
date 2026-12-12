"""Build the Track B multi-format corpus from real, permissively licensed documents on the box.

Sources (read-only):
  /workspace/reel-ogi/hachi (Apache-2.0 docs; spec and paper CC BY 4.0), commit a1bdf7a
  /workspace/reel-ogi/og.html (arXiv 2604.27820v2 HTML, CC BY 4.0)

Markdown sources are converted to HTML (python-markdown), DOCX (python-docx) and PDF
(python-markdown -> WeasyPrint, which writes PDF bookmarks for headings). Conversions are
deterministic; a manifest records source path, licence, SHA-256 of source and output.

Usage:  ./venv/bin/python benchmarks/build_corpus.py
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
HACHI = Path("/workspace/reel-ogi/hachi")
REEL = Path("/workspace/reel-ogi")
HACHI_COMMIT = "a1bdf7a83ba22b743e076f290c07401af43e6ccd"

# doc_id, source, target format, licence
DOCS = [
    # short (< 1,200 tokens)
    ("adr-0006-tech-stack", HACHI / "docs/architecture/adr/0006-lock-the-tech-stack.md", "markdown", "Apache-2.0"),
    ("trademark-policy", HACHI / "TRADEMARK.md", "markdown", "Apache-2.0"),
    ("adr-0009-sqlite-memory", HACHI / "docs/architecture/adr/0009-store-memory-in-sqlite.md", "html", "Apache-2.0"),
    ("engineering-testing", HACHI / "docs/engineering/testing.md", "docx", "Apache-2.0"),
    ("engineering-api", HACHI / "docs/engineering/api.md", "pdf", "Apache-2.0"),
    # medium (2,000 - 6,000 tokens)
    ("hachi-readme", HACHI / "README.md", "markdown", "Apache-2.0"),
    ("style-guide", HACHI / "docs/style-guide.md", "markdown", "Apache-2.0"),
    ("architecture-overview", HACHI / "docs/architecture/README.md", "html", "Apache-2.0"),
    ("engineering-structure", HACHI / "docs/engineering/structure.md", "docx", "Apache-2.0"),
    ("benchmark-reference", HACHI / "docs/reference/benchmark.md", "pdf", "Apache-2.0"),
    # long (8,000 - 25,000+ tokens)
    ("og-spec-reference", HACHI / "docs/reference/objectgraph-spec.md", "markdown", "CC-BY-4.0 / Apache-2.0"),
    ("tui-spec", HACHI / "docs/design/hachi-tui-spec.md", "pdf", "Apache-2.0"),
    ("decisions-log", HACHI / "docs/DECISIONS.md", "docx", "Apache-2.0"),
    ("og-paper-v2", REEL / "og.html", "html-native", "CC-BY-4.0 (arXiv 2604.27820v2)"),
]

EXT = {"markdown": ".md", "html": ".html", "html-native": ".html", "docx": ".docx", "pdf": ".pdf"}
CSS = """
@page { size: A4; margin: 22mm 20mm; }
body { font-family: 'DejaVu Sans', sans-serif; font-size: 10pt; line-height: 1.45; }
pre, code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.5pt; white-space: pre-wrap; }
table { border-collapse: collapse; } td, th { border: 1px solid #999; padding: 2px 4px; }
"""


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def md_to_html(md_text: str, title: str) -> str:
    import markdown

    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"], output_format="html")
    return f"<!doctype html>\n<html><head><meta charset='utf-8'><title>{title}</title><style>{CSS}</style></head>\n<body>\n{body}\n</body></html>\n"


_INLINE = [(re.compile(r"\[([^\]]+)\]\([^)]*\)"), r"\1"), (re.compile(r"[*_]{1,3}([^*_]+)[*_]{1,3}"), r"\1"), (re.compile("`([^`]+)`"), r"\1")]


def _inline(s: str) -> str:
    for pat, rep in _INLINE:
        s = pat.sub(rep, s)
    return s


def md_to_docx(md_text: str, title: str) -> bytes:
    import docx

    d = docx.Document()
    d.core_properties.title = title
    lines = md_text.splitlines()
    i = 0
    para: list[str] = []

    def flush() -> None:
        if para:
            d.add_paragraph(_inline(" ".join(s.strip() for s in para)))
            para.clear()

    fence = False
    code: list[str] = []
    while i < len(lines):
        ln = lines[i]
        if ln.strip().startswith("```"):
            if fence:
                d.add_paragraph("\n".join(code))
                code, fence = [], False
            else:
                flush()
                fence = True
            i += 1
            continue
        if fence:
            code.append(ln)
            i += 1
            continue
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if m:
            flush()
            d.add_heading(_inline(m.group(2).strip()), level=min(len(m.group(1)), 6))
        elif re.match(r"^\s*\|.*\|\s*$", ln):
            flush()
            rows = []
            while i < len(lines) and re.match(r"^\s*\|.*\|\s*$", lines[i]):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                    rows.append([_inline(c) for c in cells])
                i += 1
            if rows:
                ncol = max(len(r) for r in rows)
                t = d.add_table(rows=len(rows), cols=ncol)
                for r_i, r in enumerate(rows):
                    for c_i, c in enumerate(r):
                        t.cell(r_i, c_i).text = c
            continue
        elif re.match(r"^\s*([-*+]|\d+\.)\s+", ln):
            flush()
            style = "List Number" if re.match(r"^\s*\d+\.", ln) else "List Bullet"
            d.add_paragraph(_inline(re.sub(r"^\s*([-*+]|\d+\.)\s+", "", ln)), style=style)
        elif not ln.strip():
            flush()
        elif ln.strip().startswith(">"):
            flush()
            d.add_paragraph(_inline(ln.strip().lstrip("> ")))
        else:
            para.append(ln)
        i += 1
    flush()
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def md_to_pdf(md_text: str, title: str) -> bytes:
    from weasyprint import HTML

    return HTML(string=md_to_html(md_text, title)).write_pdf()


def main() -> None:
    if CORPUS.exists():
        shutil.rmtree(CORPUS)
    CORPUS.mkdir(parents=True)
    manifest = []
    for doc_id, src, fmt, lic in DOCS:
        raw = src.read_bytes()
        text = raw.decode("utf-8")
        title_m = re.search(r"^#\s+(.+)$", text, re.M)
        title = title_m.group(1).strip() if title_m else doc_id
        if fmt in ("markdown", "html-native"):
            out = raw
        elif fmt == "html":
            out = md_to_html(text, title).encode()
        elif fmt == "docx":
            out = md_to_docx(text, title)
        elif fmt == "pdf":
            out = md_to_pdf(text, title)
        else:
            raise ValueError(fmt)
        path = CORPUS / (doc_id + EXT[fmt])
        path.write_bytes(out)
        manifest.append({"doc_id": doc_id, "file": path.name, "format": "html" if fmt == "html-native" else fmt,
                         "conversion": "none (native)" if fmt in ("markdown", "html-native") else f"markdown -> {fmt}",
                         "source": str(src), "source_sha256": sha(raw), "output_sha256": sha(out), "licence": lic,
                         "source_commit": HACHI_COMMIT if str(src).startswith(str(HACHI)) else None})
    (CORPUS / "manifest.json").write_text(json.dumps({"documents": manifest}, indent=2))
    print(f"wrote {len(manifest)} documents to {CORPUS}")


if __name__ == "__main__":
    main()
