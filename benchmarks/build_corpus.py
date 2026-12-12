"""Build the Track B multi-format corpus from independent, openly licensed public documents.

No document in this corpus comes from Open Gigantic, Hachi or ObjectGraph. Sources span six domains:
cloud software methodology (The Twelve-Factor App, MIT), release engineering (Semantic Versioning
2.0.0, CC BY 3.0; Conventional Commits 1.0.0, CC BY 3.0), Python language standards (PEPs 8, 20, 257,
518 and 572, public domain), database engineering (SQLite documentation, public domain) and UK
business and tax guidance (GOV.UK and HMRC, Open Government Licence v3.0).

Pipeline (deterministic after the fetch step):
  1. fetch   - download each source URL (HTTP 200 required) and normalise it to a text snapshot in
               benchmarks/corpus_sources/ (Markdown, or clean HTML with site navigation, scripts and
               permalink anchors removed). Snapshots are committed, so step 2 runs offline.
  2. convert - write the corpus file in its target format: Markdown and HTML are written as text;
               DOCX via python-docx; PDF via python-markdown -> WeasyPrint (PDF bookmarks per heading).
A manifest records source URL, licence, SHA-256 of the fetched bytes, the snapshot and the output,
and the token count (tiktoken cl100k_base) of the canonical text ContextSieve ingests.

Usage:
  ./venv/bin/python benchmarks/build_corpus.py            # use committed snapshots (offline)
  ./venv/bin/python benchmarks/build_corpus.py --fetch    # re-download sources and refresh snapshots
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CORPUS = HERE / "corpus"
SOURCES = HERE / "corpus_sources"
UA = "ContextSieve-corpus-builder/1.0 (+https://github.com/rahulpatel84/contextsieve)"

TWELVE = "https://raw.githubusercontent.com/heroku/12factor/main/content/en/"
GOVUK = "https://www.gov.uk/api/content/"

# doc_id, source kind, source URL, target format, domain, licence
DOCS = [
    # short (< 1,200 tokens)
    ("twelve-factor-config", "raw_md", TWELVE + "config.md", "markdown", "cloud software methodology", "MIT (heroku/12factor)"),
    ("sqlite-in-memory-databases", "sqlite", "https://www.sqlite.org/inmemorydb.html", "html", "database engineering", "Public domain (SQLite)"),
    ("govuk-company-tax-returns", "govuk", GOVUK + "company-tax-returns", "docx", "UK business and tax guidance", "OGL-3.0 (Crown copyright)"),
    ("pep-0020-zen-of-python", "pep", "https://peps.python.org/pep-0020/", "pdf", "Python language standards", "Public domain (PEP 20)"),
    # medium (2,000 - 6,000 tokens)
    ("semver-2.0.0", "raw_md", "https://raw.githubusercontent.com/semver/semver/master/semver.md", "markdown", "release engineering", "CC-BY-3.0 (semver.org)"),
    ("conventional-commits-1.0.0", "raw_md", "https://raw.githubusercontent.com/conventional-commits/conventionalcommits.org/master/content/v1.0.0/index.md", "markdown", "release engineering", "CC-BY-3.0 (conventionalcommits.org)"),
    ("govuk-running-a-limited-company", "govuk", GOVUK + "running-a-limited-company", "html", "UK business and tax guidance", "OGL-3.0 (Crown copyright)"),
    ("sqlite-when-to-use", "sqlite", "https://www.sqlite.org/whentouse.html", "html", "database engineering", "Public domain (SQLite)"),
    ("pep-0257-docstrings", "pep", "https://peps.python.org/pep-0257/", "docx", "Python language standards", "Public domain (PEP 257)"),
    ("pep-0518-build-requirements", "pep", "https://peps.python.org/pep-0518/", "pdf", "Python language standards", "Public domain (PEP 518)"),
    # long (>= 8,000 tokens)
    ("pep-0008-style-guide", "pep", "https://peps.python.org/pep-0008/", "markdown", "Python language standards", "Public domain (PEP 8)"),
    ("sqlite-atomic-commit", "sqlite", "https://www.sqlite.org/atomiccommit.html", "html", "database engineering", "Public domain (SQLite)"),
    ("hmrc-vat-notice-700-22", "govuk", GOVUK + "government/publications/vat-notice-70022-making-tax-digital-for-vat/vat-notice-70022-making-tax-digital-for-vat", "docx", "UK business and tax guidance", "OGL-3.0 (Crown copyright)"),
    ("pep-0572-assignment-expressions", "pep", "https://peps.python.org/pep-0572/", "pdf", "Python language standards", "Public domain (PEP 572)"),
]

EXT = {"markdown": ".md", "html": ".html", "docx": ".docx", "pdf": ".pdf"}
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




def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as r:
        if r.status != 200:
            raise RuntimeError(f"{url}: HTTP {r.status}")
        return r.read()


def _strip_frontmatter(text: str) -> str:
    return re.sub(r"\A(?:---\n.*?\n---|\+\+\+\n.*?\n\+\+\+)\n", "", text, flags=re.S).lstrip()


def _clean_soup(node) -> None:
    for tag in node.find_all(["script", "style", "noscript"]):
        tag.decompose()
    for a in node.select("a.headerlink"):
        a.decompose()
    for a in node.find_all("a"):  # keep link text, drop link targets (navigation noise)
        a.unwrap()


def normalise(kind: str, raw: bytes, doc_id: str) -> tuple[str, str]:
    """Return (snapshot_kind, snapshot_text) where snapshot_kind is 'md' or 'html'."""
    from bs4 import BeautifulSoup

    if kind == "raw_md":
        return "md", _strip_frontmatter(raw.decode("utf-8")).rstrip() + "\n"
    if kind == "pep":
        soup = BeautifulSoup(raw.decode("utf-8"), "html.parser")
        sec = soup.select_one("section#pep-content")
        toc = sec.select_one("section#contents")
        if toc:
            toc.decompose()
        _clean_soup(sec)
        sec.name = "main"
        sec.attrs = {}
        return "html", str(sec)
    if kind == "sqlite":
        soup = BeautifulSoup(raw.decode("utf-8"), "html.parser")
        main = soup.select_one("div.fancy") or soup.body
        for t in main.select("div.nosearch, div.fancy_toc, div.fancy_toc_mark"):
            t.decompose()
        _clean_soup(main)
        main.name = "main"
        main.attrs = {}
        return "html", str(main)
    if kind == "govuk":
        j = json.loads(raw)
        d = j.get("details", {})
        parts = [f"<h1>{j['title']}</h1>"]
        if j.get("description"):
            parts.append(f"<p>{j['description']}</p>")
        if d.get("parts"):
            for p in d["parts"]:
                parts.append(f"<h2>{p['title'].strip()}</h2>\n{p['body']}")
        else:
            parts.append(d["body"])
        soup = BeautifulSoup("<main>" + "\n".join(parts) + "</main>", "html.parser")
        _clean_soup(soup)
        return "html", str(soup)
    raise ValueError(kind)


def html_title(html: str, doc_id: str) -> str:
    m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.S)
    return re.sub(r"<[^>]+>|\s+", " ", m.group(1)).strip() if m else doc_id


def html_to_md(html: str) -> str:
    from markdownify import markdownify

    md = markdownify(html, heading_style="ATX", bullets="-", strip=["main", "abbr", "span"])
    return re.sub(r"\n{3,}", "\n\n", md).strip() + "\n"


def wrap_html(fragment: str, title: str) -> str:
    return (f"<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\"><title>{title}</title></head>\n"
            f"<body>\n{fragment}\n</body></html>\n")


def main() -> int:
    refetch = "--fetch" in sys.argv
    SOURCES.mkdir(parents=True, exist_ok=True)
    old_manifest = {}
    if (CORPUS / "manifest.json").exists():
        old_manifest = {m["doc_id"]: m for m in json.loads((CORPUS / "manifest.json").read_text())["documents"]}
    if CORPUS.exists():
        shutil.rmtree(CORPUS)
    CORPUS.mkdir(parents=True)
    manifest = []
    for doc_id, kind, url, fmt, domain, lic in DOCS:
        snaps = [SOURCES / f"{doc_id}.{e}" for e in ("md", "html")]
        snap = next((p for p in snaps if p.exists()), None)
        if refetch or snap is None:
            raw = fetch(url)
            skind, stext = normalise(kind, raw, doc_id)
            for p in snaps:
                p.unlink(missing_ok=True)
            snap = SOURCES / f"{doc_id}.{skind}"
            snap.write_text(stext)
            src_sha = sha(raw)
        else:
            src_sha = old_manifest.get(doc_id, {}).get("source_sha256")
        stext = snap.read_text()
        is_md = snap.suffix == ".md"
        if is_md:
            md = stext
            m = re.search(r"^#{1,2}\s+(.+)$", md, re.M)
            title = m.group(1).strip() if m else doc_id
        else:
            title = html_title(stext, doc_id)
            md = html_to_md(stext)
        if fmt == "markdown":
            out = md.encode()
            conv = "none (native Markdown)" if is_md else "HTML -> Markdown (markdownify)"
        elif fmt == "html":
            out = (md_to_html(md, title) if is_md else wrap_html(stext, title)).encode()
            conv = "Markdown -> HTML" if is_md else "HTML (navigation and scripts removed)"
        elif fmt == "docx":
            out = md_to_docx(md, title)
            conv = "HTML -> Markdown -> DOCX (python-docx)"
        elif fmt == "pdf":
            out = md_to_pdf(md, title)
            conv = "HTML -> Markdown -> PDF (WeasyPrint)"
        else:
            raise ValueError(fmt)
        path = CORPUS / (doc_id + EXT[fmt])
        path.write_bytes(out)
        manifest.append({"doc_id": doc_id, "file": path.name, "format": fmt, "domain": domain, "title": title,
                         "source_url": url, "licence": lic, "conversion": conv,
                         "snapshot": f"corpus_sources/{snap.name}", "source_sha256": src_sha,
                         "snapshot_sha256": sha(snap.read_bytes()), "output_sha256": sha(out)})
    # token counts from the canonical text ContextSieve ingests
    sys.path.insert(0, str(HERE))
    from bench_common import WORK, make_engine

    WORK.mkdir(parents=True, exist_ok=True)
    db = WORK / "corpus_tokens.db"
    for suf in ("", "-wal", "-shm"):
        Path(str(db) + suf).unlink(missing_ok=True)
    eng = make_engine(db)
    for m in manifest:
        d = eng.ingest(m["file"], (CORPUS / m["file"]).read_bytes())
        doc = eng.get_document(d["doc_id"])
        m["tokens"] = doc["tokens"]
        m["sections"] = len(eng.nodes(d["doc_id"]))
    (CORPUS / "manifest.json").write_text(json.dumps({
        "description": "Track B corpus: 14 independent, openly licensed public documents in 4 formats. "
                       "No Open Gigantic / Hachi / ObjectGraph material.",
        "tokenizer": "tiktoken cl100k_base", "documents": manifest}, indent=2) + "\n")
    for m in manifest:
        print(f"{m['doc_id']:34s} {m['format']:8s} {m['tokens']:>6} tok {m['sections']:>4} sec")
    print(f"wrote {len(manifest)} documents to {CORPUS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
