"""Reader and writer for the open .og text format (spec v1.0 compatible).

Compatibility only: block syntax follows the CC BY 4.0 specification
(see NOTICE). ::assertion blocks are stored as inert metadata, never executed.
"""

from __future__ import annotations

import re
from typing import Any

from ..models import Edge, Node, Passage, ParsedDocument
from ..security import parse_assertions, sanitize_keywords, sanitize_meta, scan_content, warning
from ..textutil import LineIndex, slugify
from .sectionize import split_passages

NODE_RE = re.compile(r"^::node\[([^\]\n]+)\][ \t]*$", re.M)
TAG_RE = re.compile(r"^::([A-Za-z][\w-]*?)(s?)(?:\[([^\]\n]*)\])?(?=[ \t]|$)", re.M)
EDGE_META_RE = re.compile(r"^->\[:([^=\]\n]+?)=([^\]\n]*)\]", re.M)
EDGE_TYPED_RE = re.compile(r"^\s*->\[:([^\]=\n]+)\]\s*(\S.*)$", re.M)
KNOWN_BLOCKS = {"dense", "assertion", "steps", "config", "tool", "api", "full", "code", "list", "table", "warning",
                "note", "example", "reference", "edges", "traverse", "summary", "schema-def"}
PREAMBLE_BLOCKS = {"meta", "index", "schema", "changelog"}
NOT_DELIVERED = {"assertion", "edges", "traverse", "dense", "schema-def"}


def is_og(text: str) -> bool:
    return bool(NODE_RE.search(text))


def _kv(block: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line and (":" not in line or line.index("=") < line.index(":")):
            k, _, v = line.partition("=")
        elif ":" in line:
            k, _, v = line.partition(":")
        else:
            continue
        out[k.strip()] = v.strip()
    return out


def _preamble_blocks(pre: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    ms = list(re.finditer(r"^::(meta|index|schema|changelog)[ \t]*$", pre, re.M))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(pre)
        nxt = re.search(r"^::(?!meta|index|schema|changelog)\w", pre[m.end():end], re.M)
        if nxt:
            end = m.end() + nxt.start()
        blocks[m.group(1)] = pre[m.end():end]
    return blocks


def _index(block: str) -> list[dict[str, Any]]:
    entries = []
    for raw in block.splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", "::")):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        e: dict[str, Any] = {"node_id": parts[0], "type": parts[1], "scope": "all", "confidence": 1.0, "keywords": []}
        if len(parts) >= 3 and parts[2]:
            e["scope"] = parts[2]
        if len(parts) >= 4:
            try:
                e["confidence"] = float(parts[3])
            except ValueError:
                pass
        if len(parts) >= 5:
            e["keywords"] = [k.strip() for k in parts[4].split(",") if k.strip()]
        entries.append(e)
    return entries


def _strip_end(content: str) -> str:
    return "\n".join(ln for ln in content.splitlines() if ln.strip() != "::end")


def parse_og(text: str, filename: str, *, target_tokens: int = 120, max_tokens: int = 240) -> ParsedDocument:
    li = LineIndex(text)
    warnings: list[dict[str, Any]] = []
    node_ms = list(NODE_RE.finditer(text))
    pre = text[: node_ms[0].start()] if node_ms else text
    pb = _preamble_blocks(pre)
    raw_meta = _kv(pb.get("meta", ""))
    meta, mw = sanitize_meta(raw_meta, source="og.meta")
    warnings += mw
    index = {e["node_id"]: e for e in _index(pb.get("index", ""))}
    changelog = [ln.strip() for ln in pb.get("changelog", "").splitlines() if ln.strip() and not ln.strip().startswith("#")]
    meta["og_changelog_entries"] = len(changelog)
    nodes: list[Node] = []
    passages: list[Passage] = []
    edges: list[Edge] = []
    pending_requires: list[tuple[str, str, str, bool]] = []
    default_scope = meta.get("scope") or "all"
    for i, nm in enumerate(node_ms):
        name = nm.group(1).strip()
        body_start = nm.end() + 1 if nm.end() < len(text) and text[nm.end()] == "\n" else nm.end()
        end = node_ms[i + 1].start() if i + 1 < len(node_ms) else len(text)
        body = text[body_start:end]
        node_end = body_start + len(body.rstrip())
        md = {}
        for em in EDGE_META_RE.finditer(body):
            md[em.group(1).strip()] = em.group(2).strip()
        tags = [((m.group(1) + m.group(2)).lower(), m.group(3), body_start + m.start(), body_start + m.end()) for m in TAG_RE.finditer(body)
                if (m.group(1) + m.group(2)).lower() not in PREAMBLE_BLOCKS and (m.group(1) + m.group(2)).lower() != "end"]
        # normalise plurals (::assertions -> assertion)
        norm_tags = []
        for tag, arg, ts, te in tags:
            if tag not in KNOWN_BLOCKS and tag.endswith("s") and tag[:-1] in KNOWN_BLOCKS:
                tag = tag[:-1]
            norm_tags.append((tag, arg, ts, te))
        blocks: list[tuple[str, str | None, int, int]] = []  # tag, arg, content_start, content_end
        for j, (tag, arg, ts, te) in enumerate(norm_tags):
            be = norm_tags[j + 1][2] if j + 1 < len(norm_tags) else body_start + len(body)
            cs = te + 1 if te < len(text) and text[te] == "\n" else te
            content = text[cs:be]
            ce = cs + len(content.rstrip())
            if content.rstrip().endswith("::end"):
                ce = cs + len(content.rstrip()[: -len("::end")].rstrip())
            blocks.append((tag, arg, cs, max(cs, ce)))
        entry = index.get(name, {})
        kws_raw = list(entry.get("keywords", [])) + [k.strip() for k in md.get("keywords", "").split(",") if k.strip()]
        kws, kw_w = sanitize_keywords(kws_raw, node_id=name, source="og.keywords")
        warnings += kw_w
        dense = ""
        assertions: list[dict[str, Any]] = []
        rendered: list[str] = []
        heading = ""
        extra: dict[str, Any] = {"og_blocks": []}
        node_passages: list[Passage] = []
        for tag, arg, cs, ce in blocks:
            content = _strip_end(text[cs:ce]).strip()
            extra["og_blocks"].append(tag if not arg else f"{tag}[{arg}]")
            if tag == "dense":
                hits = scan_content(content, node_id=name)
                if hits:
                    warnings.append(warning("prompt_injection", "Dropped ::dense routing summary containing an injection-like instruction",
                                            severity="high", node_id=name, field="og.dense", excerpt=content))
                else:
                    dense = content
                continue
            if tag == "assertion":
                recs, aw = parse_assertions(content.splitlines(), node_id=name)
                assertions += recs
                warnings += aw
                continue
            if tag == "edges":
                for em in EDGE_TYPED_RE.finditer(content):
                    for dst in em.group(2).split(","):
                        if dst.strip():
                            pending_requires.append((name, dst.strip(), em.group(1).strip().lower(), True))
                continue
            if tag == "traverse":
                extra["traverse"] = _kv(content)
                continue
            if tag in NOT_DELIVERED:
                continue
            label = tag if not arg else f"{tag}[{arg}]"
            if tag == "full":
                rendered.append(content)
                hm = re.search(r"^#{1,6}\s+(.+)$", content, re.M)
                if hm and not heading:
                    heading = hm.group(1).strip()
            elif tag == "code":
                lang = (arg or "").replace("lang=", "") or "text"
                fence = "```"
                rendered.append(f"{fence}{lang}\n{content}\n{fence}")
            else:
                rendered.append(f"[{label}]\n{content}")
            for ps, pe in split_passages(text, cs, ce, target_tokens, max_tokens):
                pls, ple = li.span_lines(ps, pe)
                node_passages.append(Passage(passage_id="", node_id=name, ordinal=0, text=text[ps:pe], char_start=ps,
                                             char_end=pe, line_start=pls, line_end=ple, block_type=tag))
        if not rendered and dense:
            rendered.append(dense)
        node_text = "\n\n".join(r for r in rendered if r.strip())
        warnings += scan_content(node_text, node_id=name)
        if not heading:
            heading = name.replace("_", " ").replace("-", " ").strip() or name
        ls, le = li.span_lines(nm.start(), node_end)
        scope = md.get("scope") or entry.get("scope") or default_scope
        node = Node(node_id=name, ordinal=i, heading=heading, level=1, path=[heading],
                    node_type=entry.get("type") or md.get("role") or "concept", text=node_text,
                    char_start=nm.start(), char_end=node_end, line_start=ls, line_end=le, scope=scope or "all",
                    keywords=kws, confidence=float(entry.get("confidence", 1.0)), dense=dense, assertions=assertions,
                    extra=extra)
        if not node_passages:
            node_passages.append(Passage(passage_id="", node_id=name, ordinal=0, text=text[nm.start():node_end],
                                         char_start=nm.start(), char_end=node_end, line_start=ls, line_end=le))
        for j, p in enumerate(node_passages):
            p.passage_id = f"{name}#p{j}"
            p.ordinal = j
        nodes.append(node)
        passages += node_passages
        for dst in [d.strip() for d in md.get("requires", "").split(",") if d.strip()]:
            pending_requires.append((name, dst, "requires", True))
    names = {n.node_id for n in nodes}
    for orphan in sorted(set(index) - names):
        warnings.append(warning("index_orphan", f"::index entry '{orphan}' has no matching ::node", severity="low", node_id=orphan))
    seen = set()
    for src, dst, kind, explicit in pending_requires:
        key = (src, dst, kind)
        if key in seen:
            continue
        seen.add(key)
        if dst in names:
            edges.append(Edge(src, dst, kind, "declared in .og", explicit))
        else:
            edges.append(Edge(src, "ext:" + dst, kind, "declared in .og (target outside this file)", explicit))
    title = meta.get("title") or filename.rsplit("/", 1)[-1]
    meta["og_index_entries"] = len(index)
    return ParsedDocument(title=title, source_format="og", text=text, meta=meta, nodes=nodes, passages=passages,
                          edges=edges, warnings=warnings, page_count=None)


def _escape(content: str) -> str:
    # Block boundaries are '::tag' lines at column 0; indent any such content line by one space.
    return "\n".join((" " + ln) if ln.startswith("::") or ln.startswith("->[:") else ln for ln in content.splitlines())


def _safe_id(nid: str) -> str:
    return re.sub(r"[\]\[\n|,\s]+", "-", nid).strip("-") or "node"


def export_og(doc: dict[str, Any], nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    meta = doc.get("meta") or {}
    lines = ["::meta",
             f"  title: {doc.get('title', '')}",
             f"  version: {meta.get('version') or '1.0.0'}"]
    if meta.get("author"):
        lines.append(f"  author: {meta['author']}")
    lines += [f"  domain: {meta.get('domain') or doc.get('source_format', '')}",
              f"  scope: {meta.get('scope') or 'all'}",
              f"  source_format: {doc.get('source_format', '')}",
              f"  source_doc_id: {doc.get('doc_id', '')}",
              "  generator: contextsieve", ""]
    lines += ["::index", "  # node-id | type | scope | conf | keywords"]
    for n in nodes:
        kws = ", ".join(k.replace(",", " ").replace("|", " ") for k in n.get("keywords", []))
        lines.append(f"  {_safe_id(n['node_id'])} | {n.get('node_type', 'concept')} | {n.get('scope', 'all')} | {float(n.get('confidence', 1.0)):.2f} | {kws}")
    lines.append("")
    reqs: dict[str, list[str]] = {}
    others: dict[str, list[tuple[str, str]]] = {}
    for e in edges:
        if e["kind"] == "requires":
            reqs.setdefault(e["src"], []).append(e["dst"].removeprefix("ext:"))
        elif e["kind"] != "parent":
            others.setdefault(e["src"], []).append((e["kind"], e["dst"].removeprefix("ext:")))
    for n in nodes:
        nid = _safe_id(n["node_id"])
        lines.append(f"::node[{nid}]")
        lines.append(f"->[:role={n.get('node_type', 'concept')}]")
        lines.append(f"->[:scope={n.get('scope', 'all')}]")
        if n.get("keywords"):
            lines.append("->[:keywords=" + ", ".join(k.replace(",", " ") for k in n["keywords"]) + "]")
        if reqs.get(n["node_id"]):
            lines.append("->[:requires=" + ", ".join(_safe_id(r) for r in reqs[n["node_id"]]) + "]")
        dense = n.get("dense") or "|".join([n.get("heading", "")] + list(n.get("keywords", []))[:6])
        lines += ["::dense", _escape(dense.replace("\n", " "))]
        lines += ["::full", _escape(n.get("text", ""))]
        if n.get("assertions"):
            lines.append("::assertion")
            lines += [a.get("raw", "") for a in n["assertions"]]
        if others.get(n["node_id"]):
            lines.append("::edges")
            lines += [f"->[:{k}] {_safe_id(d)}" for k, d in others[n["node_id"]]]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
