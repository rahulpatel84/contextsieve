"""Markdown-structured text -> heading-hierarchy nodes, passages and edges.

All offsets refer to the canonical text of the document (char offsets are
0-based and end-exclusive; line numbers are 1-based and inclusive).
"""

from __future__ import annotations

import math
import re
from collections import Counter

from ..models import Edge, Node, Passage
from ..security import sanitize_keywords
from ..textutil import STOPWORDS, LineIndex, PageMap, slugify, words
from ..tokens import count_tokens

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
SETEXT_RE = re.compile(r"^[ \t]{0,3}(=+|-+)[ \t]*$")
FENCE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})")
LINK_TEXT_RE = re.compile(r"\[([^\]]*)\]\([^)]*\)")
PREREQ_HEAD = re.compile(r"\b(prerequisites?|requirements|before you (begin|start)|dependencies|setup required)\b", re.I)
PREREQ_CUE = re.compile(r"(requires?|required|prerequisites?|must (first|already)|before (you|starting|continuing|proceeding)|after completing|depends on|first complete|make sure (you|that)|complete the)", re.I)
XREF_CUE = re.compile(r"(see|refer to|described in|covered in|explained in|defined in|discussed in|as in|per|follow(ing)?|in the)", re.I)
ANCHOR_RE = re.compile(r"\]\(#([^)\s]+)\)")
SECTION_NUM_RE = re.compile(r"\b(?:section|sect\.|§|chapter|step)\s*(\d+(?:\.\d+)*)", re.I)
NUM_PREFIX_RE = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+")


def clean_heading(raw: str) -> str:
    h = LINK_TEXT_RE.sub(r"\1", raw)
    h = re.sub(r"[*_`]+", "", h)
    return re.sub(r"\s+", " ", h).strip() or "Untitled"


def find_headings(text: str) -> list[tuple[int, int, int, str]]:
    """Return (start, end_of_heading_line, level, title) for ATX and setext headings outside code fences."""
    out: list[tuple[int, int, int, str]] = []
    in_fence: str | None = None
    pos = 0
    prev: tuple[int, str] | None = None  # (start, stripped) of previous line
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        fm = FENCE_RE.match(stripped)
        if fm:
            marker = fm.group(1)[0] * 3
            if in_fence is None:
                in_fence = marker
            elif stripped.strip().startswith(in_fence):
                in_fence = None
            prev = None
        elif in_fence is None:
            h = HEADING_RE.match(stripped)
            if h:
                out.append((pos, pos + len(stripped), len(h.group(1)), clean_heading(h.group(2))))
                prev = None
            else:
                sm = SETEXT_RE.match(stripped)
                if sm and prev is not None and prev[1].strip() and not prev[1].lstrip().startswith(("-", "*", "|", ">", "#")) and len(prev[1]) <= 120:
                    if not out or out[-1][0] != prev[0]:
                        level = 1 if sm.group(1)[0] == "=" else 2
                        out.append((prev[0], pos + len(stripped), level, clean_heading(prev[1])))
                    prev = None
                else:
                    prev = (pos, stripped) if stripped.strip() else None
        pos += len(line)
    return out


def _blocks(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Split [start, end) into paragraph blocks separated by blank lines; code fences stay whole."""
    blocks: list[tuple[int, int]] = []
    pos = start
    cur_start: int | None = None
    cur_end = start
    in_fence: str | None = None
    for line in text[start:end].splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        is_blank = not stripped.strip()
        fm = FENCE_RE.match(stripped)
        if fm:
            marker = fm.group(1)[0] * 3
            if in_fence is None:
                in_fence = marker
            elif stripped.strip().startswith(in_fence):
                in_fence = None
        if is_blank and in_fence is None:
            if cur_start is not None:
                blocks.append((cur_start, cur_end))
                cur_start = None
        else:
            if cur_start is None:
                cur_start = pos
            cur_end = pos + len(stripped)
        pos += len(line)
    if cur_start is not None:
        blocks.append((cur_start, cur_end))
    return blocks


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])|\n")


def _split_big(text: str, s: int, e: int, max_tokens: int) -> list[tuple[int, int]]:
    """Split an oversized block at sentence or line boundaries into spans of <= max_tokens."""
    seg = text[s:e]
    cuts = [0] + [m.end() for m in _SENT_SPLIT.finditer(seg)] + [len(seg)]
    pieces = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if seg[cuts[i]:cuts[i + 1]].strip()]
    out: list[tuple[int, int]] = []
    acc_s: int | None = None
    acc_e = 0
    acc_tok = 0
    for ps, pe in pieces:
        t = count_tokens(seg[ps:pe])
        if acc_s is not None and acc_tok + t > max_tokens:
            out.append((s + acc_s, s + acc_e))
            acc_s, acc_tok = None, 0
        if acc_s is None:
            acc_s = ps
        acc_e = pe
        acc_tok += t
    if acc_s is not None:
        out.append((s + acc_s, s + acc_e))
    # strip trailing whitespace from each span
    return [(a, a + len(text[a:b].rstrip())) for a, b in out if text[a:b].strip()]


def split_passages(text: str, start: int, end: int, target: int, max_tokens: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    acc: tuple[int, int] | None = None
    acc_tok = 0
    for bs, be in _blocks(text, start, end):
        bt = count_tokens(text[bs:be])
        if bt > max_tokens:
            if acc is not None:
                spans.append(acc)
                acc, acc_tok = None, 0
            spans.extend(_split_big(text, bs, be, max_tokens))
            continue
        if acc is not None and (acc_tok >= target or acc_tok + bt > max_tokens):
            spans.append(acc)
            acc, acc_tok = None, 0
        if acc is None:
            acc = (bs, be)
            acc_tok = bt
        else:
            acc = (acc[0], be)
            acc_tok += bt
    if acc is not None:
        spans.append(acc)
    return spans


def infer_node_type(heading: str, body: str) -> str:
    h = heading.lower()
    if PREREQ_HEAD.search(h):
        return "prerequisite"
    if re.search(r"\b(warning|caution|danger|security|important)\b", h):
        return "warning"
    if re.search(r"\b(example|examples|usage|tutorial|walkthrough|demo)\b", h):
        return "example"
    if re.search(r"\b(faq|questions)\b", h):
        return "faq"
    if re.search(r"\b(install|installation|setup|set up|getting started|quickstart|steps?|how to|procedure|deploy)\b", h):
        return "step"
    if re.search(r"\b(reference|api|configuration|options|parameters|cli)\b", h):
        return "reference"
    code_chars = sum(len(m.group(0)) for m in re.finditer(r"`{3}[\s\S]*?`{3}", body))
    if body and code_chars / max(1, len(body)) > 0.5:
        return "code"
    return "concept"


def auto_keywords(nodes: list[Node], k: int = 8) -> None:
    """Assign TF-IDF keywords (raw words, not stems) to nodes that have none."""
    docs = [Counter(w for w in words(n.text) if len(w) >= 3 and w not in STOPWORDS and not w.isdigit()) for n in nodes]
    df: Counter[str] = Counter()
    for c in docs:
        df.update(c.keys())
    n_docs = max(1, len(nodes))
    for node, tf in zip(nodes, docs):
        if node.keywords:
            continue
        head = [w for w in words(node.heading) if len(w) >= 3 and w not in STOPWORDS]
        scored = sorted(tf.items(), key=lambda kv: (-(kv[1] * math.log(1 + n_docs / df[kv[0]])), kv[0]))
        kws: list[str] = []
        for w in head + [w for w, _ in scored]:
            if w not in kws:
                kws.append(w)
            if len(kws) >= k:
                break
        node.keywords, _ = sanitize_keywords(kws, node_id=node.node_id, source="auto_keywords")


def extract_edges(nodes: list[Node]) -> list[Edge]:
    """Structural and explicit cross-reference / prerequisite edges (src depends on / refers to dst)."""
    edges: list[Edge] = []
    seen: set[tuple[str, str, str]] = set()

    def add(src: str, dst: str, kind: str, evidence: str, explicit: bool) -> None:
        if src == dst:
            return
        key = (src, dst, kind)
        if key in seen:
            return
        seen.add(key)
        edges.append(Edge(src, dst, kind, evidence[:200], explicit))

    by_id = {n.node_id: n for n in nodes}
    by_slug = {slugify(n.heading): n for n in nodes}
    by_num: dict[str, Node] = {}
    for n in nodes:
        m = NUM_PREFIX_RE.match(n.heading)
        if m:
            by_num.setdefault(m.group(1).rstrip("."), n)

    for n in nodes:
        if n.parent_id and n.parent_id in by_id:
            add(n.node_id, n.parent_id, "parent", "heading hierarchy", False)

    # A "Prerequisites" section is a prerequisite of the sections that follow it at the same level.
    for n in nodes:
        if PREREQ_HEAD.search(n.heading):
            for m in nodes:
                if m.ordinal > n.ordinal and m.parent_id == n.parent_id and m.level == n.level:
                    add(m.node_id, n.node_id, "requires", f"structural: '{n.heading}' precedes '{m.heading}'", False)

    # Explicit references in body text.
    titles = sorted({n.heading for n in nodes if len(n.heading) >= 6 and len(n.heading.split()) >= 2}, key=len, reverse=True)
    title_re = re.compile("|".join(re.escape(t) for t in titles), re.I) if titles else None
    title_map = {t.lower(): n for n in nodes for t in [n.heading]}
    for n in nodes:
        body = n.text
        for m in ANCHOR_RE.finditer(body):
            target = by_slug.get(m.group(1).lower()) or by_id.get(m.group(1))
            if target:
                ctx = body[max(0, m.start() - 120):m.start()]
                kind = "requires" if PREREQ_CUE.search(ctx) else "xref"
                add(n.node_id, target.node_id, kind, body[max(0, m.start() - 60):m.end()], True)
        for m in SECTION_NUM_RE.finditer(body):
            target = by_num.get(m.group(1))
            if target:
                ctx = body[max(0, m.start() - 80):m.start()]
                kind = "requires" if PREREQ_CUE.search(ctx) else "xref"
                add(n.node_id, target.node_id, kind, body[max(0, m.start() - 60):m.end()], True)
        if title_re is not None:
            heading_line_end = body.find("\n") if body.startswith("#") else 0
            for m in title_re.finditer(body, max(0, heading_line_end)):
                target = title_map.get(m.group(0).lower())
                if not target or target.node_id == n.node_id:
                    continue
                ctx = body[max(0, m.start() - 60):m.start()]
                if PREREQ_CUE.search(ctx):
                    add(n.node_id, target.node_id, "requires", body[max(0, m.start() - 60):m.end()], True)
                elif XREF_CUE.search(ctx[-30:]):
                    add(n.node_id, target.node_id, "xref", body[max(0, m.start() - 60):m.end()], True)
    return edges


def sectionize(text: str, *, page_map: list[tuple[int, int]] | None = None, default_title: str = "Introduction",
               target_tokens: int = 120, max_tokens: int = 240, id_prefix: str = "") -> tuple[list[Node], list[Passage]]:
    li = LineIndex(text)
    pm = PageMap(page_map)
    heads = find_headings(text)
    spans: list[tuple[int, int, int, str, int]] = []  # start, end, level, title, body_start
    first = heads[0][0] if heads else len(text)
    if text[:first].strip():
        lead = len(text[:first]) - len(text[:first].lstrip())
        spans.append((lead, first, 0, default_title, lead))
    for i, (hs, he, lvl, title) in enumerate(heads):
        end = heads[i + 1][0] if i + 1 < len(heads) else len(text)
        spans.append((hs, end, lvl, title, he))

    nodes: list[Node] = []
    passages: list[Passage] = []
    used_ids: set[str] = set()
    stack: list[Node] = []
    for ordinal, (s, e, lvl, title, body_start) in enumerate(spans):
        e = s + len(text[s:e].rstrip())
        if e <= s:
            e = min(len(text), s + 1)
        base = id_prefix + (slugify(title) if lvl > 0 else "preamble")
        nid = base
        k = 2
        while nid in used_ids:
            nid = f"{base}-{k}"
            k += 1
        used_ids.add(nid)
        while stack and stack[-1].level >= lvl:
            stack.pop()
        parent = stack[-1] if (stack and lvl > 0) else None
        path = (parent.path if parent else []) + [title]
        ls, le = li.span_lines(s, e)
        body = text[body_start:e]
        node = Node(
            node_id=nid, ordinal=ordinal, heading=title, level=lvl, path=path,
            node_type=infer_node_type(title, body), text=text[s:e], char_start=s, char_end=e,
            line_start=ls, line_end=le, page_start=pm.page_of(s), page_end=pm.page_of(e - 1),
            parent_id=parent.node_id if parent else None,
        )
        nodes.append(node)
        if lvl > 0:
            stack.append(node)
        pspans = split_passages(text, min(body_start, e), e, target_tokens, max_tokens)
        heading_only = not pspans
        if not pspans:
            pspans = [(s, e)]
        for j, (ps, pe) in enumerate(pspans):
            pls, ple = li.span_lines(ps, pe)
            passages.append(Passage(
                passage_id=f"{nid}#p{j}", node_id=nid, ordinal=j, text=text[ps:pe], char_start=ps, char_end=pe,
                line_start=pls, line_end=ple, page_start=pm.page_of(ps), page_end=pm.page_of(pe - 1),
                block_type="heading" if heading_only else ("code" if FENCE_RE.match(text[ps:pe]) else "text"),
            ))
    return nodes, passages
