"""A tiny SVG layout kit for the paper's design diagrams.

Text is measured with the real DejaVu Sans metrics (the same face the paper PDF uses) and every string must fit
its container; text boxes may not overlap each other or leave the canvas. Violations raise, so a diagram that
builds is a diagram without overlapping or clipped text. Output is plain SVG 1.1 (attributes only, no CSS, no
markers, no external fonts) so it renders the same on GitHub, in browsers and in WeasyPrint.
"""

from __future__ import annotations

import re
from html import escape

from matplotlib import font_manager as fm
from PIL import ImageFont

FONT_STACK = "DejaVu Sans, Verdana, Geneva, sans-serif"
SAFE = 1.06  # width safety margin for renderers that hint text slightly wider

INK = "#18181b"      # zinc-900
MUTED = "#57534e"    # stone-600
FAINT = "#78716c"    # stone-500
LINE = "#d6d3d1"     # stone-300
CARD = "#ffffff"
CHIP = "#f5f5f4"     # stone-100
CHIP_LINE = "#d6d3d1"
SLATE = "#334155"    # slate-700
SLATE_SOFT = "#e2e8f0"  # slate-200
SLATE_MID = "#cbd5e1"   # slate-300
BG = "#fafaf9"       # stone-50

_FONTS: dict[tuple[int, bool], ImageFont.FreeTypeFont] = {}
_SUB = re.compile(r"_\{([^}]*)\}|_([A-Za-z0-9])(?![A-Za-z0-9_])")


def _font(size: float, bold: bool) -> ImageFont.FreeTypeFont:
    key = (int(round(size * 10)), bold)
    if key not in _FONTS:
        path = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal"), fallback_to_default=False)
        _FONTS[key] = ImageFont.truetype(path, key[0])
    return _FONTS[key]


def runs(s: str) -> list[tuple[str, bool]]:
    """Split 'C_t and S_{t-1}' into [(text, is_subscript)] runs."""
    out: list[tuple[str, bool]] = []
    pos = 0
    for m in _SUB.finditer(s):
        if m.start() > pos:
            out.append((s[pos:m.start()], False))
        out.append((m.group(1) if m.group(1) is not None else m.group(2), True))
        pos = m.end()
    if pos < len(s):
        out.append((s[pos:], False))
    return out or [("", False)]


def text_width(s: str, size: float, bold: bool = False) -> float:
    w = 0.0
    for t, sub in runs(s):
        sz = size * 0.72 if sub else size
        w += _font(sz, bold).getlength(t) / 10.0
    return w * SAFE


def wrap(s: str, size: float, maxw: float, bold: bool = False) -> list[str]:
    """Greedy word wrap using measured widths. Raises if a single word cannot fit."""
    lines: list[str] = []
    cur = ""
    for word in s.split(" "):
        trial = (cur + " " + word).strip()
        if cur and text_width(trial, size, bold) > maxw:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    for ln in lines:
        if text_width(ln, size, bold) > maxw + 0.01:
            raise ValueError(f"text does not fit {maxw:.0f}px at {size}px: {ln!r} ({text_width(ln, size, bold):.0f}px)")
    return lines


class Canvas:
    def __init__(self, w: int, h: int, title: str, desc: str, bg: str = BG) -> None:
        self.w, self.h, self.bg, self.title, self.desc = w, h, bg, title, desc
        self.parts: list[str] = []
        self.boxes: list[tuple[float, float, float, float, str]] = []

    # ---- primitives
    def rect(self, x, y, w, h, fill=CARD, stroke=LINE, rx=10, sw=1.2, dash=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def circle(self, cx, cy, r, fill=SLATE, stroke="none") -> None:
        self.parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{fill}" stroke="{stroke}"/>')

    def line(self, x1, y1, x2, y2, stroke=LINE, sw=1.2, dash=None) -> None:
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.parts.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def arrow(self, pts: list[tuple[float, float]], stroke=SLATE, sw=1.8, head=8) -> None:
        """Polyline with a filled triangular head on the last segment (no SVG markers)."""
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        dx, dy = x1 - x0, y1 - y0
        n = (dx * dx + dy * dy) ** 0.5 or 1.0
        ux, uy = dx / n, dy / n
        bx, by = x1 - ux * head, y1 - uy * head
        body = pts[:-1] + [(bx, by)]
        self.parts.append('<polyline points="' + " ".join(f"{x:.1f},{y:.1f}" for x, y in body) +
                          f'" fill="none" stroke="{stroke}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"/>')
        px, py = -uy, ux
        hw = head * 0.55
        self.parts.append(f'<polygon points="{x1:.1f},{y1:.1f} {bx + px * hw:.1f},{by + py * hw:.1f} {bx - px * hw:.1f},{by - py * hw:.1f}" fill="{stroke}"/>')

    def text(self, x, y, s, size=12, fill=INK, bold=False, anchor="start", italic=False, strike=False, check=True) -> float:
        """Draw text with baseline at y. Returns its measured width. Subscripts via _x or _{xyz}."""
        w = text_width(s, size, bold)
        x0 = x if anchor == "start" else (x - w / 2 if anchor == "middle" else x - w)
        if check:
            box = (x0, y - size * 0.80, x0 + w, y + size * 0.25, s)
            if box[0] < 4 or box[2] > self.w - 4 or box[1] < 4 or box[3] > self.h - 4:
                raise ValueError(f"text outside canvas: {s!r} {box[:4]}")
            for b in self.boxes:
                if box[0] < b[2] - 0.5 and b[0] < box[2] - 0.5 and box[1] < b[3] - 0.5 and b[1] < box[3] - 0.5:
                    raise ValueError(f"overlapping text: {s!r} vs {b[4]!r}")
            self.boxes.append(box)
        shift = size * 0.22
        spans = []
        prev_sub = False
        for t, sub in runs(s):
            attrs = ""
            if sub:
                attrs = f' font-size="{size * 0.72:.1f}" dy="{shift:.1f}"'
            elif prev_sub:
                attrs = f' dy="{-shift:.1f}"'
            spans.append(f"<tspan{attrs}>{escape(t)}</tspan>")
            prev_sub = sub
        weight = ' font-weight="bold"' if bold else ""
        style = ' font-style="italic"' if italic else ""
        deco = ' text-decoration="line-through"' if strike else ""
        self.parts.append(f'<text x="{x:.1f}" y="{y:.1f}" font-family="{FONT_STACK}" font-size="{size}" fill="{fill}" text-anchor="{anchor}"{weight}{style}{deco}>{"".join(spans)}</text>')
        return w

    def lines(self, x, y, lines: list[str], size, fill=INK, bold=False, lead=None, anchor="start") -> float:
        lead = lead or size * 1.35
        for i, ln in enumerate(lines):
            self.text(x, y + i * lead, ln, size, fill, bold, anchor)
        return y + len(lines) * lead

    def render(self) -> str:
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" role="img">'
                f"<title>{escape(self.title)}</title><desc>{escape(self.desc)}</desc>"
                f'<rect x="0" y="0" width="{self.w}" height="{self.h}" fill="{self.bg}"/>')
        return head + "".join(self.parts) + "</svg>\n"


class _Null:
    """Drop-in canvas for dry-run measurement."""

    def __getattr__(self, name):
        return lambda *a, **k: 0.0


NULL = _Null()
