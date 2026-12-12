"""Math for the PDF build: display equations become crisp vector images (matplotlib mathtext, glyphs as paths),
inline math becomes styled HTML (italic variables, sub/superscripts, Unicode symbols). The same LaTeX source is used
verbatim by the Markdown paper, which GitHub renders natively with MathJax.

Only a deliberately small LaTeX subset is used so both renderers agree; unsupported input raises instead of leaking
raw LaTeX into the PDF.
"""

from __future__ import annotations

import base64
import io
import re
from html import escape

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DOLLAR = "\x00DOLLAR\x00"

SYMBOLS = {
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "wedge": "∧", "land": "∧", "vee": "∨", "lor": "∨",
    "setminus": "∖", "cup": "∪", "cap": "∩", "bigcup": "⋃", "in": "∈", "emptyset": "∅", "to": "→", "cdot": "·",
    "times": "×", "approx": "≈", "sum": "∑", "prod": "∏", "infty": "∞", "pm": "±", "dagger": "†", "preceq": "≼",
    "langle": "⟨", "rangle": "⟩", "Vert": "‖", "ln": "ln", "log": "log", "max": "max", "min": "min", "top": "⊤",
    "ldots": "…", "dots": "…", "cdots": "⋯", "exists": "∃", "subseteq": "⊆", "mid": "∣", "forall": "∀", "ell": "ℓ",
}
GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "lambda": "λ", "rho": "ρ", "sigma": "σ", "tau": "τ",
         "pi": "π", "omega": "ω", "epsilon": "ε", "mu": "μ", "theta": "θ", "Delta": "Δ", "Sigma": "Σ", "Omega": "Ω"}
BLACKBOARD = {"N": "ℕ", "R": "ℝ"}
SPACES = {",": "\u2009", ";": "\u2005", " ": " ", "quad": "\u2003", "qquad": "\u2003\u2003", "!": ""}
RELATIONS = set("=≤≥≠∈∖→∧∨⊆≼<>")


# ---------------------------------------------------------------------------------------- inline (HTML)

class _P:
    def __init__(self, s: str) -> None:
        self.s, self.i = s, 0

    def peek(self) -> str:
        return self.s[self.i] if self.i < len(self.s) else ""

    def group(self) -> str:
        """Read one braced group or one token and return its raw source."""
        if self.peek() == "{":
            depth, j = 0, self.i
            while j < len(self.s):
                depth += {"{": 1, "}": -1}.get(self.s[j], 0)
                j += 1
                if depth == 0:
                    break
            raw = self.s[self.i + 1:j - 1]
            self.i = j
            return raw
        if self.peek() == "\\":
            m = re.match(r"\\([A-Za-z]+)", self.s[self.i:])
            self.i += len(m.group(0)) if m else 2
            return m.group(0) if m else self.s[self.i - 2:self.i]
        ch = self.peek()
        self.i += 1
        return ch


def inline_html(src: str, upright: bool = False) -> str:
    p = _P(src)
    out: list[str] = []
    while p.i < len(p.s):
        ch = p.s[p.i]
        if ch == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", p.s[p.i:])
            name = m.group(1)
            p.i += len(m.group(0))
            if name in ("text", "mathrm", "operatorname"):
                out.append(f'<span class="rm">{inline_html(p.group(), True)}</span>')
            elif name == "mathbf":
                out.append(f"<b>{inline_html(p.group(), True)}</b>")
            elif name == "mathbb":
                g = p.group()
                out.append(BLACKBOARD.get(g, g))
            elif name == "hat":
                out.append(inline_html(p.group(), upright) + "\u0302")
            elif name == "bar":
                out.append('<span class="ol">' + inline_html(p.group(), upright) + "</span>")
            elif name == "frac":
                a, b = inline_html(p.group(), upright), inline_html(p.group(), upright)
                out.append(f"({a})/({b})")
            elif name in SPACES:
                out.append(SPACES[name])
            elif name in GREEK:
                out.append(GREEK[name] if upright else f"<i>{GREEK[name]}</i>")
            elif name in SYMBOLS:
                sym = SYMBOLS[name]
                out.append(f"\u2009{sym}\u2009" if sym in RELATIONS else (f'<span class="rm">{sym}</span>' if sym.isalpha() else sym))
            elif name in "{}%&#_$":
                out.append(escape(name))
            else:
                raise ValueError(f"unsupported LaTeX macro \\{name} in inline math: {src!r}")
        elif ch in "_^":
            p.i += 1
            tag = "sub" if ch == "_" else "sup"
            out.append(f"<{tag}>{inline_html(p.group(), upright)}</{tag}>")
        elif ch == "{":
            out.append(inline_html(p.group(), upright))
        elif ch == "}":
            raise ValueError(f"unbalanced braces in {src!r}")
        else:
            p.i += 1
            if ch.isalpha() and not upright:
                out.append(f"<i>{ch}</i>")
            elif ch in RELATIONS:
                out.append(f"\u2009{ch}\u2009")
            elif ch in "+-":
                out.append("\u2009" + ("−" if ch == "-" else ch) + "\u2009")
            elif ch == "*":
                out.append("*")
            else:
                out.append(escape(ch))
    return "".join(out)


# ---------------------------------------------------------------------------------------- display (SVG)

def _svg_dims(svg: str) -> tuple[float, float]:
    m = re.search(r'<svg[^>]*width="([\d.]+)pt"[^>]*height="([\d.]+)pt"', svg)
    if not m:
        m = re.search(r'<svg[^>]*height="([\d.]+)pt"[^>]*width="([\d.]+)pt"', svg)
        return float(m.group(2)), float(m.group(1))
    return float(m.group(1)), float(m.group(2))


def display_svg(latex: str, fontsize: float = 12.5) -> str:
    with plt.rc_context({"svg.fonttype": "path", "mathtext.fontset": "dejavuserif", "svg.hashsalt": "contextsieve"}):
        fig = plt.figure(figsize=(0.1, 0.1))
        try:
            fig.text(0, 0, "$" + latex + "$", fontsize=fontsize, color="#18181b")
            buf = io.BytesIO()
            fig.savefig(buf, format="svg", bbox_inches="tight", pad_inches=0.05, transparent=True, metadata={"Date": None})
        except Exception as exc:  # mathtext ParseException -> fail the build instead of printing raw LaTeX
            raise ValueError(f"cannot render equation: {latex!r}: {exc}") from exc
        finally:
            plt.close(fig)
    return buf.getvalue().decode("utf-8")


def display_html(latex: str) -> str:
    svg = display_svg(latex)
    w, h = _svg_dims(svg)
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f'<div class="eq"><img alt="equation" style="width:{w:.1f}pt;height:{h:.1f}pt" src="data:image/svg+xml;base64,{b64}"/></div>'


# ---------------------------------------------------------------------------------------- document pass

_DISPLAY = re.compile(r"\$\$\s*\n?(.+?)\n?\s*\$\$", re.S)
_INLINE = re.compile(r"(?<![\\$])\$(?![\s$])([^$\n]+?)(?<![\s\\])\$")


def extract(md: str) -> tuple[str, dict[str, str]]:
    """Replace math with placeholders (before Markdown sees underscores and asterisks). Returns (md, tokens)."""
    md = md.replace("\\$", DOLLAR)
    store: dict[str, str] = {}

    def disp(m: re.Match) -> str:
        key = f"@@MATHD{len(store)}@@"
        store[key] = display_html(m.group(1).strip())
        return f"\n\n{key}\n\n"

    def inl(m: re.Match) -> str:
        key = f"@@MATHI{len(store)}@@"
        store[key] = f'<span class="m">{inline_html(m.group(1))}</span>'
        return key

    md = _DISPLAY.sub(disp, md)
    md = _INLINE.sub(inl, md)
    return md, store


def restore(html: str, store: dict[str, str]) -> str:
    for key, val in store.items():
        html = html.replace(f"<p>{key}</p>", val).replace(key, val)
    html = html.replace(DOLLAR, "$")
    return html


def leaks(html: str) -> list[str]:
    """Report raw LaTeX that survived into the HTML text (outside the data-URI images)."""
    text = re.sub(r"<img[^>]*>", "", html)
    text = re.sub(r"<[^>]+>", "", text)
    return re.findall(r"\\[A-Za-z]+|\$|@@MATH", text)
