"""Render the README's GIFs: docs/demo.gif (a real run of examples/quickstart/demo.py) and
docs/how_it_works.gif (the pipeline, animated).

    PYTHONPATH=. python docs/make_gifs.py

Needs Pillow and a monospace font (Menlo on macOS, else DejaVu Sans Mono).

Frames are drawn at `SCALE` times their layout size, so text stays sharp on high-density
screens when the README shows them at layout size, and every frame is mapped, without
dithering, onto one 256-colour palette taken from the last frame (which shows every colour).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FONTS = ["/System/Library/Fonts/Menlo.ttc",
         "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]

# A dark theme with saturated accents.
BG, PANEL, FG, DIM = (22, 24, 33), (34, 37, 50), (226, 230, 240), (128, 136, 160)
GREEN, RED, CYAN, YELLOW = (80, 214, 140), (255, 92, 110), (86, 200, 255), (255, 206, 84)
MAGENTA, ORANGE, BLUE, PURPLE = (232, 110, 240), (255, 150, 70), (90, 140, 255), (170, 120, 255)
TRACE = [BLUE, ORANGE, PURPLE]
QCOLOR = {"Q1": GREEN, "Q2": RED, "Q3": CYAN}
#: Pixels per layout unit. Coordinates in this file are layout units.
SCALE = 2


class Draw:
    """`ImageDraw.Draw` in layout units: every coordinate, width and radius times SCALE."""

    def __init__(self, image):
        self.d = ImageDraw.Draw(image)

    @staticmethod
    def _xy(xy):
        return [round(v * SCALE) for pt in xy for v in (pt if isinstance(pt, tuple) else (pt,))]

    def text(self, xy, text, **kw):
        self.d.text(tuple(self._xy([xy])), text, **kw)

    def multiline_text(self, xy, text, spacing=4, **kw):
        self.d.multiline_text(tuple(self._xy([xy])), text, spacing=spacing * SCALE, **kw)

    def rectangle(self, xy, **kw):
        self.d.rectangle(self._xy(xy), **kw)

    def rounded_rectangle(self, xy, radius, width=1, **kw):
        self.d.rounded_rectangle(self._xy(xy), radius * SCALE, width=width * SCALE, **kw)

    def ellipse(self, xy, **kw):
        self.d.ellipse(self._xy(xy), **kw)

    def line(self, xy, width=1, **kw):
        self.d.line(self._xy(xy), width=width * SCALE, **kw)

    def polygon(self, xy, **kw):
        self.d.polygon(self._xy(xy), **kw)


def canvas(w: float, h: float):
    image = Image.new("RGB", (round(w * SCALE), round(h * SCALE)), BG)
    return image, Draw(image)


def width(f, text: str) -> float:
    """The width of `text` in layout units."""
    return f.getbbox(text)[2] / SCALE


def font(size: int, bold: bool = False):
    for path in FONTS:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size * SCALE,
                                          index=1 if bold and path.endswith("ttc")
                                          else 0)
            except OSError:
                continue
    return ImageFont.load_default()


def save(frames, durations, out: Path) -> None:
    palette = frames[-1].quantize(256, method=Image.Quantize.MEDIANCUT)
    pal = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    pal[0].save(out, save_all=True, append_images=pal[1:], duration=durations, loop=0,
                optimize=True)
    print(f"wrote {out.relative_to(ROOT)}: {frames[0].size[0]}x{frames[0].size[1]}, "
          f"{len(frames)} frames, "
          f"{sum(durations) / 1000:.0f} s, {out.stat().st_size // 1024} KB")


# -- the demo --------------------------------------------------------------------------------

def demo_gif(out: Path) -> None:
    text = subprocess.run([sys.executable, "examples/quickstart/demo.py"], cwd=ROOT,
                          capture_output=True, text=True, check=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}).stdout
    lines = text.rstrip("\n").splitlines()
    f, b = font(14), font(14, bold=True)
    cw, lh = width(f, "M"), 20
    cols, rows, pad, top = 98, 26, 16, 34
    w, h = pad * 2 + cw * cols, top + pad + lh * rows
    cmd = "$ python examples/quickstart/demo.py"

    def badge(d, x, y, label, color):
        tw = width(b, label)
        d.rounded_rectangle([x - 6, y - 1, x + tw + 6, y + lh - 3], 5, fill=color)
        d.text((x, y), label, font=b, fill=BG)

    def draw_line(d, y, line, index):
        x = pad
        t = sum(1 for prev in lines[:index + 1] if prev.startswith("━━")) - 1
        accent = TRACE[t % 3] if t >= 0 else BLUE
        if line.startswith("━━"):
            d.rounded_rectangle([pad - 4, y, w - pad + 4, y + lh - 2], 6, fill=accent)
            d.text((x + 4, y + 1), line.strip("━ ").strip(), font=b, fill=BG)
        elif line.startswith("agent"):
            d.rectangle([pad - 4, y, pad - 1, y + lh - 2], fill=accent)
            d.text((x + 4, y), "agent ▸", font=b, fill=CYAN)
            body = line[8:].rsplit("  ", 1)[0].rstrip()
            name, _, rest = body.partition("(")
            d.text((x + 4 + cw * 8, y), name, font=b, fill=FG)
            d.text((x + 4 + cw * (8 + len(name)), y), "(" + rest, font=f, fill=DIM)
            ok = "ALLOW" in line
            badge(d, w - pad - cw * 9, y, "✓ ALLOW" if ok else "✗ REFUSE", GREEN if ok else RED)
        elif line.lstrip().startswith(("Q1", "Q2", "Q3")):
            q = line.strip()[:2]
            badge(d, x + cw * 2 + 6, y, q, QCOLOR[q])
            d.text((x + cw * 6, y), line.strip()[5:], font=b, fill=QCOLOR[q])
        elif line.lstrip().startswith("→"):
            d.text((x + cw * 4, y), "→", font=b, fill=MAGENTA)
            d.text((x + cw * 6, y), line.strip()[2:], font=f, fill=FG)
        elif line.startswith("  ?"):
            badge(d, x + cw * 2 + 6, y, "?", YELLOW)
            d.text((x + cw * 6, y), line[8:], font=b, fill=YELLOW)
        elif line.startswith("  why"):
            d.text((x + cw * 2, y), "why", font=b, fill=ORANGE)
            d.text((x + cw * 8, y), line[8:], font=f, fill=FG)
        elif line.startswith("  note"):
            d.text((x + cw * 2, y), "note", font=b, fill=DIM)
            d.text((x + cw * 8, y), line[8:], font=f, fill=DIM)
        elif line.startswith(("offline", "online", "policy")):
            label, _, rest = line.partition("▸")
            badge(d, x + 6, y, label.strip(), YELLOW if label.startswith("o") else PURPLE)
            d.text((x + cw * 11, y), rest.strip(), font=f, fill=FG)
        elif line.startswith("          ") and lines[index - 1].startswith("policy"):
            d.text((x + cw * 11, y), line.strip(), font=f, fill=FG)
        elif line.startswith("      ") and lines[index - 1].lstrip().startswith("→"):
            d.text((x + cw * 6, y), line.strip(), font=f, fill=FG)
        elif line.startswith("        "):
            d.text((x + cw * 8, y), line.strip(), font=f,
                   fill=FG if "obliges" not in line else ORANGE)
        else:
            d.text((x, y), line, font=f, fill=FG)

    def frame(shown: int, typed: int | None = None):
        im, d = canvas(w, h)
        d.rectangle([0, 0, w, 24], fill=PANEL)
        for i, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse([12 + i * 20, 7, 24 + i * 20, 19], fill=c)
        title = "steergen — steering an agent with a data-temporal policy"
        d.text(((w - cw * len(title)) / 2, 4), title, font=f, fill=DIM)
        body = [cmd, ""] + lines[:shown]
        start = max(0, len(body) - rows)
        y = top
        for i, line in enumerate(body[start:], start):
            if i == 0:
                shown_cmd = cmd if typed is None else cmd[:typed]
                d.text((pad, y), shown_cmd, font=b, fill=GREEN)
                if typed is not None:
                    x = pad + cw * len(shown_cmd)
                    d.rectangle([x, y + 2, x + cw - 2, y + lh - 4], fill=FG)
            elif i >= 2:
                draw_line(d, y, line, i - 2)
            y += lh
        return im

    frames, durations = [frame(0, 0)], [500]

    def add(im, ms):
        frames.append(im)
        durations.append(ms)

    for k in range(2, len(cmd) + 1, 2):
        add(frame(0, k), 40)
    add(frame(0), 400)
    for n in range(1, len(lines) + 1):
        line = lines[n - 1]
        nxt = lines[n] if n < len(lines) else ""
        ms = 260
        if line.startswith("agent"):
            ms = 1600 if "REFUSE" in line else 520
        elif line.startswith("━━"):
            ms = 900
        elif line.startswith("  ?"):
            ms = 1500
        elif line.lstrip().startswith(("Q1", "Q2", "Q3")):
            ms = 1300
        elif line.startswith(("  why", "  note", "        ")):
            ms = 900
        elif line.lstrip().startswith("→") or line.startswith("      "):
            ms = 2400 if not nxt.lstrip().startswith("→") and not nxt.startswith("      ") \
                else 1100
        add(frame(n), ms)
    durations[-1] = 5000
    save(frames, durations, out)


# -- how it works ----------------------------------------------------------------------------

def how_gif(out: Path) -> None:
    w, h = 900, 500
    f, b, s = font(15), font(16, bold=True), font(13)

    offline = [("policy", "registers, events,\nLTLf formula", PURPLE),
               ("automaton", "LTLf → DFA\n(MONA)", BLUE),
               ("tables", "extendability +\nfeedback (QE)", ORANGE)]
    online = [("tool call", "proposed by\nthe agent", CYAN),
              ("check", "well-formed?\nstill completable?", YELLOW)]
    bw, bh = 170, 78
    ox = [60, 360, 660]
    oy, ny = 78, 270
    nx = [60, 360]

    def box(d, x, y, title, sub, color, lit):
        fill = color if lit else PANEL
        d.rounded_rectangle([x, y, x + bw, y + bh], 12, fill=fill,
                            outline=color, width=3)
        d.text((x + bw // 2, y + 20), title, font=b, fill=BG if lit else color, anchor="mm")
        d.multiline_text((x + bw // 2, y + 52), sub, font=s, fill=BG if lit else FG,
                         anchor="mm", align="center", spacing=2)

    def arrow(d, a, z, color, lit):
        d.line([a, z], fill=color if lit else DIM, width=4 if lit else 2)
        x, y = z
        dx, dy = (z[0] - a[0], z[1] - a[1])
        if abs(dx) > abs(dy):
            sgn = 1 if dx > 0 else -1
            pts = [(x, y), (x - 12 * sgn, y - 7), (x - 12 * sgn, y + 7)]
        else:
            sgn = 1 if dy > 0 else -1
            pts = [(x, y), (x - 7, y - 12 * sgn), (x + 7, y - 12 * sgn)]
        d.polygon(pts, fill=color if lit else DIM)

    def frame(step: int):
        im, d = canvas(w, h)
        d.text((30, 22), "OFFLINE", font=b, fill=YELLOW)
        d.text((125, 23), "once per policy, then cached  ·  37 s for the paper's example",
               font=f, fill=DIM)
        d.text((30, 214), "ONLINE", font=b, fill=CYAN)
        d.text((125, 215), "every tool call  ·  ~10 ms, no solver for the verdict",
               font=f, fill=DIM)
        d.line([(30, 196), (w - 30, 196)], fill=PANEL, width=2)
        for i, (t, sub, c) in enumerate(offline):
            box(d, ox[i], oy, t, sub, c, step >= i)
            if i:
                arrow(d, (ox[i - 1] + bw + 6, oy + bh // 2), (ox[i] - 6, oy + bh // 2), c,
                      step >= i)
        # tables feed the check
        arrow(d, (ox[2] + bw // 2, oy + bh + 6), (ox[2] + bw // 2, ny - 34), ORANGE,
              step >= 4)
        d.line([(ox[2] + bw // 2, ny - 34), (nx[1] + bw + 6, ny - 34)],
               fill=ORANGE if step >= 4 else DIM, width=4 if step >= 4 else 2)
        arrow(d, (nx[1] + bw + 30, ny - 34), (nx[1] + bw + 30, ny + 10), ORANGE, step >= 4)
        for i, (t, sub, c) in enumerate(online):
            box(d, nx[i], ny, t, sub, c, step >= 3 + i)
        arrow(d, (nx[0] + bw + 6, ny + bh // 2), (nx[1] - 6, ny + bh // 2), CYAN, step >= 4)
        # outcomes
        ax = 660
        d.rounded_rectangle([ax, ny - 6, ax + 200, ny + 30], 10,
                            fill=GREEN if step >= 5 else PANEL, outline=GREEN, width=2)
        d.text((ax + 100, ny + 12), "✓ allow: run it", font=b,
               fill=BG if step >= 5 else GREEN, anchor="mm")
        d.rounded_rectangle([ax, ny + 44, ax + 200, ny + 84], 10,
                            fill=RED if step >= 6 else PANEL, outline=RED, width=2)
        d.text((ax + 100, ny + 64), "✗ refuse + feedback", font=b,
               fill=BG if step >= 6 else RED, anchor="mm")
        arrow(d, (nx[1] + bw + 6, ny + 20), (ax - 6, ny + 12), GREEN, step >= 5)
        arrow(d, (nx[1] + bw + 6, ny + 58), (ax - 6, ny + 64), RED, step >= 6)
        # the three questions, back to the agent
        if step >= 7:
            qs = [("Q1", "other arguments that work now?", GREEN),
                  ("Q2", "can this call ever happen?", RED),
                  ("Q3", "shortest way to make it work?", CYAN)]
            for i, (q, text, c) in enumerate(qs[:step - 6]):
                y = ny + 100 + i * 24
                d.rounded_rectangle([ax - 330, y, ax - 298, y + 20], 5, fill=c)
                d.text((ax - 314, y + 10), q, font=s, fill=BG, anchor="mm")
                d.text((ax - 290, y + 2), text, font=s, fill=c)
        if step >= 9:
            d.line([(ax + 100, ny + 90), (ax + 100, h - 22), (nx[0] + bw // 2, h - 22)],
                   fill=MAGENTA, width=3)
            arrow(d, (nx[0] + bw // 2, h - 22), (nx[0] + bw // 2, ny + bh + 6), MAGENTA, True)
            d.text((nx[0] + bw // 2 + 14, h - 46), "the agent revises its call", font=s,
                   fill=MAGENTA)
        return im

    steps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    durations = [700, 700, 1100, 800, 900, 1000, 1000, 900, 900, 900, 3500]
    frames = [frame(st) for st in steps]
    save(frames, durations, out)


if __name__ == "__main__":
    demo_gif(ROOT / "docs" / "demo.gif")
    how_gif(ROOT / "docs" / "how_it_works.gif")
