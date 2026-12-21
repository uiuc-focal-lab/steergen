"""Render the README's pictures: docs/demo.gif (a real run of examples/quickstart/demo.py)
and docs/how_it_works.png (the pipeline, a still diagram).

    PYTHONPATH=. python docs/make_gifs.py

Needs Pillow and a monospace font (Menlo on macOS, else DejaVu Sans Mono).

Frames are drawn at `SCALE` times their layout size, so text stays sharp on high-density
screens when the README shows them at layout size, and every frame is mapped, without
dithering, onto one 256-colour palette taken from a sample of the frames.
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
WHITE = (255, 255, 255)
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


def canvas(w: float, h: float, bg=BG):
    image = Image.new("RGB", (round(w * SCALE), round(h * SCALE)), bg)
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


def save(frames, durations, out: Path, *, per_frame: bool = False) -> None:
    """Write a GIF. Each frame is mapped without dithering onto 256 colours: its own (exact
    for a diagram with few colours), or one shared palette from a strip of sampled frames, so
    colours seen only in some frames keep their shade and nothing shimmers between frames."""
    if per_frame:
        pal = [f.quantize(256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
               for f in frames]
    else:
        sample = frames[:: max(1, len(frames) // 12)] + [frames[-1]]
        strip = Image.new("RGB", (frames[0].width, frames[0].height * len(sample)))
        for i, frame in enumerate(sample):
            strip.paste(frame, (0, i * frames[0].height))
        palette = strip.quantize(256, method=Image.Quantize.MEDIANCUT)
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
        elif line.startswith("  !"):
            badge(d, x + cw * 2 + 4, y, "!", ORANGE)
            d.text((x + cw * 5, y), line[4:], font=b, fill=ORANGE)
        elif line.startswith("  ?"):
            d.rounded_rectangle([x + cw * 2, y - 2, w - pad, y + lh], 7, fill=YELLOW)
            d.text((x + cw * 3, y), "? " + line[4:].strip(), font=b, fill=BG)
            chip = "feedback steering: ON"
            cx = w - pad - cw * (len(chip) + 3)
            d.rounded_rectangle([cx, y, w - pad - cw, y + lh - 2], 6, fill=BG)
            d.text((cx + cw, y), chip, font=b, fill=GREEN)
        elif line.startswith("✓ task completed"):
            d.rounded_rectangle([pad - 4, y - 2, w - pad + 4, y + lh], 7, fill=GREEN)
            d.text((x + 4, y), line, font=b, fill=BG)
        elif line.startswith(("offline", "online", "policy")):
            label, _, rest = line.partition("▸")
            badge(d, x + 6, y, label.strip(),
                  {"offline": YELLOW, "online": CYAN}.get(label.strip(), PURPLE))
            d.text((x + cw * 11, y), rest.strip(), font=f, fill=FG)
        elif line.startswith("          ") and lines[index - 1].startswith("policy"):
            d.text((x + cw * 11, y), line.strip(), font=f, fill=FG)
        elif line.startswith(" "):           # a continuation, at its own indentation
            indent = len(line) - len(line.lstrip())
            text = line.strip()
            if text.startswith("note:"):
                d.text((x + cw * indent, y), "note:", font=b, fill=DIM)
                d.text((x + cw * (indent + 6), y), text[6:], font=f, fill=DIM)
            else:
                d.text((x + cw * indent, y), text, font=f, fill=FG)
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

    # The first frame is the finished run: what a reader whose GitHub pauses animations
    # (reduced motion) sees before pressing play; with autoplay it is a short preview.
    frames, durations = [frame(len(lines)), frame(0, 0)], [1500, 300]

    def add(im, ms):
        frames.append(im)
        durations.append(ms)

    for k in range(2, len(cmd) + 1, 2):
        add(frame(0, k), 25)
    add(frame(0), 250)
    for n in range(1, len(lines) + 1):
        line = lines[n - 1]
        nxt = lines[n] if n < len(lines) else ""
        ms = 150
        prev = lines[n - 2] if n >= 2 else ""
        if line.startswith("          ") and prev.startswith("policy"):
            ms = 400                           # the policy's second line: no long stop
        elif line.startswith("agent"):
            ms = 900 if "REFUSE" in line else 280
        elif line.startswith("━━"):
            ms = 500
        elif line.startswith("  !"):
            ms = 450
        elif line.startswith("  ?"):
            ms = 950
        elif line.lstrip().startswith(("Q1", "Q2", "Q3")):
            ms = 700
        elif line.lstrip().startswith("→") or line.startswith("      "):
            ms = 1500 if not nxt.lstrip().startswith("→") and not nxt.startswith("      ") \
                else 650
        elif line.startswith("    "):
            ms = 750 if "note:" in line else 450
        elif line.startswith("✓ task completed"):
            ms = 2500
        add(frame(n), ms)
    durations[-1] = 4000
    save(frames, durations, out)


# -- how it works ----------------------------------------------------------------------------

def how_png(out: Path) -> None:
    """The pipeline as a still diagram, on a grey background."""
    gray, line_gray, box_dark = (62, 67, 80), (100, 107, 124), (40, 43, 54)
    w, h = 900, 580
    bw, bh = 170, 78
    ox, oy = [60, 360, 660], 70
    nx, ny = [60, 360], 300
    ax, aw = 640, 220
    bus = 255
    qx, qy, qw, qh = 280, ny + bh + 26, 345, 126
    tb, ts, s13 = font(16, bold=True), font(13), font(14)

    im, d = canvas(w, h, bg=gray)

    def path(pts, color, width=3):
        d.line(pts, fill=color, width=width, joint="curve")
        for x, y in pts[1:-1]:
            d.ellipse([x - width / 2, y - width / 2, x + width / 2, y + width / 2], fill=color)
        (x0, y0), (x, y) = pts[-2], pts[-1]
        if abs(x - x0) > abs(y - y0):
            g = 1 if x > x0 else -1
            head = [(x, y), (x - 13 * g, y - 7), (x - 13 * g, y + 7)]
        else:
            g = 1 if y > y0 else -1
            head = [(x, y), (x - 7, y - 13 * g), (x + 7, y - 13 * g)]
        d.polygon(head, fill=color)

    def box(x, y, title, sub, color):
        light = color in (YELLOW, CYAN, GREEN)
        fill = color if light else tuple(int(c * 0.78) for c in color)
        ink = BG if light else WHITE
        d.rounded_rectangle([x + 3, y + 4, x + bw + 3, y + bh + 4], 12, fill=(46, 50, 61))
        d.rounded_rectangle([x, y, x + bw, y + bh], 12, fill=fill, outline=color, width=2)
        d.text((x + bw / 2, y + 20), title, font=tb, fill=ink, anchor="mm")
        d.multiline_text((x + bw / 2, y + 52), sub, font=ts, fill=ink, anchor="mm",
                         align="center", spacing=2)

    def pill(y, text, color):
        light = color == GREEN
        d.rounded_rectangle([ax, y, ax + aw, y + 34], 10,
                            fill=color if light else tuple(int(c * 0.85) for c in color),
                            outline=color, width=2)
        d.text((ax + aw / 2, y + 17), text, font=tb, fill=BG if light else WHITE, anchor="mm")

    # headings
    d.text((30, 22), "OFFLINE COMPILATION", font=tb, fill=YELLOW)
    d.text((250, 23), "once per policy, cached  ·  37 s for the paper's example",
           font=font(15), fill=WHITE)
    d.line([(30, 190), (w - 30, 190)], fill=line_gray, width=2)
    d.text((30, 206), "ONLINE STEERING", font=tb, fill=CYAN)
    d.text((250, 207), "every tool call  ·  ~10 ms, no solver for the verdict",
           font=font(15), fill=WHITE)

    # arrows first, so boxes sit on top of their ends
    tx, cx = ox[2] + bw / 2, nx[1] + bw / 2
    path([(ox[0] + bw + 8, oy + bh / 2), (ox[1] - 8, oy + bh / 2)], BLUE)
    path([(ox[1] + bw + 8, oy + bh / 2), (ox[2] - 8, oy + bh / 2)], ORANGE)
    path([(tx, oy + bh + 8), (tx, bus), (cx, bus), (cx, ny - 8)], ORANGE)
    d.text(((tx + cx) / 2, bus - 12), "looked up, not re-solved", font=ts, fill=ORANGE,
           anchor="mm")
    path([(nx[0] + bw + 8, ny + bh / 2), (nx[1] - 8, ny + bh / 2)], CYAN)
    path([(nx[1] + bw + 8, ny + 19), (ax - 8, ny + 19)], GREEN)
    path([(nx[1] + bw + 8, ny + bh - 19), (ax - 8, ny + bh - 19)], RED)
    path([(ax + aw / 2, ny + bh + 2), (ax + aw / 2, qy + qh / 2), (qx + qw + 8, qy + qh / 2)],
         RED)
    path([(qx - 8, qy + qh / 2), (nx[0] + bw / 2, qy + qh / 2), (nx[0] + bw / 2, ny + bh + 8)],
         MAGENTA)
    d.multiline_text((nx[0] + bw / 2 - 12, qy + 6), "the model\nrevises\nits call",
                     font=font(14, bold=True), fill=MAGENTA, anchor="ra", align="right",
                     spacing=3)

    for i, (title, sub, color) in enumerate([
            ("policy", "registers, events,\nLTLf formula", PURPLE),
            ("automaton", "LTLf → DFA\n(MONA)", BLUE),
            ("lookup tables", "extendability +\nfeedback (QE)", ORANGE)]):
        box(ox[i], oy, title, sub, color)
    box(nx[0], ny, "tool call", "proposed by\nthe model", CYAN)
    box(nx[1], ny, "check", "well-formed?\nstill completable?", YELLOW)
    pill(ny + 2, "✓ allow: run it", GREEN)
    pill(ny + bh - 36, "✗ refuse + feedback", RED)

    # the feedback, boxed: a dark card, red frame, white text
    d.rounded_rectangle([qx + 3, qy + 4, qx + qw + 3, qy + qh + 4], 12, fill=(46, 50, 61))
    d.rounded_rectangle([qx, qy, qx + qw, qy + qh], 12, fill=box_dark, outline=RED, width=3)
    d.text((qx + 16, qy + 14), "the feedback answers", font=tb, fill=WHITE)
    for n, (q, text, c) in enumerate([("Q1", "other arguments that work now?", GREEN),
                                      ("Q2", "can this call ever happen?", RED),
                                      ("Q3", "shortest way to make it work?", CYAN)]):
        y = qy + 46 + n * 26
        d.rounded_rectangle([qx + 16, y, qx + 50, y + 21], 5, fill=c)
        d.text((qx + 33, y + 11), q, font=s13, fill=BG, anchor="mm")
        d.text((qx + 60, y + 2), text, font=s13, fill=WHITE)

    im.save(out, optimize=True)
    print(f"wrote {out.relative_to(ROOT)}: {im.size[0]}x{im.size[1]}, "
          f"{out.stat().st_size // 1024} KB")


if __name__ == "__main__":
    demo_gif(ROOT / "docs" / "demo.gif")
    how_png(ROOT / "docs" / "how_it_works.png")
