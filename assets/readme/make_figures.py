#!/usr/bin/env python3
"""Regenerate the README figures (SVG) from the measured benchmark and the demo output.

    python assets/readme/make_figures.py

Writes speed.svg, transform.svg and denoise.svg next to this file. Each SVG carries
its own light and dark colours (prefers-color-scheme) and a short CSS animation that
is switched off under prefers-reduced-motion. The static state is the final state,
so renderers without CSS animation show the complete figure.
"""
from __future__ import annotations

import base64
import io
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "benchmarks/measured/i7-14700F_rtx5060ti.json"
DEMO_FRAME = ROOT / "assets/demo/frame-0024.png"
OCTAVE_192_SECONDS = 741.0   # original MATLAB code under GNU Octave, measured earlier (README)

FONT = "-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"

# Reference categorical palette, first three slots (validated all-pairs, light and dark).
STYLE = f"""
  .card {{ fill: #ffffff; stroke: #e4e4e4; }}
  .t1 {{ fill: #191919; }} .t2 {{ fill: #666666; }} .grid {{ stroke: #e4e4e4; }}
  .s1 {{ fill: #257de0; }} .s2 {{ fill: #f47230; }} .s3 {{ fill: #00b894; }} .s0 {{ fill: #a3a3a3; }}
  .box {{ fill: #f6f8fa; stroke: #d0d7de; }}
  .k1 {{ stroke: #257de0; }} .k2 {{ stroke: #f47230; }} .k3 {{ stroke: #00b894; }} .k0 {{ stroke: #a3a3a3; }}
  .accent {{ fill: #1b64be; }}
  text {{ font-family: {FONT}; }}
  .mono {{ font-family: {MONO}; }}
  @media (prefers-color-scheme: dark) {{
    .card {{ fill: #0d1117; stroke: #30363d; }}
    .t1 {{ fill: #efefef; }} .t2 {{ fill: #9c9c9c; }} .grid {{ stroke: #30363d; }}
    .s1 {{ fill: #338ced; }} .s2 {{ fill: #e76624; }} .s3 {{ fill: #00a888; }} .s0 {{ fill: #6e6e6e; }}
    .box {{ fill: #161b22; stroke: #30363d; }}
    .k1 {{ stroke: #338ced; }} .k2 {{ stroke: #e76624; }} .k3 {{ stroke: #00a888; }} .k0 {{ stroke: #6e6e6e; }}
    .accent {{ fill: #6aabf1; }}
  }}
"""


def svg(width: int, height: int, title: str, body: str, extra_style: str = "") -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" aria-label="{title}">\n'
            f"<title>{title}</title>\n<style>{STYLE}{extra_style}</style>\n"
            f'<rect class="card" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="12"/>\n'
            f"{body}</svg>\n")


def bar(x: float, y: float, w: float, h: float, cls: str, extra: str = "") -> str:
    """Horizontal bar anchored on the left, 4px rounded data end."""
    r = min(4.0, w / 2, h / 2)
    path = (f"M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
            f"V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z")
    return f'<path class="{cls}" d="{path}" {extra}/>'


def speed() -> str:
    results = json.loads(BENCH.read_text())["results"]
    t = {(r["backend"], r["dtype"]): r["denoise_seconds"] for r in results if r["shape"][0] == 192}
    rows = [("Original MATLAB code*", OCTAVE_192_SECONDS, "s0"),
            ("shearlet3d · CPU · float64", t[("cpu", "float64")], "s1"),
            ("shearlet3d · CPU · float32", t[("cpu", "float32")], "s1"),
            ("shearlet3d · GPU · float32", t[("cuda:0", "float32")], "s1")]
    gpu = t[("cuda:0", "float32")]
    cpu = t[("cpu", "float64")]

    W, H = 880, 270
    x0, x1 = 500, 800                       # plot area
    lo, hi = -1, 3                          # 0.1 s .. 1000 s, log scale
    sx = lambda v: x0 + (math.log10(v) - lo) / (hi - lo) * (x1 - x0)
    top, step, bh = 78, 38, 18

    out = []
    # Hero number.
    out.append(f'<text x="32" y="56" class="t2" font-size="15">Denoise a 192×192×192 video in</text>')
    out.append(f'<text x="30" y="122" class="accent" font-size="64" font-weight="700">{gpu:.2f} s</text>')
    out.append(f'<text x="32" y="150" class="t1" font-size="16" font-weight="600">on one consumer GPU</text>')
    out.append(f'<text x="32" y="174" class="t2" font-size="14">{cpu:.1f} s on a desktop CPU</text>')
    out.append(f'<text x="32" y="222" class="t2" font-size="11.5">i7-14700F · RTX 5060 Ti · median of 3 warm runs</text>')
    out.append(f'<text x="32" y="242" class="t2" font-size="11.5">* GNU Octave, measured earlier on an older laptop CPU</text>')
    # Grid and axis.
    for v, label in [(0.1, "0.1 s"), (1, "1 s"), (10, "10 s"), (100, "100 s"), (1000, "1000 s")]:
        x = sx(v)
        out.append(f'<line class="grid" x1="{x:.1f}" y1="{top - 12}" x2="{x:.1f}" y2="{top + step * 4 - 8}" stroke-width="1"/>')
        out.append(f'<text x="{x:.1f}" y="{top + step * 4 + 10}" class="t2" font-size="12" text-anchor="middle">{label}</text>')
    out.append(f'<text x="{x1}" y="{top + step * 4 + 30}" class="t2" font-size="11.5" text-anchor="end">time, log scale</text>')
    # Bars.
    for i, (name, value, cls) in enumerate(rows):
        y = top + i * step
        w = sx(value) - x0
        out.append(f'<text x="{x0 - 12}" y="{y + 13.5}" class="t1" font-size="14" text-anchor="end">{name}</text>')
        out.append(bar(x0, y, w, bh, f"{cls} grow", f'style="animation-delay:{0.15 * i:.2f}s"'))
        label = f"{value:,.0f} s" if value >= 100 else f"{value:.2f} s" if value < 1 else f"{value:.1f} s"
        weight = ' font-weight="700"' if i == 3 else ""
        out.append(f'<text x="{x0 + w + 8:.1f}" y="{y + 14}" class="t1 fade" font-size="14"{weight} '
                   f'style="animation-delay:{0.15 * i + 0.6:.2f}s">{label}</text>')
    anim = """
  .grow { transform-box: fill-box; transform-origin: left center; animation: grow 0.9s cubic-bezier(.2,.7,.2,1) both; }
  .fade { animation: fade 0.4s ease-out both; }
  @keyframes grow { from { transform: scaleX(0); } to { transform: scaleX(1); } }
  @keyframes fade { from { opacity: 0; } to { opacity: 1; } }
  @media (prefers-reduced-motion: reduce) { .grow, .fade { animation: none; } }
"""
    title = (f"Denoising a 192-cubed video: shearlet3d GPU {gpu:.2f} s, CPU {cpu:.1f} s; "
             f"original MATLAB code {OCTAVE_192_SECONDS:.0f} s on an older laptop")
    return svg(W, H, title, "\n".join(out) + "\n", anim)


def glyphs(cx: float, cy: float, n: int, cls: str, length: float = 15) -> str:
    """A fan of n short strokes at different orientations: a picture of 'directions'."""
    parts = []
    for i in range(n):
        a = math.pi * i / n
        dx, dy = math.cos(a) * length / 2, math.sin(a) * length / 2
        parts.append(f'<line class="{cls}" x1="{cx - dx:.1f}" y1="{cy - dy:.1f}" x2="{cx + dx:.1f}" y2="{cy + dy:.1f}" '
                     f'stroke-width="2.5" stroke-linecap="round"/>')
    return "\n".join(parts)


def transform() -> str:
    W, H = 880, 330
    out = []
    flow = 'class="flow {k}" fill="none" stroke-width="2.5" stroke-linecap="round"'
    # Input volume: a small isometric cube.
    cx, cy = 82, 165
    out.append(f'<g class="t2"><path d="M{cx-28},{cy-14} l28,-14 l28,14 l-28,14 z" class="s1" opacity="0.35"/>'
               f'<path d="M{cx-28},{cy-14} v40 l28,14 v-40 z" class="s1" opacity="0.55"/>'
               f'<path d="M{cx},{cy} v40 l28,-14 v-40 z" class="s1" opacity="0.8"/></g>')
    out.append(f'<text x="{cx}" y="{cy + 78}" class="t1" font-size="14" font-weight="600" text-anchor="middle">volume</text>')
    out.append(f'<text x="{cx}" y="{cy + 96}" class="t2" font-size="12" text-anchor="middle">row × col × frame</text>')
    # Pyramid box.
    px, py, pw, ph = 160, 125, 140, 80
    out.append(f'<path {flow.format(k="k0")} d="M{cx + 36},{cy + 6} H{px - 6}"/>')
    out.append(f'<rect class="box" x="{px}" y="{py}" width="{pw}" height="{ph}" rx="10" stroke-width="1.5"/>')
    out.append(f'<text x="{px + pw / 2}" y="{py + 36}" class="t1" font-size="15" font-weight="600" text-anchor="middle">multiscale</text>')
    out.append(f'<text x="{px + pw / 2}" y="{py + 56}" class="t1" font-size="15" font-weight="600" text-anchor="middle">pyramid</text>')
    # Levels.
    levels = [("fine detail", "full size", "3 cones × 8×8", 192, "1", 8),
              ("middle detail", "2/3 size", "3 cones × 6×6", 108, "2", 6),
              ("coarse detail", "1/3 size", "3 cones × 4×4", 48, "3", 4),
              ("low-pass", "1/6 size", "kept as is", 1, "0", 0)]
    lx, ly0, lstep = 360, 52, 70
    for i, (name, size, cones, bands, c, n) in enumerate(levels):
        y = ly0 + i * lstep
        out.append(f'<path {flow.format(k="k" + c)} style="animation-delay:{0.2 * i:.1f}s" '
                   f'd="M{px + pw + 4},{py + ph / 2} C{px + pw + 40},{py + ph / 2} {lx - 50},{y} {lx - 8},{y}"/>')
        out.append(f'<circle class="s{c}" cx="{lx}" cy="{y}" r="5"/>')
        out.append(f'<text x="{lx + 14}" y="{y - 3}" class="t1" font-size="15" font-weight="600">{name}</text>')
        out.append(f'<text x="{lx + 14}" y="{y + 15}" class="t2" font-size="12">{size}</text>')
        if n:
            out.append(f'<g class="spin" style="animation-delay:{0.3 * i:.1f}s">{glyphs(lx + 175, y + 2, n, "k" + c)}</g>')
            out.append(f'<text x="{lx + 205}" y="{y + 7}" class="t2" font-size="13">{cones}</text>')
            out.append(f'<text x="{W - 130}" y="{y + 8}" class="t1 mono" font-size="20" font-weight="700" text-anchor="end">{bands}</text>')
            out.append(f'<text x="{W - 124}" y="{y + 8}" class="t2" font-size="13">directions</text>')
        else:
            out.append(f'<text x="{lx + 205}" y="{y + 7}" class="t2" font-size="13">{cones}</text>')
            out.append(f'<text x="{W - 130}" y="{y + 8}" class="t1 mono" font-size="20" font-weight="700" text-anchor="end">1</text>')
            out.append(f'<text x="{W - 124}" y="{y + 8}" class="t2" font-size="13">band</text>')
    out.append(f'<line class="grid" x1="{W - 200}" y1="{ly0 + 3.5 * lstep - 18}" x2="{W - 32}" y2="{ly0 + 3.5 * lstep - 18}" stroke-width="1"/>')
    out.append(f'<text x="{W - 130}" y="{H - 28}" class="accent mono" font-size="24" font-weight="700" text-anchor="end">348</text>')
    out.append(f'<text x="{W - 124}" y="{H - 28}" class="t1" font-size="13" font-weight="600">oriented bands</text>')
    out.append(f'<text x="{lx}" y="{H - 28}" class="t2" font-size="12">each direction = one 24×24×24 filter</text>')
    anim = """
  .flow { stroke-dasharray: 6 6; animation: flow 1.2s linear infinite; }
  @keyframes flow { to { stroke-dashoffset: -24; } }
  .spin { transform-box: fill-box; transform-origin: center; animation: spin 14s linear infinite; }
  @keyframes spin { to { transform: rotate(180deg); } }
  @media (prefers-reduced-motion: reduce) { .flow, .spin { animation: none; } }
"""
    return svg(W, H, "The 3-D shearlet transform: a multiscale pyramid, then 192 + 108 + 48 directional bands and one low-pass band",
               "\n".join(out) + "\n", anim)


def demo_panels() -> tuple[str, str]:
    from PIL import Image
    frame = Image.open(DEMO_FRAME).convert("RGB")
    uris = []
    for x in (192, 352):                     # noisy, denoised panels (96×96 at y=43)
        buf = io.BytesIO()
        frame.crop((x, 43, x + 96, 139)).save(buf, "PNG", optimize=True)
        uris.append("data:image/png;base64," + base64.b64encode(buf.getvalue()).decode())
    return uris[0], uris[1]


def denoise() -> str:
    noisy, clean = demo_panels()
    metrics = json.loads((ROOT / "assets/demo/metrics.json").read_text())
    psnr_in = metrics["noisy"]["volume"]["psnr"]          # whole-volume PSNR, not frame 24
    psnr_out = metrics["denoised"]["volume"]["psnr"]
    W, H = 880, 250
    out = []
    img = 100
    out.append(f'<image x="28" y="52" width="{img}" height="{img}" href="{noisy}" style="image-rendering:pixelated"/>')
    out.append(f'<text x="{28 + img / 2}" y="40" class="t1" font-size="14" font-weight="600" text-anchor="middle">noisy</text>')
    out.append(f'<text x="{28 + img / 2}" y="176" class="t2" font-size="13" text-anchor="middle">PSNR {psnr_in:.1f} dB</text>')
    rx = W - 28 - img
    out.append(f'<image x="{rx}" y="52" width="{img}" height="{img}" href="{clean}" style="image-rendering:pixelated"/>')
    out.append(f'<text x="{rx + img / 2}" y="40" class="t1" font-size="14" font-weight="600" text-anchor="middle">denoised</text>')
    out.append(f'<text x="{rx + img / 2}" y="176" class="accent" font-size="15" font-weight="700" text-anchor="middle">PSNR {psnr_out:.1f} dB</text>')
    # Pipeline boxes.
    steps = [("pyramid", "", "k0"), ("convolve", "band ∗ filter", "k1"), ("threshold", "|c| > k·σ·gain", "k2"),
             ("sum", "per level", "k3"), ("inverse", "pyramid", "k0")]
    bx0, bw, gap, by, bhh = 158, 100, 16, 70, 64
    for i, (name, sub, k) in enumerate(steps):
        x = bx0 + i * (bw + gap)
        out.append(f'<rect class="box {k}" x="{x}" y="{by}" width="{bw}" height="{bhh}" rx="10" stroke-width="2"/>')
        out.append(f'<text x="{x + bw / 2}" y="{by + (28 if sub else 37)}" class="t1" font-size="14" font-weight="600" text-anchor="middle">{name}</text>')
        if sub:
            out.append(f'<text x="{x + bw / 2}" y="{by + 46}" class="t2" font-size="10.5" text-anchor="middle">{sub}</text>')
    # Connectors with a travelling pulse.
    ys = by + bhh / 2
    xs = [28 + img + 4] + [bx0 + i * (bw + gap) for i in range(len(steps))] + [rx - 4]
    for i in range(len(xs) - 1):
        start = xs[i] if i == 0 else xs[i] + bw
        end = xs[i + 1] - 9
        out.append(f'<line class="k0 flow" x1="{start:.1f}" y1="{ys}" x2="{end:.1f}" y2="{ys}" stroke-width="2"/>')
        out.append(f'<path class="s0" d="M{end:.1f},{ys - 5} l7,5 l-7,5 z"/>')
    # Loop over directions.
    lx0, lx1 = bx0 + (bw + gap) + 10, bx0 + 3 * (bw + gap) + bw - 10
    out.append(f'<path class="k1 flow" fill="none" stroke-width="2" d="M{lx1},{by + bhh + 6} C{lx1},{by + bhh + 40} {lx0},{by + bhh + 40} {lx0},{by + bhh + 6}"/>')
    out.append(f'<text x="{(lx0 + lx1) / 2}" y="{by + bhh + 52}" class="t2" font-size="12.5" text-anchor="middle">'
               f'repeat for all 348 directions · only one band in memory at a time</text>')
    out.append(f'<text x="{W / 2}" y="{H - 18}" class="t2" font-size="12" text-anchor="middle">'
               f'gain = filter response to unit white noise, measured once and cached · k = 3.3 on the finest level, 3 elsewhere</text>')
    anim = """
  .flow { stroke-dasharray: 5 5; animation: flow 1s linear infinite; }
  @keyframes flow { to { stroke-dashoffset: -20; } }
  @media (prefers-reduced-motion: reduce) { .flow { animation: none; } }
"""
    return svg(W, H, f"Denoising pipeline: noisy (PSNR {psnr_in:.1f} dB) to denoised (PSNR {psnr_out:.1f} dB)",
               "\n".join(out) + "\n", anim)


def demo_gif(path: Path, frame_ms: int = 100, scale: int = 1) -> None:
    """The demo animation, cropped to the clean / noisy / denoised row, slowed down for reading."""
    from PIL import Image, ImageSequence
    source = Image.open(ROOT / "assets/demo/comparison.gif")
    frames = [f.convert("RGB").crop((0, 24, 480, 140)).resize((480 * scale, 116 * scale), Image.NEAREST)
              for f in ImageSequence.Iterator(source)]
    frames = [f.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=frame_ms, loop=0, optimize=True)


def swan() -> str:
    """Real footage: one frame of the black swan clip, clean / noisy / denoised (CPU float64, seed 0)."""
    import numpy as np
    import shearlet3d as sh
    from PIL import Image
    clean = np.load(ROOT / "assets/clips/black-swan.npz")["X"].astype(np.float64)
    noisy = clean + 30.0 * np.random.default_rng(0).standard_normal(clean.shape)
    denoised = sh.denoise(noisy, sigma=30.0)
    psnr_in, psnr_out = sh.psnr(clean, noisy, data_range=255), sh.psnr(clean, denoised, data_range=255)
    frame = 23

    def uri(volume) -> str:
        buf = io.BytesIO()
        Image.fromarray(np.clip(volume[:, :, frame], 0, 255).round().astype(np.uint8)).save(buf, "PNG", optimize=True)
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    W, H, w, h, gap, x0, y0 = 880, 262, 264, 148.5, 16, 28, 44
    out = []
    panels = [("clean", None, clean, "t2"), ("noisy", psnr_in, noisy, "t2"), ("denoised", psnr_out, denoised, "accent")]
    for i, (name, psnr, volume, cls) in enumerate(panels):
        x = x0 + i * (w + gap)
        out.append(f'<text x="{x}" y="{y0 - 12}" class="t1" font-size="14" font-weight="600">{name}</text>')
        if psnr is not None:
            weight = ' font-weight="700"' if cls == "accent" else ""
            out.append(f'<text x="{x + w}" y="{y0 - 12}" class="{cls}" font-size="14"{weight} text-anchor="end">PSNR {psnr:.1f} dB</text>')
        out.append(f'<image x="{x}" y="{y0}" width="{w}" height="{h}" href="{uri(volume)}"/>')
    out.append(f'<text x="{x0}" y="{H - 44}" class="t2" font-size="12">Real footage: 144×256×48 greyscale frames, noise σ = 30 added, frame {frame + 1} shown. '
               f'The fence wires and feather edges survive.</text>')
    out.append(f'<text x="{x0}" y="{H - 24}" class="t2" font-size="11.5">Video: “Black swan (Cygnus atratus)” by The Nature Box, '
               f'Wikimedia Commons, CC BY-SA 4.0 (cropped, scaled, greyscale)</text>')
    return svg(W, H, f"Real footage of a black swan behind a wire fence: noisy {psnr_in:.1f} dB, denoised {psnr_out:.1f} dB",
               "\n".join(out) + "\n")


if __name__ == "__main__":
    for name, make in [("speed", speed), ("transform", transform), ("denoise", denoise), ("swan", swan)]:
        (HERE / f"{name}.svg").write_text(make())
        print(f"wrote {HERE / name}.svg")
    demo_gif(HERE / "demo.gif")
    print(f"wrote {HERE / 'demo.gif'}")
