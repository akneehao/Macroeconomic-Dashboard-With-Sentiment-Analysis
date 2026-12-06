"""Banknote textures drawn as SVG: lathe-work waves and guilloche rosettes, like a dollar bill.

Everything is generated from a few sine waves at import time and returned as CSS
data URIs, so there are no image files to ship. Coordinates are stored at half-pixel
precision with relative steps to keep the URIs small.
"""
import math
from functools import lru_cache
from urllib.parse import quote


def _path(points, close=False):
    """Compact SVG path: first point absolute, the rest as relative integer steps."""
    x0, y0 = (round(v) for v in points[0])
    steps, px, py = [], x0, y0
    for x, y in points[1:]:
        ix, iy = round(x), round(y)
        steps.append(f"{ix - px} {iy - py}")
        px, py = ix, iy
    return f"M{x0} {y0}l" + " ".join(steps) + ("z" if close else "")


def _svg(width, height, body, color, opacity, stroke):
    # Drawn at 2x in the viewBox (half-pixel precision with integer coordinates).
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width * 2} {height * 2}"><g fill="none" stroke="{color}" stroke-opacity="{opacity}" '
            f'stroke-width="{stroke * 2}">{body}</g></svg>')


def _uri(svg):
    return 'url("data:image/svg+xml,' + quote(svg, safe=" =:/,.-") + '")'


@lru_cache(maxsize=8)
def lathe_waves(color, opacity, width=240, height=44, waves=7, period=120, amplitude=19, stroke=0.55):
    """Interlaced sine waves (the fine 'lathe work' on currency paper); tiles seamlessly."""
    paths = []
    for k in range(waves):
        phase = 2 * math.pi * k / waves
        pts = [(2 * x, 2 * (height / 2 + amplitude * math.sin(2 * math.pi * x / period + phase)))
               for x in range(0, width + 1, 3)]
        paths.append(f'<path d="{_path(pts)}"/>')
    return _uri(_svg(width, height, "".join(paths), color, opacity, stroke))


@lru_cache(maxsize=8)
def rosette(color, opacity, size=600, stroke=0.6):
    """A guilloche rosette: rings of phase-shifted sinusoidal loops that weave into each other."""
    c = size          # centre in viewBox units (the viewBox is 2 * size)
    rings = [         # (radius, amplitude, lobes, strands), as fractions of the size
        (0.86, 0.09, 13, 9),
        (0.62, 0.08, 19, 8),
        (0.40, 0.07, 11, 7),
        (0.20, 0.05, 7, 6),
    ]
    paths = []
    for radius, amp, lobes, strands in rings:
        for k in range(strands):
            phase = 2 * math.pi * k / strands
            pts = []
            for i in range(0, 360, 2):
                th = math.radians(i)
                r = size * (radius + amp * math.sin(lobes * th + phase))
                pts.append((c + r * math.cos(th), c + r * math.sin(th)))
            paths.append(f'<path d="{_path(pts, close=True)}"/>')
    return _uri(_svg(size, size, "".join(paths), color, opacity, stroke))
