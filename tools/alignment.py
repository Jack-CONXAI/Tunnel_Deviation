"""Horizontal alignment of the 100 m tunnel: straights and gentle circular curves.

Chainage ch (m) runs along the centreline from the west portal at (0, 0), heading +y.
Heading alpha is measured from +y, positive turning left. A point at local (x_local, ch, z)
(x_local = offset to the right of the centreline) maps to
    world = C(ch) + x_local * right(ch),   z unchanged (no superelevation).
The same definition is implemented in js/tunnel.js.
"""
from __future__ import annotations

import numpy as np

# (type, length, radius) ; radius > 0 = left-hand curve, < 0 = right-hand curve
SEGMENTS = [
    ("straight", 30.0, None),
    ("arc", 25.0, 250.0),
    ("straight", 15.0, None),
    ("arc", 30.0, -300.0),
]


def segment_table():
    out, ch, x, y, a = [], 0.0, 0.0, 0.0, 0.0
    for kind, length, radius in SEGMENTS:
        k = 0.0 if kind == "straight" else 1.0 / radius
        out.append(dict(type=kind, ch0=ch, length=length, x0=x, y0=y, a0=a, k=k, radius=radius))
        x, y, a = _advance(x, y, a, k, length)
        ch += length
    return out


def _advance(x0, y0, a0, k, d):
    d = np.asarray(d, dtype=float)
    if k == 0:
        return x0 - np.sin(a0) * d, y0 + np.cos(a0) * d, a0 + 0 * d
    a = a0 + k * d
    return x0 + (np.cos(a) - np.cos(a0)) / k, y0 + (np.sin(a) - np.sin(a0)) / k, a


def centreline(ch):
    """Returns cx, cy, heading for chainage array ch."""
    ch = np.asarray(ch, dtype=float)
    cx = np.empty_like(ch); cy = np.empty_like(ch); ca = np.empty_like(ch)
    segs = segment_table()
    idx = np.clip(np.searchsorted([s["ch0"] for s in segs], ch, side="right") - 1, 0, len(segs) - 1)
    for i, s in enumerate(segs):
        m = idx == i
        cx[m], cy[m], ca[m] = _advance(s["x0"], s["y0"], s["a0"], s["k"], ch[m] - s["ch0"])
    return cx, cy, ca


def to_world(x_local, ch, z):
    cx, cy, a = centreline(ch)
    return cx + x_local * np.cos(a), cy + x_local * np.sin(a), np.asarray(z, dtype=float).copy()
