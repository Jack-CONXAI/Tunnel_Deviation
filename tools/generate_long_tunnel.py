#!/usr/bin/env python3
"""Generate the 100 m tunnel: lower-resolution (5 cm) masonry lining along a curved
alignment, with the 2 cm detail scan (generate_tunnel.py, 10 m) embedded unchanged at
Ch 10-20 and a 30 m squeezed zone (crown drop 150 mm, walls pushed outward) at Ch 55-85.

Needs build/tunnel_pointcloud.npz from generate_tunnel.py. Writes build/combined.npz and
build/squeeze.json.

Run:  uv run --python 3.12 --with numpy python tools/generate_long_tunnel.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import generate_tunnel as G
from alignment import segment_table, to_world
from tunnel_geometry import TunnelGeometry

BUILD = Path(__file__).resolve().parent.parent / "build"
LENGTH = 100.0
DETAIL = (10.0, 20.0)            # chainage of the 2 cm detail scan
SQUEEZE = dict(ch0=55.0, ch1=85.0, taper=7.5, crown_drop_mm=150.0, side_out_mm=75.0)


def squeeze_profile(g: TunnelGeometry, s):
    """Radial displacement (mm, + outward) around the profile at full squeeze.
    Arch: d = a + b cos(2 psi), psi = angle from the crown -> crown -150, springings +75.
    Walls: outward movement fading linearly to zero at the wall foot."""
    A, B = SQUEEZE["crown_drop_mm"], SQUEEZE["side_out_mm"]
    a, b = (B - A) / 2, -(A + B) / 2
    s = np.asarray(s, dtype=float)
    d = np.empty_like(s)
    left, right = s < g.s_arch0, s > g.s_arch1
    arch = ~(left | right)
    psi = (s[arch] - g.s_crown) / g.R
    d[arch] = a + b * np.cos(2 * psi)
    d[left] = B * (s[left] / g.H)
    d[right] = B * ((g.S - s[right]) / g.H)
    return d


def squeeze_taper(ch):
    c0, c1, t = SQUEEZE["ch0"], SQUEEZE["ch1"], SQUEEZE["taper"]
    w = np.zeros_like(ch, dtype=float)
    up = (ch >= c0) & (ch < c0 + t); w[up] = 0.5 * (1 - np.cos(np.pi * (ch[up] - c0) / t))
    w[(ch >= c0 + t) & (ch <= c1 - t)] = 1.0
    dn = (ch > c1 - t) & (ch <= c1); w[dn] = 0.5 * (1 + np.cos(np.pi * (ch[dn] - (c1 - t)) / t))
    return w


def main():
    G.CFG.update(seed=11, length=LENGTH, spacing=0.05, jitter=0.01, deformations=[], n_spalls=0)
    rng = np.random.default_rng(G.CFG["seed"])
    g = TunnelGeometry(G.CFG["half_width"], G.CFG["wall_height"], LENGTH)
    course_edges, course_cuts, first_id, blocks = G.build_layout(g, rng)
    lin = G.lining_points(g, rng, course_edges, course_cuts, first_id, blocks, [], [])
    road = G.road_points(g, rng)
    lo = {k: np.concatenate([lin[k], road[k]]) for k in lin}
    grey = lo["rgb"].astype(float) @ np.array([0.3, 0.59, 0.11])
    lo["intensity"] = np.clip(grey * 180 + rng.normal(0, 600, grey.size), 0, 65535).astype(np.uint16)
    keep = (lo["y"] < DETAIL[0]) | (lo["y"] >= DETAIL[1])
    lo = {k: v[keep] for k, v in lo.items()}
    n_lo = lo["x"].size

    hi = dict(np.load(BUILD / "tunnel_pointcloud.npz"))
    n_hi = hi["x"].size

    xl = np.concatenate([lo["x"], hi["x"]]).astype(np.float64)
    ch = np.concatenate([lo["y"], hi["y"].astype(np.float64) + DETAIL[0]])
    z = np.concatenate([lo["z"], hi["z"]]).astype(np.float64)
    cls = np.concatenate([lo["cls"], hi["classification"]]).astype(np.uint8)
    rgb = np.concatenate([lo["rgb"], np.stack([hi["red"], hi["green"], hi["blue"]], 1)]).astype(np.uint8)
    inten = np.concatenate([lo["intensity"], hi["intensity"]]).astype(np.uint16)
    block = np.concatenate([np.full(n_lo, -1), hi["block_id"]]).astype(np.int32)   # block map covers the detail scan
    synth = np.concatenate([lo["gt_deform_mm"] + lo["gt_spall_mm"], hi["gt_deform_mm"] + hi["gt_spall_mm"]]).astype(np.float64)
    source = np.concatenate([np.zeros(n_lo, np.uint8), np.ones(n_hi, np.uint8)])

    # squeeze: move lining points along the design normal
    lining = cls > 0
    s, _, _ = g.to_unrolled(xl[lining], ch[lining], z[lining])
    w = squeeze_taper(ch[lining])
    dsq = squeeze_profile(g, s) * w            # mm
    _, _, _, nx, nz = g.to_xyz(s, ch[lining])
    xl[lining] += dsq / 1e3 * nx
    z[lining] += dsq / 1e3 * nz
    synth[lining] += dsq

    dev = np.full(xl.size, np.nan)
    s2, _, d2 = g.to_unrolled(xl[lining], ch[lining], z[lining])
    dev[lining] = d2 * 1e3
    s_all = np.full(xl.size, np.nan); s_all[lining] = s2

    X, Y, Z = to_world(xl, ch, z)
    np.savez_compressed(BUILD / "combined.npz", x=X, y=Y, z=Z, ch=ch, xl=xl, s=s_all, rgb=rgb, intensity=inten,
                        cls=cls, block=block, dev_mm=dev, synth_mm=synth, source=source)
    ss = np.linspace(0, g.S, 9)
    sq = dict(SQUEEZE, description="Ovalisation: crown drops, haunches/walls move outward; cosine tapers at both ends",
              profile_samples=dict(s=ss.round(3).tolist(), d_mm=squeeze_profile(g, ss).round(1).tolist()))
    json.dump(dict(squeeze=sq, alignment=segment_table(), detail=DETAIL, length=LENGTH, n_lowres=int(n_lo),
                   n_detail=int(n_hi), lowres_spacing=0.05),
              open(BUILD / "long_meta.json", "w"), indent=1, default=float)
    print(f"combined: {xl.size:,} points (5 cm: {n_lo:,}, 2 cm detail: {n_hi:,}); "
          f"crown dev in squeeze plateau: {np.nanmedian(dev[lining][(np.abs(s2 - g.s_crown) < 0.1) & (w > 0.99)]):.1f} mm")


if __name__ == "__main__":
    main()
