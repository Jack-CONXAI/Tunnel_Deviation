#!/usr/bin/env python3
"""Preview figures for the mock tunnel cloud (run after generate_tunnel.py and analyse_blocks.py).

Run:  uv run --python 3.12 --with numpy --with matplotlib python make_figures.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np

from tunnel_geometry import TunnelGeometry

HERE = Path(__file__).resolve().parent
OUT, FIG = HERE.parent / "build", HERE.parent / "build" / "figures"
FIG.mkdir(exist_ok=True)
g = TunnelGeometry()
P = dict(np.load(OUT / "tunnel_pointcloud.npz"))
rows = list(csv.DictReader(open(OUT / "block_map.csv")))
gt = json.load(open(OUT / "defects_ground_truth.json"))
ana = {int(r["block_id"]): r for r in csv.DictReader(open(OUT / "block_analysis.csv"))}
C = np.load(OUT / "_analysis_cache.npz")
spalled = {s["block_id"] for s in gt["spalls"]}


def unrolled_axes(ax, title):
    ax.set_xlim(0, g.L); ax.set_ylim(0, g.S); ax.set_aspect("equal")
    for sv, lab in ((g.s_arch0, "springing"), (g.s_crown, "crown"), (g.s_arch1, "springing")):
        ax.axhline(sv, color="k", lw=0.6, ls=":")
        ax.text(g.L + 0.05, sv, lab, va="center", fontsize=7)
    ax.set_xlabel("chainage y [m]"); ax.set_ylabel("perimeter s [m] (0 = left wall foot)")
    ax.set_title(title, fontsize=10, loc="left")


# 1 ---------------------------------------------------------------- block map
rng = np.random.default_rng(1)
fig, ax = plt.subplots(figsize=(13, 15.5))
for r in rows:
    s0, s1, y0, y1 = (float(r[k]) for k in ("s_min", "s_max", "y_min", "y_max"))
    bid = int(r["block_id"])
    fc = plt.cm.tab20(rng.integers(20)) if bid not in spalled else (0.95, 0.35, 0.3, 1)
    ax.add_patch(Rectangle((y0, s0), y1 - y0, s1 - s0, fc=fc, ec="white", lw=0.8, alpha=0.75 if bid not in spalled else 1))
    ax.text((y0 + y1) / 2, (s0 + s1) / 2, str(bid), ha="center", va="center", fontsize=4.2)
for d in gt["deformations"]:
    ax.add_patch(Circle((d["y"], d["s"]), d["diameter_m"] / 2, fill=False, ec="navy", lw=1.6, ls="--"))
    ax.text(d["y"], d["s"] + 0.3, f"D{d['id']}", color="navy", ha="center", fontsize=8, weight="bold")
unrolled_axes(ax, f"Masonry block map (unrolled intrados) - {len(rows)} blocks, {gt['n_courses']} courses. "
                  "Red = spalled block, dashed circle = 50 cm deformation")
fig.tight_layout(); fig.savefig(FIG / "block_map_unrolled.png", dpi=220); plt.close(fig)

# 2 ---------------------------------------------------------------- deviation + analysis
fig, axs = plt.subplots(1, 2, figsize=(17, 9.5))
lin = P["classification"] > 0
s_all, _, d_all = g.to_unrolled(P["x"][lin], P["y"][lin], P["z"][lin])
sc = axs[0].scatter(P["y"][lin], s_all, c=d_all * 1e3, s=0.25, cmap="RdYlBu_r", vmin=-10, vmax=50, rasterized=True)
unrolled_axes(axs[0], "Deviation from design surface d [mm] (+ = behind design: joints, deformations, spalls)")
fig.colorbar(sc, ax=axs[0], shrink=0.6, label="d [mm]")
status_col = {"spall": (0.85, 0.1, 0.1), "review_near_deformation": (1.0, 0.6, 0.0)}
for r in rows:
    bid = int(r["block_id"]); a = ana.get(bid)
    s0, s1, y0, y1 = (float(r[k]) for k in ("s_min", "s_max", "y_min", "y_max"))
    fc = (0.92, 0.92, 0.92)
    if a and a["flag_deformed"] == "1": fc = (0.55, 0.7, 0.95)
    if a and a["spall_status"] in status_col: fc = status_col[a["spall_status"]]
    axs[1].add_patch(Rectangle((y0, s0), y1 - y0, s1 - s0, fc=fc, ec="white", lw=0.6))
for d in gt["deformations"]:
    axs[1].add_patch(Circle((d["y"], d["s"]), 0.25, fill=False, ec="navy", lw=1.2, ls="--"))
for s_ in gt["spalls"]:
    axs[1].plot(s_["centre_y"], s_["centre_s"], "kx", ms=5)
unrolled_axes(axs[1], "Per-block analysis: red = spall, orange = loss next to deformation (review),\n"
                      "blue = deformed;  x = true spall centre, dashed circle = true deformation")
fig.tight_layout(); fig.savefig(FIG / "deviation_and_analysis.png", dpi=170); plt.close(fig)

# 3 ---------------------------------------------------------------- 3D close-up, full density
sel = (P["y"] > 1.0) & (P["y"] < 4.0) & (P["x"] < 0.3)   # left half, chainage 1-4 m (deformation D0 on the wall)
x, y, z = P["x"][sel], P["y"][sel], P["z"][sel]
rgb = np.stack([P["red"], P["green"], P["blue"]], 1)[sel] / 255
s_, _, d_ = g.to_unrolled(x, y, z)
dd = np.where(P["classification"][sel] == 0, 0, d_ * 1e3)
fig = plt.figure(figsize=(16, 8))
for k, title in enumerate(["RGB", "deviation from design [mm]"]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    if k == 0:
        ax.scatter(y, x, z, c=rgb, s=0.6, lw=0, depthshade=False)
    else:
        h = ax.scatter(y, x, z, c=dd, cmap="RdYlBu_r", vmin=-10, vmax=50, s=0.6, lw=0, depthshade=False)
        fig.colorbar(h, ax=ax, shrink=0.5, pad=0.02, label="d [mm]")
    ax.view_init(12, -20); ax.set_box_aspect((3, 2.8, 4.6))
    ax.set_xlabel("y [m]"); ax.set_ylabel("x [m]"); ax.set_zlabel("z [m]")
    ax.set_title(f"{title} - left half, chainage 1-4 m, every point", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "tunnel_3d_closeup.png", dpi=170); plt.close(fig)

# 4 ---------------------------------------------------------------- one block, analysed alone
sp0 = max(gt["spalls"], key=lambda s_: s_["volume_litre"])
b = sp0["block_id"]; m = C["blk"] == b
r_ = rows[b]
fig, axs = plt.subplots(1, 3, figsize=(16, 4.6))
for ax, val, title, kw in (
        (axs[0], C["d"][m] * 1e3, "raw deviation d [mm]", dict(cmap="RdYlBu_r")),
        (axs[1], C["fitted"][m] * 1e3, "robust cubic face fit [mm]", dict(cmap="RdYlBu_r")),
        (axs[2], C["resid"][m] * 1e3, "residual = material loss [mm]", dict(cmap="magma_r", vmin=0, vmax=40))):
    h = ax.scatter(C["y"][m], C["s"][m], c=val, s=28, marker="s", **kw)
    ax.set_aspect("equal"); ax.set_title(title, fontsize=10); ax.set_xlabel("y [m]")
    fig.colorbar(h, ax=ax, shrink=0.8)
axs[0].set_ylabel("s [m]")
a = ana[b]
fig.suptitle(f"Block {b} ({r_['label']}, {r_['zone']}) analysed on its own: {int(r_['n_face_points'])} face points. "
             f"Detected loss {float(a['spall_area_m2']) * 1e4:.0f} cm², max {a['spall_max_depth_mm']} mm, "
             f"{a['spall_volume_litre']} l  |  truth {sp0['area_m2'] * 1e4:.0f} cm², "
             f"max {sp0['max_depth_mm_realised']} mm, {sp0['volume_litre']} l", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "single_block_example.png", dpi=170); plt.close(fig)
print("figures written to", FIG)
