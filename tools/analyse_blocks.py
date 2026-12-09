#!/usr/bin/env python3
"""Example per-block analysis of the mock tunnel cloud using the block map.

1. Re-derives every lining point's block purely from geometry (x, y, z -> unrolled
   (s, y) -> block_map.csv bounds), as you would for a real scan with no labels, and
   checks it against the block_id stored in the cloud.
2. For each block, takes its face points on their own and fits a robust cubic
   surface to the deviation-from-design d(s, y). The fit captures the block's set,
   tilt, pillowing and any lining deformation; points sitting well behind it are
   material loss (spalling).
3. Writes output/block_analysis.csv and compares the flags with the ground truth.

Run:  uv run --python 3.12 --with numpy --with matplotlib python analyse_blocks.py
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from tunnel_geometry import TunnelGeometry

OUT = Path(__file__).resolve().parent.parent / "build"
SPALL_RESID_MM = 8.0       # point is "missing material" if this far behind the block's fitted face
SPALL_MIN_POINTS = 6       # >= 6 points (~24 cm2) to call a spall
DEFORM_MM = 15.0           # block's fitted face this far behind design -> deformed


def load_block_map():
    with open(OUT / "block_map.csv") as fh:
        rows = list(csv.DictReader(fh))
    num = {k: np.array([float(r[k]) for r in rows]) for k in ("s_min", "s_max", "y_min", "y_max", "course")}
    return rows, num


def assign_blocks(s, y, bm):
    """Block lookup from unrolled coords using only the block map."""
    courses = np.unique(bm["course"]).astype(int)
    c_edges = np.array([bm["s_min"][bm["course"] == c].min() for c in courses] + [bm["s_max"].max()])
    ci = np.clip(np.searchsorted(c_edges, s, side="right") - 1, 0, len(courses) - 1)
    out = np.full(s.size, -1, np.int32)
    for c in courses:
        ids = np.flatnonzero(bm["course"] == c)
        ids = ids[np.argsort(bm["y_min"][ids])]
        m = ci == c
        k = np.clip(np.searchsorted(bm["y_min"][ids], y[m], side="right") - 1, 0, len(ids) - 1)
        out[m] = ids[k]
    return out


def robust_surface(s, y, d, deg=3, iters=8):
    """One-sided robust polynomial fit of d(s, y) over one block (cubic by default)."""
    sc, yc = s.mean(), y.mean()
    u, v = (s - sc) / 0.15, (y - yc) / 0.25
    A = np.column_stack([u ** i * v ** j for i in range(deg + 1) for j in range(deg + 1 - i)])
    inl = np.ones(d.size, bool)
    for _ in range(iters):
        coef, *_ = np.linalg.lstsq(A[inl], d[inl], rcond=None)
        r = d - A @ coef
        sig = 1.4826 * np.median(np.abs(r[inl] - np.median(r[inl])))
        new = r < max(0.004, 2.5 * sig)          # one-sided: losses only push points behind the face
        if np.array_equal(new, inl):
            break
        inl = new
    return A @ coef, r, coef


def main():
    g = TunnelGeometry()
    P = dict(np.load(OUT / "tunnel_pointcloud.npz"))
    rows, bm = load_block_map()
    nb = len(rows)

    face = P["classification"] == 1
    x, y, z = (P[k][face].astype(float) for k in ("x", "y", "z"))
    s, y, d = g.to_unrolled(x, y, z)
    blk = assign_blocks(s, y, bm)
    agree = (blk == P["block_id"][face]).mean()
    print(f"geometric block assignment vs stored block_id: {agree * 100:.3f} % agree "
          f"({(blk != P['block_id'][face]).sum()} of {face.sum():,} face points differ)")

    gt_sp = P["gt_spall_mm"][face]; gt_df = P["gt_deform_mm"][face]
    order = np.argsort(blk, kind="stable")
    bounds = np.searchsorted(blk[order], np.arange(nb + 1))
    resid = np.zeros_like(d); fitted = np.zeros_like(d)
    res = []
    for b in range(nb):
        idx = order[bounds[b]:bounds[b + 1]]
        if idx.size < 12:
            res.append(None); continue
        f, r, coef = robust_surface(s[idx], y[idx], d[idx])
        resid[idx], fitted[idx] = r, f
        loss = r * 1e3 > SPALL_RESID_MM
        res.append(dict(
            block_id=b, label=rows[b]["label"], n_points=idx.size,
            mean_dev_mm=round(d[idx].mean() * 1e3, 2),
            fitted_max_dev_mm=round(f.max() * 1e3, 2),
            fit_rms_mm=round(np.sqrt(np.mean(r[~loss] ** 2)) * 1e3, 2),
            tilt_s=round(coef[4] / 0.15, 4), tilt_y=round(coef[1] / 0.25, 4),
            spall_points=int(loss.sum()), spall_area_m2=round(loss.sum() * 0.02 ** 2, 4),
            spall_max_depth_mm=round(r[loss].max() * 1e3, 1) if loss.any() else 0.0,
            spall_volume_litre=round(r[loss].sum() * 0.02 ** 2 * 1e3, 3),
            flag_spall=int(loss.sum() >= SPALL_MIN_POINTS),
            flag_deformed=int(f.max() * 1e3 > DEFORM_MM),
            gt_spall=int(rows[b]["gt_spall_id"] != "-1"),
            gt_deformed=int(gt_df[idx].max() > DEFORM_MM),
        ))
    # A material-loss candidate on a block in or next to a deformed area may just be the
    # deformation's curvature the per-block surface could not follow -> send to review.
    by_id = {r["block_id"]: r for r in res if r}
    for r in by_id.values():
        near = [r["block_id"]] + [int(n) for n in rows[r["block_id"]]["neighbours"].split(";") if n]
        near_def = any(by_id.get(n, {}).get("flag_deformed") for n in near)
        r["spall_status"] = ("" if not r["flag_spall"] else
                             "review_near_deformation" if near_def else "spall")
    res = list(by_id.values())
    with open(OUT / "block_analysis.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
        w.writeheader(); w.writerows(res)

    for r in res:
        r["flag_spall_confident"] = int(r["spall_status"] == "spall")
    for flag, gtk in (("flag_spall", "gt_spall"), ("flag_spall_confident", "gt_spall"),
                      ("flag_deformed", "gt_deformed")):
        tp = sum(r[flag] and r[gtk] for r in res); fp = sum(r[flag] and not r[gtk] for r in res)
        fn = sum(r[gtk] and not r[flag] for r in res)
        print(f"{flag:21s} TP {tp:3d}  FP {fp:3d}  FN {fn:3d}")
    print("spalled blocks (detected vs ground truth):")
    gt = {s_["block_id"]: s_ for s_ in __import__("json").load(open(OUT / "defects_ground_truth.json"))["spalls"]}
    for r in res:
        if r["flag_spall"] or r["gt_spall"]:
            t = gt.get(r["block_id"])
            print(f"  {r['label']:8s} {r['spall_status']:24s} det area {r['spall_area_m2']:.4f} m2 max {r['spall_max_depth_mm']:5.1f} mm"
                  + (f" | gt area {t['area_m2']:.4f} m2 max {t['max_depth_mm_realised']:5.1f} mm" if t else " | not in gt"))

    np.savez_compressed(OUT / "_analysis_cache.npz", s=s, y=y, d=d, blk=blk, resid=resid, fitted=fitted,
                        gt_sp=gt_sp, gt_df=gt_df)


if __name__ == "__main__":
    main()
