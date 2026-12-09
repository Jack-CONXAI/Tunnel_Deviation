#!/usr/bin/env python3
"""Convert the generated tunnel cloud (build/) into the web viewer's data (data/tunnel/).

Point cloud: the same Potree-style LOD octree as the Aldar viewer (one point per cell
of a 128^3 grid per node, the rest trickle down to the children), with extra
per-point attributes appended to each node payload (N points, 17 bytes each):

    uint16[N*3]  position, quantised to the node cube
    uint8[N*3]   RGB
    uint8[N]     intensity
    int16[N]     measured deviation from the ideal surface, 0.1 mm (+ = behind it); -32768 = none (road)
    int16[N]     synthetic deviation (ground truth: deformations + spalls + squeeze), 0.1 mm, signed
    uint16[N]    block id (detail scan, see blocks.json); 65535 = none
    uint8[N]     class: 0 road, 1 block face, 2 mortar joint

Also writes:
    surface.bin         int16 [2, ns, ny] grid on the unrolled intrados, 5 cm, Ch 0-100: channel 0
                        synthetic deviation, channel 1 mean measured deviation of block-face points (0.1 mm)
    surface_detail.bin  the same at 2 cm over the detail scan (Ch 10-20); -32768 = no data (joints)
    longsection.json    crown / springing / wall deviation along the tunnel (0.25 m bins)
    blocks.json   block map + per-block analysis results
    defects.json  ground-truth deformations and spalls

Run after tools/generate_tunnel.py, tools/analyse_blocks.py and tools/generate_long_tunnel.py:
    uv run --python 3.12 --with numpy python tools/build_web_data.py
"""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np

from tunnel_geometry import TunnelGeometry

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "build"
OUT = ROOT / "data" / "tunnel"
GRID = 128
MAX_LEVEL = 6
NONE_DEV = -32768


def node_name(level, nx, ny, nz):
    digits = []
    for lv in range(1, level + 1):
        s = level - lv
        digits.append(str((((nx >> s) & 1) << 2) | (((ny >> s) & 1) << 1) | ((nz >> s) & 1)))
    return "r" + "".join(digits)


def node_bounds(name, cube_min, cube_size):
    mn = np.array(cube_min, dtype=np.float64)
    size = float(cube_size)
    for c in name[1:]:
        c = int(c)
        size /= 2
        mn = mn + np.array([(c >> 2) & 1, (c >> 1) & 1, c & 1]) * size
    return mn, size


def fill_nan(a, passes=3):
    """Fill empty grid cells from the mean of valid 3x3 neighbours."""
    a = a.copy()
    for _ in range(passes):
        m = np.isnan(a)
        if not m.any():
            break
        v = np.where(m, 0, a); c = (~m).astype(float)
        sv = sum(np.roll(np.roll(v, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))
        sc = sum(np.roll(np.roll(c, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))
        a[m & (sc > 0)] = (sv / np.maximum(sc, 1))[m & (sc > 0)]
    return a


def grid(si, yi, ns, ny, vals):
    flat = si * ny + yi
    sums = np.bincount(flat, weights=vals, minlength=ns * ny)
    cnts = np.bincount(flat, minlength=ns * ny)
    return np.where(cnts > 0, sums / np.maximum(cnts, 1), np.nan).reshape(ns, ny)


def to_i16(a):
    return np.where(np.isnan(a), NONE_DEV, np.clip(np.rint(a * 10), -32767, 32767)).astype("<i2")


def write_octree(xyz, payload_cols):
    bmin, bmax = xyz.min(0), xyz.max(0)
    cube_size = float((bmax - bmin).max()) * 1.001
    cube_min = bmin
    rel = (xyz - cube_min) / cube_size
    hierarchy, level_counts = {}, []
    remaining = np.arange(len(xyz))
    rng = np.random.default_rng(0)
    for level in range(MAX_LEVEL + 1):
        if remaining.size == 0:
            break
        res = GRID << level
        f = rel[remaining] * res
        cell = np.clip(f.astype(np.int64), 0, res - 1)
        if level < MAX_LEVEL:
            key = (cell[:, 0] * res + cell[:, 1]) * res + cell[:, 2]
            d = ((f - cell - 0.5) ** 2).sum(1)
            order = np.lexsort((d, key))
            ks = key[order]
            first = np.ones(ks.size, bool); first[1:] = ks[1:] != ks[:-1]
            sel_local = order[first]
            keep = np.ones(remaining.size, bool); keep[sel_local] = False
        else:
            sel_local = np.arange(remaining.size); keep = np.zeros(remaining.size, bool)
        sel = remaining[sel_local]
        nodes = cell[sel_local] // GRID
        m = 1 << level
        nkey = (nodes[:, 0] * m + nodes[:, 1]) * m + nodes[:, 2]
        order = np.argsort(nkey, kind="stable")
        uniq, starts = np.unique(nkey[order], return_index=True)
        ends = list(starts[1:]) + [order.size]
        for k, a, b in zip(uniq, starts, ends):
            nx, ny, nz = int(k // (m * m)), int((k // m) % m), int(k % m)
            name = node_name(level, nx, ny, nz)
            idx = sel[order[a:b]]
            idx = idx[rng.permutation(idx.size)]
            mn, size = node_bounds(name, cube_min, cube_size)
            q = np.clip(np.rint((xyz[idx] - mn) / size * 65535.0), 0, 65535).astype("<u2")
            (OUT / "nodes" / f"{name}.bin").write_bytes(q.tobytes() + b"".join(c[idx].tobytes() for c in payload_cols))
            hierarchy[name] = int(idx.size)
        level_counts.append(int(sel.size))
        remaining = remaining[keep]
    return dict(bmin=bmin, bmax=bmax, cube_min=cube_min, cube_size=cube_size, hierarchy=hierarchy, level_counts=level_counts)


def main():
    from alignment import centreline, segment_table
    g = TunnelGeometry(length=100.0)
    C = dict(np.load(SRC / "combined.npz"))
    lm = json.load(open(SRC / "long_meta.json"))
    off = lm["detail"][0]
    n = C["x"].size
    xyz = np.stack([C["x"], C["y"], C["z"]], 1)
    cls = C["cls"].astype(np.uint8)
    lin = cls > 0
    dev = to_i16(C["dev_mm"])
    synth = to_i16(np.where(np.abs(C["synth_mm"]) < 0.05, 0, C["synth_mm"]))
    block = np.where(C["block"] >= 0, C["block"], 65535).astype("<u2")
    inten = np.clip(C["intensity"].astype(np.float64) / 257.0, 0, 255).astype(np.uint8)
    rgb = C["rgb"].astype(np.uint8)

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "nodes").mkdir(parents=True)
    oc = write_octree(xyz, [rgb, inten, dev, synth, block, cls])

    # ---------------- deviation grids on the unrolled lining
    s, chl = C["s"][lin], C["ch"][lin]
    face = cls[lin] == 1
    ds = 0.05
    ns, ny = int(np.ceil(g.S / ds)), int(np.ceil(g.L / ds))
    si = np.clip((s / ds).astype(int), 0, ns - 1); yi = np.clip((chl / ds).astype(int), 0, ny - 1)
    g_syn = fill_nan(grid(si, yi, ns, ny, C["synth_mm"][lin]))
    g_mea = fill_nan(grid(si[face], yi[face], ns, ny, C["dev_mm"][lin][face]))
    np.stack([to_i16(g_syn), to_i16(g_mea)]).tofile(OUT / "surface.bin")

    det = lin & (C["source"] == 1)
    ds2 = 0.02
    ns2, ny2 = int(np.ceil(g.S / ds2)), int(np.ceil(10.0 / ds2))
    s_d, ch_d = C["s"][det], C["ch"][det] - off
    si2 = np.clip((s_d / ds2).astype(int), 0, ns2 - 1); yi2 = np.clip((ch_d / ds2).astype(int), 0, ny2 - 1)
    gs2 = np.zeros(ns2 * ny2); np.maximum.at(gs2, si2 * ny2 + yi2, C["synth_mm"][det])
    f2 = cls[det] == 1
    gm2 = grid(si2[f2], yi2[f2], ns2, ny2, C["dev_mm"][det][f2])
    np.stack([to_i16(gs2.reshape(ns2, ny2)), to_i16(gm2)]).tofile(OUT / "surface_detail.bin")

    # ---------------- longitudinal profile (0.25 m bins)
    bins = np.arange(0, g.L + 1e-9, 0.25)
    keys = dict(crown=(g.s_crown, 0.12), spring_l=(g.s_arch0 + 0.1, 0.1), spring_r=(g.s_arch1 - 0.1, 0.1),
                wall_l=(1.0, 0.15), wall_r=(g.S - 1.0, 0.15))
    bi = np.clip(np.digitize(chl, bins) - 1, 0, len(bins) - 2)
    ls = dict(ch=((bins[:-1] + bins[1:]) / 2).round(3).tolist())
    for k, (sc, hw) in keys.items():
        m = np.abs(s - sc) < hw
        for name, vals in (("m", C["dev_mm"][lin]), ("t", C["synth_mm"][lin])):
            out = np.full(len(bins) - 1, np.nan)
            sel = m & (face if name == "m" else True)
            order = np.argsort(bi[sel], kind="stable")
            b_sorted, v_sorted = bi[sel][order], vals[sel][order]
            starts = np.searchsorted(b_sorted, np.arange(len(bins) - 1)); ends = np.searchsorted(b_sorted, np.arange(len(bins) - 1), side="right")
            for j, (a, b) in enumerate(zip(starts, ends)):
                if b > a:
                    out[j] = np.median(v_sorted[a:b])
            ls[f"{k}_{name}"] = [None if np.isnan(v) else round(float(v), 1) for v in out]
    json.dump(ls, open(OUT / "longsection.json", "w"), separators=(",", ":"))

    # ---------------- blocks (detail scan, chainage-shifted) + defects
    rows = list(csv.DictReader(open(SRC / "block_map.csv")))
    ana = {int(r["block_id"]): r for r in csv.DictReader(open(SRC / "block_analysis.csv"))}
    blocks = []
    for r in rows:
        a = ana.get(int(r["block_id"]))
        blocks.append(dict(
            id=int(r["block_id"]), label=r["label"], course=int(r["course"]), zone=r["zone"],
            s=[float(r["s_min"]), float(r["s_max"])], y=[float(r["y_min"]) + off, float(r["y_max"]) + off],
            c=[float(r["centre_x"]), float(r["centre_y"]) + off, float(r["centre_z"])],
            n=[float(r["normal_x"]), float(r["normal_y"]), float(r["normal_z"])],
            pts=int(r["n_face_points"]), trunc=int(r["truncated"]),
            nb=[int(v) for v in r["neighbours"].split(";") if v],
            gt_spall=int(r["gt_spall_id"]), gt_def=[int(v) for v in r["gt_deformation_ids"].split(";") if v],
            gt_offset=float(r["gt_face_offset_mm"]),
            a=dict(mean=float(a["mean_dev_mm"]), fmax=float(a["fitted_max_dev_mm"]), rms=float(a["fit_rms_mm"]),
                   ts=float(a["tilt_s"]), ty=float(a["tilt_y"]), loss_area=float(a["spall_area_m2"]),
                   loss_max=float(a["spall_max_depth_mm"]), loss_vol=float(a["spall_volume_litre"]),
                   status=a["spall_status"], deformed=int(a["flag_deformed"])) if a else None,
        ))
    json.dump(blocks, open(OUT / "blocks.json", "w"), separators=(",", ":"))
    gt = json.load(open(SRC / "defects_ground_truth.json"))
    for d in gt["deformations"]:
        d["y"] += off; d["centre_y"] += off
    for sp in gt["spalls"]:
        sp["centre_y"] += off
    gt["geometry"]["length_m"] = g.L
    gt["squeeze"] = lm["squeeze"]
    gt["detail_scan"] = dict(ch0=off, ch1=lm["detail"][1], spacing_m=0.02)
    json.dump(gt, open(OUT / "defects.json", "w"), indent=1)

    # centreline x as a function of world y (for the cut-away and the 3D section rings)
    chs = np.linspace(0, g.L, 4001)
    cx, cy, ca = centreline(chs)
    yq = np.arange(0, 100.5 + 1e-9, 0.5)
    cxq = np.interp(yq, cy, cx)
    bmin, bmax = oc["bmin"], oc["bmax"]
    meta = dict(
        name="Masonry tunnel - mock scan (100 m)", source="tools/generate_tunnel.py + tools/generate_long_tunnel.py (synthetic)",
        points=n, bounds=dict(min=bmin.tolist(), max=bmax.tolist()),
        cube=dict(min=oc["cube_min"].tolist(), size=oc["cube_size"]), grid=GRID, spacing=oc["cube_size"] / GRID,
        maxLevel=len(oc["level_counts"]) - 1, levelCounts=oc["level_counts"], upAxis="z",
        encoding=dict(position="uint16x3 node-relative", color="uint8x3", intensity="uint8",
                      deviation="int16 0.1 mm (+ behind ideal surface), -32768 none",
                      synthetic="int16 0.1 mm signed", block="uint16 (65535 none)", cls="uint8 0 road 1 face 2 joint"),
        bytesPerPoint=17,
        geometry=dict(halfWidth=g.hw, wallHeight=g.H, radius=g.R, length=g.L, perimeter=g.S),
        alignment=[{k: (None if v is None else float(v)) if k != "type" else v for k, v in sd.items()} for sd in segment_table()],
        centreX=dict(y0=0.0, dy=0.5, values=cxq.round(4).tolist()),
        detail=dict(ch0=off, ch1=lm["detail"][1], spacing=0.02, lowresSpacing=0.05),
        surface=dict(file="surface.bin", ns=ns, ny=ny, ds=ds, ch0=0.0),
        surfaceDetail=dict(file="surface_detail.bin", ns=ns2, ny=ny2, ds=ds2, ch0=off),
        squeeze=lm["squeeze"],
    )
    json.dump(meta, open(OUT / "metadata.json", "w"), indent=1)
    json.dump(oc["hierarchy"], open(OUT / "hierarchy.json", "w"), separators=(",", ":"))

    # slim PLY of the combined cloud for download
    dt = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1"),
          ("classification", "u1"), ("block_id", "<i4"), ("chainage", "<f4"), ("dev_mm", "<f4"), ("synthetic_mm", "<f4")]
    a = np.zeros(n, dt)
    a["x"], a["y"], a["z"] = xyz.T
    a["red"], a["green"], a["blue"] = rgb.T
    a["classification"] = cls; a["block_id"] = C["block"]; a["chainage"] = C["ch"]
    a["dev_mm"] = np.nan_to_num(C["dev_mm"], nan=0.0); a["synthetic_mm"] = C["synth_mm"]
    hdr = ["ply", "format binary_little_endian 1.0",
           "comment mock 100 m masonry tunnel; classification 0 road 1 block face 2 mortar joint; block_id -1 none",
           f"element vertex {n}"] + [f"property {'float' if t[1] == '<f4' else 'uchar' if t[1] == 'u1' else 'int'} {t[0]}" for t in dt] + ["end_header"]
    with open(ROOT / "downloads" / "tunnel_100m_pointcloud.ply", "wb") as fh:
        fh.write(("\n".join(hdr) + "\n").encode()); a.tofile(fh)

    tot = sum(f.stat().st_size for f in (OUT / "nodes").iterdir())
    print(f"{len(oc['hierarchy'])} nodes, levels {oc['level_counts']}, {tot / 1e6:.1f} MB; cube {oc['cube_size']:.1f} m; "
          f"surface {ns}x{ny}, detail {ns2}x{ny2}")


if __name__ == "__main__":
    main()
