#!/usr/bin/env python3
"""Generate a mock laser-scan point cloud of a 10 m section of a single-lane,
masonry-lined road tunnel, with local lining deformations, spalled blocks and a
block map that ties every masonry-face point to its block.

Outputs (in ./output):
    tunnel_pointcloud.ply         binary PLY, all points + per-point attributes
    tunnel_pointcloud.las         LAS 1.4 with the same attributes as extra bytes (if laspy installed)
    tunnel_pointcloud.npz         numpy arrays (fastest to load in Python)
    block_map.csv                 one row per masonry block: bounds, 3D corners, centre, normal, ground truth
    block_map.geojson             block outlines in unrolled (y, s) coordinates (open in QGIS etc.)
    defects_ground_truth.json     deformations and spalls as generated
    config_used.json              all generator parameters

Run:  uv run --python 3.12 --with numpy --with laspy python generate_tunnel.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from tunnel_geometry import TunnelGeometry

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "build"

CFG = dict(
    seed=7,
    # geometry (m)
    length=10.0, half_width=2.5, wall_height=2.0,
    # scan
    spacing=0.02, jitter=0.004, sensor_noise_mm=1.5, road_noise_mm=2.5, road_crossfall=0.025,
    # masonry
    course_height_nominal=0.30, course_height_var=0.08,      # +-8 % per course
    block_length_range=(0.35, 0.60), min_bond_overlap=0.08,  # running bond, joints >= 8 cm apart
    joint_width=0.015, joint_recess_mm=12.0,                 # mortar joints recessed 12 mm
    arris_width=0.012, arris_drop_mm=5.0,                    # rounded block edges
    block_offset_mm=4.0, block_tilt=0.012, block_pillow_mm=4.0, block_texture_mm=0.8,
    # local deformations: 50 cm diameter, 5 cm deep, (s given as zone + fraction or absolute)
    deformation_diameter=0.50, deformation_depth_mm=50.0,
    deformations=[
        dict(id=0, where="left_wall",  s=1.15, y=2.30),
        dict(id=1, where="arch",       arch_angle_deg=135, y=4.70),   # left haunch
        dict(id=2, where="arch",       arch_angle_deg=90,  y=7.40),   # crown
        dict(id=3, where="arch",       arch_angle_deg=35,  y=8.70),   # right shoulder
        dict(id=4, where="right_wall", s_from_foot=0.95, y=5.60),
    ],
    # spalling
    n_spalls=14, spall_depth_mm=(15.0, 40.0), spall_type_probs=dict(face=0.55, edge=0.30, corner=0.15),
    spall_clear_of_deformations=0.45,   # spalled-block centres kept this far (m) from deformation centres
)

CLASS_ROAD, CLASS_FACE, CLASS_JOINT = 0, 1, 2


# --------------------------------------------------------------------------- masonry layout
def build_layout(g: TunnelGeometry, rng):
    c = CFG
    n_c = int(round(g.S / c["course_height_nominal"]))
    h = rng.uniform(1 - c["course_height_var"], 1 + c["course_height_var"], n_c)
    h *= g.S / h.sum()
    course_edges = np.concatenate([[0.0], np.cumsum(h)])
    course_edges[-1] = g.S

    blocks, course_cuts = [], []
    prev = np.array([])
    lo, hi = c["block_length_range"]
    for ci in range(n_c):
        avoid = np.concatenate([prev, [0.0, g.L]])
        edges = [-rng.uniform(0.0, hi)]
        while edges[-1] < g.L:
            for _ in range(200):
                nxt = edges[-1] + rng.uniform(lo, hi)
                if np.min(np.abs(avoid - nxt)) >= c["min_bond_overlap"]:
                    break
            edges.append(nxt)
        edges = np.array(edges)
        prev = edges[(edges > 0) & (edges < g.L)]
        cuts = np.clip(edges, 0.0, g.L)
        course_cuts.append(cuts)
        s0, s1 = course_edges[ci], course_edges[ci + 1]
        for bi in range(len(edges) - 1):
            blocks.append(dict(
                block_id=len(blocks), course=ci, index_in_course=bi,
                label=f"C{ci:02d}-B{bi:02d}",
                s_min=s0, s_max=s1, y_min=cuts[bi], y_max=cuts[bi + 1],
                truncated=bool(edges[bi] < 0 or edges[bi + 1] > g.L),
            ))
    # per-block "as built" face variation (ground truth)
    for b in blocks:
        b["gt_face_offset_mm"] = float(rng.uniform(-1, 1) * c["block_offset_mm"])
        b["gt_tilt_s"] = float(rng.uniform(-1, 1) * c["block_tilt"])
        b["gt_tilt_y"] = float(rng.uniform(-1, 1) * c["block_tilt"])
        b["gt_pillow_mm"] = float(rng.uniform(0, 1) * c["block_pillow_mm"])
        base = np.array([172, 146, 112]) + rng.normal(0, 12, 3) + rng.normal(0, 10)
        b["_rgb"] = np.clip(base, 60, 235)
        b["_tex"] = rng.uniform(0, 1, 4)  # texture phases / wavelengths
    first_id = np.cumsum([0] + [len(cc) - 1 for cc in course_cuts])[:-1]
    return course_edges, course_cuts, first_id, blocks


def deformation_centres(g: TunnelGeometry):
    out = []
    for d in CFG["deformations"]:
        if "s" in d:
            s = d["s"]
        elif "s_from_foot" in d:
            s = g.S - d["s_from_foot"]
        else:  # arch angle from +x axis (0 = right springing, 90 = crown, 180 = left springing)
            s = g.s_arch0 + (np.pi - np.radians(d["arch_angle_deg"])) * g.R
        out.append(dict(id=d["id"], s=float(s), y=float(d["y"])))
    return out


def choose_spalls(blocks, defs, rng):
    c = CFG
    cand = []
    for b in blocks:
        if b["truncated"]:
            continue
        sc, yc = (b["s_min"] + b["s_max"]) / 2, (b["y_min"] + b["y_max"]) / 2
        if min(np.hypot(sc - d["s"], yc - d["y"]) for d in defs) < c["spall_clear_of_deformations"]:
            continue
        cand.append(b["block_id"])
    ids = rng.choice(cand, size=c["n_spalls"], replace=False)
    types = list(c["spall_type_probs"].keys())
    probs = np.array(list(c["spall_type_probs"].values()))
    spalls = []
    for k, bid in enumerate(sorted(ids)):
        b = blocks[bid]
        a = (b["y_max"] - b["y_min"]) / 2  # half length along tunnel
        h = (b["s_max"] - b["s_min"]) / 2  # half height (around perimeter)
        t = types[rng.choice(len(types), p=probs / probs.sum())]
        m = min(a, h)
        if t == "face":
            u0, v0 = rng.uniform(-0.4, 0.4, 2); r0 = rng.uniform(0.40, 0.70) * m
        elif t == "edge":
            if rng.random() < 0.5:
                u0, v0 = rng.choice([-1, 1]) * 1.0, rng.uniform(-0.5, 0.5)
            else:
                u0, v0 = rng.uniform(-0.6, 0.6), rng.choice([-1, 1]) * 1.0
            r0 = rng.uniform(0.50, 0.85) * m
        else:
            u0, v0 = rng.choice([-1, 1]) * 1.0, rng.choice([-1, 1]) * 1.0
            r0 = rng.uniform(0.70, 1.10) * m
        spalls.append(dict(
            spall_id=k, block_id=int(bid), block_label=b["label"], type=t,
            centre_y=float((b["y_min"] + b["y_max"]) / 2 + u0 * a),
            centre_s=float((b["s_min"] + b["s_max"]) / 2 + v0 * h),
            r0=float(r0), max_depth_mm=float(rng.uniform(*c["spall_depth_mm"])),
            harm_amp=(rng.uniform(0, 0.22, 4) / np.sqrt(np.arange(2, 6))).tolist(),
            harm_phase=rng.uniform(0, 2 * np.pi, 4).tolist(),
            rough_phase=rng.uniform(0, 2 * np.pi, 3).tolist(),
        ))
    return spalls


# --------------------------------------------------------------------------- point generation
def lining_points(g, rng, course_edges, course_cuts, first_id, blocks, defs, spalls):
    c = CFG
    sp, jit = c["spacing"], c["jitter"]
    s_ax = np.arange(sp / 2, g.S, sp)
    y_ax = np.arange(sp / 2, g.L, sp)
    S, Y = np.meshgrid(s_ax, y_ax, indexing="ij")
    s = (S + rng.uniform(-jit, jit, S.shape)).ravel().clip(1e-4, g.S - 1e-4)
    y = (Y + rng.uniform(-jit, jit, Y.shape)).ravel().clip(1e-4, g.L - 1e-4)
    n = s.size

    course = np.clip(np.searchsorted(course_edges, s, side="right") - 1, 0, len(course_edges) - 2)
    bid = np.empty(n, dtype=np.int32)
    dist_y = np.empty(n)
    for ci, cuts in enumerate(course_cuts):
        m = course == ci
        bi = np.clip(np.searchsorted(cuts, y[m], side="right") - 1, 0, len(cuts) - 2)
        bid[m] = first_id[ci] + bi
        internal = cuts[(cuts > 0) & (cuts < g.L)]
        dist_y[m] = np.min(np.abs(y[m][:, None] - internal[None, :]), axis=1) if internal.size else np.inf
    lo_e, hi_e = course_edges[course], course_edges[course + 1]
    dist_s = np.minimum(np.where(lo_e > 0, s - lo_e, np.inf), np.where(hi_e < g.S, hi_e - s, np.inf))
    dist_j = np.minimum(dist_s, dist_y)

    half_j = c["joint_width"] / 2
    is_joint = dist_j < half_j

    # block geometry arrays
    B = lambda k: np.array([b[k] for b in blocks])
    s_min, s_max, y_min, y_max = B("s_min"), B("s_max"), B("y_min"), B("y_max")
    sc, yc = (s_min + s_max) / 2, (y_min + y_max) / 2
    hs, hy = (s_max - s_min) / 2, (y_max - y_min) / 2
    off, ts, ty, pil = B("gt_face_offset_mm") / 1e3, B("gt_tilt_s"), B("gt_tilt_y"), B("gt_pillow_mm") / 1e3
    tex = np.stack([b["_tex"] for b in blocks])

    ds_, dy_ = s - sc[bid], y - yc[bid]
    u, v = np.clip(dy_ / hy[bid], -1, 1), np.clip(ds_ / hs[bid], -1, 1)
    d_face = off[bid] + ts[bid] * ds_ + ty[bid] * dy_ - pil[bid] * (1 - u**2) * (1 - v**2)
    tx = c["block_texture_mm"] / 1e3
    d_face += tx * np.sin(2 * np.pi * (s / (0.05 + 0.06 * tex[bid, 0]) + tex[bid, 1])) \
                 * np.sin(2 * np.pi * (y / (0.05 + 0.06 * tex[bid, 2]) + tex[bid, 3]))
    aw = c["arris_width"]
    arris = np.clip(1 - (dist_j - half_j) / aw, 0, 1) ** 2
    d_face += (c["arris_drop_mm"] / 1e3) * arris * (~is_joint)

    d_joint = c["joint_recess_mm"] / 1e3 + rng.normal(0, 1.5e-3, n)
    d = np.where(is_joint, d_joint, d_face)

    # local deformations (affect blocks and mortar alike)
    Rd = CFG["deformation_diameter"] / 2
    gt_def = np.zeros(n); def_id = np.full(n, -1, np.int16)
    for df in defs:
        r = np.hypot(s - df["s"], y - df["y"])
        m = r < Rd
        gt_def[m] = (CFG["deformation_depth_mm"] / 1e3) * 0.5 * (1 + np.cos(np.pi * r[m] / Rd))
        def_id[m] = df["id"]
    d += gt_def

    # spalls: only on face points of the spalled block
    gt_spall = np.zeros(n); spall_id = np.full(n, -1, np.int16)
    for spl in spalls:
        m = (bid == spl["block_id"]) & ~is_joint
        if not m.any():
            continue
        dyp, dsp = y[m] - spl["centre_y"], s[m] - spl["centre_s"]
        rr, phi = np.hypot(dyp, dsp), np.arctan2(dsp, dyp)
        k = np.arange(2, 6)[:, None]
        rb = spl["r0"] * (1 + np.sum(np.array(spl["harm_amp"])[:, None]
                                     * np.cos(k * phi[None, :] + np.array(spl["harm_phase"])[:, None]), axis=0))
        rho = rr / rb
        inside = rho < 1
        dmax = spl["max_depth_mm"] / 1e3
        prof = np.clip((1 - rho) / 0.3, 0, 1) ** 0.7
        p1, p2, p3 = spl["rough_phase"]
        rough = 0.5 * np.sin(2 * np.pi * y[m] / 0.045 + p1) * np.sin(2 * np.pi * s[m] / 0.038 + p2) \
              + 0.5 * np.sin(2 * np.pi * (y[m] + s[m]) / 0.07 + p3)
        depth = np.where(inside, dmax * prof * (1 + 0.18 * rough) + rng.normal(0, 1e-3, m.sum()) * inside, 0.0)
        depth = np.clip(depth, 0, None)
        idx = np.flatnonzero(m)
        gt_spall[idx] = depth
        spall_id[idx[depth > 0.002]] = spl["spall_id"]
        spl["n_points"] = int((depth > 0.002).sum())
        spl["area_m2"] = round(spl["n_points"] * sp * sp, 4)
        spl["volume_litre"] = round(float(depth.sum()) * sp * sp * 1e3, 3)
        spl["max_depth_mm_realised"] = round(float(depth.max() * 1e3), 1)
    d += gt_spall

    d += rng.normal(0, c["sensor_noise_mm"] / 1e3, n)
    x, yy, z, nx, nz = g.to_xyz(s, y, d)

    # colour
    rgb = np.stack([b["_rgb"] for b in blocks])[bid] + rng.normal(0, 7, (n, 1)) + rng.normal(0, 3, (n, 3))
    rgb -= 35 * arris[:, None] * (~is_joint)[:, None]                    # shadowed arrises
    rgb[is_joint] = np.array([196, 192, 182]) + rng.normal(0, 8, (is_joint.sum(), 1))
    sp_m = gt_spall > 0.002
    rgb[sp_m] = rgb[sp_m] * 0.85 + np.array([222, 190, 150]) * 0.15 + 18  # fresh stone exposed
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)

    cls = np.where(is_joint, CLASS_JOINT, CLASS_FACE).astype(np.uint8)
    block_id = np.where(is_joint, -1, bid).astype(np.int32)
    return dict(x=x, y=yy, z=z, rgb=rgb, cls=cls, block_id=block_id,
                course=np.where(is_joint, -1, course).astype(np.int16),
                s=s, gt_deform_mm=gt_def * 1e3, gt_spall_mm=gt_spall * 1e3,
                deform_id=def_id, spall_id=spall_id, owner_block=bid)


def road_points(g, rng):
    c = CFG
    sp, jit = c["spacing"], c["jitter"]
    xs = np.arange(-g.hw + sp / 2, g.hw, sp)
    ys = np.arange(sp / 2, g.L, sp)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    x = (X + rng.uniform(-jit, jit, X.shape)).ravel().clip(-g.hw + 0.004, g.hw - 0.004)
    y = (Y + rng.uniform(-jit, jit, Y.shape)).ravel().clip(1e-4, g.L - 1e-4)
    z = c["road_crossfall"] * (g.hw - np.abs(x)) * 0.5 + rng.normal(0, c["road_noise_mm"] / 1e3, x.size)
    n = x.size
    rgb = np.clip(np.array([72, 72, 75]) + rng.normal(0, 9, (n, 1)), 0, 255).astype(np.uint8)
    rgb[np.abs(np.abs(x) - (g.hw - 0.35)) < 0.05] = np.array([235, 235, 228])  # white edge lines
    return dict(x=x, y=y, z=z, rgb=rgb, cls=np.full(n, CLASS_ROAD, np.uint8),
                block_id=np.full(n, -1, np.int32), course=np.full(n, -1, np.int16),
                s=np.full(n, np.nan), gt_deform_mm=np.zeros(n), gt_spall_mm=np.zeros(n),
                deform_id=np.full(n, -1, np.int16), spall_id=np.full(n, -1, np.int16),
                owner_block=np.full(n, -1, np.int32))


# --------------------------------------------------------------------------- writers
PLY_FIELDS = [
    ("x", "f4", "float"), ("y", "f4", "float"), ("z", "f4", "float"),
    ("red", "u1", "uchar"), ("green", "u1", "uchar"), ("blue", "u1", "uchar"),
    ("intensity", "u2", "ushort"),
    ("classification", "u1", "uchar"),
    ("block_id", "i4", "int"), ("course", "i2", "short"),
    ("s_unrolled", "f4", "float"),
    ("gt_deform_mm", "f4", "float"), ("gt_spall_mm", "f4", "float"),
    ("deform_id", "i2", "short"), ("spall_id", "i2", "short"),
]


def to_struct(P):
    n = P["x"].size
    a = np.zeros(n, dtype=[(f, t) for f, t, _ in PLY_FIELDS])
    for k in ("x", "y", "z", "block_id", "course", "gt_deform_mm", "gt_spall_mm", "deform_id", "spall_id"):
        a[k] = P[k]
    a["red"], a["green"], a["blue"] = P["rgb"].T
    a["intensity"] = P["intensity"]
    a["classification"] = P["cls"]
    a["s_unrolled"] = P["s"]
    return a


def write_ply(path, a):
    header = ["ply", "format binary_little_endian 1.0",
              "comment mock masonry tunnel point cloud; classification 0=road 1=block face 2=mortar joint",
              "comment block_id -1 = not a block face; see block_map.csv",
              f"element vertex {a.size}"]
    header += [f"property {p} {f}" for f, _, p in PLY_FIELDS] + ["end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(header) + "\n").encode("ascii"))
        a.astype(a.dtype.newbyteorder("<")).tofile(fh)


def write_las(path, P):
    try:
        import laspy
    except ImportError:
        print("  laspy not installed - skipping LAS")
        return
    hdr = laspy.LasHeader(point_format=7, version="1.4")
    hdr.scales = [0.0005, 0.0005, 0.0005]
    hdr.offsets = [0, 0, 0]
    extras = [("block_id", np.int32), ("course", np.int16), ("s_unrolled", np.float32),
              ("gt_deform_mm", np.float32), ("gt_spall_mm", np.float32),
              ("deform_id", np.int16), ("spall_id", np.int16)]
    hdr.add_extra_dims([laspy.ExtraBytesParams(name=k, type=t) for k, t in extras])
    las = laspy.LasData(hdr)
    las.x, las.y, las.z = P["x"], P["y"], P["z"]
    las.red, las.green, las.blue = (P["rgb"].astype(np.uint16) * 257).T
    las.intensity = P["intensity"]
    # ASPRS-ish: 11 road surface, 6 = building (lining face), 64 = user (mortar joint)
    las.classification = np.select([P["cls"] == 0, P["cls"] == 1], [11, 6], 64).astype(np.uint8)
    las["block_id"] = P["block_id"]; las["course"] = P["course"]
    las["s_unrolled"] = np.nan_to_num(P["s"], nan=-1).astype(np.float32)
    for k in ("gt_deform_mm", "gt_spall_mm", "deform_id", "spall_id"):
        las[k] = P[k]
    las.write(path)


# --------------------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(CFG["seed"])
    g = TunnelGeometry(CFG["half_width"], CFG["wall_height"], CFG["length"])
    course_edges, course_cuts, first_id, blocks = build_layout(g, rng)
    defs = deformation_centres(g)
    spalls = choose_spalls(blocks, defs, rng)

    lin = lining_points(g, rng, course_edges, course_cuts, first_id, blocks, defs, spalls)
    road = road_points(g, rng)
    P = {k: np.concatenate([lin[k], road[k]]) for k in lin}
    grey = P["rgb"].astype(float) @ np.array([0.3, 0.59, 0.11])
    P["intensity"] = np.clip(grey * 180 + rng.normal(0, 600, grey.size), 0, 65535).astype(np.uint16)

    a = to_struct(P)
    write_ply(OUT / "tunnel_pointcloud.ply", a)
    write_las(OUT / "tunnel_pointcloud.las", P)
    np.savez_compressed(OUT / "tunnel_pointcloud.npz", **{f: a[f] for f in a.dtype.names})

    # ---------------- block map
    face = P["cls"] == CLASS_FACE
    counts = np.bincount(P["block_id"][face], minlength=len(blocks))
    jcounts = np.bincount(P["owner_block"][P["cls"] == CLASS_JOINT], minlength=len(blocks))
    # adjacency: same course touching ends, or adjacent course with overlapping chainage
    nbrs = {b["block_id"]: [] for b in blocks}
    for b in blocks:
        for o in blocks:
            if o["block_id"] <= b["block_id"] or abs(o["course"] - b["course"]) > 1:
                continue
            if o["course"] == b["course"]:
                touch = abs(o["y_min"] - b["y_max"]) < 1e-9 or abs(o["y_max"] - b["y_min"]) < 1e-9
            else:
                touch = min(o["y_max"], b["y_max"]) - max(o["y_min"], b["y_min"]) > 1e-6
            if touch:
                nbrs[b["block_id"]].append(o["block_id"]); nbrs[o["block_id"]].append(b["block_id"])
    rows, feats = [], []
    for b in blocks:
        bid = b["block_id"]
        sc, yc = (b["s_min"] + b["s_max"]) / 2, (b["y_min"] + b["y_max"]) / 2
        cx, cy, cz, nx, nz = g.to_xyz(np.array([sc]), np.array([yc]))
        cs = [(b["s_min"], b["y_min"]), (b["s_min"], b["y_max"]), (b["s_max"], b["y_max"]), (b["s_max"], b["y_min"])]
        X, Yc, Z, _, _ = g.to_xyz(np.array([p[0] for p in cs]), np.array([p[1] for p in cs]))
        sp = [s for s in spalls if s["block_id"] == bid]
        in_def = sorted({d["id"] for d in defs
                         if np.hypot(np.clip(d["s"], b["s_min"], b["s_max"]) - d["s"],
                                     np.clip(d["y"], b["y_min"], b["y_max"]) - d["y"]) < CFG["deformation_diameter"] / 2})
        row = dict(
            block_id=bid, label=b["label"], course=b["course"], index_in_course=b["index_in_course"],
            zone=str(g.zone(sc)), truncated=int(b["truncated"]),
            s_min=round(b["s_min"], 4), s_max=round(b["s_max"], 4),
            y_min=round(b["y_min"], 4), y_max=round(b["y_max"], 4),
            height_m=round(b["s_max"] - b["s_min"], 4), length_m=round(b["y_max"] - b["y_min"], 4),
            centre_x=round(cx[0], 4), centre_y=round(cy[0], 4), centre_z=round(cz[0], 4),
            normal_x=round(-nx[0], 4), normal_y=0.0, normal_z=round(-nz[0], 4),   # normal pointing into tunnel
            **{f"c{i}_{ax}": round(float(v[i]), 4) for i in range(4) for ax, v in (("x", X), ("y", Yc), ("z", Z))},
            neighbours=";".join(map(str, sorted(nbrs[bid]))),
            n_face_points=int(counts[bid]), n_adjacent_joint_points=int(jcounts[bid]),
            gt_spall_id=sp[0]["spall_id"] if sp else -1,
            gt_spall_type=sp[0]["type"] if sp else "",
            gt_deformation_ids=";".join(map(str, in_def)),
            gt_face_offset_mm=round(b["gt_face_offset_mm"], 2),
            gt_tilt_s=round(b["gt_tilt_s"], 4), gt_tilt_y=round(b["gt_tilt_y"], 4),
            gt_pillow_mm=round(b["gt_pillow_mm"], 2),
        )
        rows.append(row)
        feats.append(dict(type="Feature",
                          geometry=dict(type="Polygon", coordinates=[[[p[1], p[0]] for p in cs + cs[:1]]]),
                          properties={k: row[k] for k in ("block_id", "label", "course", "zone", "truncated",
                                                           "n_face_points", "gt_spall_id", "gt_deformation_ids")}))
    with open(OUT / "block_map.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(OUT / "block_map.geojson", "w") as fh:
        json.dump(dict(type="FeatureCollection",
                       name="masonry_blocks_unrolled (x = chainage y [m], y = perimeter s [m] from left wall foot)",
                       features=feats), fh)

    # ---------------- ground truth
    for d in defs:
        x, y, z, nx, nz = g.to_xyz(np.array([d["s"]]), np.array([d["y"]]))
        d.update(zone=str(g.zone(d["s"])), centre_x=round(x[0], 4), centre_y=round(y[0], 4), centre_z=round(z[0], 4),
                 diameter_m=CFG["deformation_diameter"], depth_mm=CFG["deformation_depth_mm"],
                 profile="cosine bell, displaced into the lining (away from tunnel space)",
                 blocks_affected=[r["block_id"] for r in rows if str(d["id"]) in r["gt_deformation_ids"].split(";")])
    for s in spalls:
        x, y, z, _, _ = g.to_xyz(np.array([s["centre_s"]]), np.array([s["centre_y"]]))
        s.update(centre_x=round(x[0], 4), centre_z=round(z[0], 4))
        for k in ("harm_amp", "harm_phase", "rough_phase"):
            s.pop(k)
    gt = dict(
        geometry=dict(type="vertical walls + semicircular arch", half_width_m=g.hw, wall_height_m=g.H,
                      arch_radius_m=g.R, crown_height_m=g.H + g.R, length_m=g.L,
                      developed_perimeter_m=round(g.S, 4), s_springing_left=g.s_arch0,
                      s_springing_right=round(g.s_arch1, 4)),
        n_points=int(a.size), n_lining_points=int(lin["x"].size), n_road_points=int(road["x"].size),
        n_blocks=len(blocks), n_courses=len(course_edges) - 1,
        deformations=defs, spalls=spalls,
    )
    with open(OUT / "defects_ground_truth.json", "w") as fh:
        json.dump(gt, fh, indent=2, default=float)
    with open(OUT / "config_used.json", "w") as fh:
        json.dump(CFG, fh, indent=2)

    print(f"points: {a.size:,} (lining {lin['x'].size:,}, road {road['x'].size:,})")
    print(f"  face {face.sum():,}  joint {(P['cls'] == CLASS_JOINT).sum():,}")
    print(f"blocks: {len(blocks)} in {len(course_edges) - 1} courses; face pts/block median {int(np.median(counts))}")
    print(f"deformations: {len(defs)}  spalls: {len(spalls)}")
    for s in spalls:
        print(f"  spall {s['spall_id']:2d} {s['block_label']} {s['type']:6s} area {s['area_m2']:.3f} m2 "
              f"max {s['max_depth_mm_realised']} mm vol {s['volume_litre']} l")


if __name__ == "__main__":
    main()
