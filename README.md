# Tunnel Deviation

A static web dashboard for a masonry-lined, single-lane road tunnel. It shows the point cloud against the ideal (design) surface, with deviation heat maps, measurement tools, cross-sections every 5 m, a longitudinal profile and a map of the masonry blocks. The scan is **synthetic**: no real tunnel was scanned.

It reuses the streaming octree point cloud renderer from the Aldar scan viewer (`js/pointcloud.js`, extended with per-point deviation attributes) and the Conxai dashboard theme (`css/conxai.css`).

## Run it

```bash
python3 -m http.server 8000
```

Open <http://localhost:8000/>. Any static host works, including GitHub Pages: Settings › Pages › Deploy from branch › `main` / root. Browsers block the data loading from `file://`.

| URL | Opens |
|---|---|
| `#/viewer` | 3D deviation viewer |
| `#/sections/70` | Cross-section at Ch 70 and the longitudinal profile |
| `#/blocks` | Unrolled block map |
| `#/data` | Data, method and downloads |

## The tunnel

| | |
|---|---|
| Profile | 2.0 m vertical walls and a semicircular arch, R 2.5 m: 5.0 m span, 4.5 m to the crown |
| Alignment, 100 m | 0–30 straight · 30–55 left-hand curve R 250 m · 55–70 straight · 70–100 right-hand curve R 300 m |
| Point spacing | 5 cm along the whole tunnel; **2 cm detail scan at Ch 10–20** (the original 10 m mock section, embedded unchanged) |
| Masonry | about 0.30 × 0.35–0.60 m blocks in running bond, with 15 mm joints recessed 12 mm; 890 blocks mapped in the detail scan |
| Local defects (detail scan) | 5 deformations, 50 cm Ø × 50 mm deep; 14 spalls on individual blocks |
| **Squeezed zone, Ch 55–85** | Crown drops 150 mm, and the walls move outward by up to 75 mm at the springings, fading to zero at the wall foot. Full movement over Ch 62.5–77.5, with 7.5 m cosine tapers. The zone spans both straight and curved alignment. |
| Points | 1,028,100, in a 7-level LOD octree, 17.5 MB |

Deviation is measured along the normal of the ideal surface: **+ outward** (behind the design surface, e.g. a depression or material loss), **− inward** (into the tunnel space, e.g. the dropped crown).

## Features

- **3D viewer**
  - Colour the point cloud by measured deviation, synthetic deviation (the ground truth), RGB, intensity, height, class (block face, mortar joint, road) or masonry block.
  - Toggle the **ideal surface model** and show it as a heat map (synthetic or measured deviation), plain or wireframe. Choose the heat-map scale between ±10 and ±150 mm.
  - Crop by chainage, cut away the right half (this follows the curved alignment) and show **section rings every 5 m**.
- **Measure**: distance (D), height (vertical and horizontal offset, H), deviation at a point (P) and cross-section profile (X). Clicks snap to the nearest scan point.
- **Cross-sections & profile**
  - Step through the sections at **5 m spacing** with ← → (or open any chainage).
  - Each section is drawn against the ideal profile. Deviation can be exaggerated ×1 to ×50, and a shaded band between the ideal and as-scanned shape highlights it (red outward, blue inward).
  - The synthetic truth shape can be overlaid. Crown, springing and span-change readouts are given.
  - The **longitudinal profile** plots crown and springing movement along the 100 m.
- **Block map**: the unrolled lining, showing measured deviation, synthetic deviation or per-block analysis results. Click a block to inspect its own face points: a deviation mini-map, robust-fit results and the ground truth.

## Rebuild the data

```bash
cd tools
uv run --python 3.12 --with numpy python generate_tunnel.py        # 10 m, 2 cm detail scan + block map
uv run --python 3.12 --with numpy python analyse_blocks.py         # per-block analysis
uv run --python 3.12 --with numpy python generate_long_tunnel.py   # 100 m, 5 cm, curved, squeezed zone
cd .. && uv run --python 3.12 --with numpy python tools/build_web_data.py   # data/tunnel/ + downloads/
```

The generators are deterministic (fixed seeds). Their parameters are at the top of `generate_tunnel.py` (`CFG`), and `generate_long_tunnel.py` (`SQUEEZE`, `DETAIL`). The alignment is set in `alignment.py`.

## Layout

```
index.html, css/, js/         the dashboard (three.js from a CDN, no build step)
  js/pointcloud.js            LOD octree renderer (from the Aldar viewer) + deviation shading
  js/tunnel.js                profile + alignment geometry, ideal surface model, heat maps
  js/measure.js               measurement tools
  js/section.js               cross-section and longitudinal profile charts
data/tunnel/                  octree nodes, deviation grids, block map, ground truth
downloads/                    PLY clouds, block map CSV, analysis CSV, ground truth JSON
tools/                        generators and the web data build
```
