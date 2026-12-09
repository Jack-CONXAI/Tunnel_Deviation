"""Design geometry of the mock tunnel and the unrolled (s, y) lining coordinate system.

Coordinate system (metres)
    x : across the tunnel, 0 on the centreline, + to the right looking in +y
    y : along the tunnel, 0 .. length (chainage within the section)
    z : up, 0 at the foot of the side walls

Profile: vertical side walls (x = +-half_width, 0 <= z <= wall_height) carrying a
semicircular arch of radius = half_width centred at (0, wall_height).

Unrolled lining coordinate s: arc length around the intrados, starting at the foot
of the left wall (s = 0), up the left wall, over the crown, down the right wall
(s = S). (s, y) is an isometric unrolling of the design surface, so distances and
areas measured in (s, y) are true distances and areas on the lining.

d: deviation from the design surface along its outward normal (+ = into the lining,
away from the tunnel space; a depression or material loss is positive).
"""
from __future__ import annotations

import numpy as np


class TunnelGeometry:
    def __init__(self, half_width: float = 2.5, wall_height: float = 2.0, length: float = 10.0):
        self.hw = float(half_width)
        self.R = float(half_width)  # semicircular arch springing from the walls
        self.H = float(wall_height)
        self.L = float(length)
        self.s_arch0 = self.H                      # springing, left
        self.s_arch1 = self.H + np.pi * self.R     # springing, right
        self.S = 2 * self.H + np.pi * self.R       # total developed perimeter
        self.s_crown = self.S / 2

    # ------------------------------------------------------------------ forward
    def to_xyz(self, s, y, d=0.0):
        """Map unrolled lining coords (s, y) plus outward deviation d to (x, y, z).
        Returns x, y, z and the outward unit normal (nx, nz) of the design surface."""
        s = np.asarray(s, dtype=float)
        y = np.asarray(y, dtype=float)
        d = np.broadcast_to(np.asarray(d, dtype=float), s.shape)
        x0 = np.empty_like(s); z0 = np.empty_like(s)
        nx = np.empty_like(s); nz = np.empty_like(s)

        left = s <= self.s_arch0
        right = s >= self.s_arch1
        arch = ~(left | right)

        x0[left], z0[left], nx[left], nz[left] = -self.hw, s[left], -1.0, 0.0
        x0[right], z0[right], nx[right], nz[right] = self.hw, self.S - s[right], 1.0, 0.0
        th = np.pi - (s[arch] - self.s_arch0) / self.R
        nx[arch], nz[arch] = np.cos(th), np.sin(th)
        x0[arch] = self.R * nx[arch]
        z0[arch] = self.H + self.R * nz[arch]
        return x0 + d * nx, y.copy(), z0 + d * nz, nx, nz

    # ------------------------------------------------------------------ inverse
    def to_unrolled(self, x, y, z):
        """Project measured points onto the design surface: returns (s, y, d).
        Valid for lining points (not the road)."""
        x = np.asarray(x, dtype=float); z = np.asarray(z, dtype=float)
        s = np.empty_like(x); d = np.empty_like(x)
        wall = z <= self.H
        lw = wall & (x < 0)
        rw = wall & (x >= 0)
        s[lw], d[lw] = z[lw], -x[lw] - self.hw
        s[rw], d[rw] = self.S - z[rw], x[rw] - self.hw
        a = ~wall
        th = np.arctan2(z[a] - self.H, x[a])
        s[a] = self.s_arch0 + (np.pi - th) * self.R
        d[a] = np.hypot(x[a], z[a] - self.H) - self.R
        return s, np.asarray(y, dtype=float).copy(), d

    def zone(self, s):
        s = np.asarray(s)
        return np.where(s < self.s_arch0, "left_wall", np.where(s > self.s_arch1, "right_wall", "arch"))
