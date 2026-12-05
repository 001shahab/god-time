"""Module 4. The Ark.

Transverse stability of a box-shaped hull.

Upright (small angles):
    KB = T / 2                     centre of buoyancy above the keel
    BM = B^2 / (12 T)              metacentric radius
    KM = KB + BM
    GM = KM - KG                   positive means stable upright

Large angles: the righting arm GZ is found from exact geometry. The rectangular
cross-section is cut by a tilted waterline placed so that the submerged area
stays equal to B T. GZ is the horizontal distance from the centre of gravity
to the centroid of the submerged part.

Lengths are in cubits unless a name ends in _m. Only the cross-section matters
for transverse stability, so GM and GZ do not depend on the length.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np

CUBIT_PRESETS = {"common": 0.4445, "eighteen_inch": 0.4572, "royal": 0.518}
BISECTION_STEPS = 60


def _clip_moments(breadth: np.ndarray, depth: np.ndarray, sin_t: np.ndarray,
                  cos_t: np.ndarray, level: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Area and first moments of the part of the rectangle below a tilted waterline.

    The rectangle has corners (+-B/2, 0) and (+-B/2, D) in hull coordinates
    (y to starboard, z up from the keel). The submerged part is where
    -y sin(theta) + z cos(theta) <= level. All inputs are arrays of one shape.
    Returns (area, area * y_centroid, area * z_centroid), using Green's theorem
    on the clipped outline.
    """
    half = breadth / 2.0
    ys = [-half, half, half, -half]
    zs = [np.zeros_like(depth), np.zeros_like(depth), depth, depth]
    signed = [-y * sin_t + z * cos_t - level for y, z in zip(ys, zs)]

    area2 = np.zeros_like(level)
    moment_y = np.zeros_like(level)
    moment_z = np.zeros_like(level)
    exit_y = np.zeros_like(level)
    exit_z = np.zeros_like(level)
    entry_y = np.zeros_like(level)
    entry_z = np.zeros_like(level)
    crossed = np.zeros(level.shape, dtype=bool)

    for i in range(4):
        j = (i + 1) % 4
        s1, s2 = signed[i], signed[j]
        in1, in2 = s1 <= 0.0, s2 <= 0.0
        denom = s1 - s2
        t = np.divide(s1, denom, out=np.zeros_like(s1), where=denom != 0.0)
        # The kept piece of this edge runs from parameter ta to tb.
        ta = np.where(in1, 0.0, t)
        tb = np.where(in2, 1.0, t)
        keep = in1 | in2
        dy, dz = ys[j] - ys[i], zs[j] - zs[i]
        ay, az = ys[i] + ta * dy, zs[i] + ta * dz
        by, bz = ys[i] + tb * dy, zs[i] + tb * dz
        cross = np.where(keep, ay * bz - by * az, 0.0)
        area2 += cross
        moment_y += (ay + by) * cross
        moment_z += (az + bz) * cross
        leaving = in1 & ~in2
        entering = ~in1 & in2
        exit_y = np.where(leaving, by, exit_y)
        exit_z = np.where(leaving, bz, exit_z)
        entry_y = np.where(entering, ay, entry_y)
        entry_z = np.where(entering, az, entry_z)
        crossed |= leaving

    # Close the outline along the waterline, from the exit point to the entry point.
    cross = np.where(crossed, exit_y * entry_z - entry_y * exit_z, 0.0)
    area2 += cross
    moment_y += (exit_y + entry_y) * cross
    moment_z += (exit_z + entry_z) * cross
    return area2 / 2.0, moment_y / 6.0, moment_z / 6.0


def heeled_section(breadth: Any, depth: Any, draft: Any, kg: Any, angle_deg: Any
                   ) -> dict[str, np.ndarray]:
    """Exact righting arm of a box section at any heel angle.

    Inputs broadcast against each other. Returns arrays:
    gz (righting arm), level (height of the waterline along the tilted
    vertical), by and bz (centre of buoyancy in hull coordinates).
    """
    b, d, t, g, a = np.broadcast_arrays(*[np.asarray(v, dtype=float)
                                          for v in (breadth, depth, draft, kg, angle_deg)])
    theta = np.radians(a)
    sin_t, cos_t = np.sin(theta), np.cos(theta)
    target = b * t
    # The waterline level lies between the lowest and the highest corner.
    lo = -(b / 2.0) * np.abs(sin_t) + np.minimum(0.0, d * cos_t)
    hi = (b / 2.0) * np.abs(sin_t) + np.maximum(0.0, d * cos_t)
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2.0
        area, _, _ = _clip_moments(b, d, sin_t, cos_t, mid)
        too_low = area < target
        lo = np.where(too_low, mid, lo)
        hi = np.where(too_low, hi, mid)
    level = (lo + hi) / 2.0
    area, my, mz = _clip_moments(b, d, sin_t, cos_t, level)
    by, bz = my / area, mz / area
    # Horizontal direction in hull coordinates is (cos, sin). G sits at (0, KG).
    gz = by * cos_t + (bz - g) * sin_t
    return {"gz": gz, "level": level, "by": by, "bz": bz}


def wall_sided_gz(gm: float, bm: float, angle_deg: float) -> float:
    """The wall-sided formula: GZ = sin(theta) (GM + BM tan^2(theta) / 2)."""
    theta = math.radians(angle_deg)
    return math.sin(theta) * (gm + 0.5 * bm * math.tan(theta) ** 2)


def upright(breadth: float, depth: float, draft: float, kg: float) -> dict[str, float]:
    """Upright hydrostatics of the box section, in the units of the inputs."""
    kb = draft / 2.0
    bm = breadth ** 2 / (12.0 * draft)
    km = kb + bm
    return {
        "kb": kb,
        "bm": bm,
        "km": km,
        "kg": kg,
        "gm": km - kg,
        "deck_edge_angle": math.degrees(math.atan((depth - draft) / (breadth / 2.0))),
        "bilge_angle": math.degrees(math.atan(draft / (breadth / 2.0))),
        "kg_limit_fraction": km / depth,
    }


def vanishing_angle(angles: np.ndarray, gz: np.ndarray, gm: float, scale: float
                    ) -> float | None:
    """Angle at which the righting arm first falls to zero.

    Returns None when the hull is unstable upright (GM <= 0), and 90 when the
    arm is still positive, or zero within rounding, at 90 degrees.
    """
    if gm <= 0.0:
        return None
    tolerance = 1e-9 * scale
    for i in range(1, len(angles)):
        if gz[i] < -tolerance:
            a0, a1, g0, g1 = angles[i - 1], angles[i], gz[i - 1], gz[i]
            if g0 <= 0.0:
                return float(a0)
            return float(a0 + (a1 - a0) * g0 / (g0 - g1))
    return 90.0


def _curve(breadth: float, depth: float, draft: float, kg: float) -> dict[str, Any]:
    angles = np.arange(0.0, 91.0, 1.0)
    section = heeled_section(breadth, depth, draft, kg, angles)
    up = upright(breadth, depth, draft, kg)
    gz = section["gz"]
    peak = int(np.argmax(gz))
    return {
        "angles": angles,
        "gz": gz,
        "section": section,
        "upright": up,
        "max_gz": float(gz[peak]),
        "max_gz_angle": float(angles[peak]),
        "vanishing_angle": vanishing_angle(angles, gz, up["gm"], breadth),
    }


@lru_cache(maxsize=256)
def stability(length: float = 300.0, breadth: float = 50.0, depth: float = 30.0,
              draft: float = 15.0, cubit_m: float = 0.4445, kg_fraction: float = 0.5,
              density: float = 1025.0) -> dict[str, Any]:
    """Full stability report for the ark and for a cube of the same volume."""
    if not 0.0 < draft < depth:
        raise ValueError("The draft must be greater than zero and less than the depth.")
    kg = kg_fraction * depth
    ark = _curve(breadth, depth, draft, kg)
    up = ark["upright"]
    wall_limit = min(up["deck_edge_angle"], up["bilge_angle"])

    # A homogeneous cube with the same total volume, floating half submerged.
    side = (length * breadth * depth) ** (1.0 / 3.0)
    cube = _curve(side, side, side / 2.0, side / 2.0)

    volume_m3 = length * breadth * draft * cubit_m ** 3
    rows = []
    for i, angle in enumerate(ark["angles"]):
        within = angle <= wall_limit + 1e-9
        rows.append({
            "angle": float(angle),
            "gz_m": float(ark["gz"][i]) * cubit_m,
            "gz_cubits": float(ark["gz"][i]),
            "wall_sided_m": wall_sided_gz(up["gm"], up["bm"], float(angle)) * cubit_m
            if within else None,
            "cube_gz_m": float(cube["gz"][i]) * cubit_m,
            "level": float(ark["section"]["level"][i]),
            "by": float(ark["section"]["by"][i]),
            "bz": float(ark["section"]["bz"][i]),
        })
    return {
        "inputs": {"length": length, "breadth": breadth, "depth": depth, "draft": draft,
                   "cubit_m": cubit_m, "kg_fraction": kg_fraction, "density": density},
        "size_m": {"length": length * cubit_m, "breadth": breadth * cubit_m,
                   "depth": depth * cubit_m, "draft": draft * cubit_m},
        "displaced_volume_m3": volume_m3,
        "displacement_tonnes": volume_m3 * density / 1000.0,
        "kb": up["kb"], "bm": up["bm"], "km": up["km"], "kg": kg, "gm": up["gm"],
        "gm_m": up["gm"] * cubit_m,
        "deck_edge_angle": up["deck_edge_angle"],
        "wall_sided_limit": wall_limit,
        "kg_limit_fraction": up["kg_limit_fraction"],
        "stable_upright": up["gm"] > 0.0,
        "max_gz_m": ark["max_gz"] * cubit_m,
        "max_gz_angle": ark["max_gz_angle"],
        "vanishing_angle": ark["vanishing_angle"],
        "curve": rows,
        "cube": {
            "side": side,
            "side_m": side * cubit_m,
            "gm": cube["upright"]["gm"],
            "gm_m": cube["upright"]["gm"] * cubit_m,
            "max_gz_m": cube["max_gz"] * cubit_m,
            "max_gz_angle": cube["max_gz_angle"],
            "stable_upright": cube["upright"]["gm"] > 0.0,
        },
    }


LB_VALUES = tuple(float(3 + i) for i in range(8))          # 3 to 10
BD_VALUES = tuple(round(0.5 + 0.5 * i, 1) for i in range(8))   # 0.5 to 4


@lru_cache(maxsize=128)
def heatmap(length: float = 300.0, draft_fraction: float = 0.5, kg_fraction: float = 0.5,
            cubit_m: float = 0.4445) -> dict[str, Any]:
    """GM and the angle of vanishing stability over a grid of hull proportions.

    The length is held fixed. Breadth is length / (L:B) and depth is
    breadth / (B:D). Draft and KG are fixed fractions of the depth.
    """
    lb = np.array(LB_VALUES)
    bd = np.array(BD_VALUES)
    breadth = np.broadcast_to(length / lb[None, :], (len(bd), len(lb)))
    depth = breadth / bd[:, None]
    draft = draft_fraction * depth
    kg = kg_fraction * depth
    gm = draft / 2.0 + breadth ** 2 / (12.0 * draft) - kg
    angles = np.arange(0.0, 91.0, 1.0)
    section = heeled_section(breadth[..., None], depth[..., None], draft[..., None],
                             kg[..., None], angles[None, None, :])
    gz = section["gz"]
    avs: list[list[float | None]] = []
    for i in range(len(bd)):
        avs.append([vanishing_angle(angles, gz[i, j], float(gm[i, j]), float(breadth[i, j]))
                    for j in range(len(lb))])
    return {
        "length": length,
        "draft_fraction": draft_fraction,
        "kg_fraction": kg_fraction,
        "lb": list(LB_VALUES),
        "bd": list(BD_VALUES),
        "gm_m": (gm * cubit_m).tolist(),
        "vanishing_angle": avs,
    }
