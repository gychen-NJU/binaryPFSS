"""Magnetic field-line tracing and classification.

Field lines are integrated with a vectorised classical RK4 in arc length,
``dx/ds = +/- B/|B|``, starting from seeds just above the stellar surfaces.
Integration stops when a line hits a stellar surface, leaves the computational
domain (``r > r_stop``) or exhausts its step budget.  Each line is classified by
the pair of surfaces its two ends touch:

``connecting``
    one end on star 1 and the other on star 2 (the cyan bundle of the
    reference figure);
``closed``
    both ends on the same star (closed loops);
``open``
    at least one end leaves through the outer boundary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

__all__ = ["FieldLineSet", "trace_field_lines", "surface_seeds"]


@dataclass
class FieldLineSet:
    """Traced polylines plus their start/end classification."""

    lines: List[np.ndarray]
    starts: List[int]
    end_minus: List[str]
    end_plus: List[str]
    classes: List[str]
    step: float
    max_steps: int

    def __len__(self) -> int:
        return len(self.lines)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for cls in self.classes:
            out[cls] = out.get(cls, 0) + 1
        return out

    def by_class(self, name: str) -> List[np.ndarray]:
        return [ln for ln, cls in zip(self.lines, self.classes) if cls == name]

    def total_length(self) -> float:
        return float(sum(np.sum(np.linalg.norm(np.diff(ln, axis=0), axis=1))
                         for ln in self.lines))


def surface_seeds(n_per_star: int = 80, offset: float = 1.004,
                  distinct_poles: bool = True) -> List[np.ndarray]:
    """Fibonacci-sphere seed directions (unit vectors) for one star."""
    n = int(n_per_star)
    i = np.arange(n) + 0.5
    if distinct_poles:
        z = 1.0 - 2.0 * i / n
    else:
        z = np.cos(np.pi * i / n)
    r = np.sqrt(np.maximum(1.0 - z * z, 0.0))
    phi = np.pi * (1.0 + np.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z]) * offset


def _star_label(point: np.ndarray, geometry, tol: float = 2e-3) -> str:
    for star in geometry.stars:
        if np.linalg.norm(point - star.center) <= star.radius * (1.0 + tol) + 1e-6:
            return star.name
    return "outer"


def _integrate(field, seeds: np.ndarray, direction: int, step: float,
               max_steps: int, r_stop: float, geometry
               ) -> (np.ndarray, List[str], np.ndarray):
    """Vectorised RK4 in arc length for many lines at once."""
    n = seeds.shape[0]
    traj = np.full((max_steps + 1, n, 3), np.nan)
    traj[0] = seeds
    active = np.ones(n, dtype=bool)
    reasons: List[str] = ["max_steps"] * n

    def unit(b, norm):
        with np.errstate(invalid="ignore", divide="ignore"):
            return b / norm[:, None]

    for k in range(max_steps):
        if not np.any(active):
            break
        idx = np.flatnonzero(active)
        p = traj[k, idx]
        b1 = field.field(p)
        n1 = np.linalg.norm(b1, axis=1)
        # freeze lines whose field is (numerically) zero
        stuck = n1 < 1e-10
        if np.any(stuck):
            active[idx[stuck]] = False
            reasons_arr = np.asarray(reasons, dtype=object)
            reasons_arr[idx[stuck]] = "stagnated"
            reasons = list(reasons_arr)
        idx = idx[~stuck]
        if idx.size == 0:
            continue
        p = traj[k, idx]
        n1 = n1[~stuck]
        k1 = direction * unit(b1[~stuck], n1)
        b2 = field.field(p + 0.5 * step * k1)
        n2 = np.linalg.norm(b2, axis=1)
        k2 = direction * unit(b2, n2)
        b3 = field.field(p + 0.5 * step * k2)
        n3 = np.linalg.norm(b3, axis=1)
        k3 = direction * unit(b3, n3)
        b4 = field.field(p + step * k3)
        n4 = np.linalg.norm(b4, axis=1)
        k4 = direction * unit(b4, n4)
        new = p + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        good = np.all(np.isfinite(new), axis=1)
        new[~good] = p[~good]
        traj[k + 1, idx] = new

        # ------------------------------------------------------ termination
        inside = np.zeros(idx.size, dtype=bool)
        for star in geometry.stars:
            rho = np.linalg.norm(new - star.center[None, :], axis=1)
            inside |= rho <= star.radius * 1.0005
        outside = np.linalg.norm(new, axis=1) >= r_stop
        done = inside | outside | (~good)
        if np.any(done):
            reasons_arr = np.asarray(reasons, dtype=object)
            labels = np.asarray(["outer"] * idx.size, dtype=object)
            for star in geometry.stars:
                rho = np.linalg.norm(new - star.center[None, :], axis=1)
                labels[rho <= star.radius * 1.0005] = star.name
            labels[outside] = "outer"
            reasons_arr[idx[done]] = labels[done]
            reasons = list(reasons_arr)
            active[idx[done]] = False
    return traj, reasons, active


def trace_field_lines(field, n_per_star: int = 80, step: float = 0.02,
                      max_steps: int = 1200, r_stop: Optional[float] = None,
                      offset: float = 1.004) -> FieldLineSet:
    """Trace field lines from both stellar surfaces and classify them."""
    geometry = field.geometry
    r_stop = float(geometry.source_surface_radius) if r_stop is None else float(r_stop)
    directions = surface_seeds(n_per_star, offset=offset)
    seeds: List[np.ndarray] = []
    starts: List[int] = []
    for si, star in enumerate(geometry.stars):
        pts = star.center[None, :] + star.radius * directions
        seeds.append(pts)
        starts.extend([si] * pts.shape[0])
    seeds_arr = np.vstack(seeds)
    starts_arr = np.asarray(starts, dtype=int)

    traj_fwd, end_fwd, _ = _integrate(field, seeds_arr, +1, step, max_steps,
                                      r_stop, geometry)
    traj_bwd, end_bwd, _ = _integrate(field, seeds_arr, -1, step, max_steps,
                                      r_stop, geometry)

    lines: List[np.ndarray] = []
    classes: List[str] = []
    for i in range(seeds_arr.shape[0]):
        fwd = traj_fwd[:, i, :]
        bwd = traj_bwd[:, i, :]
        fwd = fwd[np.all(np.isfinite(fwd), axis=1)]
        bwd = bwd[np.all(np.isfinite(bwd), axis=1)]
        line = np.vstack([bwd[::-1], fwd[1:]]) if len(bwd) else fwd
        if line.shape[0] < 2:
            continue
        lines.append(line)
        start_name = geometry.stars[starts_arr[i]].name
        ends = {end_bwd[i], end_fwd[i], start_name}
        if {"A", "B"} <= ends:
            classes.append("connecting")
        elif end_bwd[i] == "outer" or end_fwd[i] == "outer":
            classes.append("open")
        else:
            classes.append("closed")
    return FieldLineSet(lines=lines,
                        starts=[int(s) for s in starts_arr],
                        end_minus=list(end_bwd),
                        end_plus=list(end_fwd),
                        classes=classes, step=step, max_steps=max_steps)
