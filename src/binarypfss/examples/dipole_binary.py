"""Example 1: two analytic dipole stars -> binary PFSS, figure and VTU.

The two magnetograms are analytic dipoles (no data files), the potential field
is extrapolated with the standard two-centre solver, field lines are traced and
rendered, and a ParaView bundle (``field.vtu`` plus the two stellar surface
``.vtp`` files) is written to the output directory.

Run with::

    python -m binarypfss.examples.dipole_binary --outdir runs/example_dipole
    python -m binarypfss.examples.dipole_binary --smoke
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List, Optional

import numpy as np

from ..export import export_vtu
from ..field import PotentialField
from ..geometry import BinaryGeometry, Star
from ..magnetogram import SphericalMagnetogram
from ..plots import Camera, plot_magnetogram_comparison, render_scene
from ..solver import ExtrapolationConfig, solve
from ..trace import trace_field_lines
from ._common import save_field_lines

LAT = np.arange(-89.5, 90.0, 1.0)
LON = np.arange(0.5, 360.0, 1.0)


def dipole_map(amplitude: float, tilt_deg: float) -> np.ndarray:
    """Radial field of a dipole tilted in the x-z plane (G, positive outward)."""
    lat, lon = np.meshgrid(np.deg2rad(LAT), np.deg2rad(LON), indexing="ij")
    tilt = np.deg2rad(tilt_deg)
    return amplitude * (np.cos(lat) * np.cos(lon) * np.cos(tilt)
                        + np.sin(lat) * np.sin(tilt))


def build_geometry() -> BinaryGeometry:
    """Two 0.6 R_sun stars at x = -1 and +1 R_sun with dipole maps."""
    def make_star(name, center, radius, amplitude, tilt):
        magnetogram = SphericalMagnetogram(
            latitude_deg=LAT, longitude_deg=LON,
            values=dipole_map(amplitude, tilt), lmax=2, name=name)
        return Star(name, center, radius, magnetogram=magnetogram)

    return BinaryGeometry(
        stars=(make_star("A", (-1.0, 0.0, 0.0), 0.6, +400.0, +20.0),
               make_star("B", (1.0, 0.0, 0.0), 0.6, -300.0, -35.0)),
        source_surface_radius=4.0)


def run(outdir: str = "runs/example_dipole", spacing: float = 0.2,
        lmax: int = 4, lmax_regular: int = 3,
        seeds_per_star: int = 80, step: float = 0.05, max_steps: int = 400,
        render: bool = True, azimuth: float = -90.0, elevation: float = 0.0,
        sphere_pixels: int = 900, dpi: int = 300,
        smoke: bool = False) -> Dict[str, object]:
    """Run the dipole example and return a summary dictionary."""
    if smoke:
        spacing = 1.0
        seeds_per_star = 6
        step = 0.1
        max_steps = 80
        sphere_pixels = 200
        dpi = 80
    os.makedirs(outdir, exist_ok=True)
    figures_dir = os.path.join(outdir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    started = time.time()

    geometry = build_geometry()
    config = ExtrapolationConfig(lmax=lmax, lmax_regular=lmax_regular)
    result = solve(geometry, config)
    field = PotentialField(result)
    lines = trace_field_lines(field, n_per_star=seeds_per_star, step=step,
                              max_steps=max_steps)

    summary: Dict[str, object] = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime_seconds": None,
        "geometry": geometry.describe(),
        "method": result.method,
        "config": config.to_dict(),
        "diagnostics": result.diagnostics,
        "field_lines": dict(lines.counts()),
    }

    save_field_lines(os.path.join(outdir, "fieldlines.npz"), lines.lines)
    export = export_vtu(field, os.path.join(outdir, "field.vtu"),
                        spacing=spacing,
                        surface_resolution=(48, 24) if smoke else (360, 180))
    summary["export"] = {key: export[key] for key in
                         ("path", "grid_shape", "n_points", "n_cells", "surfaces")}
    summary["magnetogram_fit"] = plot_magnetogram_comparison(
        [s.magnetogram for s in geometry.stars],
        os.path.join(figures_dir, "fig02_magnetogram_fit.png"),
        names=tuple(s.name for s in geometry.stars), field=field)

    if render:
        figure = os.path.join(figures_dir, "fig01_dipole_fieldlines.png")
        render_scene(field, lines, figure,
                     camera=Camera(azimuth, elevation),
                     figsize=(4.0, 3.0) if smoke else (11.0, 8.5),
                     dpi=dpi, sphere_pixels=sphere_pixels)
        summary["figure"] = figure

    summary["runtime_seconds"] = round(time.time() - started, 2)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", default="runs/example_dipole")
    parser.add_argument("--spacing", type=float, default=0.2,
                        help="VTU grid spacing in R_sun (default 0.2)")
    parser.add_argument("--lmax", type=int, default=4)
    parser.add_argument("--lmax-regular", type=int, default=3)
    parser.add_argument("--seeds-per-star", type=int, default=80)
    parser.add_argument("--step", type=float, default=0.05)
    parser.add_argument("--max-steps", type=int, default=400)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="fast smoke test (coarse grid, few field lines)")
    args = parser.parse_args(argv)
    summary = run(outdir=args.outdir, spacing=args.spacing, lmax=args.lmax,
                  lmax_regular=args.lmax_regular,
                  seeds_per_star=args.seeds_per_star, step=args.step,
                  max_steps=args.max_steps, render=not args.no_render,
                  dpi=args.dpi, smoke=args.smoke)
    print(json.dumps({key: summary[key] for key in
                      ("method", "field_lines", "runtime_seconds")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
