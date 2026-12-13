"""End-to-end example: YY Gem binary PFSS extrapolation.

The configuration reproduces the reference case: two stars with radii
``0.614`` and ``0.612`` R_sun at ``x = -1.956997565`` and ``+1.955830825``
R_sun, a common source surface at ``R = 4`` R_sun, expansion degree ``L = 12``
and input magnetograms of degree ``L_map = 10``.

The two YY Gem magnetograms are shipped with the package, so the example
runs out of the box.  Run with::

    binarypfss-yy-gem --outdir runs/yygem
    python -m binarypfss.examples.yy_gem --outdir runs/yygem
    python -m binarypfss.examples.yy_gem --smoke     # fast smoke test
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

DEFAULT_STARS = (
    dict(name="A", center=(-1.956997565, 0.0, 0.0), radius=0.614),
    dict(name="B", center=(1.955830825, 0.0, 0.0), radius=0.612),
)
DEFAULT_MAPS = {
    "A": "YY_Gem_A_Br_digitized_L10.fits",
    "B": "YY_Gem_B_Br_digitized_L10.fits",
}


def _save_lines(path: str, lines, starts, end_minus, end_plus, classes) -> None:
    flat = []
    offsets = [0]
    for line in lines:
        flat.append(np.asarray(line, dtype=float))
        offsets.append(offsets[-1] + line.shape[0])
    np.savez_compressed(
        path,
        points=np.vstack(flat) if flat else np.zeros((0, 3)),
        offsets=np.asarray(offsets, dtype=np.int64),
        starts=np.asarray(starts, dtype=np.int64),
        end_minus=np.asarray(end_minus, dtype=object),
        end_plus=np.asarray(end_plus, dtype=object),
        classes=np.asarray(classes, dtype=object),
    )


def run(input_dir: Optional[str] = None, outdir: str = "runs/yygem",
        method: str = "two_center", spacing: float = 0.2,
        lmax: int = 12, lmax_regular: int = 6,
        n_phi: int = 56, n_theta: int = 28,
        n_source_phi: int = 24, n_source_theta: int = 12,
        seeds_per_star: int = 180, step: float = 0.03,
        max_steps: int = 1000, render: bool = True,
        azimuth: float = -90.0, elevation: float = 0.0,
        sphere_pixels: int = 900, dpi: int = 300,
        figure_name: str = "fig01_yygem_fieldlines.png",
        smoke: bool = False) -> Dict[str, object]:
    """Run the full pipeline and return a summary dictionary."""
    if smoke:
        lmax = min(lmax, 6)
        lmax_regular = min(lmax_regular, 4)
        n_phi, n_theta = 24, 12
        n_source_phi, n_source_theta = 12, 6
        seeds_per_star = 6
        step = max(step, 0.1)
        max_steps = min(max_steps, 80)
        spacing = 1.0
        sphere_pixels = 180
        dpi = 80
    if input_dir is None:
        input_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "data")
    os.makedirs(outdir, exist_ok=True)
    figures_dir = os.path.join(outdir, "figures")
    os.makedirs(figures_dir, exist_ok=True)
    t_start = time.time()

    maps = {}
    for star in DEFAULT_STARS:
        path = os.path.join(input_dir, DEFAULT_MAPS[star["name"]])
        maps[star["name"]] = SphericalMagnetogram.from_fits(path)
    stars = tuple(
        Star(name=s["name"], center=s["center"], radius=s["radius"],
             magnetogram=maps[s["name"]])
        for s in DEFAULT_STARS
    )
    geometry = BinaryGeometry(stars=stars, source_surface_radius=4.0)
    config = ExtrapolationConfig(lmax=lmax, lmax_regular=lmax_regular,
                                 n_phi=n_phi, n_theta=n_theta,
                                 n_source_phi=n_source_phi,
                                 n_source_theta=n_source_theta)
    result = solve(geometry, config, method=method)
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
        "map_reconstruction_rms": {k: v.reconstruction_rms()
                                   for k, v in maps.items()},
        "field_lines": dict(lines.counts()),
        "field_line_lengths": {
            cls: float(np.median([np.sum(np.linalg.norm(np.diff(ln, axis=0),
                                                        axis=1))
                                  for ln in lines.by_class(cls)]))
            for cls in ("connecting", "open", "closed")
            if lines.by_class(cls)
        },
    }

    # sample diagnostics of the produced field
    rng = np.random.default_rng(20261213)
    dirs = rng.normal(size=(400, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    inner = dirs * rng.uniform(0.2, 1.2, size=(400, 1))
    outer = dirs * rng.uniform(1.6, 3.9, size=(400, 1))
    outer = outer[~field.inside_stars(outer)]
    summary["field_stats"] = {
        "inner_median_G": float(np.median(field.field_magnitude(inner))),
        "inner_max_G": float(field.field_magnitude(inner).max()),
        "outer_median_G": float(np.median(field.field_magnitude(outer))),
        "outer_max_G": float(field.field_magnitude(outer).max()),
        "divergence_rel_max": float(np.max(np.abs(field.divergence(outer[:16])))
                                    / max(1e-12, np.median(field.field_magnitude(outer[:16])) / 4.0)),
        "curl_rel_max": float(np.max(field.curl_magnitude(outer[:16]))
                              / max(1e-12, np.median(field.field_magnitude(outer[:16])) / 4.0)),
    }

    export = export_vtu(field, os.path.join(outdir, "field.vtu"),
                        spacing=spacing,
                        surface_resolution=(48, 24) if smoke else (360, 180))
    summary["export"] = {key: export[key] for key in
                         ("path", "grid_shape", "n_points", "n_cells", "surfaces")}
    summary["magnetogram_fit"] = plot_magnetogram_comparison(
        [stars[0].magnetogram, stars[1].magnetogram],
        os.path.join(figures_dir, "fig02_magnetogram_fit.png"),
        names=tuple(star.name for star in stars), field=field)

    _save_lines(os.path.join(outdir, "fieldlines.npz"), lines.lines, lines.starts,
                lines.end_minus, lines.end_plus, lines.classes)

    if render:
        figure = os.path.join(figures_dir, figure_name)
        render_scene(field, lines, figure, camera=Camera(azimuth, elevation),
                     figsize=(4.0, 3.0) if smoke else (11.0, 8.5),
                     dpi=dpi, sphere_pixels=sphere_pixels)
        summary["figure"] = figure

    summary["runtime_seconds"] = round(time.time() - t_start, 2)
    with open(os.path.join(outdir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None,
                        help="directory with the two FITS maps (default: packaged data)")
    parser.add_argument("--spacing", type=float, default=0.2,
                        help="VTU grid spacing in R_sun (default 0.2)")
    parser.add_argument("--outdir", default="runs/yygem")
    parser.add_argument("--method", default="two_center",
                        choices=["two_center", "origin"],
                        help="two_center (default) or origin (comparison)")
    parser.add_argument("--lmax", type=int, default=12)
    parser.add_argument("--lmax-regular", type=int, default=6)
    parser.add_argument("--seeds-per-star", type=int, default=180)
    parser.add_argument("--step", type=float, default=0.03)
    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--azimuth", type=float, default=-90.0)
    parser.add_argument("--elevation", type=float, default=0.0)
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--no-render", action="store_true")
    parser.add_argument("--smoke", action="store_true",
                        help="fast smoke test (coarse grid, few field lines)")
    args = parser.parse_args(argv)
    summary = run(input_dir=args.input_dir, outdir=args.outdir,
                  method=args.method, spacing=args.spacing,
                  smoke=args.smoke,
                  lmax=args.lmax, lmax_regular=args.lmax_regular,
                  seeds_per_star=args.seeds_per_star, step=args.step,
                  max_steps=args.max_steps, render=not args.no_render,
                  azimuth=args.azimuth, elevation=args.elevation, dpi=args.dpi)
    print(json.dumps({k: summary[k] for k in ("field_lines", "figure")},
                     ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
