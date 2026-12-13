"""Three-dimensional rendering of the binary magnetosphere.

The output mimics the reference figure: a black background, two shaded stellar
spheres textured with the radial-field magnetograms, thin field lines and the
inter-star connecting field lines highlighted in cyan.  Rendering is done with a
small orthographic painter's algorithm on top of matplotlib: spheres are
textured images of their visible hemispheres and each polyline is split into
visible runs so that lines behind a star are correctly occluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize, to_rgb  # noqa: E402

__all__ = ["Camera", "plot_magnetogram_comparison", "render_scene"]

_CONNECTING_COLOUR = "#2ed8c9"   # cyan: star-to-star
_OPEN_COLOUR = "#6fa8ff"        # blue: reaches the source surface
_CLOSED_COLOUR = "#f2a541"      # orange: returns to the same star
_DEFAULT_COLOUR = "#d8cb55"


@dataclass
class Camera:
    """Orthographic camera defined by azimuth/elevation of the view point."""

    azimuth_deg: float = -90.0
    elevation_deg: float = 0.0

    @property
    def direction(self) -> np.ndarray:
        a = np.deg2rad(self.azimuth_deg)
        e = np.deg2rad(self.elevation_deg)
        return np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    @property
    def right(self) -> np.ndarray:
        k = self.direction
        r = np.cross(np.array([0.0, 0.0, 1.0]), k)
        return r / np.linalg.norm(r)

    @property
    def up(self) -> np.ndarray:
        return np.cross(self.direction, self.right)

    def project(self, points: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pts = np.atleast_2d(points)
        sx = pts @ self.right
        sy = pts @ self.up
        depth = -(pts @ self.direction)      # smaller = closer to the camera
        return sx, sy, depth


def _sphere_image(star, camera: Camera, n_pix: int = 640,
                  vmin: float = 1.0, vmax: float = 1.0,
                  colormap: str = "coolwarm",
                  light: Sequence[float] = (-0.35, -0.80, 0.45),
                  base_gray: float = 0.58, texture_strength: float = 0.60,
                  supersample: int = 2) -> np.ndarray:
    """RGBA image of the visible hemisphere of one star."""
    radius = float(star.radius)
    n = int(n_pix) * int(supersample)
    lin = np.linspace(-radius, radius, n)
    sx, sy = np.meshgrid(lin, lin)
    rr = sx ** 2 + sy ** 2
    inside = rr <= radius ** 2
    zz = np.sqrt(np.maximum(radius ** 2 - rr, 0.0))

    right = camera.right
    up = camera.up
    k = camera.direction
    # near-hemisphere points in global coordinates
    px = star.center[0] + sx * right[0] + sy * up[0] + zz * k[0]
    py = star.center[1] + sx * right[1] + sy * up[1] + zz * k[1]
    pz = star.center[2] + sx * right[2] + sy * up[2] + zz * k[2]
    nx, ny, nz = (px - star.center[0]) / radius, (py - star.center[1]) / radius, \
        (pz - star.center[2]) / radius
    lat = np.arcsin(np.clip(nz, -1.0, 1.0))
    lon = np.arctan2(ny, nx) - np.deg2rad(getattr(star, "map_rotation_deg", 0.0))

    texture = _map_texture(star.magnetogram, lat, lon)
    cmap = plt.get_cmap(colormap)
    norm = Normalize(vmin=-vmax, vmax=vmax)
    colour = cmap(norm(np.clip(texture, -vmax, vmax)))[..., :3]

    light_dir = np.asarray(light, dtype=float)
    light_dir /= np.linalg.norm(light_dir)
    shade = np.clip(nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2], 0, 1)
    shade = 0.58 + 0.42 * shade
    base = np.array([base_gray, base_gray, base_gray])
    rgb = base[None, None, :] * (1.0 - texture_strength) \
        + colour * texture_strength
    rgb = rgb * shade[..., None]
    alpha = inside.astype(float)
    rgba = np.dstack([np.clip(rgb, 0, 1), alpha])
    rgba[~inside] = 0.0
    if supersample > 1:
        rgba = rgba.reshape(n_pix, supersample, n_pix, supersample, 4).mean(axis=(1, 3))
    return rgba


def _map_texture(magnetogram, lat_rad: np.ndarray, lon_rad: np.ndarray) -> np.ndarray:
    """Bilinear interpolation of the stored lon/lat grid (periodic in lon)."""
    lat_deg = np.rad2deg(lat_rad)
    lon_deg = np.mod(np.rad2deg(lon_rad), 360.0)
    lat0 = float(magnetogram.latitude_deg[0])
    lon0 = float(magnetogram.longitude_deg[0])
    dlat = float(np.diff(magnetogram.latitude_deg).mean())
    dlon = float(np.diff(magnetogram.longitude_deg).mean())
    fj = np.clip((lat_deg - lat0) / dlat, 0, magnetogram.values.shape[0] - 1.001)
    fi = (lon_deg - lon0) / dlon
    fi = np.mod(fi, magnetogram.values.shape[1])
    j0 = np.floor(fj).astype(int)
    i0 = np.floor(fi).astype(int)
    tj = fj - j0
    ti = fi - i0
    j1 = np.minimum(j0 + 1, magnetogram.values.shape[0] - 1)
    i1 = np.mod(i0 + 1, magnetogram.values.shape[1])
    v = magnetogram.values
    return ((1 - tj) * (1 - ti) * v[j0, i0] + (1 - tj) * ti * v[j0, i1]
            + tj * (1 - ti) * v[j1, i0] + tj * ti * v[j1, i1])


def _visible_runs(sx, sy, depth, stars, camera: Camera, pad: float = 0.0):
    """Split a projected polyline into visible runs.

    Returns a list of ``(slice, in_front)`` tuples; ``in_front`` marks runs
    closer to the camera than the stellar surface (drawn after the spheres).
    """
    hidden = np.zeros(sx.size, dtype=bool)
    front = np.zeros(sx.size, dtype=bool)
    for star in stars:
        cx, cy, cdepth = camera.project(star.center[None, :])
        dx = sx - cx[0]
        dy = sy - cy[0]
        rr = dx ** 2 + dy ** 2
        disk = rr <= (star.radius + pad) ** 2
        zz = np.sqrt(np.maximum(star.radius ** 2 - rr, 0.0))
        is_hidden = disk & (depth > cdepth[0] - zz)
        hidden |= is_hidden
        front |= disk & ~is_hidden
    visible = ~hidden
    runs = []
    n = sx.size
    i = 0
    while i < n:
        if not visible[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and visible[j + 1]:
            j += 1
        runs.append((slice(i, j + 1), bool(front[i:j + 1].any())))
        i = j + 1
    return runs


def render_scene(field, lines, outfile: str,
                 camera: Camera = Camera(),
                 connecting_colour: str = _CONNECTING_COLOUR,
                 open_colour: str = _OPEN_COLOUR,
                 closed_colour: str = _CLOSED_COLOUR,
                 default_colour: str = _DEFAULT_COLOUR,
                 show_legend: bool = True,
                 line_width: float = 0.9,
                 alpha: float = 0.95,
                 figsize: Tuple[float, float] = (11.0, 8.5),
                 dpi: int = 300,
                 sphere_pixels: int = 700,
                 texture_percentile: float = 99.5,
                 xlim: Optional[Tuple[float, float]] = None,
                 zlim: Optional[Tuple[float, float]] = None,
                 hide_short_lines: float = 0.0) -> str:
    """Render spheres + field lines and save a PNG."""
    geometry = field.geometry
    stars = geometry.stars
    fig = plt.figure(figsize=figsize, dpi=dpi)
    fig.patch.set_facecolor("black")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor("black")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # ------------------------------------------------------------ field lines
    behind = []  # (depth, xy, colour, lw, alpha)
    front = []
    for line, cls in zip(lines.lines, lines.classes):
        if line.shape[0] < 2:
            continue
        if hide_short_lines > 0:
            length = np.sum(np.linalg.norm(np.diff(line, axis=0), axis=1))
            if length < hide_short_lines:
                continue
        sx, sy, depth = camera.project(line)
        if cls == "connecting":
            colour = connecting_colour
        elif cls == "open":
            colour = open_colour
        elif cls == "closed":
            colour = closed_colour
        else:
            colour = default_colour
        for sl, in_front in _visible_runs(sx, sy, depth, stars, camera):
            seg = np.column_stack([sx[sl], sy[sl]])
            if seg.shape[0] < 2:
                continue
            mean_depth = float(np.mean(depth[sl]))
            item = (mean_depth, seg, colour)
            (front if in_front else behind).append(item)

    def draw(items, lw, a):
        if not items:
            return
        items = sorted(items, key=lambda t: -t[0])
        for _, seg, colour in items:
            ax.add_collection(LineCollection([seg], colors=[colour],
                                             linewidths=lw, alpha=a,
                                             capstyle="round",
                                             joinstyle="round",
                                             antialiaseds=True))

    draw(behind, line_width, alpha)

    # ---------------------------------------------------------------- spheres
    finite = np.concatenate([np.asarray(l).ravel() for l in
                             [star.magnetogram.values for star in stars]])
    vmax = float(np.percentile(np.abs(finite), texture_percentile))
    vmax = max(vmax, 1e-6)
    for star in stars:
        rgba = _sphere_image(star, camera, n_pix=sphere_pixels, vmax=vmax)
        cx, cy, _ = camera.project(star.center[None, :])
        r = star.radius
        ax.imshow(rgba, extent=[cx[0] - r, cx[0] + r, cy[0] - r, cy[0] + r],
                  origin="lower", interpolation="bilinear", zorder=5)

    draw(front, line_width, alpha)

    if show_legend:
        from matplotlib.lines import Line2D
        handles = [
            Line2D([0], [0], color=connecting_colour, lw=2.0, label="connecting"),
            Line2D([0], [0], color=open_colour, lw=2.0, label="open"),
            Line2D([0], [0], color=closed_colour, lw=2.0, label="closed"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False,
                  fontsize=10, labelcolor="white")

    # ----------------------------------------------------------------- limits
    if xlim is None:
        span = max(abs(geometry.source_surface_radius) * 1.05, 1.0)
        xlim = (-span, span)
    if zlim is None:
        span = max(abs(geometry.source_surface_radius) * 0.8, 1.0)
        zlim = (-span, span)
    ax.set_xlim(*xlim)
    ax.set_ylim(*zlim)
    fig.savefig(outfile, facecolor="black", dpi=dpi)
    plt.close(fig)
    return outfile


def plot_magnetogram_comparison(magnetograms, outfile: str,
                                names: Optional[Sequence[str]] = None,
                                field=None,
                                figsize=None, dpi: int = 300,
                                cmap: str = "RdBu_r",
                                percentile: float = 99.5) -> Dict[str, object]:
    """Compare input magnetograms with the fitted stellar surface field.

    One row per star, three columns: input ``Br``, fitted ``Br`` and the
    residual (input minus fit).  Input and fit share one symmetric colour
    scale; the residual has its own symmetric scale.

    By default the fitted panel is the spherical-harmonic reconstruction of the
    map (:meth:`SphericalMagnetogram.evaluate`).  Pass a solved
    :class:`~binarypfss.field.PotentialField` as ``field`` to use the magnetic
    field at the stellar surface instead, ``B_r = B . n`` (the solver boundary
    condition, accurate to the solve residual).

    Parameters
    ----------
    magnetograms : SphericalMagnetogram or sequence of them
        Maps to compare (typically ``[star.magnetogram for star in stars]``).
    outfile : str
        Output PNG path (parent directories are created).
    names : sequence of str, optional
        Row labels (default: the magnetogram names).
    field : PotentialField, optional
        Solved field; when given, the fitted panel uses the surface ``B . n``
        of this solution instead of the harmonic map reconstruction.

    Returns
    -------
    dict
        ``{"figure": path, "source": "solved_field"|"fit",
        "stars": [{"name", "rms_G", "max_abs_G"}, ...]}``
    """
    if isinstance(magnetograms, (list, tuple)):
        maps = list(magnetograms)
    else:
        maps = [magnetograms]
    if not maps:
        raise ValueError("at least one magnetogram is required")
    if names is None:
        names = [str(getattr(m, "name", "") or "star_{}".format(i + 1))
                 for i, m in enumerate(maps)]
    names = [str(n) for n in names]
    if len(names) != len(maps):
        raise ValueError("names must match the number of magnetograms")
    stars = None
    if field is not None:
        stars = list(field.geometry.stars)
        if len(stars) != len(maps):
            raise ValueError("number of magnetograms must match the stars of field")

    rows = []
    for index, magnetogram in enumerate(maps):
        lat = np.asarray(magnetogram.latitude_deg, dtype=float)
        lon = np.asarray(magnetogram.longitude_deg, dtype=float)
        lat2, lon2 = np.meshgrid(lat, lon, indexing="ij")
        if field is None:
            fitted = np.asarray(
                magnetogram.evaluate(np.deg2rad(lat2).ravel(),
                                     np.deg2rad(lon2).ravel()),
                dtype=float).reshape(lat2.shape)
        else:
            star = stars[index]
            lat_rad = np.deg2rad(lat2)
            lon_rad = np.deg2rad(lon2)
            cos_lat = np.cos(lat_rad)
            units = np.stack([cos_lat * np.cos(lon_rad),
                              cos_lat * np.sin(lon_rad),
                              np.sin(lat_rad)], axis=-1)
            rotation = np.deg2rad(float(getattr(star, "map_rotation_deg", 0.0)))
            if rotation:
                cos_r, sin_r = np.cos(rotation), np.sin(rotation)
                x = units[..., 0].copy()
                y = units[..., 1].copy()
                units[..., 0] = cos_r * x - sin_r * y
                units[..., 1] = sin_r * x + cos_r * y
            flat_units = units.reshape(-1, 3)
            points = (np.asarray(star.center, dtype=float)[None, :]
                      + float(star.radius) * flat_units)
            surface_field = field.field(points)
            fitted = np.einsum("ij,ij->i", surface_field,
                               flat_units).reshape(lat2.shape)
        residual = np.asarray(magnetogram.values, dtype=float) - fitted
        rows.append((lat, lon, np.asarray(magnetogram.values, dtype=float),
                     fitted, residual))

    field_limit = max(float(np.percentile(np.abs(r[2]), percentile))
                      for r in rows)
    field_limit = max(field_limit, 1e-12)
    residual_limit = max(float(np.percentile(np.abs(r[4]), percentile))
                         for r in rows)
    residual_limit = max(residual_limit, 1e-12)
    field_norm = Normalize(vmin=-field_limit, vmax=field_limit)
    residual_norm = Normalize(vmin=-residual_limit, vmax=residual_limit)

    n = len(rows)
    if figsize is None:
        figsize = (12.0, 3.2 * n)
    figure, axes = plt.subplots(n, 3, figsize=figsize, squeeze=False)
    labels = ("Input $B_r$", "Fitted $B_r$", "Residual (input - fit)")
    summary = []
    for row, (magnetogram, (lat, lon, values, fitted, residual)) in enumerate(
            zip(maps, rows)):
        rms = float(np.sqrt(np.mean(residual ** 2)))
        max_abs = float(np.max(np.abs(residual)))
        summary.append({"name": names[row], "rms_G": rms, "max_abs_G": max_abs})
        panels = ((values, field_norm, "$B_r$ [G]"),
                  (fitted, field_norm, "$B_r$ [G]"),
                  (residual, residual_norm, "residual [G]"))
        for col, (array, norm, label) in enumerate(panels):
            axis = axes[row, col]
            mesh = axis.pcolormesh(lon, lat, array, cmap=cmap, norm=norm,
                                   shading="auto")
            axis.set_title("{}: {}  (RMS {:.3g} G)".format(
                names[row], labels[col], rms), fontsize=10)
            axis.set_xlabel("longitude [deg]")
            axis.set_ylabel("latitude [deg]")
            axis.set_aspect("auto")
            colorbar = figure.colorbar(mesh, ax=axis, pad=0.02)
            colorbar.set_label(label)
    figure.tight_layout()
    directory = os.path.dirname(os.path.abspath(outfile))
    if directory:
        os.makedirs(directory, exist_ok=True)
    figure.savefig(outfile, dpi=dpi, bbox_inches="tight")
    plt.close(figure)
    return {"figure": outfile,
            "source": "solved_field" if field is not None else "fit",
            "stars": summary}
