"""Export the extrapolated field to a ParaView-ready VTK XML file.

The exporter writes a **VTK StructuredGrid** (``.vts``) on a regular Cartesian
grid covering the solution domain, with one value per grid point:

* vector ``B`` and its Cartesian components ``Bx, By, Bz``;
* spherical components ``Br, Bt, Bp`` (about the global origin);
* ``mask`` (1 = valid coronal point, 0 = inside a star or outside the source
  surface) and ``region`` (-1 star, 0 corona, 1 inner "waist", 2 outside
  ``R_ss``);
* global metadata in ``FieldData``: the two stellar centres, the two radii, the
  source-surface radius and ``r_min``.

Invalid points keep their coordinates but carry ``NaN`` field values and
``mask = 0`` so that ParaView thresholds/NaN handling shows only the physical
domain.  A JSON sidecar with the same metadata is written next to the ``.vts``
file.

The output is written in chunks of ``z`` planes, so memory use stays bounded
for large grids; appended-data offsets are computed analytically, which lets the
file be streamed without buffering the whole field.

Example
-------
>>> from binarypfss.export import export_vts
>>> export_vts(field, "runs/yygem/field.vts", spacing=0.1)
{'path': '...', 'grid_shape': (81, 81, 81), ...}
"""

from __future__ import annotations

import json
import os
import struct
import tempfile
import time
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["export_vts"]

_FLOAT = "Float64"


def _resolve_spacing(spacing) -> Tuple[float, float, float]:
    if np.isscalar(spacing):
        step = float(spacing)
        return step, step, step
    values = tuple(float(v) for v in spacing)
    if len(values) != 3:
        raise ValueError("spacing must be a scalar or a 3-tuple")
    return values


def _axis(lo: float, hi: float, step: float) -> np.ndarray:
    if step <= 0:
        raise ValueError("spacing must be positive")
    if hi <= lo:
        raise ValueError("extent maximum must exceed its minimum")
    n = int(np.floor((hi - lo) / step + 1e-9)) + 1
    return lo + step * np.arange(n)


def _field_chunk(field, xs, ys, zs, mask_stars, mask_outside):
    """Compute the six field components and the labels for one z-slab."""
    zg, yg, xg = np.meshgrid(zs, ys, xs, indexing="ij")
    pts = np.stack([xg, yg, zg], axis=-1).reshape(-1, 3)

    geometry = field.geometry
    # a grid point may sit exactly on a stellar centre (singular); nudge it,
    # the value is masked anyway
    eval_pts = pts.copy()
    for star in geometry.stars:
        coincident = np.linalg.norm(eval_pts - star.center[None, :],
                                    axis=1) < 1e-12
        if np.any(coincident):
            eval_pts[coincident] = star.center + np.array([1e-6, 0.0, 0.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        b = field.field(eval_pts)
    b = np.asarray(b, dtype=float)
    r = np.linalg.norm(pts, axis=1)

    with np.errstate(invalid="ignore", divide="ignore"):
        cost = np.where(r > 0, pts[:, 2] / r, 0.0)
        sint = np.sqrt(np.maximum(1.0 - cost ** 2, 0.0))
        phi = np.arctan2(pts[:, 1], pts[:, 0])
        cos_phi, sin_phi = np.cos(phi), np.sin(phi)
        br = b[:, 0] * sint * cos_phi + b[:, 1] * sint * sin_phi + b[:, 2] * cost
        bt = b[:, 0] * cost * cos_phi + b[:, 1] * cost * sin_phi - b[:, 2] * sint
        bp = -b[:, 0] * sin_phi + b[:, 1] * cos_phi
    br = np.where(r > 0, br, np.nan)
    bt = np.where(r > 0, bt, np.nan)
    bp = np.where(r > 0, bp, np.nan)

    star_label = np.full(pts.shape[0], -1, dtype=np.int8)
    inside_star = np.zeros(pts.shape[0], dtype=bool)
    for index, star in enumerate(geometry.stars):
        rho = np.linalg.norm(pts - star.center[None, :], axis=1)
        hit = rho <= star.radius
        inside_star |= hit
        star_label[hit & (star_label < 0)] = index
    outside = r > geometry.source_surface_radius
    waist = (r < geometry.r_min) & ~inside_star & ~outside

    region = np.zeros(pts.shape[0], dtype=np.int8)
    region = np.where(waist, 1, region).astype(np.int8)
    region = np.where(outside, 2, region).astype(np.int8)
    region = np.where(inside_star, -1, region).astype(np.int8)

    invalid = np.zeros(pts.shape[0], dtype=bool)
    if mask_stars:
        invalid |= inside_star
    if mask_outside:
        invalid |= outside

    for array in (b, br, bt, bp):
        array[invalid] = np.nan

    mask = (~invalid).astype(np.uint8)
    return pts, b, br, bt, bp, mask, region


def export_vts(field, path: str, spacing=0.1,
               extent: Optional[Sequence[Tuple[float, float]]] = None,
               mask_stars: bool = True, mask_outside: bool = True,
               write_metadata: bool = True,
               chunk_planes: Optional[int] = None) -> Dict[str, object]:
    """Write the solution to a VTK StructuredGrid (``.vts``) file.

    Parameters
    ----------
    field : PotentialField
        Solved model (see :class:`binarypfss.field.PotentialField`).
    path : str
        Output ``.vts`` path (parent directories are created).
    spacing : float or (3,) sequence
        Grid spacing in :math:`R_\\odot`.
    extent : ((xmin, xmax), (ymin, ymax), (zmin, zmax)), optional
        Grid extent in :math:`R_\\odot`; defaults to ``[-R_ss, R_ss]`` in all
        three directions.
    mask_stars, mask_outside : bool
        If true (default) points inside a star / outside the source surface
        are masked (``mask = 0``, field values ``NaN``).
    write_metadata : bool
        Also write a JSON sidecar (same stem, ``.json``).
    chunk_planes : int, optional
        Number of ``z`` planes per chunk (default: about two million points).

    Returns
    -------
    dict
        Summary with the output path, grid shape and metadata path.
    """
    geometry = field.geometry
    r_ss = float(geometry.source_surface_radius)
    if extent is None:
        extent = ((-r_ss, r_ss), (-r_ss, r_ss), (-r_ss, r_ss))
    dx, dy, dz = _resolve_spacing(spacing)
    xs = _axis(float(extent[0][0]), float(extent[0][1]), dx)
    ys = _axis(float(extent[1][0]), float(extent[1][1]), dy)
    zs = _axis(float(extent[2][0]), float(extent[2][1]), dz)
    nx, ny, nz = xs.size, ys.size, zs.size
    npoints = nx * ny * nz
    if chunk_planes is None:
        chunk_planes = max(1, min(nz, 2_000_000 // max(1, nx * ny)))

    point_arrays = [
        ("Points", 3, _FLOAT),
        ("B", 3, _FLOAT),
        ("Bx", 1, _FLOAT), ("By", 1, _FLOAT), ("Bz", 1, _FLOAT),
        ("Br", 1, _FLOAT), ("Bt", 1, _FLOAT), ("Bp", 1, _FLOAT),
        ("mask", 1, "UInt8"), ("region", 1, "Int8"),
    ]
    field_arrays = [
        ("star_centers", 3, 2, _FLOAT),
        ("star_radii", 1, 2, _FLOAT),
        ("source_surface_radius", 1, 1, _FLOAT),
        ("r_min", 1, 1, _FLOAT),
    ]

    itemsize = {_FLOAT: 8, "UInt8": 1, "Int8": 1}
    offsets: Dict[str, int] = {}
    cursor = 0
    for name, ncomp, ntuples, dtype in field_arrays:
        offsets[name] = cursor
        cursor += 8 + ncomp * ntuples * itemsize[dtype]
    for name, ncomp, dtype in point_arrays:
        offsets[name] = cursor
        cursor += 8 + npoints * ncomp * itemsize[dtype]

    extent_str = f"0 {nx - 1} 0 {ny - 1} 0 {nz - 1}"
    point_xml = "\n".join(
        f'        <DataArray type="{dtype}" Name="{name}"'
        + (f' NumberOfComponents="{ncomp}"' if ncomp > 1 else "")
        + f' format="appended" offset="{offsets[name]}"/>'
        for name, ncomp, dtype in point_arrays)
    field_xml = "\n".join(
        f'      <DataArray type="{dtype}" Name="{name}"'
        + (f' NumberOfComponents="{ncomp}"' if ncomp > 1 else "")
        + f' NumberOfTuples="{ntuples}"'
        + f' format="appended" offset="{offsets[name]}"/>'
        for name, ncomp, ntuples, dtype in field_arrays)
    header = f'''<?xml version="1.0"?>
<VTKFile type="StructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">
  <StructuredGrid WholeExtent="{extent_str}">
    <FieldData>
{field_xml}
    </FieldData>
    <Piece Extent="{extent_str}">
      <PointData Vectors="B">
{point_xml}
      </PointData>
      <CellData/>
      <Points>
        <DataArray type="{_FLOAT}" Name="Points" NumberOfComponents="3" format="appended" offset="{offsets["Points"]}"/>
      </Points>
    </Piece>
  </StructuredGrid>
  <AppendedData encoding="raw">
   _'''

    out_path = os.path.abspath(path)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    total_chunks = (nz + chunk_planes - 1) // chunk_planes

    with tempfile.TemporaryDirectory(prefix="binarypfss_vts_") as scratch:
        handles = {name: open(os.path.join(scratch, name), "wb")
                   for name, _, _ in point_arrays}
        try:
            for start in range(0, nz, chunk_planes):
                sl = slice(start, min(start + chunk_planes, nz))
                pts, b, br, bt, bp, mask, region = _field_chunk(
                    field, xs, ys, zs[sl], mask_stars, mask_outside)
                payloads = {
                    "Points": np.ascontiguousarray(
                        pts.reshape(-1, 3), dtype=np.float64).tobytes(),
                    "B": np.ascontiguousarray(b, dtype=np.float64).tobytes(),
                    "Bx": np.ascontiguousarray(b[:, 0], dtype=np.float64).tobytes(),
                    "By": np.ascontiguousarray(b[:, 1], dtype=np.float64).tobytes(),
                    "Bz": np.ascontiguousarray(b[:, 2], dtype=np.float64).tobytes(),
                    "Br": np.ascontiguousarray(br, dtype=np.float64).tobytes(),
                    "Bt": np.ascontiguousarray(bt, dtype=np.float64).tobytes(),
                    "Bp": np.ascontiguousarray(bp, dtype=np.float64).tobytes(),
                    "mask": np.ascontiguousarray(mask, dtype=np.uint8).tobytes(),
                    "region": np.ascontiguousarray(region, dtype=np.int8).tobytes(),
                }
                for name, data in payloads.items():
                    handles[name].write(data)
        finally:
            for handle in handles.values():
                handle.close()

        field_values = {
            "star_centers": np.asarray(
                [component for star in geometry.stars
                 for component in star.center], dtype=np.float64),
            "star_radii": np.asarray([star.radius for star in geometry.stars],
                                     dtype=np.float64),
            "source_surface_radius": np.asarray([r_ss], dtype=np.float64),
            "r_min": np.asarray([geometry.r_min], dtype=np.float64),
        }

        with open(out_path, "wb") as out:
            out.write(header.encode("ascii"))
            for name, ncomp, ntuples, dtype in field_arrays:
                payload = np.ascontiguousarray(field_values[name],
                                               dtype=np.float64).tobytes()
                out.write(struct.pack("<Q", len(payload)))
                out.write(payload)
            for name, ncomp, dtype in point_arrays:
                nbytes = npoints * ncomp * itemsize[dtype]
                out.write(struct.pack("<Q", nbytes))
                with open(os.path.join(scratch, name), "rb") as src:
                    while True:
                        block = src.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
            out.write(b"\n  </AppendedData>\n</VTKFile>\n")

    summary: Dict[str, object] = {
        "path": out_path,
        "bytes": os.path.getsize(out_path),
        "grid_shape": [nx, ny, nz],
        "spacing": [dx, dy, dz],
        "extent": [[float(a), float(b)] for a, b in extent],
        "n_chunks": total_chunks,
        "arrays": [name for name, _, _ in point_arrays],
        "field_data": [name for name, *_ in field_arrays],
        "masked_stars": bool(mask_stars),
        "masked_outside": bool(mask_outside),
        "metadata_path": None,
    }
    if write_metadata:
        metadata_path = os.path.splitext(out_path)[0] + ".json"
        metadata = {
            "format": "VTK StructuredGrid (.vts)",
            "file": os.path.basename(out_path),
            "units": {"length": "R_sun", "magnetic_field": "G"},
            "grid": {
                "origin": [float(xs[0]), float(ys[0]), float(zs[0])],
                "spacing": [dx, dy, dz],
                "shape": [int(nx), int(ny), int(nz)],
            },
            "stars": [
                {"name": str(star.name),
                 "center": [float(v) for v in star.center],
                 "radius": float(star.radius)}
                for star in geometry.stars
            ],
            "source_surface_radius": r_ss,
            "r_min": float(geometry.r_min),
            "arrays": {
                "B": "vector (Bx, By, Bz), G",
                "Bx, By, Bz": "global Cartesian components, G",
                "Br, Bt, Bp": "global spherical components, G (NaN on the z axis at r=0)",
                "mask": "1 = valid coronal point, 0 = masked",
                "region": "-1 star, 0 corona, 1 inner waist (r<r_min), 2 outside R_ss",
            },
            "field_data": {
                "star_centers": "x1, y1, z1, x2, y2, z2 (R_sun)",
                "star_radii": "R1, R2 (R_sun)",
                "source_surface_radius": "R_sun",
                "r_min": "R_sun",
            },
            "method": field.result.method,
            "config": field.result.config.to_dict(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2, ensure_ascii=False)
        summary["metadata_path"] = metadata_path
    return summary
