"""Binary geometry: stellar centres, radii, surface sampling.

Conventions
-----------
* All lengths are in solar radii, all magnetic fields in gauss.
* Both stellar rotation axes are assumed parallel to the global ``z`` axis
  (the configuration of the reference case).  A per-star longitude offset
  ``map_rotation_deg`` rotates the magnetogram about that axis.
* The global spherical coordinates are ``r = |x|``, ``theta = arccos(z/r)``
  and ``phi = atan2(y, x)``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

__all__ = ["Star", "BinaryGeometry", "gauss_legendre_latitudes",
           "surface_sampling"]


def gauss_legendre_latitudes(n_theta: int) -> np.ndarray:
    """Latitudes (radians) of the ``n_theta`` Gauss–Legendre nodes in sin(lat)."""
    nodes, _ = np.polynomial.legendre.leggauss(int(n_theta))
    return np.arcsin(nodes)


def surface_sampling(center: np.ndarray, radius: float,
                     n_phi: int, n_theta: int,
                     rotation_deg: float = 0.0
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample points on a stellar surface.

    Returns
    -------
    points : (N, 3) global Cartesian coordinates
    normals : (N, 3) outward unit normals (= local radial direction)
    lat, lon : (N,) latitudes and (rotated) map longitudes in radians

    The flattening order is latitude-major, longitude-minor, i.e. the loop over
    latitude is the outer one and all longitudes of one latitude ring are
    contiguous, matching the order of the design-matrix rows.
    """
    center = np.asarray(center, dtype=float)
    lats = gauss_legendre_latitudes(n_theta)                 # (n_theta,)
    lons = 2.0 * np.pi * np.arange(int(n_phi)) / int(n_phi)  # (n_phi,)
    lat_grid = np.repeat(lats, int(n_phi))
    lon_grid = np.tile(lons, int(n_theta))
    cos_lat = np.cos(lat_grid)
    normals = np.column_stack([cos_lat * np.cos(lon_grid),
                               cos_lat * np.sin(lon_grid),
                               np.sin(lat_grid)])
    points = center[None, :] + float(radius) * normals
    lon_map = lon_grid - np.deg2rad(rotation_deg)
    return points, normals, lat_grid, lon_map


@dataclass
class Star:
    """A single star of the binary system."""

    name: str
    center: Sequence[float]
    radius: float
    map_rotation_deg: float = 0.0
    magnetogram: Optional[object] = None

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=float)
        if self.center.shape != (3,):
            raise ValueError("center must have three components")
        if self.radius <= 0:
            raise ValueError("radius must be positive")

    @property
    def distance_to_origin(self) -> float:
        return float(np.linalg.norm(self.center))

    def sample_surface(self, n_phi: int = 56, n_theta: int = 28):
        return surface_sampling(self.center, self.radius, n_phi, n_theta,
                                self.map_rotation_deg)


@dataclass
class BinaryGeometry:
    """Two stars plus the common source surface."""

    stars: Tuple[Star, Star]
    source_surface_radius: float
    regular_scale: Optional[float] = None

    def __post_init__(self) -> None:
        self.stars = tuple(self.stars)  # type: ignore[assignment]
        if len(self.stars) != 2:
            raise ValueError("exactly two stars are required")
        if self.source_surface_radius <= 0:
            raise ValueError("source surface radius must be positive")
        if self.regular_scale is None:
            self.regular_scale = self.source_surface_radius

    # ------------------------------------------------------------------ props
    @property
    def r_min(self) -> float:
        """Radius of the sphere that encloses both stars (validity radius)."""
        return float(min(np.linalg.norm(s.center) - s.radius
                         for s in self.stars))

    @property
    def separation(self) -> float:
        return float(np.linalg.norm(self.stars[0].center - self.stars[1].center))

    def source_surface_points(self, n_phi: int = 24, n_theta: int = 12,
                              radius: Optional[float] = None):
        """Points on the outer source sphere (uniform in longitude)."""
        radius = self.source_surface_radius if radius is None else radius
        lats = gauss_legendre_latitudes(n_theta)
        lons = 2.0 * np.pi * np.arange(int(n_phi)) / int(n_phi)
        lat_grid = np.repeat(lats, int(n_phi))
        lon_grid = np.tile(lons, int(n_theta))
        cos_lat = np.cos(lat_grid)
        normals = np.column_stack([cos_lat * np.cos(lon_grid),
                                   cos_lat * np.sin(lon_grid),
                                   np.sin(lat_grid)])
        return radius * normals, normals

    def describe(self) -> dict:
        return {
            "stars": [{"name": s.name,
                       "center": [float(v) for v in s.center],
                       "radius": float(s.radius),
                       "map_rotation_deg": float(s.map_rotation_deg)}
                      for s in self.stars],
            "source_surface_radius": float(self.source_surface_radius),
            "separation": self.separation,
            "r_min": self.r_min,
        }
