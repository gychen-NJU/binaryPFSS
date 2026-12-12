"""Digitised stellar magnetograms and their spherical-harmonic expansion.

The input maps are regular longitude–latitude grids of the radial field
``B_r`` (positive outward).  They are expanded in the same complex,
orthonormal spherical harmonics used by the extrapolation, so that the boundary
data can be evaluated at arbitrary surface points (Gauss–Legendre nodes,
field-line seeds, ...) without interpolation artefacts.

The FITS reader understands the headers produced for the YY Gem digitised maps
(``OBJECT``, ``RSTAR``, ``CENX/CENY/CENZ``, ``LMAX``, ``MONOPOLE``,
``MAPOFF``/``LONZERO``/``LONDIR``); other files only need the primary image.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np

from .harmonics import SolidHarmonics

__all__ = ["SphericalMagnetogram"]

_DEG = math.pi / 180.0


@dataclass
class SphericalMagnetogram:
    """Radial-field map on a regular lon/lat grid.

    Parameters
    ----------
    latitude_deg, longitude_deg : 1-D arrays of cell centres (degrees)
    values : (n_lat, n_lon) radial field in gauss, any ordering of axes that
        matches ``latitude_deg``/``longitude_deg``
    lmax : maximum degree used to represent (and evaluate) the map
    name : stellar label
    """

    latitude_deg: np.ndarray
    longitude_deg: np.ndarray
    values: np.ndarray
    lmax: int = 10
    name: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)
    _coeff: Optional[np.ndarray] = None
    _sh: Optional[SolidHarmonics] = None

    # ------------------------------------------------------------------ build
    def __post_init__(self) -> None:
        self.latitude_deg = np.asarray(self.latitude_deg, dtype=float)
        self.longitude_deg = np.asarray(self.longitude_deg, dtype=float)
        self.values = np.asarray(self.values, dtype=float)
        if self.values.shape != (self.latitude_deg.size,
                                 self.longitude_deg.size):
            raise ValueError("values shape does not match the coordinate axes")
        self.fit()

    @classmethod
    def from_fits(cls, path: str, lmax: Optional[int] = None) -> "SphericalMagnetogram":
        from astropy.io import fits

        with fits.open(path) as hdul:
            data = np.array(hdul[0].data, dtype=float, copy=True)
            hdr = hdul[0].header
            meta = {k: hdr[k] for k in hdr if not k.startswith(("NAXIS", "SIMPLE",
                                                               "EXTEND",
                                                               "BITPIX",
                                                               "CHECKSUM",
                                                               "DATASUM",
                                                               "HISTORY",
                                                               "COMMENT"))}
            # cell centres from the linear WCS keywords (1-based CRPIX)
            n_lon, n_lat = data.shape[1], data.shape[0]
            crpix1 = float(hdr.get("CRPIX1", 1.0))
            crval1 = float(hdr.get("CRVAL1", 0.5))
            cdelt1 = float(hdr.get("CDELT1", 1.0))
            crpix2 = float(hdr.get("CRPIX2", 1.0))
            crval2 = float(hdr.get("CRVAL2", -89.5))
            cdelt2 = float(hdr.get("CDELT2", 1.0))
            lon = crval1 + (np.arange(n_lon) + 1.0 - crpix1) * cdelt1
            lat = crval2 + (np.arange(n_lat) + 1.0 - crpix2) * cdelt2
            lmax_map = int(hdr.get("LMAX", lmax if lmax is not None else 10))
        if lmax is None:
            lmax = lmax_map
        return cls(latitude_deg=lat, longitude_deg=lon, values=data,
                   lmax=lmax, name=str(meta.get("OBJECT", "")), metadata=meta)

    # -------------------------------------------------------------------- fit
    def fit(self) -> None:
        """Least-squares-free quadrature expansion of the map (exact for a
        band-limited map on a fine grid)."""
        sh = SolidHarmonics(self.lmax)
        n_lat, n_lon = self.values.shape
        lat = self.latitude_deg * _DEG
        lon = self.longitude_deg * _DEG
        dlat = float(np.abs(np.diff(lat)).mean()) if n_lat > 1 else _DEG
        dlon = float(np.abs(np.diff(lon)).mean()) if n_lon > 1 else _DEG
        coeff = np.zeros(sh.n_modes, dtype=complex)
        chunk = max(1, min(n_lat, 4096 // max(1, n_lon)))
        for start in range(0, n_lat, chunk):
            sl = slice(start, min(start + chunk, n_lat))
            lat_c = lat[sl]
            cos_lat = np.cos(lat_c)
            units = np.stack([
                cos_lat[:, None] * np.cos(lon)[None, :],
                cos_lat[:, None] * np.sin(lon)[None, :],
                np.sin(lat_c)[:, None] * np.ones_like(lon)[None, :],
            ], axis=-1).reshape(-1, 3)
            weights = (cos_lat[:, None] * np.ones_like(lon)[None, :]).ravel()
            weights = weights * dlat * dlon
            y = sh.values(units)
            # quadrature of  c_lm = \int B_r Y*_{lm} dOmega  (f is real)
            coeff += (self.values[sl].ravel() * weights) @ np.conjugate(y)
        # Hermite fill for negative orders
        for l in range(1, self.lmax + 1):
            for m in range(1, l + 1):
                pos = l * l + l + m
                neg = l * l + l - m
                coeff[neg] = ((-1) ** m) * np.conjugate(coeff[pos])
        self._coeff = coeff
        self._sh = sh

    # ---------------------------------------------------------------- evaluate
    @property
    def coefficients(self) -> np.ndarray:
        if self._coeff is None:
            self.fit()
        return self._coeff

    def evaluate_directions(self, units: np.ndarray) -> np.ndarray:
        unit = np.asarray(units, dtype=float)
        if unit.ndim == 1:
            unit = unit[None, :]
        return (self._sh.values(unit) @ self.coefficients).real

    def evaluate(self, latitude_rad: np.ndarray,
                 longitude_rad: np.ndarray) -> np.ndarray:
        lat = np.asarray(latitude_rad, dtype=float)
        lon = np.asarray(longitude_rad, dtype=float)
        cos_lat = np.cos(lat)
        units = np.stack([cos_lat * np.cos(lon),
                          cos_lat * np.sin(lon),
                          np.sin(lat)], axis=-1)
        return self.evaluate_directions(units)

    def net_flux(self, radius: float) -> float:
        """Surface integral of ``B_r`` over the sphere, in G R_sun^2."""
        return float(math.sqrt(4.0 * math.pi) * self.coefficients[0].real
                     * radius ** 2)

    def reconstruction_rms(self) -> float:
        """RMS difference between the input grid and the harmonic map."""
        lat = self.latitude_deg * _DEG
        lon = self.longitude_deg * _DEG
        lat_g, lon_g = np.meshgrid(lat, lon, indexing="ij")
        rec = self.evaluate(lat_g.ravel(), lon_g.ravel()).reshape(self.values.shape)
        return float(np.sqrt(np.mean((rec - self.values) ** 2)))
