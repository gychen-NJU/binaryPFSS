"""Harmonic bases for the potential field.

Two kinds of basis functions are used:

``exterior``
    Free-field multipoles about a stellar centre,

    .. math:: f_{s\\beta}(\\mathbf{x}) =
        a_s\\left(\\frac{a_s}{\\rho_s}\\right)^{\\ell+1} Y_\\beta(\\hat{\\rho}_s),
        \\qquad \\rho_s = |\\mathbf{x}-\\mathbf{c}_s| .

    They are harmonic in the corona, singular only at their own stellar centre,
    and their field is

    .. math:: \\mathbf{b} = -\\nabla f =
        \\rho_s^{-(2\\ell+1)}\\left[\\frac{p P(\\mathbf u)}{s^2}\\mathbf u
        - \\nabla_{\\mathbf u}P\\right] ,

    with ``u = (x-c)/a``, ``s = |u|``, ``p = 2l+1`` and ``P = s^l Y``.

``regular``
    Regular harmonics about the global origin used as a low-order correction
    block that lets the solution satisfy the outer (source-surface) condition,

    .. math:: g_\\beta(\\mathbf{x}) = (r/R_0)^{\\ell} Y_\\beta(\\hat{\\mathbf r}),
        \\qquad \\mathbf{b} = -R_0^{-1}\\nabla_{\\mathbf u}P(\\mathbf u),
        \\quad \\mathbf u = \\mathbf x/R_0 .

Both bases are evaluated through solid-harmonic polynomials, so no polar
singularity appears anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .harmonics import SolidHarmonics

__all__ = ["HarmonicBasis", "ExteriorBasis", "RegularBasis"]


@dataclass
class HarmonicBasis:
    """Common container: a set of spherical-harmonic modes and their geometry."""

    center: np.ndarray
    scale: float
    lmax: int
    kind: str
    exclude_monopole: bool = True

    def __post_init__(self) -> None:
        self.center = np.asarray(self.center, dtype=float)
        if self.center.shape != (3,):
            raise ValueError("center must have three components")
        self.scale = float(self.scale)
        self.lmax = int(self.lmax)
        self.sh = SolidHarmonics(self.lmax)
        degrees = self.sh.mode_degrees()
        orders = self.sh.mode_orders()
        keep = np.ones(self.sh.n_modes, dtype=bool)
        if self.exclude_monopole:
            keep &= degrees >= 1
        self.mode_indices = np.flatnonzero(keep)
        self.degrees = degrees[self.mode_indices]
        self.orders = orders[self.mode_indices]
        self.powers = 2 * self.degrees + 1

    # -------------------------------------------------------------- required
    @property
    def n_modes(self) -> int:
        return int(self.mode_indices.size)

    def potential(self, points: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def field(self, points: np.ndarray) -> np.ndarray:
        """Magnetic field of each basis function, ``(N, 3, n_modes)``."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {
            "kind": self.kind,
            "center": [float(v) for v in self.center],
            "scale": self.scale,
            "lmax": self.lmax,
            "n_modes": self.n_modes,
            "exclude_monopole": self.exclude_monopole,
        }


class ExteriorBasis(HarmonicBasis):
    """Multipole basis about one stellar centre (singular at that centre)."""

    def __init__(self, center: Sequence[float], radius: float, lmax: int,
                 exclude_monopole: bool = True):
        super().__init__(center=np.asarray(center, dtype=float),
                         scale=radius, lmax=lmax, kind="exterior",
                         exclude_monopole=exclude_monopole)

    # ------------------------------------------------------------------ eval
    def _prepare(self, points: np.ndarray):
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        u = (pts - self.center[None, :]) / self.scale
        s = np.linalg.norm(u, axis=1)
        return pts, u, s

    def potential(self, points: np.ndarray) -> np.ndarray:
        _, u, s = self._prepare(points)
        values = self.sh.values(u)[:, self.mode_indices]
        radial = self.scale * s[:, None] ** (-self.powers[None, :])
        return radial * values

    def field(self, points: np.ndarray) -> np.ndarray:
        _, u, s = self._prepare(points)
        values = self.sh.values(u)[:, self.mode_indices]
        grads = self.sh.gradients(u)[:, :, self.mode_indices]
        s_inv_p = s[:, None] ** (-self.powers[None, :])
        s2 = (s ** 2)[:, None]
        # p P u / s^2  -  grad P
        radial_term = (self.powers[None, :] * values / s2)[:, None, :] * u[:, :, None]
        return s_inv_p[:, None, :] * (radial_term - grads)


class RegularBasis(HarmonicBasis):
    """Regular harmonics about the global origin (used for the source surface)."""

    def __init__(self, scale: float, lmax: int,
                 exclude_monopole: bool = True,
                 center: Sequence[float] = (0.0, 0.0, 0.0)):
        super().__init__(center=np.asarray(center, dtype=float),
                         scale=scale, lmax=lmax, kind="regular",
                         exclude_monopole=exclude_monopole)

    def potential(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        v = pts / self.scale
        return self.sh.values(v)[:, self.mode_indices]

    def field(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        v = pts / self.scale
        grads = self.sh.gradients(v)[:, :, self.mode_indices]
        return -grads / self.scale
