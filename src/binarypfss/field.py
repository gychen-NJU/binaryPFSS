"""Evaluate the extrapolated potential field at arbitrary points."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .solver import ExtrapolationResult

__all__ = ["PotentialField"]


@dataclass
class PotentialField:
    """Callable potential and magnetic field of a solved model.

    Parameters
    ----------
    result : :class:`~binarypfss.solver.ExtrapolationResult`
        Solved model (geometry, bases and complex coefficients).
    """

    result: ExtrapolationResult

    # ------------------------------------------------------------------ props
    @property
    def geometry(self):
        return self.result.geometry

    @property
    def r_min(self) -> float:
        return self.geometry.r_min

    def describe(self) -> Dict[str, object]:
        return self.result.to_json_summary()

    # -------------------------------------------------------------- evaluation
    def potential(self, points: np.ndarray) -> np.ndarray:
        """Scalar potential :math:`\\Psi` (G R_sun) at ``points``."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        psi = np.zeros(pts.shape[0], dtype=complex)
        for basis, coeff in zip(self.result.bases, self.result.coefficients):
            psi += basis.potential(pts) @ coeff
        return psi.real

    def field(self, points: np.ndarray) -> np.ndarray:
        """Magnetic field :math:`\\mathbf B = -\\nabla\\Psi` (G), shape (N, 3)."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        b = np.zeros((pts.shape[0], 3), dtype=complex)
        for basis, coeff in zip(self.result.bases, self.result.coefficients):
            field = basis.field(pts)                       # (N, 3, k)
            b += np.einsum("nck,k->nc", field, coeff, optimize=True)
        return b.real

    def field_magnitude(self, points: np.ndarray) -> np.ndarray:
        return np.linalg.norm(self.field(points), axis=1)

    def field_spherical(self, points: np.ndarray
                        ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Global spherical components ``(B_r, B_theta, B_phi)``."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        b = self.field(pts)
        r = np.linalg.norm(pts, axis=1)
        cost = pts[:, 2] / r
        sint = np.sqrt(np.maximum(1.0 - cost ** 2, 0.0))
        phi = np.arctan2(pts[:, 1], pts[:, 0])
        cos_phi, sin_phi = np.cos(phi), np.sin(phi)
        br = b[:, 0] * sint * cos_phi + b[:, 1] * sint * sin_phi + b[:, 2] * cost
        bt = b[:, 0] * cost * cos_phi + b[:, 1] * cost * sin_phi - b[:, 2] * sint
        bp = -b[:, 0] * sin_phi + b[:, 1] * cos_phi
        return br, bt, bp

    # ------------------------------------------------------------------ masks
    def inside_stars(self, points: np.ndarray) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        mask = np.zeros(pts.shape[0], dtype=bool)
        for star in self.geometry.stars:
            rho = np.linalg.norm(pts - star.center[None, :], axis=1)
            mask |= rho <= star.radius
        return mask

    def region(self, points: np.ndarray) -> np.ndarray:
        """Region label: 0 = coronal outer region, 1 = inner "waist" region.

        Points inside a star are labelled ``-1``.  For the production
        two-centre model the inner region is a legitimate analytic
        continuation; it is flagged because the origin-centred method is not
        reliable there.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        r = np.linalg.norm(pts, axis=1)
        labels = (r < self.r_min).astype(int)
        labels[self.inside_stars(pts)] = -1
        return labels

    def divergence(self, points: np.ndarray, step: float = 1e-5) -> np.ndarray:
        """Finite-difference :math:`\\nabla\\cdot\\mathbf B` (diagnostic)."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        div = np.zeros(pts.shape[0])
        for axis in range(3):
            plus = pts.copy()
            minus = pts.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            div += (self.field(plus)[:, axis] - self.field(minus)[:, axis]) / (2 * step)
        return div

    def curl_magnitude(self, points: np.ndarray, step: float = 1e-5) -> np.ndarray:
        """Finite-difference :math:`|\\nabla\\times\\mathbf B|` (diagnostic)."""
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        jac = np.zeros((pts.shape[0], 3, 3))
        for axis in range(3):
            plus = pts.copy()
            minus = pts.copy()
            plus[:, axis] += step
            minus[:, axis] -= step
            jac[:, :, axis] = (self.field(plus) - self.field(minus)) / (2 * step)
        curl = np.stack([
            jac[:, 2, 1] - jac[:, 1, 2],
            jac[:, 0, 2] - jac[:, 2, 0],
            jac[:, 1, 0] - jac[:, 0, 1],
        ], axis=1)
        return np.linalg.norm(curl, axis=1)
