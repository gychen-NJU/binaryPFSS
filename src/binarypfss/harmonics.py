"""Solid-harmonic polynomials and their Cartesian derivatives.

The module provides *complex* orthonormal spherical harmonics in the convention
used throughout the project notes,

.. math::

    Y_{\\ell m}(\\theta,\\varphi) =
        (-1)^m \\sqrt{\\frac{2\\ell+1}{4\\pi}\\frac{(\\ell-m)!}{(\\ell+m)!}}\\,
        P_\\ell^m(\\cos\\theta)\\, e^{\\mathrm{i}m\\varphi}, \\qquad m \\ge 0,

with :math:`Y_{\\ell,-m} = (-1)^m Y_{\\ell m}^{*}` and Condon–Shortley phase
inside :math:`P_\\ell^m`.  Instead of evaluating the harmonics through polar
angles (which is singular on the polar axis) everything is expressed through
*regular solid harmonics*

.. math::

    P_{\\ell m}(\\mathbf{u}) = |\\mathbf{u}|^\\ell\\, Y_{\\ell m}(\\hat{\\mathbf{u}}),

which are homogeneous polynomials in :math:`(u_x,u_y,u_z)`.  Values and
Cartesian gradients are then obtained from monomial sums, so the evaluation is
regular everywhere, including the origin and the rotation axis.

Coefficient construction follows the three-term recurrences of the project notes
(``Binary_PFSS_full_mathematics_zh.md`` §10):

.. math::

    H_{00} &= 1, \\\\
    H_{mm} &= -(2m-1)\\,w\\,H_{m-1,m-1}, \\quad w = u_x + \\mathrm{i}u_y, \\\\
    H_{m+1,m} &= (2m+1)\\,u_z\\,H_{mm}, \\\\
    H_{\\ell m} &= \\frac{(2\\ell-1)u_z H_{\\ell-1,m}
                        -(\\ell+m-1)s^2 H_{\\ell-2,m}}{\\ell-m},

with :math:`s^2 = u_x^2+u_y^2+u_z^2` and :math:`P_{\\ell m} = N_{\\ell m} H_{\\ell m}`.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

__all__ = ["SolidHarmonics", "monomial_matrix", "monomial_gradient_matrix"]

_EXP = Tuple[int, int, int]


def _monomial_exponents(lmax: int) -> List[_EXP]:
    """All monomial exponents ``(px, py, pz)`` with ``px+py+pz <= lmax``."""
    exps: List[_EXP] = []
    for deg in range(lmax + 1):
        for px in range(deg, -1, -1):
            for py in range(deg - px, -1, -1):
                exps.append((px, py, deg - px - py))
    return exps


def _shift(poly: Dict[_EXP, complex], axis: int) -> Dict[_EXP, complex]:
    out: Dict[_EXP, complex] = {}
    for exp, coeff in poly.items():
        new = list(exp)
        new[axis] += 1
        key = (new[0], new[1], new[2])
        out[key] = out.get(key, 0.0) + coeff
    return out


def _add(poly_a: Dict[_EXP, complex], poly_b: Dict[_EXP, complex],
         scale_a: float = 1.0, scale_b: float = 1.0) -> Dict[_EXP, complex]:
    out: Dict[_EXP, complex] = {}
    for exp, coeff in poly_a.items():
        out[exp] = out.get(exp, 0.0) + scale_a * coeff
    for exp, coeff in poly_b.items():
        out[exp] = out.get(exp, 0.0) + scale_b * coeff
    return {k: v for k, v in out.items() if v != 0}


def _mul_by_xy_complex(poly: Dict[_EXP, complex]) -> Dict[_EXP, complex]:
    """Multiply a polynomial by ``w = u_x + i u_y``."""
    return _add(_shift(poly, 0), _shift(poly, 1), 1.0, 1j)


def _mul_by_radius_sq(poly: Dict[_EXP, complex]) -> Dict[_EXP, complex]:
    """Multiply a polynomial by ``s^2 = u_x^2 + u_y^2 + u_z^2``."""
    out: Dict[_EXP, complex] = {}
    for axis in range(3):
        twice = _shift(_shift(poly, axis), axis)
        for exp, coeff in twice.items():
            out[exp] = out.get(exp, 0.0) + coeff
    return out


def _normalization(l: int, m: int) -> float:
    """N_lm such that N_lm * H_lm = |u|^l Y_lm, m >= 0."""
    return math.sqrt((2 * l + 1) / (4.0 * math.pi)
                     * math.factorial(l - m) / math.factorial(l + m))


def monomial_matrix(points: np.ndarray, exps: Sequence[_EXP]) -> np.ndarray:
    """Evaluate every monomial at ``points``.

    Parameters
    ----------
    points : (N, 3) float array
    exps : sequence of (px, py, pz)

    Returns
    -------
    (N, M) float array with ``x**px y**py z**pz``.
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]
    exps_arr = np.asarray(exps, dtype=int)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    px, py, pz = exps_arr[:, 0], exps_arr[:, 1], exps_arr[:, 2]
    xp = x[:, None] ** np.arange(px.max() + 1)
    yp = y[:, None] ** np.arange(py.max() + 1)
    zp = z[:, None] ** np.arange(pz.max() + 1)
    return xp[:, px] * yp[:, py] * zp[:, pz]


def monomial_gradient_matrix(points: np.ndarray,
                             exps: Sequence[_EXP]) -> np.ndarray:
    """Derivatives of every monomial, shape ``(3, N, M)``."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim == 1:
        pts = pts[None, :]
    exps_arr = np.asarray(exps, dtype=int)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    px, py, pz = exps_arr[:, 0], exps_arr[:, 1], exps_arr[:, 2]
    xp = x[:, None] ** np.arange(px.max() + 1)
    yp = y[:, None] ** np.arange(py.max() + 1)
    zp = z[:, None] ** np.arange(pz.max() + 1)
    out = np.zeros((3, pts.shape[0], len(exps_arr)), dtype=float)
    power = (px, py, pz)
    tables = (xp, yp, zp)
    for axis in range(3):
        p = power[axis]
        active = p > 0
        if not np.any(active):
            continue
        idx = np.maximum(p - 1, 0)
        cols = [tables[0][:, px], tables[1][:, py], tables[2][:, pz]]
        cols[axis] = tables[axis][:, idx]
        deriv = cols[0] * cols[1] * cols[2]
        deriv *= p
        out[axis] = deriv
    return out


class SolidHarmonics:
    """Regular solid harmonics ``|u|^l Y_lm(u/|u|)`` up to degree ``lmax``.

    Modes are ordered with the flat index ``nu = l*l + l + m`` (``0 <= nu < K``,
    ``K = (lmax+1)**2``), as in the project notes.
    """

    def __init__(self, lmax: int):
        if lmax < 0:
            raise ValueError("lmax must be non-negative")
        self.lmax = int(lmax)
        self.exps = _monomial_exponents(self.lmax)
        self.n_monomials = len(self.exps)
        self._index = {e: i for i, e in enumerate(self.exps)}
        self.n_modes = (self.lmax + 1) ** 2
        self.modes: List[Tuple[int, int]] = [
            (l, m) for l in range(self.lmax + 1) for m in range(-l, l + 1)
        ]
        # sanity: ordering must be nu = l^2 + l + m
        for nu, (l, m) in enumerate(self.modes):
            assert nu == l * l + l + m

        H: Dict[Tuple[int, int], Dict[_EXP, complex]] = {}
        H[(0, 0)] = {(0, 0, 0): 1.0}
        for m in range(1, self.lmax + 1):
            w_times = _mul_by_xy_complex(H[(m - 1, m - 1)])
            H[(m, m)] = {e: c * (-(2 * m - 1)) for e, c in w_times.items()}
        for m in range(0, self.lmax):
            shifted = _shift(H[(m, m)], 2)
            H[(m + 1, m)] = {e: c * (2 * m + 1) for e, c in shifted.items()}
        for m in range(0, self.lmax + 1):
            for l in range(m + 2, self.lmax + 1):
                term_a = {e: c * (2 * l - 1)
                          for e, c in _shift(H[(l - 1, m)], 2).items()}
                term_b = {e: c * (-(l + m - 1))
                          for e, c in _mul_by_radius_sq(H[(l - 2, m)]).items()}
                combined = _add(term_a, term_b)
                H[(l, m)] = {e: c / (l - m) for e, c in combined.items()}

        coeff = np.zeros((self.n_modes, self.n_monomials), dtype=complex)
        for l in range(self.lmax + 1):
            for m in range(0, l + 1):
                norm = _normalization(l, m)
                nu_pos = l * l + l + m
                for e, c in H[(l, m)].items():
                    coeff[nu_pos, self._index[e]] = c * norm
                if m > 0:
                    nu_neg = l * l + l - m
                    coeff[nu_neg] = ((-1) ** m) * np.conjugate(coeff[nu_pos])
        self.coeff = coeff

        deriv = np.zeros((3, self.n_modes, self.n_monomials), dtype=complex)
        for nu in range(self.n_modes):
            row = coeff[nu]
            nz = np.flatnonzero(row)
            for axis in range(3):
                for j in nz:
                    px, py, pz = self.exps[j]
                    p = (px, py, pz)[axis]
                    if p == 0:
                        continue
                    new = [px, py, pz]
                    new[axis] -= 1
                    deriv[axis, nu, self._index[tuple(new)]] += p * row[j]
        self.coeff_grad = deriv

    # ------------------------------------------------------------------ eval
    def values(self, points: np.ndarray) -> np.ndarray:
        """Solid harmonics at ``points``, shape ``(N, K)`` (complex)."""
        mono = monomial_matrix(points, self.exps)
        return mono @ self.coeff.T

    def gradients(self, points: np.ndarray) -> np.ndarray:
        """Cartesian gradients, shape ``(N, 3, K)`` (complex).

        The derivative polynomials are expressed in the same monomial basis as
        the values (``coeff_grad`` maps monomial -> differentiated monomial),
        so the monomial matrix -- not its derivative -- multiplies them.
        """
        mono = monomial_matrix(points, self.exps)
        out = np.empty((mono.shape[0], 3, self.n_modes), dtype=complex)
        for axis in range(3):
            out[:, axis, :] = mono @ self.coeff_grad[axis].T
        return out

    # -------------------------------------------------------------- helpers
    def mode_index(self, l: int, m: int) -> int:
        """Flat index ``nu = l^2 + l + m``."""
        return l * l + l + m

    def mode_degrees(self) -> np.ndarray:
        """Degree ``l`` of every flat mode index."""
        return np.array([l for l, _ in self.modes], dtype=int)

    def mode_orders(self) -> np.ndarray:
        """Order ``m`` of every flat mode index."""
        return np.array([m for _, m in self.modes], dtype=int)
