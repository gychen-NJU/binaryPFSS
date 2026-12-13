"""Assembly and solution of the binary PFSS boundary-value problem.

The production formulation (``two_center``) follows the project notes: the
potential is a sum of exterior multipole expansions about each stellar centre
plus a low-order regular (origin-centred) correction block,

.. math::

    \\Psi(\\mathbf x) = \\sum_{s=1}^{2}\\sum_{\\ell=1}^{L} a^{(s)}_{\\ell m}
        \\frac{Y_{\\ell m}(\\hat{\\boldsymbol\\rho}_s)}{\\rho_s^{\\ell+1}}
        + \\sum_{\\ell=1}^{L_0} b_{\\ell m}\\, r^{\\ell} Y_{\\ell m}
        (\\hat{\\mathbf r}),

where :math:`\\boldsymbol\\rho_s = \\mathbf x - \\mathbf c_s`.  Star-surface
rows impose :math:`\\mathbf B\\cdot\\hat{\\mathbf n}_s = g_s`; source-surface
rows impose the weak Dirichlet condition :math:`\\Psi(R_{ss}) = 0`.  Complex
coefficients are split into real and imaginary parts, equilibrated by column
norms and solved with a truncated SVD.

The single global expansion about the origin (method A of the main note) is
provided by :class:`OriginExpansionBasis` / :func:`solve_origin_expansion` for
comparison; its field is only meaningful outside ``r_min``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .basis import ExteriorBasis, HarmonicBasis, RegularBasis
from .geometry import BinaryGeometry
from .harmonics import SolidHarmonics

__all__ = ["ExtrapolationConfig", "ExtrapolationResult", "solve",
           "solve_two_center", "solve_origin_expansion", "OriginExpansionBasis"]


@dataclass
class ExtrapolationConfig:
    """Numerical parameters of the extrapolation."""

    lmax: int = 12
    lmax_regular: int = 6
    n_phi: int = 56
    n_theta: int = 28
    n_source_phi: int = 24
    n_source_theta: int = 12
    source_weight: float = 1.0
    svd_rtol: float = 1e-11
    exclude_monopole: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "ExtrapolationConfig":
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


@dataclass
class ExtrapolationResult:
    """Solved model: geometry, bases and (complex) coefficients."""

    geometry: BinaryGeometry
    config: ExtrapolationConfig
    method: str
    bases: List[HarmonicBasis]
    coefficients: List[np.ndarray]
    diagnostics: Dict[str, object] = field(default_factory=dict)

    def to_json_summary(self) -> dict:
        return {
            "method": self.method,
            "geometry": self.geometry.describe(),
            "config": self.config.to_dict(),
            "bases": [b.describe() for b in self.bases],
            "diagnostics": self.diagnostics,
        }


# ---------------------------------------------------------------- helpers
def _surface_rows(star, n_phi: int, n_theta: int):
    points, normals, lat, lon = star.sample_surface(n_phi, n_theta)
    if star.magnetogram is None:
        raise ValueError(f"star {star.name} has no magnetogram attached")
    data = star.magnetogram.evaluate(lat, lon)
    return points, normals, data


def _assemble(bases: List[HarmonicBasis],
              star_points: List[np.ndarray],
              star_normals: List[np.ndarray],
              source_points: Optional[np.ndarray],
              source_weight: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Complex design matrix and row bookkeeping."""
    n_cols = int(sum(b.n_modes for b in bases))
    starts = np.cumsum([0] + [b.n_modes for b in bases])
    col_slices = [slice(int(starts[i]), int(starts[i + 1]))
                  for i in range(len(bases))]

    blocks = []
    row_info: Dict[str, int] = {"n_star_rows": 0, "n_source_rows": 0}
    for pts, normals in zip(star_points, star_normals):
        block = np.zeros((pts.shape[0], n_cols), dtype=complex)
        for basis, cols in zip(bases, col_slices):
            field = basis.field(pts)                       # (N, 3, k)
            block[:, cols] = np.einsum("nck,nc->nk", field, normals,
                                       optimize=True)
        blocks.append(block)
        row_info["n_star_rows"] += pts.shape[0]
    if source_points is not None and source_weight != 0.0:
        block = np.zeros((source_points.shape[0], n_cols), dtype=complex)
        for basis, cols in zip(bases, col_slices):
            block[:, cols] = basis.potential(source_points)
        blocks.append(source_weight * block)
        row_info["n_source_rows"] = source_points.shape[0]
    return np.vstack(blocks), np.array(starts, dtype=int), row_info


def _real_split(matrix: np.ndarray) -> np.ndarray:
    """Stack ``[Re  -Im ; Im  Re]`` of a complex matrix."""
    return np.vstack([np.hstack([matrix.real, -matrix.imag]),
                      np.hstack([matrix.imag, matrix.real])])


def _solve_real(a_real: np.ndarray, y_real: np.ndarray, rtol: float
                ) -> Tuple[np.ndarray, Dict[str, object]]:
    """Column-equilibrated truncated-SVD least squares."""
    norms = np.linalg.norm(a_real, axis=0)
    norms[norms == 0] = 1.0
    scaled = a_real / norms
    u, s, vt = np.linalg.svd(scaled, full_matrices=False)
    keep = s > rtol * s[0]
    proj = (u[:, keep].T @ y_real) / s[keep]
    x_scaled = vt[keep].T @ proj
    x = x_scaled / norms
    diag = {
        "singular_values": [float(v) for v in s],
        "rank": int(keep.sum()),
        "n_unknowns": int(s.size),
        "condition_number": (float(s[0] / s[keep][-1]) if np.any(keep)
                             else float("inf")),
        "residual_norm": float(np.linalg.norm(a_real @ x - y_real)),
        "svd_rtol": float(rtol),
    }
    return x, diag


def _pack_complex(x: np.ndarray, n_total: int) -> np.ndarray:
    """Recombine the real unknown vector into one complex coefficient array."""
    return x[:n_total] + 1j * x[n_total:]


def _split_by_basis(complex_coeffs: np.ndarray,
                    starts: np.ndarray) -> List[np.ndarray]:
    return [complex_coeffs[int(starts[i]):int(starts[i + 1])].copy()
            for i in range(len(starts) - 1)]


def _model_normal_field(bases, coefficients, points, normals):
    model = np.zeros(points.shape[0], dtype=complex)
    for basis, coeff in zip(bases, coefficients):
        field = basis.field(points)                        # (N,3,k)
        normal_component = np.einsum("nck,nc->nk", field, normals,
                                     optimize=True)
        model += normal_component @ coeff
    return model.real


def _diagnostics(bases, coefficients, star_points, star_normals, star_data,
                 source_points) -> Dict[str, object]:
    out: Dict[str, object] = {
        "star_residual_rms": [],
        "star_data_rms": [],
        "star_correlation": [],
    }
    for pts, normals, data in zip(star_points, star_normals, star_data):
        model = _model_normal_field(bases, coefficients, pts, normals)
        residual = model - data
        out["star_residual_rms"].append(float(np.sqrt(np.mean(residual ** 2))))
        out["star_data_rms"].append(float(np.sqrt(np.mean(data ** 2))))
        if np.std(model) > 0:
            out["star_correlation"].append(float(np.corrcoef(model, data)[0, 1]))
        else:
            out["star_correlation"].append(None)
    if source_points is not None:
        psi = np.zeros(source_points.shape[0], dtype=complex)
        for basis, coeff in zip(bases, coefficients):
            psi += basis.potential(source_points) @ coeff
        out["source_potential_rms"] = float(np.sqrt(np.mean(np.abs(psi) ** 2)))
    return out


def solve(geometry: BinaryGeometry,
          config: ExtrapolationConfig = ExtrapolationConfig(),
          method: str = "two_center") -> ExtrapolationResult:
    """Solve the boundary-value problem with the requested method.

    Parameters
    ----------
    geometry, config
        As for :func:`solve_two_center`.
    method : ``"two_center"`` or ``"origin"``
        ``"two_center"`` (default) uses the two-centre local expansion plus the
        origin regularisation block, i.e. the production method.
        ``"origin"`` uses the single global expansion about the origin, whose
        field is only reliable outside ``r_min`` (kept for comparison).

    Examples
    --------
    >>> result = solve(geometry, ExtrapolationConfig(lmax=12))          # two-centre
    >>> result = solve(geometry, ExtrapolationConfig(lmax=12), method="origin")
    """
    key = str(method).strip().lower().replace("-", "_")
    if key in {"two_center", "two_centre", "two", "binary", "default"}:
        return solve_two_center(geometry, config)
    if key in {"origin", "single", "single_center", "single_centre", "global"}:
        return solve_origin_expansion(geometry, config)
    raise ValueError(
        f"unknown method {method!r}; expected 'two_center' (default) or 'origin'")


def solve_two_center(geometry: BinaryGeometry,
                     config: ExtrapolationConfig = ExtrapolationConfig()
                     ) -> ExtrapolationResult:
    """Joint two-centre fit (production method)."""
    if config.lmax < 1:
        raise ValueError("lmax must be >= 1")
    stars = geometry.stars
    bases: List[HarmonicBasis] = [
        ExteriorBasis(star.center, star.radius, config.lmax,
                      exclude_monopole=config.exclude_monopole)
        for star in stars
    ]
    if config.lmax_regular and config.lmax_regular > 0:
        bases.append(RegularBasis(scale=float(geometry.regular_scale),
                                  lmax=int(min(config.lmax_regular, config.lmax)),
                                  exclude_monopole=config.exclude_monopole))

    star_points, star_normals, star_data = [], [], []
    for star in stars:
        pts, nrm, data = _surface_rows(star, config.n_phi, config.n_theta)
        star_points.append(pts)
        star_normals.append(nrm)
        star_data.append(data)

    source_points = None
    if config.n_source_phi > 0 and config.n_source_theta > 0:
        source_points, _ = geometry.source_surface_points(
            config.n_source_phi, config.n_source_theta)

    matrix, starts, row_info = _assemble(bases, star_points, star_normals,
                                         source_points, config.source_weight)
    rhs_parts = [np.asarray(d, dtype=float).ravel() for d in star_data]
    if source_points is not None and config.source_weight != 0.0:
        rhs_parts.append(np.zeros(source_points.shape[0]))
    rhs = np.concatenate(rhs_parts)

    a_real = _real_split(matrix)
    y_real = np.concatenate([rhs, np.zeros_like(rhs)])
    x, diag = _solve_real(a_real, y_real, float(config.svd_rtol))
    n_total = int(starts[-1])
    coefficients = _split_by_basis(_pack_complex(x, n_total), starts)

    diag.update(_diagnostics(bases, coefficients, star_points, star_normals,
                             star_data, source_points))
    diag.update({
        "n_star_rows": row_info["n_star_rows"],
        "n_source_rows": row_info["n_source_rows"],
        "n_complex_columns": n_total,
        "n_real_rows": int(a_real.shape[0]),
        "column_norm_min": float(np.linalg.norm(matrix, axis=0).min()),
        "column_norm_max": float(np.linalg.norm(matrix, axis=0).max()),
    })
    return ExtrapolationResult(geometry=geometry, config=config,
                               method="two_center", bases=bases,
                               coefficients=coefficients, diagnostics=diag)


# ------------------------------------------------------------------- method A
class OriginExpansionBasis(HarmonicBasis):
    """Single expansion about the global origin with source-surface elimination.

    .. math:: f_{\\ell m}(\\mathbf x) = \\left(r^\\ell - R_{ss}^{2\\ell+1}
        r^{-(\\ell+1)}\\right) Y_{\\ell m}(\\hat{\\mathbf r}).

    The field is evaluated in the global spherical basis; callers must project
    onto the appropriate stellar normal.
    """

    def __init__(self, source_radius: float, lmax: int,
                 exclude_monopole: bool = True):
        super().__init__(center=np.zeros(3), scale=float(source_radius),
                         lmax=lmax, kind="origin", exclude_monopole=exclude_monopole)

    def _radial(self, points):
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        r = np.linalg.norm(pts, axis=1)
        degrees = self.degrees.astype(float)
        R = self.scale
        f = r[:, None] ** degrees[None, :] - R ** (2 * degrees + 1)[None, :] \
            * r[:, None] ** (-(degrees + 1))[None, :]
        df = degrees[None, :] * r[:, None] ** (degrees - 1)[None, :] \
            + (degrees + 1)[None, :] * R ** (2 * degrees + 1)[None, :] \
            * r[:, None] ** (-(degrees + 2))[None, :]
        return pts, r, f, df

    def potential(self, points):
        pts, r, f, _ = self._radial(points)
        units = pts / r[:, None]
        return self.sh.values(units)[:, self.mode_indices] * f

    def field_components(self, points):
        """Spherical components of ``-grad Psi`` for each basis function."""
        pts, r, f, df = self._radial(points)
        units = pts / r[:, None]
        values = self.sh.values(units)[:, self.mode_indices]
        dtheta = self.sh.gradients(units)[:, :, self.mode_indices]
        # gradients are Cartesian; convert to (r_hat, theta_hat, phi_hat)
        sin_theta = np.sqrt(np.maximum(1.0 - units[:, 2] ** 2, 1e-300))
        cos_phi = units[:, 0] / np.maximum(sin_theta, 1e-300)
        sin_phi = units[:, 1] / np.maximum(sin_theta, 1e-300)
        theta_hat = np.stack([units[:, 2] * cos_phi, units[:, 2] * sin_phi,
                              -sin_theta], axis=1)
        phi_hat = np.stack([-sin_phi, cos_phi, np.zeros_like(sin_phi)], axis=1)
        d_dtheta = (dtheta * theta_hat[:, :, None]).sum(axis=1) * r[:, None]
        d_dphi = (dtheta * phi_hat[:, :, None]).sum(axis=1) * r[:, None] * sin_theta[:, None]
        br = -(df * values)
        btheta = -(f / r[:, None]) * d_dtheta
        bphi = -(f / r[:, None]) * (d_dphi / np.maximum(sin_theta, 1e-300)[:, None])
        return br, btheta, bphi

    def field(self, points):
        """Cartesian field; needs the normal projection done by the caller."""
        pts = np.asarray(points, dtype=float)
        if pts.ndim == 1:
            pts = pts[None, :]
        br, bt, bp = self.field_components(pts)
        r = np.linalg.norm(pts, axis=1)
        units = pts / r[:, None]
        sin_theta = np.sqrt(np.maximum(1.0 - units[:, 2] ** 2, 1e-300))
        r_hat = units
        cos_phi = units[:, 0] / np.maximum(sin_theta, 1e-300)
        sin_phi = units[:, 1] / np.maximum(sin_theta, 1e-300)
        theta_hat = np.stack([units[:, 2] * cos_phi, units[:, 2] * sin_phi,
                              -sin_theta], axis=1)
        phi_hat = np.stack([-sin_phi, cos_phi, np.zeros_like(sin_phi)], axis=1)
        return (br[:, None, :] * r_hat[:, :, None]
                + bt[:, None, :] * theta_hat[:, :, None]
                + bp[:, None, :] * phi_hat[:, :, None])


def solve_origin_expansion(geometry: BinaryGeometry,
                           config: ExtrapolationConfig = ExtrapolationConfig()
                           ) -> ExtrapolationResult:
    """Joint fit with the single origin-centred expansion (method A)."""
    if config.lmax < 1:
        raise ValueError("lmax must be >= 1")
    basis = OriginExpansionBasis(source_radius=geometry.source_surface_radius,
                                 lmax=config.lmax,
                                 exclude_monopole=config.exclude_monopole)
    bases: List[HarmonicBasis] = [basis]
    stars = geometry.stars
    star_points, star_normals, star_data = [], [], []
    for star in stars:
        pts, nrm, data = _surface_rows(star, config.n_phi, config.n_theta)
        star_points.append(pts)
        star_normals.append(nrm)
        star_data.append(data)

    matrix, starts, row_info = _assemble(bases, star_points, star_normals,
                                         None, 0.0)
    rhs = np.concatenate([np.asarray(d, dtype=float).ravel() for d in star_data])
    a_real = _real_split(matrix)
    y_real = np.concatenate([rhs, np.zeros_like(rhs)])
    x, diag = _solve_real(a_real, y_real, float(config.svd_rtol))
    coefficients = _split_by_basis(_pack_complex(x, int(starts[-1])), starts)
    diag.update(_diagnostics(bases, coefficients, star_points, star_normals,
                             star_data, None))
    diag.update({
        "n_star_rows": row_info["n_star_rows"],
        "n_source_rows": 0,
        "n_complex_columns": int(starts[-1]),
        "n_real_rows": int(a_real.shape[0]),
    })
    return ExtrapolationResult(geometry=geometry, config=config,
                               method="origin", bases=bases,
                               coefficients=coefficients, diagnostics=diag)
