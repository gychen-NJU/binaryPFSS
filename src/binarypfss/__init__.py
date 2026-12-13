"""binarypfss — potential-field source-surface extrapolation for binaries."""

from .export import export_vts, export_vtu
from .geometry import BinaryGeometry, Star, gauss_legendre_latitudes, surface_sampling
from .harmonics import SolidHarmonics
from .magnetogram import SphericalMagnetogram
from .solver import ExtrapolationConfig, solve

__all__ = [
    "BinaryGeometry",
    "export_vts",
    "export_vtu",
    "ExtrapolationConfig",
    "Star",
    "SolidHarmonics",
    "SphericalMagnetogram",
    "gauss_legendre_latitudes",
    "solve",
    "surface_sampling",
]

__version__ = "0.1.0"
