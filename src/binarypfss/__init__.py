"""binarypfss — potential-field source-surface extrapolation for binaries."""

from .geometry import BinaryGeometry, Star, gauss_legendre_latitudes, surface_sampling
from .harmonics import SolidHarmonics
from .magnetogram import SphericalMagnetogram

__all__ = [
    "BinaryGeometry",
    "Star",
    "SolidHarmonics",
    "SphericalMagnetogram",
    "gauss_legendre_latitudes",
    "surface_sampling",
]

__version__ = "0.1.0"
