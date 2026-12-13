"""Runnable examples shipped with :mod:`binarypfss`.

The package bundles the two YY Gem magnetograms under ``data/`` so the examples
can be run right after installation::

    python -m binarypfss.examples.dipole_binary --outdir runs/example_dipole
    python -m binarypfss.examples.yy_gem --outdir runs/example_yygem
    python -m binarypfss.examples --smoke

Each example writes ``summary.json``, ``fieldlines.npz``, a rendered figure,
``field.vtu`` and the two stellar surface ``.vtp`` files.
"""

from __future__ import annotations

import os

__all__ = ["DATA_DIR", "data_path"]

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def data_path(name: str) -> str:
    """Absolute path of a file bundled in ``binarypfss/examples/data``."""
    return os.path.join(DATA_DIR, name)
