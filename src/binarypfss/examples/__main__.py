"""Smoke-test both packaged examples: ``python -m binarypfss.examples``."""

from __future__ import annotations

import os
import tempfile

from . import dipole_binary, yy_gem


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="binarypfss_examples_") as tmp:
        dipole = dipole_binary.run(outdir=os.path.join(tmp, "dipole"), smoke=True)
        yy = yy_gem.run(outdir=os.path.join(tmp, "yygem"), smoke=True)
    print("dipole:", dipole["field_lines"])
    print("yy_gem:", yy["field_lines"])
    print("example smoke test: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
