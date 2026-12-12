# binarypfss

[中文](README.md) ｜ [English](README.en.md)

Potential-field source-surface (PFSS) extrapolation for close binaries, in Python.
Starting from the radial-field maps of two stars, the package reconstructs the
current-free coronal field between and around them, and provides field
evaluation, field-line tracing and 3-D visualisation.

**Features**

- Two solvers: two-centre local expansion (default, regular everywhere) and a
  single origin-centred expansion (for comparison, valid outside $r_{\min}$ only)
- Boundary conditions imposed on the **normal** component at each stellar surface
  (the maps are *not* used as $B_r$)
- Regular solid-harmonic polynomials: no singularity at the poles or the origin
- Complex-to-real least squares with column equilibration and truncated SVD;
  reports condition number, rank and residuals
- Vectorised RK4 field-line tracing with `connecting` / `open` / `closed` classes
- Self-contained 3-D renderer: magnetogram-textured spheres, lighting, occlusion,
  class-dependent colours

## Installation

Python ≥ 3.9; requires `numpy`, `scipy`, `astropy`, `matplotlib`.

```bash
python -m pip install -e .        # editable install, needs pip >= 21.3
```

With an older pip (e.g. Anaconda's 21.2.4) use a virtual environment or run with
`PYTHONPATH=src`:

```bash
python -m venv .venv && . .venv/bin/activate && python -m pip install -e .
# or: PYTHONPATH=src python -c "import binarypfss"
```

Verify:

```bash
python -c "import binarypfss; print(binarypfss.__version__)"   # 0.1.0
python -m pytest tests -q                                       # 14 passed
```

## Quick start

```bash
python -m binarypfss.examples.yy_gem --outdir runs/yygem
```

This writes `summary.json` (geometry, configuration, diagnostics),
`fieldlines.npz` (polylines and classes) and
`figures/fig01_yygem_fieldlines.png` into `runs/yygem/`.

Minimal Python usage:

```python
from binarypfss import BinaryGeometry, SphericalMagnetogram, Star
from binarypfss.field import PotentialField
from binarypfss.solver import ExtrapolationConfig, solve_two_center

map_a = SphericalMagnetogram.from_fits("input/YY_Gem_A_Br_digitized_L10.fits")
map_b = SphericalMagnetogram.from_fits("input/YY_Gem_B_Br_digitized_L10.fits")
geometry = BinaryGeometry(
    stars=(Star("A", (-1.956997565, 0.0, 0.0), 0.614, magnetogram=map_a),
           Star("B", ( 1.955830825, 0.0, 0.0), 0.612, magnetogram=map_b)),
    source_surface_radius=4.0,
)
result = solve_two_center(geometry, ExtrapolationConfig(lmax=12, lmax_regular=6))
field = PotentialField(result)
print(result.diagnostics["condition_number"], field.field([[0.0, 0.0, 1.0]]))
```

## Essentials

| Topic | Notes |
| --- | --- |
| Input maps | Radial field on a regular lon/lat grid (G, positive outward). The FITS reader uses `CRPIX/CRVAL/CDELT` for cell centres; arrays can also be passed directly to `SphericalMagnetogram(latitude_deg=..., longitude_deg=..., values=..., lmax=...)` |
| Geometry | Centres and radii in $R_\odot$; the source surface must enclose both stars, $R_{ss}>\max_s(\lvert\mathbf c_s\rvert+R_s)$; rotation axes are parallel to $z$ by default (`map_rotation_deg` adds a longitude offset) |
| Solver options | `lmax`, `lmax_regular`, `n_phi/n_theta` (surface sampling), `n_source_phi/n_source_theta` (weak source-surface rows), `svd_rtol` |
| Field | `field.potential`, `field.field`, `field.field_spherical`, `field.inside_stars`, `field.region`, `field.divergence`, `field.curl_magnitude` |
| Field lines | `trace_field_lines(field, n_per_star=180)` → `lines.counts()` / `lines.by_class("connecting")` |
| Rendering | `render_scene(field, lines, "fig.png", camera=Camera(azimuth_deg=-90, elevation_deg=0))` |

## Method

In a current-free corona, $\nabla\times\mathbf B=0$ and $\nabla\cdot\mathbf B=0$ give

$$
\mathbf B=-\nabla\Psi,\qquad \nabla^2\Psi=0 .
$$

The domain is the region outside both stars and inside the source surface
$r<R_{ss}$. The inner boundaries carry the normal-field condition
$\mathbf B\cdot\hat{\mathbf n}_s=g_s$; the outer boundary is $\Psi=0$, which makes
the field radial there. The stellar normal is *not* parallel to the global radial
direction (median angle $\approx 73^\circ$ for YY Gem), so the maps must be
projected onto the normals rather than used as $B_r$.

**Method A (`origin`, comparison).** A single expansion about the global origin,

$$
\Psi=\sum_{\ell m}A_{\ell m}\left(r^{\ell}-\frac{R_{ss}^{2\ell+1}}{r^{\ell+1}}\right)Y_{\ell m}.
$$

The source-surface condition is eliminated mode by mode, but the $r^{-(\ell+1)}$
term blows up inside $r_{\min}=\min_s(\lvert\mathbf c_s\rvert-R_s)$ as
$(r_{\min}/r)^{\ell+1}$, so the field is only usable outside that radius.

**Method B (`two_center`, default).** An exterior expansion about each stellar
centre plus a low-order regular correction block at the origin,

$$
\Psi=\sum_{s=1}^{2}\sum_{\ell m}a^{(s)}_{\ell m}\frac{Y_{\ell m}(\hat{\boldsymbol\rho}_s)}{\rho_s^{\ell+1}}
+\sum_{\ell\le L_0}b_{\ell m}\,r^{\ell}Y_{\ell m}.
$$

Each exterior expansion is singular only at its own centre, which lies outside the
domain, so the representation is regular everywhere in the corona and can be used
to draw field lines between the stars. The source-surface condition becomes a
weak Dirichlet constraint on a few points, absorbed by the regular block.

**Solution.** Complex coefficients are split into real and imaginary parts, giving
a real over-determined system, which is column-equilibrated and solved with a
truncated SVD. All basis functions are evaluated through regular solid-harmonic
polynomials, so no $1/\sin\theta$ singularity appears at the poles. For the
reference configuration ($L=12$, $L_0=6$, $R_{ss}=4\,R_\odot$, $56\times28$
samples) the condition number is 4.67, surface residuals are
$10^{-5}$–$10^{-4}$ G and the field between the stars stays at the $10^1$ G level.

## Data and citation

The YY Gem A/B maps in `input/` are a digitised approximation of Figure 5 of
Kochukhov & Shulyak (2019, ApJ 873, 69; DOI 10.3847/1538-4357/ab06c5), flagged by
`DATASRC=FIGURE DIGITIZATION` and `DIGRMS≈26 G` in the FITS headers. BibTeX
entries are in `refs.bib`.

If you use this package in a publication, cite the data source above and state
the method (`two_center`) and parameters you used.

## License

[MIT](LICENSE), SPDX identifier `MIT`.
