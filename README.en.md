# binarypfss

[中文](README.md) ｜ [English](README.en.md)

Potential-field source-surface (PFSS) extrapolation for close binaries, in Python.
Starting from the radial-field maps of two stars, the package reconstructs the
current-free coronal field between and around them, and provides field
evaluation, field-line tracing and 3-D visualisation.

**Features**

- Two-centre local expansion: exterior expansions about both stellar centres
  plus a regular origin block; regular everywhere and suited for inter-star field lines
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
```

## Quick start

The example below is self-contained: it builds two analytic dipole maps (no data
files needed), solves the potential field and evaluates one point.

```python
import numpy as np

from binarypfss import (BinaryGeometry, ExtrapolationConfig,
                        SphericalMagnetogram, Star, solve)
from binarypfss.field import PotentialField

# Surface grid (degrees): cell-centred latitude x longitude
lat = np.arange(-89.5, 90.0, 1.0)
lon = np.arange(0.5, 360.0, 1.0)
lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
lat_rad, lon_rad = np.deg2rad(lat2d), np.deg2rad(lon2d)


def dipole_map(amplitude, tilt_deg):
    """Radial field B_r (G, positive outward) of a dipole tilted in the x-z plane."""
    tilt = np.deg2rad(tilt_deg)
    return amplitude * (np.cos(lat_rad) * np.cos(lon_rad) * np.cos(tilt)
                        + np.sin(lat_rad) * np.sin(tilt))


def make_star(name, center, radius, amplitude, tilt_deg):
    mag = SphericalMagnetogram(latitude_deg=lat, longitude_deg=lon,
                               values=dipole_map(amplitude, tilt_deg),
                               lmax=2, name=name)
    return Star(name, center, radius, magnetogram=mag)


geometry = BinaryGeometry(
    stars=(make_star("A", (-1.0, 0.0, 0.0), 0.6, +400.0, +20.0),
           make_star("B", ( 1.0, 0.0, 0.0), 0.6, -300.0, -35.0)),
    source_surface_radius=4.0,
)
result = solve(geometry, ExtrapolationConfig(lmax=4, lmax_regular=3))  # two-centre (default)

field = PotentialField(result)
print(result.diagnostics["condition_number"])   # condition number
print(field.field([[0.0, 0.0, 1.0]]))           # B vector at 1 R_sun (G)
```

Replace `dipole_map(...)` with your own `(n_lat, n_lon)` array to use real
magnetograms; FITS files can also be read with
`SphericalMagnetogram.from_fits(...)` (optional).

## Essentials

| Topic | Notes |
| --- | --- |
| Input maps | Your own arrays: `values` is `(n_lat, n_lon)` radial field (G, positive outward) with `latitude_deg`/`longitude_deg` cell centres, passed to `SphericalMagnetogram(latitude_deg=..., longitude_deg=..., values=..., lmax=...)`; it is fitted to spherical-harmonic coefficients internally. FITS files are optional (`from_fits`) |
| Geometry | Centres and radii in $R_\odot$; the source surface must enclose both stars, $R_{ss}>\max_s(\lvert\mathbf c_s\rvert+R_s)$; rotation axes are parallel to $z$ by default (`map_rotation_deg` adds a longitude offset) |
| Solver | `solve(geometry, config)` with the two-centre expansion: exterior expansions about both centres plus a regular origin block |
| Solver options | `lmax`, `lmax_regular`, `n_phi/n_theta` (surface sampling), `n_source_phi/n_source_theta` (weak source-surface rows), `svd_rtol` |
| Field | `field.potential`, `field.field`, `field.field_spherical`, `field.inside_stars`, `field.region`, `field.divergence`, `field.curl_magnitude` |
| Field lines | `trace_field_lines(field, n_per_star=180)` → `lines.counts()` / `lines.by_class("connecting")` |
| Rendering | `render_scene(field, lines, "fig.png", camera=Camera(azimuth_deg=-90, elevation_deg=0))` |

## Examples

Two complete examples ship with the package (`binarypfss.examples`) and run
right after installation:

```bash
python -m binarypfss.examples.dipole_binary --outdir runs/example_dipole   # two analytic dipoles
python -m binarypfss.examples.yy_gem --outdir runs/example_yygem           # YY Gem maps (bundled)
python -m binarypfss.examples --smoke                                      # fast smoke test
```

Each run writes `summary.json`, `fieldlines.npz`, `figures/*.png`,
`field.vtu` and the two surface files `field_star_{A,B}_surface.vtp`.  The
top-level `examples/` directory only holds entry scripts; the code and data
are installed with the package.

![YY Gem field lines](docs/fig01_yygem_fieldlines.png)

*YY Gem reference case: input maps and 3-D field lines (cyan = connecting,
blue = open, orange = closed).*

## Visualisation

Continuing the example, render the solution as a 3-D field-line scene (spheres
shaded by $B_r$, cyan = connecting, blue = open, orange = closed):

```python
from binarypfss.plots import Camera, render_scene
from binarypfss.trace import trace_field_lines

lines = trace_field_lines(field, n_per_star=180, step=0.03)   # connecting/open/closed
print(lines.counts())
render_scene(field, lines, "fig01.png",
             camera=Camera(azimuth_deg=-90, elevation_deg=0),
             figsize=(11, 8.5), dpi=300)
```

Appearance can be tuned through `render_scene` (`connecting_colour`,
`default_colour`, `line_width`, `sphere_pixels`, `texture_percentile`, ...).
For a 2-D slice, evaluate `field.field_magnitude(points)` (or `field.field`) on
any grid and plot it with `pcolormesh` / `contourf`.


### Magnetogram fit check

`plot_magnetogram_comparison` shows the input map next to the **solved surface
field** ($B\cdot\hat n$; one row per star: input / fit / residual):

```python
from binarypfss.plots import plot_magnetogram_comparison

plot_magnetogram_comparison([star.magnetogram for star in geometry.stars],
                            "magnetogram_fit.png", names=("A", "B"),
                            field=field)
```

Without `field` the fit column is the map's spherical-harmonic reconstruction
(`m.evaluate`); with `field=field` it is the solved surface field
$B\cdot\hat n$, and the residual is input minus solved field.  For YY Gem the
comparison residual (RMS ≈ 0.05 G) is dominated by the map-fit error; the solve
residual itself is at the $10^{-5}$–$10^{-4}$ G level.

### Export to ParaView

`export_vts` writes the solution to a VTK StructuredGrid (`.vts`) that ParaView
opens directly:

```python
from binarypfss import export_vts

export_vts(field, "field.vts", spacing=0.1)   # covers [-R_ss, R_ss]^3 by default
```

- each grid point carries the vector `B`, its Cartesian components `Bx, By, Bz`,
  the spherical components `Br, Bt, Bp` (G), plus `mask` (1 = valid) and
  `region` (-1 star, 0 corona, 1 inner waist, 2 outside `R_ss`);
- `FieldData` stores `star_centers`, `star_radii`, `source_surface_radius` and
  `r_min` (in $R_\odot$);
- points inside the stars or outside the source surface keep their coordinates
  but have NaN field values and `mask = 0`; threshold on `mask` (or NaN) to show
  only the solution domain;
- a `.json` sidecar with the same metadata (grid, centres/radii, units, config)
  is written next to the `.vts` file.


For an unstructured grid (`.vtu`) or the stellar surface maps, use
`export_vtu` (default `spacing=0.1`):

```python
from binarypfss import export_vtu

export_vtu(field, "field.vtu")   # also writes field_star_A_surface.vtp / field_star_B_surface.vtp
```

The surface `.vtp` files are spherical PolyData with `Br` point data, already
centred and scaled to the stellar geometry.

In ParaView, use `B` for streamlines, colour by `Br`, and place spheres at
`star_centers` / `star_radii`.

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

**Starting from an origin-centred expansion.** Expanding about the global origin
and eliminating the outgoing part mode by mode with $\Psi(R_{ss})=0$ gives

$$
\Psi=\sum_{\ell m}A_{\ell m}\left(r^{\ell}-\frac{R_{ss}^{2\ell+1}}{r^{\ell+1}}\right)Y_{\ell m}.
$$

It contains $r^{-(\ell+1)}$ near the origin, which lies inside the domain between
the two stars; inside $r<r_{\min}=\min_s(\lvert\mathbf c_s\rvert-R_s)$ the terms
grow as $(r_{\min}/r)^{\ell+1}$, so this form cannot describe the near-star
region or the waist.

**Transition to a two-point expansion.** Move each singularity to its stellar
centre: an exterior expansion about each star, plus a regular origin block that
carries the source-surface condition,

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

The YY Gem A/B maps (not bundled with this package) are a digitised
approximation of Figure 5 of Kochukhov & Shulyak (2019, ApJ 873, 69;
DOI 10.3847/1538-4357/ab06c5); you need to provide the map data yourself
(`B_r` in G).

If you use this package in a publication, cite the data source above and state
the method (`two_center`) and parameters you used.

## License

[MIT](LICENSE), SPDX identifier `MIT`.
