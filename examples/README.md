# Examples

Two complete, runnable examples ship with the `binarypfss` package
(`binarypfss.examples`):

| Example | Module | What it does |
| --- | --- | --- |
| 1 | `binarypfss.examples.dipole_binary` | two analytic dipole stars → binary PFSS, field lines, figure, `.vtu` + surface `.vtp` |
| 2 | `binarypfss.examples.yy_gem` | the bundled YY Gem magnetograms → binary PFSS, figure, `.vtu` + surface `.vtp` |

The scripts in this directory are thin entry points; the real code and the YY Gem
data live inside the installed package.

```bash
# after pip install binarypfss (or: PYTHONPATH=src python ...)
python -m binarypfss.examples.dipole_binary --outdir runs/example_dipole
python -m binarypfss.examples.yy_gem --outdir runs/example_yygem

# fast smoke test of both examples (temporary output directory)
python -m binarypfss.examples --smoke
```

Each run writes `summary.json`, `fieldlines.npz`, `figures/*.png`,
`field.vtu` and `field_star_{A,B}_surface.vtp` (open the `.vtu`/`.vtp` files in
ParaView; threshold `mask == 1` to keep the coronal domain).  `runs/` is
gitignored, so example products never enter the repository.
