# binarypfss

[中文](README.md) ｜ [English](README.en.md)

双星势场源表面外推（binary potential-field source-surface extrapolation）的 Python 实现：
从两颗恒星的表面径向磁图出发，在无电流势场假定下重建两星之间与外部的三维磁场，
并提供场求值、磁力线追踪与三维可视化。

**主要能力**

- 两种求解方法：双中心局部展开（默认，全域正则）与单中心全局展开（对照，仅外区可信）
- 星面边界严格按**法向分量**施加，不把磁图当 $B_r$ 直接使用
- 正则固体球谐多项式求值，极点与原点附近无奇异
- 复系数拆实虚部、列均衡 + 截断 SVD，可输出条件数、秩与残差
- 向量化 RK4 磁力线追踪，自动分类为 `connecting` / `open` / `closed`
- 自包含三维渲染器：球面磁图纹理、光照、遮挡消隐、按场线类别配色

## 安装

要求 Python ≥ 3.9，依赖 `numpy`、`scipy`、`astropy`、`matplotlib`。

```bash
python -m pip install -e .        # 可编辑安装，需要 pip >= 21.3
```

pip 较旧时（如 Anaconda 自带的 21.2.4）可改用虚拟环境，或直接设置 `PYTHONPATH=src` 运行：

```bash
python -m venv .venv && . .venv/bin/activate && python -m pip install -e .
# 或：PYTHONPATH=src python -c "import binarypfss"
```

验证安装：

```bash
python -c "import binarypfss; print(binarypfss.__version__)"   # 0.1.0
python -m pytest tests -q                                       # 14 passed
```

## 快速开始

```bash
python -m binarypfss.examples.yy_gem --outdir runs/yygem
```

运行后在 `runs/yygem/` 得到 `summary.json`（几何、配置、诊断）、`fieldlines.npz`（场线折线与分类）
和 `figures/fig01_yygem_fieldlines.png`（三维场线图）。

最小 Python 用法：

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

## 使用要点

| 主题 | 说明 |
| --- | --- |
| 输入磁图 | 规则经纬网格的径向场（G，正值向外）。FITS 读取器按 `CRPIX/CRVAL/CDELT` 解释格点中心；也可用 `SphericalMagnetogram(latitude_deg=..., longitude_deg=..., values=..., lmax=...)` 直接构造 |
| 几何 | 星心与半径单位 $R_\odot$；源面须包住两星：$R_{ss}>\max_s(\lvert\mathbf c_s\rvert+R_s)$；自转轴默认平行 $z$，可用 `map_rotation_deg` 加经度偏移 |
| 求解参数 | `lmax`（外展开阶数）、`lmax_regular`（原点正则块阶数）、`n_phi/n_theta`（星面采样）、`n_source_phi/n_source_theta`（源面弱约束）、`svd_rtol`（截断阈值） |
| 场求值 | `field.potential`、`field.field`、`field.field_spherical`、`field.inside_stars`、`field.region`、`field.divergence`、`field.curl_magnitude` |
| 磁力线 | `trace_field_lines(field, n_per_star=180)` → `lines.counts()` / `lines.by_class("connecting")` |
| 可视化 | `render_scene(field, lines, "fig.png", camera=Camera(azimuth_deg=-90, elevation_deg=0))` |

## 原理

无电流日冕中 $\nabla\times\mathbf B=0$、$\nabla\cdot\mathbf B=0$，故

$$
\mathbf B=-\nabla\Psi,\qquad \nabla^2\Psi=0 .
$$

求解域是两颗恒星之外、源表面 $r<R_{ss}$ 之内。内边界为星面法向条件
$\mathbf B\cdot\hat{\mathbf n}_s=g_s$，外边界为源面上 $\Psi=0$（磁场径向化）。
关键点是星面法向与该点的全局径向不平行（YY Gem 上夹角中位数约 $73^\circ$），
因此磁图必须投到法向上，不能直接当成 $B_r$。

**方法 A（`origin`，对照）** 以全局原点为中心作单中心展开：

$$
\Psi=\sum_{\ell m}A_{\ell m}\left(r^{\ell}-\frac{R_{ss}^{2\ell+1}}{r^{\ell+1}}\right)Y_{\ell m}.
$$

源面条件逐项消元，结构最简洁；但含 $r^{-(\ell+1)}$，在 $r<r_{\min}=\min_s(\lvert\mathbf c_s\rvert-R_s)$
的内区按 $(r_{\min}/r)^{\ell+1}$ 伪放大，只能用于外区。

**方法 B（`two_center`，默认）** 以两颗星心为中心作外向展开，再加原点正则修正块：

$$
\Psi=\sum_{s=1}^{2}\sum_{\ell m}a^{(s)}_{\ell m}\frac{Y_{\ell m}(\hat{\boldsymbol\rho}_s)}{\rho_s^{\ell+1}}
+\sum_{\ell\le L_0}b_{\ell m}\,r^{\ell}Y_{\ell m}.
$$

它在整个求解域内正则（奇点只在各自星心，而星心不在域内），因此可以画两星之间的
连接场线；源面条件改为少量点上的弱 Dirichlet 约束，由正则块吸收。

**求解**：复系数拆分实部/虚部，堆叠成实超定线性系统；按列范数均衡后用截断 SVD 求解。
所有基函数通过正则固体球谐多项式求值与求梯度，避免极点处的 $1/\sin\theta$。
参考配置（YY Gem，$L=12$、$L_0=6$、$R_{ss}=4\,R_\odot$、$56\times28$ 采样）：
条件数 4.67、星面残差 $10^{-5}$–$10^{-4}$ G、内区场强 $10^1$ G 量级无尖峰。

## 数据与引用

仓库内 YY Gem A/B 磁图为 Kochukhov & Shulyak (2019) Figure 5 的数字化近似
（ApJ 873, 69；DOI 10.3847/1538-4357/ab06c5），由 FITS 头 `DATASRC=FIGURE DIGITIZATION`、
`DIGRMS≈26 G` 标识。文献条目见 `refs.bib`。

若在论文中使用本库，请引用上述数据来源，并说明所用的方法（`two_center`）与参数。

## 许可证

[MIT](LICENSE)，SPDX 标识符 `MIT`。
