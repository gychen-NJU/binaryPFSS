# binarypfss

[中文](README.md) ｜ [English](README.en.md)

双星势场源表面外推（binary potential-field source-surface extrapolation）的 Python 实现：
从两颗恒星的表面径向磁图出发，在无电流势场假定下重建两星之间与外部的三维磁场，
并提供场求值、磁力线追踪与三维可视化。

**主要能力**

- 双中心局部展开：两星心外向展开 + 原点正则修正块，全域正则、可画星间连接场线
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
```

## 快速开始

下面的例子完全自包含：用解析偶极构造两片星面磁图（不需要任何数据文件），求解势场并求一点的磁场。

```python
import numpy as np

from binarypfss import (BinaryGeometry, ExtrapolationConfig,
                        SphericalMagnetogram, Star, solve)
from binarypfss.field import PotentialField

# 星面网格（度）：纬度格点中心 x 经度格点中心
lat = np.arange(-89.5, 90.0, 1.0)
lon = np.arange(0.5, 360.0, 1.0)
lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
lat_rad, lon_rad = np.deg2rad(lat2d), np.deg2rad(lon2d)


def dipole_map(amplitude, tilt_deg):
    """解析偶极的星面径向场 B_r（G，正值向外），偶极轴在 x-z 平面内倾斜。"""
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
result = solve(geometry, ExtrapolationConfig(lmax=4, lmax_regular=3))  # 默认双中心

field = PotentialField(result)
print(result.diagnostics["condition_number"])   # 条件数
print(field.field([[0.0, 0.0, 1.0]]))           # 1 R_sun 处的 B 矢量（G）
```

把 `dipole_map(...)` 换成你自己的 `(n_lat, n_lon)` 数组即可用于真实磁图；
FITS 文件也可用 `SphericalMagnetogram.from_fits(...)` 读取（可选）。

## 使用要点

| 主题 | 说明 |
| --- | --- |
| 输入磁图 | 外部数组：`values` 为 `(n_lat, n_lon)` 的径向场（G，正值向外），配 `latitude_deg`/`longitude_deg` 格点中心；用 `SphericalMagnetogram(latitude_deg=..., longitude_deg=..., values=..., lmax=...)` 构造，内部拟合成球谐系数。FITS 可选（`from_fits`） |
| 几何 | 星心与半径单位 $R_\odot$；源面须包住两星：$R_{ss}>\max_s(\lvert\mathbf c_s\rvert+R_s)$；自转轴默认平行 $z$，可用 `map_rotation_deg` 加经度偏移 |
| 求解 | `solve(geometry, config)`：两星心外向展开 + 原点正则修正块（默认 `two_center`） |
| 求解参数 | `lmax`（外展开阶数）、`lmax_regular`（原点正则块阶数）、`n_phi/n_theta`（星面采样）、`n_source_phi/n_source_theta`（源面弱约束）、`svd_rtol`（截断阈值） |
| 场求值 | `field.potential`、`field.field`、`field.field_spherical`、`field.inside_stars`、`field.region`、`field.divergence`、`field.curl_magnitude` |
| 磁力线 | `trace_field_lines(field, n_per_star=180)` → `lines.counts()` / `lines.by_class("connecting")` |
| 可视化 | `render_scene(field, lines, "fig.png", camera=Camera(azimuth_deg=-90, elevation_deg=0))` |

## 示例

两个完整示例随包提供（`binarypfss.examples`），安装后可直接运行：

```bash
python -m binarypfss.examples.dipole_binary --outdir runs/example_dipole   # 两个解析偶极双星
python -m binarypfss.examples.yy_gem --outdir runs/example_yygem           # YY Gem 磁图（数据随包）
python -m binarypfss.examples --smoke                                      # 快速冒烟测试
```

每个示例输出 `summary.json`、`fieldlines.npz`、`figures/*.png`、`field.vtu` 与两颗星面
`field_star_{A,B}_surface.vtp`。仓库根目录的 `examples/` 只是入口脚本，实际代码与数据随包安装。

![YY Gem field lines](docs/fig01_yygem_fieldlines.png)

*YY Gem 参考算例：A/B 两颗星的输入磁图与三维场线（青=连接两星，蓝=开放，橙=闭合）。*

## 可视化

接上例，把求解结果画成三维场线图（球面按 $B_r$ 上色，青色=连接两星、蓝色=开放、橙色=闭合）：

```python
from binarypfss.plots import Camera, render_scene
from binarypfss.trace import trace_field_lines

lines = trace_field_lines(field, n_per_star=180, step=0.03)   # 自动分为 connecting/open/closed
print(lines.counts())
render_scene(field, lines, "fig01.png",
             camera=Camera(azimuth_deg=-90, elevation_deg=0),
             figsize=(11, 8.5), dpi=300)
```

外观可用 `render_scene` 的 `connecting_colour` / `default_colour` / `line_width` /
`sphere_pixels` / `texture_percentile` 等参数调整。若要二维切片，用
`field.field_magnitude(points)`（或 `field.field`）在任意网格上取值后自行
`pcolormesh` / `contourf` 即可。


### 磁图拟合对比

`plot_magnetogram_comparison` 把输入磁图与**解出的星面场**（$B\cdot\hat n$）放在一起（每颗星一行：输入 / 拟合 / 残差）：

```python
from binarypfss.plots import plot_magnetogram_comparison

plot_magnetogram_comparison([star.magnetogram for star in geometry.stars],
                            "magnetogram_fit.png", names=("A", "B"),
                            field=field)
```

不传 `field` 时，“拟合”列使用磁图的球谐重建（`m.evaluate`）；传 `field=field` 时改用解出的场在星面投影 $B\cdot\hat n$，残差 = 输入磁图 − 解出场。YY Gem 的对比残差（RMS≈0.05 G）主要来自磁图拟合误差，求解残差本身在 $10^{-5}$–$10^{-4}$ G 量级。

### 导出给 ParaView

`export_vts` 把解域内的三维场写成 VTK StructuredGrid（`.vts`）文件，ParaView 可直接打开：

```python
from binarypfss import export_vts

export_vts(field, "field.vts", spacing=0.1)   # 默认覆盖 [-R_ss, R_ss]^3
```

- 每个格点含矢量 `B` 与 `Bx, By, Bz`、球坐标分量 `Br, Bt, Bp`（G），以及
  `mask`（1 = 有效）与 `region`（-1 星内 / 0 日冕 / 1 腰区 / 2 源面外）；
- FieldData 带两颗星的 `star_centers`、`star_radii`、`source_surface_radius`、`r_min`（$R_\odot$）；
- 星内与源面外的点保留坐标、场值为 NaN 且 `mask = 0`，用 Threshold 过滤 `mask`（或 NaN）即可只显示解域；
- 同目录自动生成同名 `.json` 元数据（网格、星心/半径、单位、配置）。


需要非结构网格（`.vtu`）或星面磁图时用 `export_vtu`（默认 spacing 0.1）：

```python
from binarypfss import export_vtu

export_vtu(field, "field.vtu")   # 同时写 field_star_A_surface.vtp、field_star_B_surface.vtp
```

星面 `.vtp` 是带 `Br` 点数据的球面 PolyData，中心与半径已按几何放置。

ParaView 中可用 `B` 追踪 streamline、按 `Br` 上色；星体可用 Sphere source 按
`star_centers` / `star_radii` 放置。

## 原理

无电流日冕中 $\nabla\times\mathbf B=0$、$\nabla\cdot\mathbf B=0$，故

$$
\mathbf B=-\nabla\Psi,\qquad \nabla^2\Psi=0 .
$$

求解域是两颗恒星之外、源表面 $r<R_{ss}$ 之内。内边界为星面法向条件
$\mathbf B\cdot\hat{\mathbf n}_s=g_s$，外边界为源面上 $\Psi=0$（磁场径向化）。
星面法向与该点的全局径向不平行（YY Gem 上夹角中位数约 $73^\circ$），
因此磁图必须投到法向上，不能直接当成 $B_r$。

**从原点展开出发。** 以全局原点为中心作球谐展开，并按源面条件 $\Psi(R_{ss})=0$
逐项消去外解，得到

$$
\Psi=\sum_{\ell m}A_{\ell m}\left(r^{\ell}-\frac{R_{ss}^{2\ell+1}}{r^{\ell+1}}\right)Y_{\ell m}.
$$

它在原点附近含 $r^{-(\ell+1)}$，而原点位于两星之间的求解域内；展开在
$r<r_{\min}=\min_s(\lvert\mathbf c_s\rvert-R_s)$ 的内区按 $(r_{\min}/r)^{\ell+1}$ 放大，
无法描述近星面和腰区。

**过渡到两点展开。** 把奇点移到各自星心：两颗星各作一个以星心为中心的外向展开，
再加原点正则修正块来承担源面条件，

$$
\Psi=\sum_{s=1}^{2}\sum_{\ell m}a^{(s)}_{\ell m}\frac{Y_{\ell m}(\hat{\boldsymbol\rho}_s)}{\rho_s^{\ell+1}}
+\sum_{\ell\le L_0}b_{\ell m}\,r^{\ell}Y_{\ell m}.
$$

每个外向展开只在自身星心奇异，而星心不在求解域内，因此全域正则，可画两星之间的
连接场线；源面条件由少量点上的弱 Dirichlet 约束实现，由正则块吸收。

**求解**：复系数拆分实部/虚部，堆叠成实超定线性系统；按列范数均衡后用截断 SVD 求解。
所有基函数通过正则固体球谐多项式求值与求梯度，避免极点处的 $1/\sin\theta$。
参考配置（YY Gem，$L=12$、$L_0=6$、$R_{ss}=4\,R_\odot$、$56\times28$ 采样）：
条件数 4.67、星面残差 $10^{-5}$–$10^{-4}$ G、内区场强 $10^1$ G 量级无尖峰。

## 数据与引用

YY Gem A/B 磁图（本库不附带）来自 Kochukhov & Shulyak (2019, ApJ 873, 69；
DOI 10.3847/1538-4357/ab06c5) Figure 5 的数字化近似；使用本库时需自行准备磁图数据
（`B_r`，单位 G）。

若在论文中使用本库，请引用上述数据来源，并说明所用的方法（`two_center`）与参数。

## 许可证

[MIT](LICENSE)，SPDX 标识符 `MIT`。
