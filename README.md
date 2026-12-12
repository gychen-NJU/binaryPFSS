# binarypfss

**双星势场源表面外推（binary potential-field source-surface extrapolation）的 Python 实现。**

给定两颗恒星各自的光球径向磁图、星心位置与半径，以及一个共同源表面半径，
本库在**无电流势场**假定下重建两星之间与外部日冕的三维磁场，并提供场求值、
磁力线追踪、连通性分类和三维可视化。

- 两种求解方法：**双中心局部展开（默认，`two_center`）** 与 **单中心全局展开（`origin`，对照用）**
- 星面边界严格按**法向分量**施加（不是把磁图当 $B_r$ 用）
- 球谐基函数用**正则固体球谐多项式**求值，极点与原点附近无奇异
- 大矩阵按列均衡 + 截断 SVD 求解，可报告条件数、秩、残差
- 向量化 RK4 磁力线追踪，自动分类为 `connecting` / `open` / `closed`
- 自包含三维渲染器：球面磁图纹理、光照、遮挡消隐、分类配色
- 14 个单元/集成测试；一条命令复现 YY Gem 参考算例

> 项目工作约定（任务编号、提示词存档、文献库、计算节点规则）见 [`AGENTS.md`](AGENTS.md)。
> 两份方法推导手稿见 [`md/双星PFSS外推_推导与实现.md`](md/双星PFSS外推_推导与实现.md)
> 与 [`md/双星PFSS_原点奇性与内区外推.md`](md/双星PFSS_原点奇性与内区外推.md)。

---

## 目录

- [1. 简介](#1-简介)
- [2. 安装](#2-安装)
- [3. 快速开始](#3-快速开始)
- [4. 使用指南](#4-使用指南)
- [5. 原理](#5-原理)
- [6. 参考算例与验证](#6-参考算例与验证)
- [7. 项目结构](#7-项目结构)
- [8. 常见问题](#8-常见问题)
- [9. 局限与适用域](#9-局限与适用域)
- [10. 引用](#10-引用)
- [11. 许可证](#11-许可证)

---

## 1. 简介

PFSS（potential-field source-surface）模型把恒星日冕近似为无电流势场，
并在一个称为**源表面**的外球面上强制磁场径向化。单星情形已有成熟实现；
密近双星的困难在于求解域不再是以一颗恒星为中心的单连通球壳：

- 两颗恒星各自是一个**球形内边界**，球心不在全局原点；
- 原点落在求解域**内部**；
- 星面法向 $\hat{\mathbf n}_s$ 与该点的全局径向 $\hat{\mathbf r}$ **不平行**
  （YY Gem 上夹角中位数约 $73^\circ$），因此磁图数据不能直接当作 $B_r$ 使用。

本库实现了两种处理路线（详见 [§5](#5-原理)）：

| 方法 | 基函数 | 优点 | 缺点 |
| --- | --- | --- | --- |
| `two_center`（默认） | 两星各一套外向多极展开 + 原点正则修正块 | 整个求解域内正则，可画两星之间的连接场线；条件数极好 | 源面条件为弱约束；未知量翻倍 |
| `origin` | 全局单中心展开，源面条件逐项消元 | 结构最简洁，外区精度由 $L$ 控制 | 内区（$r<r_{\min}$）按 $(r_{\min}/r)^{\ell+1}$ 伪放大，不可用 |

参考算例（YY Gem，$L=12$）结果：条件数 4.67、星面残差 $10^{-5}$–$10^{-4}$ G、
腰区场强 $10^{1}$ G 量级无尖峰、360 条种子场线中 18 条连接两星。

---

## 2. 安装

### 2.1 系统要求

- Python ≥ 3.9（开发与验证环境：Python 3.9.7）
- Linux / macOS；Windows 未测试（纯 numpy/matplotlib，理论上可用）
- 无需编译器、MPI 或 GPU；单核即可运行参考算例（约 15 s）

### 2.2 依赖

| 包 | 版本要求 | 用途 |
| --- | --- | --- |
| `numpy` | ≥ 1.20 | 全部数值计算 |
| `scipy` | ≥ 1.7 | SVD、Gauss–Legendre 节点 |
| `astropy` | ≥ 4.3 | 读取 FITS 磁图 |
| `matplotlib` | ≥ 3.4 | 三维渲染与出图 |

### 2.3 安装方式

**方式一：可编辑安装（推荐开发用）**

```bash
cd /mn/stornext/u3/guoyinc/Documents/2026/binaryPFSS
python -m pip install -e .
```

可编辑安装需要 **pip ≥ 21.3**（PEP 660）。本机 Anaconda 自带的是 pip 21.2.4，
会报 "editable mode currently requires a setuptools-based build" 或把包装成 `UNKNOWN`。
此时任选一种：

```bash
# (a) 升级本环境的 pip
python -m pip install --upgrade pip

# (b) 建独立虚拟环境（推荐，不污染 Anaconda base）
python -m venv .venv
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -e .
```

**方式二：不安装，直接用 `PYTHONPATH`**

```bash
cd /mn/stornext/u3/guoyinc/Documents/2026/binaryPFSS
PYTHONPATH=src python3 -m binarypfss.examples.yy_gem --outdir runs/yygem
```

仓库内所有复现命令都按这种方式验证过；若不想改环境，这是最省事的路径。

**方式三：普通（非可编辑）安装到当前环境**

```bash
python -m pip install .          # 安装后 binarypfss 进入 site-packages
```

安装后可用的命令：

```bash
binarypfss-yy-gem --help         # 命令行入口（等价于 python -m binarypfss.examples.yy_gem）
```

### 2.4 验证安装

```bash
python -c "import binarypfss; print(binarypfss.__version__)"   # 0.1.0
PYTHONPATH=src python3 -m pytest tests -q                      # 14 passed（约 4 s）
```

运行参考算例并检查输出：

```bash
python -m binarypfss.examples.yy_gem --outdir runs/check --no-render
cat runs/check/summary.json | head -40
```

期望看到 `"condition_number": 4.66...`、`"star_residual_rms": [~1.7e-5, ~5.0e-4]`。

### 2.5 常见安装问题

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `editable mode currently requires a setuptools-based build` | pip < 21.3 | 升级 pip 或改用 venv；或直接 `PYTHONPATH=src` |
| 安装成功但 `import binarypfss` 失败 | 装成了 `UNKNOWN`（旧 pip 忽略 `pyproject.toml`） | `pip uninstall binarypfss` 后用新 pip 重装 |
| `ModuleNotFoundError: astropy` | 依赖未装（本机 base 环境已自带） | `python -m pip install astropy` |
| matplotlib 出图中文变方框 | 系统仅 1 个中文字体 | 图内文字用英文（本项目约定） |
| 想卸载 | — | `python -m pip uninstall binarypfss` |

---

## 3. 快速开始

```bash
cd /mn/stornext/u3/guoyinc/Documents/2026/binaryPFSS

# 测试 + YY Gem L=12 外推 + 磁力线 + 三维图（约 15–20 s，单核）
bash 001_binary_pfss_library/code/00_run_all.sh
```

输出写入 `001_binary_pfss_library/runs/20261213-0630_yygem_L12/`：

```text
runs/20261213-0630_yygem_L12/
├── cmd.sh                 实际执行的完整命令
├── run.log                stdout/stderr
├── env.txt                节点、Python、包版本、git commit
├── summary.json           几何 / 配置 / 诊断 / 场统计 / 场线统计
├── fieldlines.npz         全部磁力线折线与分类（可复渲染）
└── figures/
    └── fig01_yygem_fieldlines.png
```

`summary.json` 的 `diagnostics` 是最先该看的部分：

```json
{
  "rank": 768, "n_unknowns": 768, "condition_number": 4.67,
  "star_residual_rms": [1.7e-05, 5.0e-04],
  "star_data_rms": [209.2, 127.5],
  "source_potential_rms": 0.039
}
```

命令行参数（`binarypfss-yy-gem --help` 可查全部）：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--input-dir` | `input` | 磁图目录 |
| `--outdir` | `runs/yygem` | 输出目录 |
| `--lmax` | 12 | 外展开截断阶数 $L$ |
| `--lmax-regular` | 6 | 原点正则块阶数 $L_0$ |
| `--seeds-per-star` | 180 | 每星场线种子数 |
| `--step` | 0.03 | RK4 弧长步长（$R_\odot$） |
| `--max-steps` | 1000 | 每条线最大步数 |
| `--azimuth` / `--elevation` | −90 / 0 | 相机方位角 / 仰角（度） |
| `--dpi` | 300 | 出图分辨率 |
| `--no-render` | — | 只算不画 |

---

## 4. 使用指南

### 4.1 输入磁图

内置 FITS 读取器面向"规则经纬网格的径向磁图"，要求：

| 项 | 约定 |
| --- | --- |
| 数据 | 二维 `B_r`，单位 **G**，正值向外 |
| 网格 | 等间隔经纬度（cell-centred），经度方向周期 |
| 头字段 | `CRPIX1/CRVAL1/CDELT1`（经度）、`CRPIX2/CRVAL2/CDELT2`（纬度）给出格点中心；`RSTAR`、`CENX/CENY/CENZ` 给出半径与星心（$R_\odot$）；`LMAX` 给磁图阶数 |
| 坐标系 | 经度零方向与方向、北极、是否含单极由 `LONZERO/LONDIR/NORTH/MONOPOLE` 描述；本库按零经度 = 全局 +X、+X→+Y、北极 = +Z 解释 |

```python
from binarypfss import SphericalMagnetogram

m = SphericalMagnetogram.from_fits("input/YY_Gem_A_Br_digitized_L10.fits")
print(m.name, m.lmax, m.values.shape)          # YY Gem A 10 (180, 360)
print(m.net_flux(0.614))                       # 净通量（G R_sun^2），应接近 0
print(m.reconstruction_rms())                  # 谐波重构与输入网格的 RMS 差
```

若磁图不是 FITS，可以直接用数组构造（轴顺序为 `[lat, lon]`）：

```python
import numpy as np
lat = np.arange(-89.5, 90.0, 1.0)              # 度
lon = np.arange(0.5, 360.0, 1.0)               # 度
br = np.load("my_map.npy")                     # (180, 360)，单位 G
m = SphericalMagnetogram(latitude_deg=lat, longitude_deg=lon,
                         values=br, lmax=10, name="my star")
```

磁图在库内部会被展开成复球谐系数（面积加权积分），因此可以平滑地在
Gauss–Legendre 采样点、场线种子点等任意方向上求值，不需要自己做双线性插值。
`lmax` 应取输入数据的真实阶数（YY Gem 数字化图为 10），不要虚高。

### 4.2 几何与配置

```python
from binarypfss import BinaryGeometry, Star

stars = (Star("A", (-1.956997565, 0.0, 0.0), 0.614, magnetogram=map_a),
         Star("B", ( 1.955830825, 0.0, 0.0), 0.612, magnetogram=map_b))
geometry = BinaryGeometry(stars=stars, source_surface_radius=4.0)

print(geometry.separation)   # 3.9128 R_sun
print(geometry.r_min)        # 1.343 R_sun：能容纳两星的最小球半径
```

约束：

- 星心用**全局 Cartesian**坐标、单位 $R_\odot$，两星默认在 $x$ 轴上；
- 两星自转轴默认平行全局 $z$ 轴；磁图有经度偏移时用
  `Star(..., map_rotation_deg=δ)`（磁图零经度相对全局 +X 的转动）；
- 源表面必须包住两星：$R_{ss}>\max_s(\lvert\mathbf c_s\rvert+R_s)$；
- `regular_scale` 是正则修正块的参考半径，默认等于 $R_{ss}$。

求解参数：

```python
from binarypfss.solver import ExtrapolationConfig

config = ExtrapolationConfig(
    lmax=12,             # 外展开截断阶数 L
    lmax_regular=6,      # 原点正则块阶数 L0（0 = 关闭）
    n_phi=56, n_theta=28,          # 每星星面采样：经度等间隔 + 纬度 Gauss–Legendre
    n_source_phi=24, n_source_theta=12,  # 源面弱约束采样（0 = 不施加）
    source_weight=1.0,   # 源面 Dirichlet 行权重
    svd_rtol=1e-11,      # 相对奇异值截断阈值
    exclude_monopole=True,        # 舍去 l=0（输入净通量为 0 时必须）
)
```

选择经验：

- $L$ 控制模型的角分辨率。输入磁图阶数为 $L_{\rm map}$ 时，$L$ 取 $L_{\rm map}$ 或略高
  （参考算例 $L_{\rm map}=10$、$L=12$）；$L$ 太高会把数值噪声拟合进去，并使条件数恶化。
- $L_0$ 只需覆盖源面条件所需的大尺度部分（4–8），过大没有收益。
- 星面采样 $(N_\varphi,N_\theta)$ 要能精确积分到 $\sim L$ 阶：$N_\theta\ge L+2$ 较稳；
  参考算例用 $56\times28$（乘积积分对 $\ell\lesssim27$ 精确）。
- $R_{ss}$ 是模型参数：经验取 $(2$–$4)\max_s(\lvert\mathbf c_s\rvert+R_s)$；
  取太小会过早把磁力线压成径向，取太大则趋向无源面处理。

### 4.3 求解

```python
from binarypfss.solver import solve_two_center, solve_origin_expansion

result = solve_two_center(geometry, config)     # 默认方法（推荐）
# result_origin = solve_origin_expansion(geometry, config)   # 对照用

print(result.method, len(result.bases), result.diagnostics["condition_number"])
print(result.diagnostics["star_residual_rms"])   # 与输入磁图比较的 rms（G）
print(result.diagnostics["source_potential_rms"])# 源面上 Ψ 的 rms（弱约束残差）
```

`ExtrapolationResult` 的字段：

| 字段 | 含义 |
| --- | --- |
| `geometry` / `config` | 输入的几何与配置 |
| `method` | `"two_center"` 或 `"origin"` |
| `bases` | 基函数对象列表（星 A、星 B、可选正则块） |
| `coefficients` | 每个基函数的复系数数组 |
| `diagnostics` | 奇异值、秩、条件数、星面残差、源面 Ψ、行列数、列范数范围 |

健康检查建议（参考算例的量级）：

- `rank == n_unknowns`：满秩；若有截断需检查 `svd_rtol` 与条件数；
- 星面残差应远小于输入磁图 rms（参考算例 $10^{-5}$–$10^{-4}$ G vs $10^2$ G）；
- `source_potential_rms` 相对场强尺度应很小（参考算例 0.039）。

### 4.4 场的求值

```python
from binarypfss.field import PotentialField

field = PotentialField(result)

pts = [[0.0, 0.0, 1.0], [1.0, 0.5, -0.3]]        # 全局 Cartesian，单位 R_sun
psi = field.potential(pts)                        # 标量势（G R_sun）
b = field.field(pts)                              # (N, 3) 全局 Cartesian 分量，G
b_mag = field.field_magnitude(pts)                # 场强，G
br, bt, bp = field.field_spherical(pts)           # 全局球坐标分量

inside = field.inside_stars(pts)                  # 是否落在恒星内部（未定义）
region = field.region(pts)                        # 0=外区，1=腰区(r<r_min)，-1=星内

print(field.divergence(pts[:1]))                  # 有限差分 ∇·B（诊断）
print(field.curl_magnitude(pts[:1]))              # 有限差分 |∇×B|（诊断）
```

约定：

- 位置单位 $R_\odot$，磁场单位 G；
- $\mathbf B=-\nabla\Psi$；
- 若点落在恒星内部，求值没有物理意义（`inside_stars` 为 True）；
- `region` 的"腰区"是方法 A 不可信、方法 B 只是解析延拓的区域，报告时应标注。

### 4.5 磁力线追踪与分类

```python
from binarypfss.trace import trace_field_lines, surface_seeds

lines = trace_field_lines(field, n_per_star=180, step=0.03, max_steps=1000)
print(lines.counts())            # {'connecting': 18, 'open': 47, 'closed': 295}

for line in lines.by_class("connecting"):
    print(line.shape)            # (n_points, 3) 折线

# 自定义种子：单位球面上的方向（会被放大/平移到星面附近）
seeds = surface_seeds(n_per_star=50, offset=1.004)   # offset 相对星半径
```

分类含义：

| 类别 | 判据 |
| --- | --- |
| `connecting` | 一条线的两端分别落在两颗恒星表面 |
| `open` | 至少有一端穿过源表面（$r\ge R_{ss}$） |
| `closed` | 两端落在同一颗恒星表面 |

追踪细节：`dx/ds = ±B/|B|`（弧长参数化）、RK4、双向积分；
终止条件为进入恒星、$r\ge R_{ss}$、$|B|$ 过小或步数用尽。
`step` 建议 0.02–0.03 $R_\odot$；`max_steps` 需覆盖最长线的弧长。

> `counts()` 只是**拓扑计数**：种子在球面上均匀，没有按磁通加权，
> 不能读成"连接磁通占比"。需要通量占比时应按 $|B_r|\,\mathrm dS$ 抽样种子。

### 4.6 可视化

```python
from binarypfss.plots import Camera, render_scene

render_scene(field, lines, "fig01.png",
             camera=Camera(azimuth_deg=-90, elevation_deg=0),
             line_width=0.9, alpha=0.95,
             figsize=(11.0, 8.5), dpi=300, sphere_pixels=900,
             texture_percentile=99.5,
             connecting_colour="#2ed8c9", default_colour="#d8cb55")
```

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `camera` | `Camera(-90, 0)` | 正交相机：方位角 / 仰角（度） |
| `line_width` / `alpha` | 0.9 / 0.95 | 场线线宽（pt）与不透明度 |
| `figsize` / `dpi` | (11, 8.5) / 300 | 画布尺寸与分辨率 |
| `sphere_pixels` | 700 | 每颗星球面纹理的采样像素（含 2× 超采样） |
| `texture_percentile` | 99.5 | 球面颜色上限取 $|B_r|$ 的哪个百分位 |
| `connecting_colour` / `default_colour` | 青 / 黄 | 连接两星 / 其余场线颜色 |
| `hide_short_lines` | 0 | 丢弃弧长小于该值的线（$R_\odot$） |
| `xlim` / `zlim` | 自动 | 视野范围（屏幕横 / 纵坐标） |

渲染器是正交投影 + 画家算法的自实现（不是 mplot3d）：球面按 $B_r$ 上色并加
Lambert 光照，场线逐点做球面遮挡检测后分段绘制，因此线会被球正确遮挡。

若已有 `fieldlines.npz`（运行产物，`runs/` 不入 git，需先跑过算例），可以只重渲染而不重算：

```python
import numpy as np
from binarypfss.trace import FieldLineSet
from binarypfss.plots import Camera, render_scene

d = np.load("001_binary_pfss_library/runs/20261213-0630_yygem_L12/fieldlines.npz",
            allow_pickle=True)
pts, off = d["points"], d["offsets"]
lines = FieldLineSet(lines=[pts[off[i]:off[i+1]] for i in range(len(off)-1)],
                     starts=list(d["starts"]), end_minus=list(d["end_minus"]),
                     end_plus=list(d["end_plus"]), classes=list(d["classes"]),
                     step=0.03, max_steps=1000)
render_scene(field, lines, "redo.png")
```

### 4.7 参数扫描与并行

一次求解是确定性的、无随机性（场线种子是 Fibonacci 球面），因此扫描很直接：

```python
import json
from binarypfss.solver import ExtrapolationConfig, solve_two_center

rows = []
for lmax in (8, 10, 12, 14, 16):
    res = solve_two_center(geometry, ExtrapolationConfig(lmax=lmax))
    d = res.diagnostics
    rows.append(dict(lmax=lmax, cond=d["condition_number"], rank=d["rank"],
                     res_a=d["star_residual_rms"][0], res_b=d["star_residual_rms"][1]))
json.dump(rows, open("sweep_lmax.json", "w"), indent=2)
```

- 每个参数组合的求解是**独立**的，可以直接用 `multiprocessing` / `xargs -P`
  并行；进程数 ≤ 物理核数 × 0.9；
- 单核内存 < 2 GB（$L\le16$），$L=20$ 时 SVD 规模约 $10^4\times10^3$，仍属轻量；
- 需要长时间、多核的大扫描时按 [`AGENTS.md`](AGENTS.md) §8 登录 `hyades*`/`eagle7`，
  不要在登录节点 `tsih4` 起大规模并行；
- 把每个组合的参数与输出写进 `runs/<tag>/args.jsonl`，便于复现。

---

## 5. 原理

### 5.1 物理假设

无电流日冕中

$$
\nabla\times\mathbf B=0 \;\Longrightarrow\; \mathbf B=-\nabla\Psi,
\qquad
\nabla\cdot\mathbf B=0 \;\Longrightarrow\; \nabla^2\Psi=0 .
$$

求解域与边界：

$$
\Omega=\{\mathbf x:\ r<R_{ss},\ \rho_s>R_s\ (s=1,2)\},\qquad
\rho_s=\lvert\mathbf x-\mathbf c_s\rvert,
$$

$$
\mathbf B\cdot\hat{\mathbf n}_s=g_s\ \text{于星面 }S_s,
\qquad
\Psi=0\ \text{于源表面 }S_0 .
$$

$g_s$ 是磁图给出的星面径向场（正值向外），$\hat{\mathbf n}_s=\hat{\boldsymbol\rho}_s$ 是星面外法向。

### 5.2 为什么必须投影

星面法向与该点**全局**径向不平行：

$$
\hat{\mathbf n}_s\ne\hat{\mathbf r}
\qquad(\text{YY Gem 上夹角中位数}\approx73^\circ).
$$

若强行令全局 $B_r=g_s$，等价于把边界条件加在错误的面上：在约 28% 的星面上
连符号都反了。本库的两种方法都严格使用 $\mathbf B\cdot\hat{\mathbf n}_s=g_s$；
方法 A 显式引入三个投影系数，方法 B 则在 Cartesian 坐标系里直接点乘（更简洁）。

### 5.3 方法 A：单中心全局展开

通解（含源面条件逐项消元后）为

$$
\Psi(\mathbf x)=\sum_{\ell=0}^{L}\sum_{m=-\ell}^{\ell}
A_{\ell m}\underbrace{\left(r^{\ell}-\frac{R_{ss}^{2\ell+1}}{r^{\ell+1}}\right)}_{f_\ell(r)}
Y_{\ell m}(\hat{\mathbf r}),
$$

场的球坐标分量为

$$
B_r=-\sum A_{\ell m}f'_\ell\,Y_{\ell m},\quad
B_\theta=-\sum A_{\ell m}\frac{f_\ell}{r}\partial_\theta Y_{\ell m},\quad
B_\varphi=-\sum A_{\ell m}\frac{f_\ell}{r}\frac{\mathrm im}{\sin\theta}Y_{\ell m}.
$$

星面法向条件在全局球基下展开，得到每个模式对每个采样点的三项贡献：

$$
\alpha_{\mu\nu}=-f'_\ell(r_\mu)Y_{\mu\nu}\xi_\mu,\quad
\beta_{\mu\nu}=-\frac{f_\ell(r_\mu)}{r_\mu}(\partial_\theta Y)_{\mu\nu}\eta_\mu,\quad
\gamma_{\mu\nu}=-\frac{f_\ell(r_\mu)}{r_\mu}\frac{\mathrm im}{\sin\theta_\mu}Y_{\mu\nu}\zeta_\mu,
$$

其中 $(\xi,\eta,\zeta)$ 是 $\hat{\mathbf n}$ 在 $(\hat{\mathbf r},\hat{\boldsymbol\theta},\hat{\boldsymbol\varphi})$ 上的分量。
两星共用同一组系数（它们描述同一个场），堆叠后超定，实部虚部分离后用最小二乘求解。

**适用域限制**：$f_\ell$ 含 $r^{-(\ell+1)}$，在 $r<r_{\min}=\min_s(\lvert\mathbf c_s\rvert-R_s)$
的内区产生伪放大，放大因子为

$$
\mathcal A_\ell(r)=\left(\frac{r_{\min}}{r}\right)^{\ell+1}.
$$

YY Gem 的 $r_{\min}=1.343\,R_\odot$，内区场强可达 $10^{24}$ G 量级。因此方法 A
只能用于 $r>r_{\min}$；本库保留它作对照与收敛性检查。

### 5.4 方法 B：双中心局部展开（默认）

以两颗星心为中心的外向展开 + 以原点为中心的低阶正则修正块：

$$
\Psi(\mathbf x)=\sum_{s=1}^{2}\sum_{\ell=1}^{L}a^{(s)}_{\ell m}
\frac{Y_{\ell m}(\hat{\boldsymbol\rho}_s)}{\rho_s^{\ell+1}}
+\sum_{\ell=1}^{L_0}b_{\ell m}\,r^{\ell}Y_{\ell m}(\hat{\mathbf r}).
$$

- 每个外向展开只在**自己的星心**奇异，而星心不在 $\Omega$ 内，故 $\Omega$ 内处处正则；
- 星面法向条件退化：在 $S_s$ 上 $\hat{\boldsymbol\rho}_s=\hat{\mathbf n}_s$，
  单一展开对 $-\partial_{\rho_s}\Psi$ 的贡献是 $(\ell+1)Y_{\ell m}$；
- 源面条件 $\Psi(R_{ss})=0$ 不再能逐项消元，改为在源面取少量点作为**弱 Dirichlet 行**
  （参考算例 $24\times12$ 点、权重 1）；
- 原点正则块 $r^{\ell}Y_{\ell m}$（$\ell\le L_0$）在原点附近正则，专门吸收源面条件；
- **交叉项**：星 A 的展开在星 B 星面上仍有贡献（反之亦然），边界方程必须包含它；
  只写"本星块"会漏掉这部分，星面残差会从 $10^{-5}$ G 升到 $10^{-1}$ G 量级。

两星与正则块共用一组未知量，全部边界方程联立成实超定系统。

**为什么不用"逐星 PFSS 后叠加"**：叠加解通常不满足对方星面条件，也不满足共同的源面条件；
方法 B 不是两个独立解相加，而是**同一个势场**在两组局部基下展开。

### 5.5 固体球谐与求值

球谐约定（复、正交归一、含 Condon–Shortley 相位）：

$$
Y_{\ell m}(\theta,\varphi)=(-1)^m\sqrt{\frac{2\ell+1}{4\pi}\frac{(\ell-m)!}{(\ell+m)!}}\,
P_\ell^m(\cos\theta)\,e^{\mathrm im\varphi},\quad m\ge0,
$$

$$
Y_{\ell,-m}=(-1)^mY_{\ell m}^{*},\qquad
\partial_\theta Y_{\ell m}=\frac{1}{\sin\theta}
\left[\ell C_{\ell m}Y_{\ell+1,m}-(\ell+1)C_{\ell-1,m}Y_{\ell-1,m}\right],
$$

$$
C_{\ell m}=\sqrt{\frac{(\ell+1)^2-m^2}{(2\ell+1)(2\ell+3)}} .
$$

为了避免 $1/\sin\theta$ 在极点与原点附近的数值问题，实现中不使用极角求值，而是用
**正则固体球谐**

$$
P_{\ell m}(\mathbf u)=\lvert\mathbf u\rvert^{\ell}Y_{\ell m}(\hat{\mathbf u}),
$$

它是 $(\mathbf u_x,\mathbf u_y,\mathbf u_z)$ 的 $\ell$ 次齐次调和多项式，由三项递推
（见 `binarypfss/harmonics.py` 文档注释）生成系数，再用单项式矩阵一次性算出
$P$ 与 $\partial_x P,\partial_y P,\partial_z P$。所有梯度随后在 Cartesian 坐标下
点乘法向或投影到球基，因此极点不特殊、原点不发散。

### 5.6 线性代数与数值细节

1. 每个基函数在采样点给出复数值（势）与复矢量（场），组成复设计矩阵 $\mathsf M$ 与实右端 $\mathbf g$；
2. 拆实虚部：$\mathsf M\mathbf A=\mathbf g$ 变成两组实方程
   $\operatorname{Re}\mathsf M\,\mathbf a-\operatorname{Im}\mathsf M\,\mathbf b=\mathbf g$、
   $\operatorname{Im}\mathsf M\,\mathbf a+\operatorname{Re}\mathsf M\,\mathbf b=\mathbf 0$；
3. 按列范数均衡：$\widetilde{\mathsf M}=\mathsf M\mathsf D^{-1}$，消掉列尺度的巨大动态范围；
4. 对 $\widetilde{\mathsf M}$ 做经济 SVD，保留 $\sigma_k>\varepsilon\sigma_1$ 的模态
   （参考算例 $\varepsilon=10^{-11}$，768/768 全保留）；
5. 反变换回系数，并用原矩阵计算残差、条件数、秩。

参考算例：$L=12$、$L_0=6$ 时复未知量 384 个（实未知量 768），实方程 6848 个；
列均衡后条件数 4.67——这是方法 B 相对方法 A（$10^{6}$–$10^{16}$）的主要优势。

若需要更平滑的解，可把 SVD 截断换成 Tikhonov 滤波
$\sigma_k\to\sigma_k^2/(\sigma_k^2+\mu)$（见推导文档 §6.4），当前实现保留截断 SVD。

### 5.7 磁力线与分类

场线按弧长参数化积分：

$$
\frac{\mathrm d\mathbf x}{\mathrm ds}=\pm\frac{\mathbf B(\mathbf x)}{\lvert\mathbf B\rvert},
$$

用经典 RK4，从星面外侧的种子点**双向**积分；遇到恒星表面、$r\ge R_{ss}$、
场强过小或步数用尽即终止。按两端落点分类

$$
\text{connecting}:\ A\leftrightarrow B,\qquad
\text{open}:\ \text{至少一端到源面},\qquad
\text{closed}:\ \text{两端同星}.
$$

### 5.8 精度、收敛与适用域

- **星面残差**由模型空间与输入数据的匹配决定：方法 B 在 $L\ge L_{\rm map}$ 时可把
  平滑的数字化磁图拟合到 $10^{-5}$ G；这反映的是"模型能表示这条曲线"，不是观测精度。
- **条件数**随 $L$ 增长：方法 B 在 $L=12$ 时约 5，$L=20$ 仍远好于方法 A；
  方法 A 在 $L=12$ 时约 $6.5\times10^{6}$，$L\ge24$ 后双精度不稳。
- **内区**：方法 A 在 $r<r_{\min}$ 不可用；方法 B 的整个求解域正则，但内区是
  "由边界条件唯一确定的最小能量延拓"，不是观测约束，报告时必须注明。
- **角度分辨率**：球谐阶数 $L$ 对应的角尺度约 $\pi/L$；星面上的结构投影到全局球面
  时视角尺度被压缩，故方法 A 需要 $L\gtrsim(d/R_s)\ell_{\rm local}$；
  方法 B 以星心为中心展开，没有这个放大要求，$L\approx L_{\rm map}+2$ 已足够。

---

## 6. 参考算例与验证

配置：YY Gem A/B（$a=0.614/0.612\,R_\odot$，$c=(-1.956997565,+1.955830825,0,0)\,R_\odot$），
源面 $R_{ss}=4\,R_\odot$，$L=12$，$L_0=6$，$L_{\rm map}=10$，$56\times28$ 采样。

| 量 | 值 |
| --- | --- |
| 条件数 / 秩 | 4.67 / 768（满秩） |
| 星 A 星面残差 rms | $1.7\times10^{-5}$ G（输入 rms 209.2 G，相关系数 1.0000000） |
| 星 B 星面残差 rms | $5.0\times10^{-4}$ G（输入 rms 127.5 G，相关系数 1.0000000） |
| 源面 $\Psi$ rms | 0.039 |
| 腰区 $\lvert B\rvert$ 中位 / 最大 | 5.9 / 50 G |
| 外区 $\lvert B\rvert$ 中位 / 最大 | 3.0 / 324 G |
| $\lvert\nabla\cdot\mathbf B\rvert$、$\lvert\nabla\times\mathbf B\rvert$（相对） | $1.7\times10^{-8}$、$6.5\times10^{-9}$ |
| 场线（360 种子） | connecting 18、open 47、closed 295 |
| 运行时间 | 约 15 s（单核，登录节点） |

测试（`pytest tests -q`，14 项）：

| 文件 | 覆盖 |
| --- | --- |
| `test_harmonics.py` | 球谐值对 scipy、正交归一、齐次性、梯度对有限差分、单项式矩阵 |
| `test_geometry_basis.py` | Gauss–Legendre 节点、星面采样、几何量、磁图重构、外展开径向响应 $(l+1)Y$、基函数场 vs $-\nabla\Psi$ |
| `test_solver.py` | 方法 B / 方法 A 合成场恢复（$10^{-8}$ 相对）、无散无旋诊断 |

合成场恢复是"组装—求解—求值"三条路径的自洽性检查；星面数据由两星展开之和生成
（包含交叉项），这是该测试能通过的前提。

---

## 7. 项目结构

```text
binaryPFSS/
├── AGENTS.md                    项目规范（任务、提示词存档、文献、计算节点）
├── pyproject.toml               安装配置（src 布局）
├── LICENSE                      MIT
├── README.md                    本文件
├── refs.bib / LITERATURE.md     文献库与清单（Crossref 核实）
├── src/binarypfss/
│   ├── harmonics.py             固体球谐多项式与 Cartesian 梯度
│   ├── geometry.py              Star / BinaryGeometry / 采样
│   ├── magnetogram.py           FITS 读取与球谐展开
│   ├── basis.py                 外展开与正则基函数
│   ├── solver.py                装配、实最小二乘、SVD 求解、两种方法
│   ├── field.py                 PotentialField：势、场、分量、区域、诊断
│   ├── trace.py                 RK4 场线追踪与分类
│   ├── plots.py                 正交投影渲染器
│   └── examples/yy_gem.py       端到端参考算例
├── tests/                       14 个 pytest 测试
├── input/                       YY Gem A/B 磁图（FITS）
├── md/                          两份方法推导手稿
├── usrPrompts/                  用户提示词存档
└── 001_binary_pfss_library/     任务记录：README、runs/、figures/、results/
```

---

## 8. 常见问题

**Q1：为什么我的结果在原点附近出现 $10^{20}$ G 的尖峰？**
用了方法 A（`origin`），且求值点落进 $r<r_{\min}$ 的腰区。换 `solve_two_center`，
或把求值/画图限制在 $r>r_{\min}$。

**Q2：星面残差只有 $10^{-5}$ G，是不是过拟合？**
不是。输入是 $L_{\rm map}=10$ 的平滑数字化图，而模型有 $L=12$ 个模式/星，
在 56×28 采样点上足以精确表示。真正该看的是输入数据本身的误差
（这份数字化图约 26 G）与物理模型的适用范围。

**Q3：源面上的场不是严格径向？**
方法 B 把 $\Psi=0$ 作为弱约束（少量行），源面残差 `source_potential_rms` 不为零
（参考算例 0.039，相对场强尺度很小）。若需要更严格的径向化，可调大
`source_weight` 或增加源面采样点，代价是星面拟合变差。

**Q4：单极项要不要保留？**
输入磁图净通量为零时必须去掉（`exclude_monopole=True`），否则最小二乘会在原点
放一个虚假的磁单极子。用 `map.net_flux(R)` 先检查数据。

**Q5：怎么换成别的双星系统？**
准备两张磁图（FITS 或数组）、已知星心与半径、选一个 $R_{ss}>$ 两星外包半径，
替换 `Star`/`BinaryGeometry` 即可；`lmax` 取磁图阶数附近，`lmax_regular` 保持 4–8。

**Q6：能不能倾斜自转轴 / 加自转相位？**
目前 `Star` 只支持绕 $z$ 轴的经度偏移（`map_rotation_deg`）。三维倾斜需要
在采样时对方向乘旋转矩阵（推导文档 §10.4），尚未实现；观测相位亦是（待办）。

**Q7：能不能算开放磁通、质量损失率？**
库已提供场、场线、分类和诊断；通量积分（按 $|B_r|dS$ 加权）尚未实现，
属于下一步任务（见 `AGENTS.md` §2.4 与任务 001 的待办）。

**Q8：结果能直接用于论文吗？**
可以作为"势场近似下的模型场"使用，但必须写明：零电流假设、源面弱约束、
腰区为解析延拓、输入为数字化近似；磁力线计数不能当作磁通占比。

---

## 9. 局限与适用域

1. **无电流假设**：不描写电流片、磁重联与星风碰撞；连接场线是势场拓扑，不是 MHD 解。
2. **静态快照**：磁图无历元信息、未指定自转相位；不支持时间演化。
3. **轴平行假定**：两星自转轴平行全局 $z$；倾斜尚未实现。
4. **源面弱约束**：$\Psi(R_{ss})$ 不严格为零；权重与采样点数是可调参数。
5. **输入数据近似**：YY Gem 磁图是 Kochukhov & Shulyak (2019) Figure 5 的数字化近似
   （`DIGRMS≈26 G`），不是原始观测数据。
6. **未做参数系统扫描**：$L$、$L_0$、$R_{ss}$、种子策略对连接线数量的影响尚未量化；
   `18/360` 只是拓扑示意。
7. **单极/净通量**：默认去掉 $\ell=0$；若输入数据本身有净通量，需先处理，否则结果会偏。

---

## 10. 引用

方法与数据来源：

- `Kochukhov2019YYGem` — YY Gem 磁场成像与本文所用磁图（ApJ 873, 69；DOI 10.3847/1538-4357/ab06c5）
- `Altschuler1969PFSS` — 势场源表面模型的原始文献（Solar Physics 9, 131）
- `Schrijver2003PFSS` — 现代 PFSS 实现与开闭磁通分类（Solar Physics 212, 165）

完整条目见 [`refs.bib`](refs.bib) 与 [`LITERATURE.md`](LITERATURE.md)（均经 Crossref 核实）。
若在论文中使用本库，请引用上述文献并说明所用的方法与参数。

---

## 11. 许可证

本项目以 **MIT License** 发布，全文见 [`LICENSE`](LICENSE)。

```text
MIT License

Copyright (c) 2026 guo

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software ... （完整文本见 LICENSE 文件）
```

SPDX 标识符：`MIT`。
