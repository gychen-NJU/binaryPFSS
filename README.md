# binarypfss

**双星势场源表面外推（binary PFSS）的 Python 实现。**

给定两颗恒星各自的光球径向磁图、星心位置与半径、以及一个共同源表面半径，
本库用**无电流势场**（$\nabla\times\mathbf B=0$，$\mathbf B=-\nabla\Psi$）重建
两星之间与外部日冕的三维磁场，并提供场求值、磁力线追踪、连通性分类与三维可视化。

工作区约定、任务记录与文献规则见 [`AGENTS.md`](AGENTS.md)；方法推导见
[`md/双星PFSS外推_推导与实现.md`](md/双星PFSS外推_推导与实现.md) 与
[`md/双星PFSS_原点奇性与内区外推.md`](md/双星PFSS_原点奇性与内区外推.md)。

---

## 1. 物理模型

求解域为两颗恒星之外、半径为 $R_{ss}$ 的源表面之内：

$$
\Omega=\{\mathbf x:\ r<R_{ss},\ \rho_s>R_s\ (s=1,2)\},\qquad
\rho_s=|\mathbf x-\mathbf c_s|,
$$

边界条件为

$$
\mathbf B\cdot\hat{\mathbf n}_s=g_s \quad\text{于星面 }S_s,
\qquad
\Psi=0 \quad\text{于源表面 }S_0 .
$$

星面外法向 $\hat{\mathbf n}_s=\hat{\boldsymbol\rho}_s$ 与该点的**全局**径向
$\hat{\mathbf r}$ 并不平行（YY Gem 上夹角中位数约 $73^\circ$），因此边界数据不能
直接当作 $B_r$ 使用；本库在两个方法的实现中都按法向条件处理。

### 方法 B（默认，`two_center`）

以两颗星心为中心的外向多极展开 + 以原点为中心的低阶正则修正块：

$$
\Psi(\mathbf x)=\sum_{s=1}^{2}\sum_{\ell=1}^{L}a^{(s)}_{\ell m}
\frac{Y_{\ell m}(\hat{\boldsymbol\rho}_s)}{\rho_s^{\ell+1}}
+\sum_{\ell=1}^{L_0}b_{\ell m}\,r^{\ell}Y_{\ell m}(\hat{\mathbf r}).
$$

- 每个展开在**自己的星心**处奇异，但在整个求解域内收敛；原点附近不会出现
  单中心展开的 $r^{-(\ell+1)}$ 伪发散，因此可以绘制穿过两星之间"腰区"的磁力线。
- 两星共用同一组未知量（同一个势场），星面条件与源面条件联立求解。
- 源表面条件以弱 Dirichlet 行实现（少量采样点），正则块负责吸收它。

### 方法 A（`origin`，用于对照）

单中心展开

$$
\Psi=\sum_{\ell m}A_{\ell m}\left(r^{\ell}-R_{ss}^{2\ell+1}r^{-(\ell+1)}\right)Y_{\ell m},
$$

源面条件逐项消元；其场只在 $r>r_{\min}=\min_s(|\mathbf c_s|-R_s)$ 的外区可信
（内区误差按 $(r_{\min}/r)^{\ell+1}$ 放大）。保留该实现是为了与推导文档对照，
并作为收敛性/正确性的交叉检查。

### 求解

复系数拆成实部/虚部，堆叠成实超定线性系统；按列范数均衡后用**截断 SVD**
（`svd_rtol`）求解。所有基函数都通过**正则固体球谐多项式**求值与求梯度，
因此极点与原点附近没有 $\sin\theta$ 奇性。

## 2. 安装

```bash
cd /mn/stornext/u3/guoyinc/Documents/2026/binaryPFSS
python -m pip install -e .          # 依赖 numpy / scipy / astropy / matplotlib
```

- **要求 pip ≥ 21.3**（可编辑安装需要 PEP 660）。本机 Anaconda 自带 pip 21.2.4 偏旧，
  可先 `python -m pip install --upgrade pip`，或建独立环境：
  `python -m venv .venv && . .venv/bin/activate && python -m pip install -e .`。
- 不想安装也可以直接用 `PYTHONPATH=src`（仓库里所有复现命令都按这种方式验证过）。
- 已验证：Python 3.9.7 + pip 26.0.1 的 venv 中 `pip install -e .` 成功，
  `binarypfss-yy-gem --help` 可用，安装后的 `pytest tests` 14 项通过。

## 3. 快速开始

### 命令行（YY Gem 参考算例）

```bash
PYTHONPATH=src python3 -m binarypfss.examples.yy_gem \
    --outdir runs/yygem --lmax 12 --lmax-regular 6
# 或安装后：
binarypfss-yy-gem --outdir runs/yygem
```

### Python API

```python
from binarypfss import SphericalMagnetogram, Star, BinaryGeometry
from binarypfss.solver import ExtrapolationConfig, solve_two_center
from binarypfss.field import PotentialField
from binarypfss.trace import trace_field_lines

map_a = SphericalMagnetogram.from_fits("input/YY_Gem_A_Br_digitized_L10.fits")
map_b = SphericalMagnetogram.from_fits("input/YY_Gem_B_Br_digitized_L10.fits")

geometry = BinaryGeometry(
    stars=(Star("A", (-1.956997565, 0, 0), 0.614, magnetogram=map_a),
           Star("B", (1.955830825, 0, 0), 0.612, magnetogram=map_b)),
    source_surface_radius=4.0,
)
result = solve_two_center(geometry, ExtrapolationConfig(lmax=12, lmax_regular=6))
field = PotentialField(result)

b = field.field([[0.0, 0.0, 1.0]])          # (1, 3) G，全局笛卡尔分量
br, bt, bp = field.field_spherical([[0.0, 0.0, 1.0]])
lines = trace_field_lines(field, n_per_star=180)
print(lines.counts())                        # {'open': .., 'closed': .., 'connecting': ..}
```

三维渲染：

```python
from binarypfss.plots import Camera, render_scene
render_scene(field, lines, "fig01.png", camera=Camera(azimuth_deg=-90, elevation_deg=0))
```

## 4. 主要模块

| 模块 | 内容 |
| --- | --- |
| `binarypfss.harmonics` | 正则固体球谐多项式 $r^\ell Y_{\ell m}$ 及其 Cartesian 梯度（递推 + 单项式求值） |
| `binarypfss.geometry` | `Star`、`BinaryGeometry`、Gauss–Legendre 星面采样、`r_min` |
| `binarypfss.magnetogram` | FITS 读取、球谐系数拟合、任意方向求值、净通量检查 |
| `binarypfss.basis` | `ExteriorBasis`（星心外展开）与 `RegularBasis`（原点正则块） |
| `binarypfss.solver` | 设计矩阵装配、实最小二乘、列均衡 + 截断 SVD、两种方法 |
| `binarypfss.field` | `PotentialField`：$\Psi$、$\mathbf B$、球坐标分量、区域标记、$\nabla\cdot\mathbf B$ / $\nabla\times\mathbf B$ 诊断 |
| `binarypfss.trace` | 向量化 RK4 磁力线追踪与开放/闭合/连接两星分类 |
| `binarypfss.plots` | 正交投影渲染器（球面纹理 + 遮挡消隐 + 分类配色） |
| `binarypfss.examples.yy_gem` | 端到端参考算例（求解 → 追踪 → 出图 → 落盘） |

## 5. 配置参数（`ExtrapolationConfig`）

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `lmax` | 12 | 外展开截断阶数 $L$ |
| `lmax_regular` | 6 | 原点正则修正块阶数 $L_0$（0 = 关闭） |
| `n_phi`, `n_theta` | 56, 28 | 每星星面采样（经度等间隔 + 纬度 Gauss–Legendre） |
| `n_source_phi`, `n_source_theta` | 24, 12 | 源表面弱约束采样（0 = 不施加） |
| `source_weight` | 1.0 | 源面 Dirichlet 行权重 |
| `svd_rtol` | 1e-11 | 相对奇异值截断阈值 |
| `exclude_monopole` | True | 舍去 $\ell=0$（输入磁图净通量为零时必须） |

## 6. 参考算例实测（YY Gem，2026-12-13）

配置：$c_A=(-1.956997565,0,0)$、$c_B=(1.955830825,0,0)$、$a_A=0.614$、$a_B=0.612$、
$R_{ss}=4$、$L=12$、$L_0=6$、$L_{\rm map}=10$；$r_{\min}=1.343\,R_\odot$。

| 量 | 值 |
| --- | --- |
| 未知量 / 实方程 | 768 / 6848 |
| 条件数（列均衡后） | 4.67（满秩 768） |
| 星 A 星面残差 rms | $1.7\times10^{-5}$ G（输入 rms 209.2 G） |
| 星 B 星面残差 rms | $5.0\times10^{-4}$ G（输入 rms 127.5 G） |
| 源面 $\Psi$ rms | 0.039 |
| 腰区（$r<r_{\min}$）$\lvert B\rvert$ 中位 / 最大 | 5.9 / 50 G（无尖峰） |
| 外区 $\lvert B\rvert$ 中位 / 最大 | 3.0 / 324 G |
| $\lvert\nabla\cdot\mathbf B\rvert/(\lvert B\rvert/R)$ | $1.7\times10^{-8}$ |
| $\lvert\nabla\times\mathbf B\rvert/(\lvert B\rvert/R)$ | $6.5\times10^{-9}$ |
| 磁力线（360 条种子） | 连接两星 18，开放 47，闭合 295 |
| 单核运行时间 | 约 15 s（登录节点 `tsih4`） |

参考图见 [`001_binary_pfss_library/figures/fig01_yygem_fieldlines.png`](001_binary_pfss_library/figures/fig01_yygem_fieldlines.png)
（说明见同名 `.md`）：黑底、两颗球面按 $B_r$ 上色，黄色为单星开放/闭合磁力线，
青色为连接两颗恒星的磁力线。

> 星面残差远小于推导文档报告的 $0.48/0.40$ G，原因是本实现把**另一颗星的展开在
> 本星面上的贡献（交叉项）**也纳入了边界方程，模型空间因此能更完整地覆盖两侧边界数据。

## 7. 数据与文献

- `input/YY_Gem_A_Br_digitized_L10.fits`、`input/YY_Gem_B_Br_digitized_L10.fits`：
  YY Gem A/B 的径向磁图（$360\times180$，$1^\circ$，$L_{\rm map}=10$，单位 G），
  由 [@Kochukhov2019YYGem] 的 Figure 5 **图像数字化**得到（FITS 头 `DATASRC=FIGURE DIGITIZATION`，
  `DIGRMS≈26 G`，属近似重建，不是观测数据本身）。
- 文献库见 [`refs.bib`](refs.bib) 与 [`LITERATURE.md`](LITERATURE.md)（均经 Crossref 核实）。

## 8. 局限与适用域

1. **无电流假设**：不描写电流片、磁重联与星风碰撞；两星间"连接"场线的拓扑是势场解，
   不是 MHD 解。
2. **两星自转轴平行于全局 $z$ 轴**（参考算例的配置）；倾斜需在采样前加旋转矩阵。
3. **源面条件为弱约束**：$\Psi(R_{ss})$ 的 rms（此处 0.039，相对场强尺度）不为零；
   加严权重会牺牲星面拟合。
4. **方法 A 的内区不可用**：$r<r_{\min}$ 的场有伪放大；方法 B 的内区是"由边界条件唯一
   确定的最小能量延拓"，只宜描述为解析延拓，不是观测约束的内区场。
5. **输入为数字化近似**：磁图本身含约 26 G 的图像重建误差与 $L_{\rm map}=10$ 的截断。

## 9. 测试

```bash
PYTHONPATH=src python3 -m pytest tests -q     # 14 个测试，约 4 s
```

覆盖：球谐值与梯度（对 scipy / 有限差分）、Gauss–Legendre 采样、磁图重构、
外展开径向响应 $(l+1)Y$、两种方法的合成场恢复（$10^{-8}$ 相对）、$\nabla\cdot\mathbf B$
与 $\nabla\times\mathbf B$ 诊断。

## 10. 目录结构

```text
binaryPFSS/
├── AGENTS.md                项目规范（任务、提示词存档、文献、计算节点规则）
├── pyproject.toml           安装配置（src 布局）
├── README.md                本文件
├── refs.bib / LITERATURE.md 文献库与清单
├── src/binarypfss/          库源码
├── tests/                   单元与集成测试
├── input/                   YY Gem 磁图（FITS）
├── md/                      两份方法推导文档（手稿）
├── usrPrompts/              用户提示词存档
└── 001_binary_pfss_library/ 任务记录：README、runs/、figures/、results/
```
