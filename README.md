# xfoil-turbo

**Exact MIT XFOIL 6.99 physics at 1,000× throughput — 344,064 viscous airfoil solves in 12.7 seconds on a single workstation.**

[![Release](https://img.shields.io/github/v/release/yuntu-aviation/xfoil-turbo)](https://github.com/yuntu-aviation/xfoil-turbo/releases/tag/v1.0.0)
[![Preprint DOI](https://img.shields.io/badge/Preprint%20DOI-10.5281%2Fzenodo.25735429-blue.svg)](https://doi.org/10.5281/zenodo.25735429)
[![CI](https://github.com/yuntu-aviation/xfoil-turbo/actions/workflows/ci.yml/badge.svg)](https://github.com/yuntu-aviation/xfoil-turbo/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yuntu-aviation/xfoil-turbo/blob/v1.0.0/notebooks/xfoil_turbo_colab_demo.ipynb)
[![Software License: GPL v3+](https://img.shields.io/badge/Software%20License-GPLv3%2B-blue.svg)](LICENSE)
[![C++20 | AVX-512 | CUDA](https://img.shields.io/badge/C%2B%2B20-AVX--512%20%7C%20CUDA%20SM%E2%89%A57.0-0071C5.svg)](#how-it-reaches-1000-without-approximating-physics)

**`xfoil-turbo`** is an open-source **C++20, multi-ISA SIMD (AVX-512 / AVX2 / SSE2), and CUDA** reimplementation of Mark Drela's MIT XFOIL 6.99. It solves the **identical coupled viscous-inviscid equations and `RMSBL < 1e-4` Newton convergence criterion**—with zero neural-network surrogates and zero physical approximations—reaching **27,141.1 α/s** on a single workstation (Intel Xeon Gold 6248R + NVIDIA RTX A4000):

- **1,043.8× faster than MIT XFOIL 6.99** (`27,141.1 α/s` hybrid GPU + 46 CPU threads vs. `26.0 α/s` official MIT `xfoil.exe` per-polar; **1,006.8×** vs. single-session MIT `xfoil.exe`; **612.6×** vs. native `gfortran 16.2 -O3 -march=native`; **338.5×** vs. 48-process `FlexFoil 1.1.6` in its incompressible regime).
- **Exact governing physics, sub-0.2 drag-count gold fidelity:** linear-vorticity panel method, Karman-Tsien compressibility (verified to Mach 0.50), Drela-Giles two-equation lagged-dissipation integral boundary layer, $e^N$ transition, Type 2 polars, `CSEQ`, `GDES`, `QDES`, and `MDES` — matching **89/89** MIT XFOIL 6.99 gold reference cases to **`max |ΔCD| = 0.000009`** (0.09 drag counts, host-native) and **`0.000018`** (0.18 counts, portable multi-ISA wheel).
- **Drop-in Python API, C ABI & Native CLI:** zero runtime dependencies beyond NumPy, automatic x86-64 ISA dispatch (SSE2 / AVX2 / AVX-512), and zero compile-time CUDA Toolkit dependency (dynamic CUDA Driver / NVRTC loading with automatic CPU fallback).

[Open Colab Demo](https://colab.research.google.com/github/yuntu-aviation/xfoil-turbo/blob/v1.0.0/notebooks/xfoil_turbo_colab_demo.ipynb) ·
[Preprint PDF (Zenodo DOI)](https://doi.org/10.5281/zenodo.25735429) ·
[Full Benchmark Report](BENCHMARK_REPORT.md) ·
[Preprint Source](arxiv/main.tex) ·
[Reproduce Checks](CONTRIBUTING.md) ·
[Software License (GPL-3.0)](LICENSE) ·
[Assets License (MITNC-1.0)](LICENSES/MITNC-1.0.txt)

---

## About This Version

This is version g1.2.1 of the Gig8 fork, changed in December 2026 from xfoil-turbo 1.0.0 by Feng Tian. The solver, the kernels and the speed described on this page are Feng's work. We added two modes for those who need the numbers of MIT XFOIL itself, and a check that refuses input too large for the fixed arrays.

| Mode | What it gives | When to use it |
|---|---|---|
| `original` (the default) | The solver of xfoil-turbo 1.0.0 | Screening many airfoils quickly |
| `windows-6.99` | The results of the XFOIL 6.99 solver, to the last bit, on the CPU and the GPU | A reference, or a replacement for XFOIL in existing work |
| `windows-6.99` with `fast=True` | The same calculation with quicker division and square root on the GPU | Many points, with results as close to XFOIL as we could keep them |

```python
flow = xt.PolarConfig(re=1e6, mode="windows-6.99", fast=True)
```

Both settings belong to each job, so one batch may hold all three. The name `windows-6.99-fast` from version g1.1.0 still works and means the same. The command line program accepts `--mode windows-6.99`.

**Please use g1.2.1 in place of g1.0 to g1.2.0.** The `windows-6.99` mode of those versions had two faults, and both are corrected here. The `original` mode is not changed.

- When the flow stayed laminar to the trailing edge on one side, the mode used the wrong equations at one station in the wake. It could then give a different result, or report a solution where XFOIL finds none. This is rare in ordinary work, and it comes up mostly when a trip is placed very near the nose. It affected the CPU and the GPU.
- When `VISC` was typed alone and the Reynolds number was given at the prompt, the command line program ignored that number and solved at 1,000,000. The Python library was not affected.

**What we compared.** Our reference is the Windows source of XFOIL 6.99, compiled with gfortran 13 on one computer. We ran 10,000 random sweeps through it and through the `windows-6.99` mode on the CPU, and 5,000 of them were drawn after the code was finished. All of them agreed to the last bit at every iteration. In 66 of these sweeps the drag or another result becomes infinite, and XFOIL then never finishes drawing the number on its plot. We compared those 66 with a copy of XFOIL that leaves out the drawing of numbers and is otherwise the same. We also compared the GPU with the CPU after every stage of the calculation on 2,000 sweeps, and found no difference.

**What still differs from XFOIL.** The comparison covers the solver and the commands used in those sweeps. We know of these differences in the `windows-6.99` mode.

- `MDES` and `QDES` are the routines of xfoil-turbo 1.0.0, and their results are not identical to those of XFOIL.
- `INTE`, and the commands `!`, `GSET`, `SYMM` and `RERO` within `GDES`, are not available.
- The settings file `xfoil.def` and the command `RDEF` are ignored.
- Some airfoil files in unusual forms are read by one program and refused by the other.
- Some columns of polar files differ when the calculation is inviscid.
- `ITER` and `TYPE` accept a number with a fraction or an exponent, which XFOIL refuses.
- Where XFOIL stops because its arrays are full, this program marks the point as not solved and continues.

The fast mode does not carry the same assurance. Its division is correctly rounded for numbers of ordinary size, and it can fail without notice when the numbers become extreme. We have compared it with the exact mode on 42,200 points. Every point that converged was identical. Five points that did not converge were different.

**Speed and agreement.** The table was measured with g1.2.0. It gives the GPU time for 20,000 single points on 300 airfoils from the UIUC collection, on an RTX 3090. The Reynolds numbers run from 50,000 to 10 million and the angles from −2° to 8°, with a limit of 40 iterations. A point counts as different when its lift coefficient is off by more than 0.01 or its drag by more than 5 counts, among the points that both modes solve.

| Mode | Time | Points solved | Points that differ from `windows-6.99` |
|---|---:|---:|---:|
| `original` | 8.3 s | 17,228 | 74 of 16,532 |
| `windows-6.99` | 10.6 s | 17,980 | |
| `windows-6.99` with `fast=True` | 8.3 s | 17,980 | 0 of 17,980 |

The `original` mode is much the faster on smaller sets and on simple airfoils. For 4,000 points of the same kind it takes 1.1 s, where the fast mode takes 2.7 s. These figures come from one machine, and others will differ.

Agreement with XFOIL is not agreement with experiment. Where XFOIL is wrong about an airfoil, these modes are wrong in the same way.

---

## Verified Throughput & Accuracy

![Strict apples-to-apples throughput comparison on the compressible NACA 2412 grid: 26.0 α/s in MIT XFOIL 6.99 up to 27,141.1 α/s in xfoil-turbo Hybrid (1,043.8×).](docs/figures/fig1_throughput_speedup.png)

*Strict apples-to-apples compressible NACA 2412 sweep (`N = 160`, `α = 0° → 10°` step `0.5°`, 21 angles/polar, `ITER 100`, `Re ∈ [3e5, 6e6]`, `Ma ∈ [0, 0.30]`, `Ncrit ∈ {6, 8, 10, 12}`) on Windows x64 (Intel Xeon Gold 6248R, 24C/48T + NVIDIA RTX A4000 `sm_86`). Rates count requested points per second end-to-end including Python/`ctypes` marshaling; workloads use different batch sizes suited to each regime (see [BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) for full methodology and 20-polar 410/410 accuracy parity).*

| Engine | Workload | Wall Time | Converged | Throughput (α/s) | vs. MIT-PP / gfortran-SS |
|---|---:|---:|---:|---:|---:|
| MIT `xfoil.exe` (per-polar) | 420 α (20 polars) | 16.15 s | 97.6% | 26.0 | 1.0× / 0.6× |
| MIT `xfoil.exe` (single-session) | 420 α (20 polars) | 15.58 s | 97.6% | 27.0 | 1.0× / 0.6× |
| `gfortran 16.2 -O3 -march=native` (single-session) | 420 α (20 polars) | 9.48 s | 98.6% | 44.3 | 1.7× / 1.0× |
| `xfoil-turbo` CPU 1T (AVX-512) | 1,344 α (64 polars) | 3.31 s | 99.9% | 406.4 | 15.6× / 9.2× |
| `xfoil-turbo` CPU 48T (Xeon) | 86,016 α (4,096 polars) | 9.02 s | 99.97% | 9,540.8 | 366.9× / 215.3× |
| `xfoil-turbo` GPU-Only (RTX A4000) | 344,064 α (16,384 polars) | 17.80 s | 99.80% | 19,328.0 | 743.3× / 436.2× |
| **`xfoil-turbo` Hybrid (RTX A4000 + 46T)** | **344,064 α (16,384 polars)** | **12.68 s** | **99.81%** | **27,141.1** | **1,043.8× / 612.6×** |

On a **64-airfoil heterogeneous design-optimization batch** (2,048 polars, 22,528 α including full geometry paneling, inviscid LU, and wake setup for all 64 airfoils), hybrid execution finishes in **1.96 s** (**11,511.2 α/s**).

![Hybrid GPU+CPU concurrent execution timeline on 16,384 polars (2.1% compute imbalance) and 64-airfoil heterogeneous batch throughput (11,511 α/s in 1.96 s).](docs/figures/fig3_hybrid_breakdown.png)

![Maximum drag-count and lift-coefficient deviations against official MIT XFOIL 6.99 across all 8 gold reference cases (89/89 converged).](docs/figures/fig2_gold_accuracy.png)

---

## How It Reaches 1,000× Without Approximating Physics

Every optimization in `xfoil-turbo` solves the exact same discrete nonlinear boundary-layer residual $F(x) = 0$ and `RMSBL < 1e-4` stopping criterion as MIT XFOIL 6.99:

1. **Exact $N_{\mathrm{sys}} \times N_{\mathrm{sys}}$ Schur-Complement Newton Reduction** — Algebraically eliminates the local station variables $(\Delta C_\tau, \Delta\theta)$ via the $3\times 2$ diagonal and bidiagonal blocks before dense factorization, shrinking classic $3N_{\mathrm{sys}}$ `BLSOLV` (`~420 KB`) to an equilibrated $N_{\mathrm{sys}} \times N_{\mathrm{sys}}$ system (`182×182 ≈ 139 KB` at 160 panels) that fits inside private CPU L2 caches and GPU shared memory while cutting dense LU work by `~3×`.
2. **Exact Shamanskii Frozen-LU Reuse** — On smooth warm Newton iterations with unchanged stagnation and transition indices, reuses the equilibrated Schur LU factors to solve the *freshly assembled exact nonlinear residual*, automatically triggering full refactorization whenever residual decay slows or `k ≥ 10`.
3. **Deduplicated `WakeCache` & Compacted `MRCHDU` Filtering** — Shares read-only inviscid wake trajectories and $\mathbf{D}_{ij}$ coupling matrices across all OpenMP threads and GPU warps (`18 ms` total across `16,384` polars), and bypasses redundant laminar remarching on `~81%` of warm steps when transition does not shift downstream.
4. **Heterogeneous Multi-ISA CPU + Dynamic CUDA Scheduling** — Compiles isolated SSE2, AVX2, and AVX-512 (`6×32` FMA micro-kernel) translation units selected at runtime via `__builtin_cpu_supports`, paired with an atomic GPU work queue (`4,096` concurrent polar slots, register-tiled shared-memory LU, stream compaction) that overlaps dynamically with OpenMP CPU workers (`2.1%` compute imbalance).

---

## 30-Second Live CLI Tour

![Two timed CPU runs for NACA 2412 with 40 requested points per solver. The original executable wrote 38 rows in 2.814 s and xfoil-turbo wrote 40 in 0.469 s.](docs/assets/compare.gif)

The animation replays **eight timed launches per solver** at half speed,
recorded on a pre-release build (Windows x64, Xeon Gold 6248R, single OpenMP thread, CUDA disabled, alternating launch order, including startup and file I/O).
Both runs used NACA 2412, Mach 0.2, Re 800,000 to 1,500,000 in 100,000 steps,
Ncrit 9 and 100 iterations per point at 0°, 2°, 4°, 6° and 8°. XFOIL 6.99
did not write the 2° row at Re 1,000,000 and 1,200,000. Across the **38
shared rows**, the maximum absolute difference in the printed drag
coefficient was `0.00001`. Missing rows are excluded from the difference
and counted separately.

---

## Install from Source

Start in the repository root with Python 3.10+, a C++20 compiler and
CMake 3.18+. Use a fresh virtual environment. NumPy is the only runtime dependency.
The examples target 64-bit Linux with GCC or Windows with MinGW-w64 UCRT.
For MSYS2 UCRT64 install `mingw-w64-ucrt-x86_64-gcc`,
[`mingw-w64-ucrt-x86_64-libgomp`](https://packages.msys2.org/packages/mingw-w64-ucrt-x86_64-libgomp)
and `mingw-w64-ucrt-x86_64-winpthreads` for static runtime linking.
The build creates a platform-specific wheel containing the Python interface,
native library and CUDA kernel source.

```bash
# Linux, with g++ on PATH
python -m pip install ninja
CXX=g++ CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=2 python -m pip install .
```

```powershell
# Windows PowerShell, with the UCRT64 bin directory on PATH
python -m pip install ninja
$env:CXX = "g++"
$env:CMAKE_GENERATOR = "Ninja"
$env:CMAKE_BUILD_PARALLEL_LEVEL = "2"
python -m pip install .
```

Want to try it immediately with zero local setup?
[Open the demo in Google Colab](https://colab.research.google.com/github/yuntu-aviation/xfoil-turbo/blob/v1.0.0/notebooks/xfoil_turbo_colab_demo.ipynb)
and run all cells (select a T4 GPU if available; [Colab capacity varies](https://research.google.com/colaboratory/faq.html), and the notebook also runs on CPU). To use a local source archive, set `XFOIL_DEMO_SOURCE` to its path.

## Quickstart: One Polar

```python
import xfoil_turbo as xt

print(xt.info())
foil = xt.Airfoil.naca(2412)
flow = xt.PolarConfig(re=1e6, mach=0.2, ncrit=9, itmax=100)
angles = [0, 2, 4, 6, 8]
p = xt.solve_polar(foil, alphas=angles, config=flow)
print(p[["alpha_deg", "cl", "cd", "cm", "converged"]])
if not (p["converged"] == 1).all():
    raise RuntimeError("Inspect missing points before using the polar")
assert abs(p["cl"][2] - 0.7314) < 5e-4
assert abs(p["cd"][2] - 0.00707) < 5e-5
```

Angles are in degrees. `cl`, `cd` and `cm` are dimensionless section
coefficients. To specify lift targets, pass `cls=[0.4, 0.7]` in place of
`alphas`. To load coordinates, use `xt.Airfoil.load(path)`.

## Quickstart: Many Polars (CPU / GPU / Hybrid)

Each job selects an airfoil by its zero-based index and supplies a flow
configuration and a nonempty sequence of angles. The arrays come back in
job order.

```python
import xfoil_turbo as xt

foil = xt.Airfoil.naca(2412)
jobs = [(0, xt.PolarConfig(re=4e5 + i*2e4, mach=0.2), range(11))
        for i in range(64)]
polars, stats = xt.solve_batch([foil], jobs, backend="hybrid", num_threads=4)
n = sum(len(p) for p in polars)
ok = sum(int((p["converged"] == 1).sum()) for p in polars)
print(f"{ok}/{n} converged, GPU steps = {stats.gpu_steps}")
```

- `cpu`, `gpu` and `hybrid` are requests. Inspect `xt.info()` for the
  detected CPU and CUDA capabilities, and `stats.gpu_steps` for evidence of
  GPU execution. Unsupported cases, including inviscid and oversized panel
  jobs, can use the CPU. Set `XFOIL_DISABLE_GPU=1` before importing to force CPU.
- CPU builds select a baseline SSE2, AVX2 or AVX-512 path at runtime.
  The CUDA path targets NVIDIA compute capability 7.0 or newer (`sm_70+`, including Colab T4). It needs a
  compatible driver and NVRTC for the default source build. Linux searches
  for `libcuda.so.1` and the NVRTC shared library. Allow time for first-use
  compilation. Set `XFOIL_CACHE_DIR` to a writable, private directory if needed.
- `XFOIL_TURBO_LIB` overrides library discovery and must point to a trusted
  file of the same ABI. Otherwise the installed package loads its own library.
  The standalone wrapper also searches the project's build and bin directories.

## Native CLI

```bash
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=g++ -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 2
./build/xfoil_turbo --info
./build/xfoil_turbo --bench --backend cpu --polars 64 --threads 1
```

On Windows the executable is `build/xfoil_turbo.exe`. The wheel installs the
Python interface. Build the CLI separately for command files and native tests.

---

## Numerical Verification & Scope Limits

The portable multi-ISA build is verified automatically against all **89 rows** in
[eight MIT XFOIL 6.99 gold reference cases](tests/gold/gold_reference.json)
(NACA 0012, 2412, 4415, 23012, Mach up to 0.50, forced transition, Type 2 polars, `CSEQ`, and 10° deflected flap). Native output and the installed Python wheel are evaluated independently:

| Path | Matched | max \|ΔCL\| | max \|ΔCD\| | max \|ΔCM\| |
|---|---:|---:|---:|---:|
| Host-native benchmark build (`-march=native`) | 89/89 | 0.000170 | 0.000009 | 0.000055 |
| Portable multi-ISA `verify_core` (v1.0.0) | 89/89 | 0.000137 | 0.000014 | 0.000060 |
| Portable multi-ISA installed wheel on CPU (v1.0.0) | 89/89 | 0.000223 | 0.000018 | 0.000073 |
| Automated CI acceptance gate | 89 required | 0.000500 | 0.000050 | 0.000200 |

The reference gate also checks the exact input grid, pressure drag (absolute
tolerance `0.00005`), transition locations (`0.01` chord) and angles recovered
from prescribed lift (`0.005°`). Nonfinite results on a matched row fail the check.

In two Windows checks on an RTX A4000, CPU, GPU and hybrid runs shared
5,595 or 5,596 converged points out of 5,632 requested. The set of shared
points can vary slightly between backends; report that count alongside error statistics.

A separate live sweep matched **367 of 368** points written by the reference
program. For NACA 0009 at Re 500,000, Mach 0, Ncrit 9 and a sweep from −4°
to 14° in 1° steps, only the original converged at 12°. Keep failed rows
visible. Paneling, initialization, angle order and floating-point differences
can change convergence, especially near separation. These are comparisons
between numerical solvers; experimental validation and finite-wing analysis
require additional evidence.

---

## Credits, Citation & License

Based on [XFOIL 6.99 by Mark Drela and Harold Youngren](https://web.mit.edu/drela/Public/web/xfoil/).
Feng Tian ([ORCID: 0009-0007-9132-7402](https://orcid.org/0009-0007-9132-7402)) is the author of `xfoil-turbo`. Yuntu Aviation Technology (Shanghai) Co., Ltd.
(Yuntu Aviation) maintains this modified implementation.

- **Software (`src/`, `python/`, build files, core tests, and Python `sdist`/`wheel` packages):**
  Licensed strictly under pure **`GPL-3.0-or-later`** ([LICENSE](LICENSE)) with no additional
  restrictions under GPLv3 Sections 7 and 10, retaining full attribution to the original
  MIT XFOIL 6.99 authors (see [NOTICE](NOTICE)).
- **Standalone Yuntu Aviation original repository assets (`BENCHMARK_REPORT.md`, `docs/`,
  `notebooks/`, `tests/bench_compare_all.py`, `tests/bench_speedup.py`,
  `tests/reproduce_benchmark.py`, and `tools/generate_figures.py`):**
  Independently authored, non-derivative works (excluded from Python source/wheel packages)
  licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)**
  ([LICENSES/MITNC-1.0.txt](LICENSES/MITNC-1.0.txt), `SPDX-License-Identifier: LicenseRef-MITNC-1.0`),
  a source-available license that excludes Anthropic, PBC and its affiliates, crawlers, models,
  and training/evaluation pipelines and reserves all text and data mining rights against Excluded Parties.
- **Academic manuscript drafts (`arxiv/`, `paper/`):** Maintained outside `MITNC-1.0` for
  preprint and journal submission compatibility.

See [CITATION.cff](CITATION.cff) for software citation metadata, and
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) for
contributions and responsible reporting.

```bibtex
@misc{tian2026xfoilturbo,
  author       = {Tian, Feng},
  title        = {{XFOIL-TURBO}: Exact Coupled Viscous-Inviscid Airfoil Analysis at 1,000$\times$ Throughput via Schur-Complement Reduction, Shamanskii Reuse, {AVX-512}, and {CUDA}},
  year         = {2026},
  month        = dec,
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25735429},
  url          = {https://doi.org/10.5281/zenodo.25735429}
}
```
