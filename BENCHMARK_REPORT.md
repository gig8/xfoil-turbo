# XFOIL-TURBO Benchmark & Verification Report

> **License (`LicenseRef-MITNC-1.0`):** This independently authored benchmark report is owned by Yuntu Aviation Technology (Shanghai) Co., Ltd. and licensed under the [MIT + NO CLAUDE License (MITNC-1.0)](LICENSES/MITNC-1.0.txt) (excluding Anthropic, PBC and its affiliates, models, crawlers, and pipelines). The `xfoil-turbo` software itself remains licensed strictly under pure [`GPL-3.0-or-later`](LICENSE).
>
> **100% Exact MIT XFOIL 6.99 Physics — Zero Surrogates, Zero Neural Approximations**
>
> Strictly apples-to-apples benchmarked against official MIT `xfoil.exe` (both per-polar and single-session) and a headless `gfortran 16.2 -O3 -march=native` rebuild of the official MIT XFOIL 6.99 Fortran source.

---

## 1. Executive Summary

| Metric | Verified Result |
|---|---|
| **Peak Strict Apples-to-Apples Speedup vs MIT `xfoil.exe` (per-polar)** | **1,043.8×** (`27,141.1` vs `26.00 alpha/s`) |
| **Peak Strict Apples-to-Apples Speedup vs MIT `xfoil.exe` (single-session)** | **1,006.8×** (`27,141.1` vs `26.96 alpha/s`) |
| **Speedup vs `gfortran 16.2 -O3 -march=native` (per-polar / single-session)** | **639.3× / 612.6×** (`27,141.1` vs `42.45 / 44.31 alpha/s`) |
| **Single-Thread CPU Speedup (AVX-512 vs MIT-PP / GF-SS)** | **15.6× / 9.2×** (`406.4 alpha/s`) |
| **48-Thread CPU-Only Throughput (Xeon Gold 6248R)** | **9,540.8 alpha/s** (`366.9×` vs MIT-PP, `353.9×` vs MIT-SS) |
| **GPU-Only Throughput (NVIDIA RTX A4000)** | **19,328.0 alpha/s** (`743.3×` vs MIT-PP, `717.0×` vs MIT-SS) |
| **Heterogeneous 64-Airfoil Batch (Hybrid, 1° sweep)** | **11,511.2 alpha/s** (`22,467/22,528` conv in `1.96 s`) |
| **89-Point MIT Gold Reference Accuracy (Native `-march=native` / Portable Multi-ISA)** | **89/89** (`max|dCL|=0.000170, max|dCD|=0.000009` native; `verify_core` `0.000137 / 0.000014`, DLL `0.000223 / 0.000018` portable) |
| **420-Point Benchmark Grid Accuracy (CPU & GPU vs MIT)** | **410/410 matched**, `max|dCL| = 0.000282`, `max|dCD| = 0.000021`, `max|dCM| = 0.000064` |
| **GPU vs CPU Gold Parity (85 Alpha-Sweep Points, RTX A4000)** | **85/85** (`max|dCL|=0.000027, max|dCD|=0.000001` native; `0.000065 / 0.000008 / dCM 0.000007 / dXtr 0.002416` portable NVRTC) |
| **Functional Parity** | `NACA 4/5`, `LOAD/SAVE/PSAV`, `PANE/PPAR`, `GDES`, `OPER` (Type 1/2/3, `ALFA/CL/ASEQ/CSEQ/PACC/DUMP/CPWR`), `QDES`, `MDES` |

---

## 2. Testbed Hardware & Software

- **Host**: Windows x64 Workstation
- **CPU**: Intel Xeon Gold 6248R — 24 physical cores / 48 hardware threads, AVX-512F, 32 KB L1d + 1 MB private L2 per core
- **GPU**: NVIDIA RTX A4000 — 16 GB GDDR6, Ampere `sm_86` (48 SMs)
- **C++ / Fortran Compiler**: MinGW-w64 GCC / G++ / GFortran `16.2.0` (`-O3 -march=native -Wa,-muse-unaligned-vector-move -fopenmp`)
- **GPU JIT Compiler**: NVIDIA NVRTC `12.9` (runtime-compiled to cached `sm_86` CUBIN under `build/`)
- **Reference Baselines**:
  - Official MIT Windows binary `third_party/mit_win/xfoil.exe` (XFOIL 6.99, `IQX=500`, `HVRAT=0.35`, `NW=N/8+2`)
  - Headless native Fortran rebuild `build/xfoil_gfortran_o3.exe` compiled from all 29 official MIT XFOIL 6.99 `.f` files with `gfortran -O3 -march=native -std=legacy -fallow-argument-mismatch` and a 45-symbol headless Xplot11 stub (`third_party/plotlib_stub.c`)

---

## 3. Architecture & Exact Acceleration Methods

Every optimization solves the **exact same XFOIL 6.99 coupled viscous-inviscid equations** (linear-vorticity streamfunction panel method, Karman-Tsien compressibility, Drela-Giles 2-equation integral boundary layer with Sutherland viscosity `HVRAT=0.35`, $e^N$ envelope transition, wake gap, and full Newton coupling with `VACCEL` and exact `1e-4` RMSBL convergence criterion):

1. **Inviscid Operator & Deduplicated Wake Caching (`src/xfoil_panel.hpp`, `src/xfoil_solver.hpp`)**
   - The inviscid linear-vorticity matrix LU (`AIJ`) and airfoil sensitivity matrix (`DIJ_air`) depend strictly on airfoil geometry and are computed **once per airfoil**.
   - Wake geometry and the full viscous-inviscid coupling matrix (`DIJ`) depend only on `(airfoil, alpha, waklen)`, so batch sweeps across thousands of `(Re, Ma, Ncrit, Xtr)` conditions deduplicate and share `WakeCache` read-only across all CPU threads and GPU warps.
2. **Exact `182×182` Schur Complement Reduction (`src/xfoil_blsolv.hpp`, `src/xfoil_cuda_kernels.cuh`)**
   - Classic XFOIL `BLSOLV` eliminates the `3 × N_sys` (`546 × 182`, `420 KB`) coupled Jacobian directly.
   - Because each station's `3×2` local block (`VA`) and bidiagonal neighbor coupling (`VB`, plus TE-wake `VZ`) eliminate `(Δctau, Δtheta)` algebraically in a single forward sweep, the system reduces **exactly** (zero approximation) to an equilibrated **`182×182` (`139 KB`) dense Schur system** for mass defect `Δm` alone — cutting memory footprint by **3×** and factorization FLOPs by **~3×** while fitting completely inside each Xeon core's private L2 cache and GPU SM shared memory.
3. **Exact Shamanskii Frozen-LU Reuse (CPU & GPU)**
   - On well-behaved warm Newton steps (`2 <= iter < 10`, `rlx >= 0.99`, `rmsbl < 0.25`, unchanged stagnation point `ist` and transition indices `itran`), the factored equilibrated Schur LU from the previous iteration is reused to solve the **freshly evaluated exact nonlinear residual `F(x_k)`**.
   - Because convergence is still judged strictly on the exact residual `rmsbl < 1e-4` with automatic full-LU fallback whenever residual reduction slows (`rmsbl >= 0.55 * rms_prev`), the converged fixed point `F(x*) = 0` is **mathematically identical** to full Newton.
4. **Compacted Laminar `MRCHDU` Filter (CPU & GPU)**
   - On warm steps (`iter < 10`), a lightweight laminar `trchek2` check detects whether transition shifted downstream. On ~81% of warm steps where transition does not move downstream, full `MRCHDU` remarching is unnecessary and safely skipped (reverting automatically to full exact `MRCHDU` for `iter >= 10` or downstream transition shift).
5. **CPU AVX-512 Optimization (`src/xfoil_blsolv.hpp`)**
   - 16-column L1-blocked AVX-512 LU factorization with partial pivoting and a **`6×32` AVX-512 FMA SGEMM** trailing micro-kernel (`U12` resident in L1d).
   - Algebraic matvec reuse in `update_bl`: `unew = usav + udot0` and `u_ac = uinv_ac - udot1`, eliminating one full `182×182 × 2-RHS` dense matvec per Newton iteration.
   - Pre-permuted, 64-byte-aligned `dij_sys` (`-vti_r * vti_j * DIJ`) + dynamic OpenMP load balancing.
6. **NVIDIA Ampere CUDA Engine (`src/xfoil_cuda_kernels.cuh`, `src/xfoil_cuda.hpp`)**
   - Dynamic atomic polar work-queue (`4,096` resident active slots) with per-step stream compaction (cold `k_mrchue_cold`, `k_mrchdu`, full-LU vs Shamanskii-reuse lanes) eliminating straggler tails.
   - 3-block/SM `IB=32` register-row / register-U shared-memory Schur LU (`k_schur_lu_smem`, `160` threads/block) and 4-block/SM fused Shamanskii solve (`k_schur_reuse_solve`).
   - 64-thread (2-warp) parallel `k_update_and_advance` with warp-shuffle reductions and safe `d_stfind`/`d_stmove` bounds guards.
7. **Balanced Heterogeneous Hybrid Scheduler (`src/xfoil_cuda.hpp`)**
   - Interleaves polars across RTX A4000 (`69.5%`) and 46 Xeon AVX-512 threads (`30.5%`) over shared `WakeCache`s, with elevated priority on the GPU dispatch thread. On 16,384 polars, GPU finishes in `12.31 s` and CPU in `12.58 s` (2.1% load imbalance).

---

## 4. Strict Apples-to-Apples 6-Engine Benchmark

### 4.1 Primary Workload (Identical Physics, Grid, and Sweep)
- **Airfoil**: NACA 2412 (`N = 160` panels, default `PPAR`)
- **Alpha Sweep**: `0.0° → 10.0°` step `0.5°` (21 alphas/polar, sequential warm-start, `ITER 100`)
- **Parameter Grid**: Log-spaced `Re ∈ [3×10⁵, 6×10⁶]` (64 levels), `Ma ∈ [0.00, 0.30]` (8 levels), `Ncrit ∈ {6, 8, 10, 12}` (4 levels)
- **Fortran Baselines**: Measured on 20 representative polars (420 alphas) sampled evenly across the exact grid. Single-session runs use `PDEL 1` after each polar to bypass XFOIL's `NPX=12` polar buffer limit (verifying identical `410/420` convergence for MIT and `414/420` for gfortran).
- **Reproduce**: `python tests/reproduce_benchmark.py` (or `python tests/bench_speedup.py`)

| Engine | Workload | Wall Time | Conv Rate | Throughput (`alpha/s`) | vs MIT-PP | vs MIT-SS | vs GF-PP | vs GF-SS |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Official MIT `xfoil.exe` (per-polar)** | 20 polars (420 α) | `16.15 s` | `410/420` (97.6%) | **26.0** | `1.0×` | `1.0×` | `0.6×` | `0.6×` |
| **Official MIT `xfoil.exe` (single-session)** | 20 polars (420 α) | `15.58 s` | `410/420` (97.6%) | **27.0** | `1.0×` | `1.0×` | `0.6×` | `0.6×` |
| **`gfortran 16.2 -O3 -march=native` (per-polar)** | 20 polars (420 α) | `9.89 s` | `414/420` (98.6%) | **42.5** | `1.6×` | `1.6×` | `1.0×` | `1.0×` |
| **`gfortran 16.2 -O3 -march=native` (single-session)** | 20 polars (420 α) | `9.48 s` | `414/420` (98.6%) | **44.3** | `1.7×` | `1.6×` | `1.0×` | `1.0×` |
| **`xfoil-turbo` CPU 1T (AVX-512)** | 64 polars (1,344 α) | `3.31 s` | `1,343/1,344` (99.9%) | **406.4** | **15.6×** | **15.1×** | **9.6×** | **9.2×** |
| **`xfoil-turbo` CPU 48T (Xeon Gold 6248R)** | 4,096 polars (86,016 α) | `9.02 s` | `85,991/86,016` (99.97%) | **9,540.8** | **366.9×** | **353.9×** | **224.7×** | **215.3×** |
| **`xfoil-turbo` GPU-Only (RTX A4000)** | 16,384 polars (344,064 α) | `17.80 s` | `343,360/344,064` (99.80%) | **19,328.0** | **743.3×** | **717.0×** | **455.3×** | **436.2×** |
| **`xfoil-turbo` Hybrid (RTX A4000 + 46T Xeon)** | 16,384 polars (344,064 α) | **`12.68 s`** | **`343,427/344,064` (99.81%)** | **27,141.1** | **1,043.8×** | **1,006.8×** | **639.3×** | **612.6×** |

*Hybrid timing breakdown (end-to-end including Python/ctypes marshaling)*: shared CPU prep `18 ms`, H2D `110 ms`, GPU execution `12,313 ms` (792 steps), concurrent 46T CPU execution `12,578 ms`, D2H `2 ms`, total wall `12.68 s`.

### 4.2 Heterogeneous 64-Airfoil Batch (Multi-Geometry Design Optimization)
- **Workload**: 64 distinct 4-digit NACA airfoils × 32 `(Re, Ma, Ncrit)` polars = `2,048` polars × `11` alphas (`0..10° @ 1.0°`) = `22,528` alphas, including full geometry paneling, inviscid LU, and deduplicated `WakeCache` construction for all 64 airfoils.

| Engine | Wall Time | Conv Rate | Throughput (`alpha/s`) | Prep + Device Breakdown |
|---|---:|---:|---:|---|
| `xfoil-turbo` CPU 48T | `4.11 s` | — | **5,483.4** | Pure Xeon AVX-512 |
| `xfoil-turbo` GPU-Only | `2.66 s` | — | **8,466.0** | prep `85 ms`, H2D `110 ms`, GPU `2,390 ms` |
| `xfoil-turbo` Hybrid (RTX A4000 + 46T Xeon) | **`1.96 s`** | `22,467/22,528` (99.73%) | **11,511.2** | prep `85 ms`, GPU `1,726 ms`, CPU `1,323 ms` |

---

## 5. Accuracy & Functional Verification

### 5.1 8-Case / 89-Point MIT XFOIL 6.99 Gold Reference (`libxfoil_turbo.dll` vs Official MIT `xfoil.exe`)

| Gold Case | Matched | `max|dCL|` | `max|dCD|` | `max|dCM|` | `max|dXtr|` |
|---|---:|---:|---:|---:|---:|
| `naca0012_re1e6_m0` (`0..14°, -1..-4°`) | **19/19** | `0.000084` | `0.000005` | `0.000049` | `0.000284` |
| `naca2412_re3e5_m0` (`0..14°, -1..-4°`) | **18/18** | `0.000077` | `0.000009` | `0.000055` | `0.000213` |
| `naca4415_re5e5_m035` (`Ma=0.35`) | **17/17** | `0.000091` | `0.000007` | `0.000052` | `0.000088` |
| `naca23012_re3e6_m050` (NACA 5-digit, `Ma=0.50`) | **13/13** | `0.000076` | `0.000005` | `0.000044` | `0.000611` |
| `naca0012_xtr01_ncrit5` (forced `Xtr=0.10`, `Ncrit=5`) | **6/6** | `0.000078` | `0.000003` | `0.000038` | `0.000039` |
| `naca2412_type2_m02` (Type 2 `Re·√CL`, `Ma·√CL`) | **5/5** | `0.000040` | `0.000004` | `0.000052` | `0.000154` |
| `naca2412_cseq_re1e6` (`CSEQ 0.2..1.2`) | **6/6** | `0.000000` | `0.000005` | `0.000048` | `0.000774` |
| `naca0012_flap10_re1e6` (`GDES FLAP 0.75 0 10°`) | **5/5** | `0.000170` | `0.000003` | `0.000049` | `0.000784` |
| **TOTAL** | **89/89** | **`0.000170`** | **`0.000009`** | **`0.000055`** | **`0.000784`** |

*Note on portable multi-ISA dispatch builds (`-march=x86-64-v4` / `x86-64-v3` / `x86-64` vs. host-specific `-march=native`): due to minor IEEE-754 float32 FMA instruction-scheduling differences, the portable multi-ISA `libxfoil_turbo.dll` matches **89/89** gold points with `max|dCL| = 0.000223`, `max|dCD| = 0.000018` (0.18 counts), and `max|dCM| = 0.000073` (`verify_core` CLI: `max|dCL| = 0.000137`, `max|dCD| = 0.000014`, `max|dCM| = 0.000060`).*

### 5.2 20-Polar (420-Alpha) Benchmark Grid Accuracy vs Official MIT `xfoil.exe`
- **Turbo CPU vs MIT**: **410/410** matched | `max|dCL| = 0.000282` | `max|dCD| = 0.000021` | `max|dCM| = 0.000064`
- **Turbo GPU vs MIT**: **410/410** matched | `max|dCL| = 0.000282` | `max|dCD| = 0.000021` | `max|dCM| = 0.000064`

### 5.3 GPU vs CPU Parity
- **85-Point Gold Alpha Sweeps (`build/verify_gpu.exe --gold`, RTX A4000 `sm_86`)**:
  - *Historical host-native (`-march=native`) build*: **85/85** converged | `max|dCL| = 0.000027`, `max|dCD| = 0.000001`, `max|dCM| = 0.000005`, `max|dXtr| = 0.000121`
  - *v1.0.0 portable multi-ISA (`-DXFOIL_USE_DISPATCH` + NVRTC 12.9 `nvrtc:sm_86`) build*: **85/85** converged | `max|dCL| = 0.000065`, `max|dCD| = 0.000008`, `max|dCM| = 0.000007`, `max|dXtr| = 0.002416`
- **512-Polar Python API Parity (`tests/test_python_api.py`)**: `5,599/5,632` converged (historical native: `max|dCL| = 0.000031`, `max|dCD| = 0.000001`); portable v1.0.0 build verified 3-backend convergence parity cleanly on RTX A4000 (`max|dCD| <= 0.000008`)

### 5.4 Extended Feature Verification (`build/verify_features.exe`)
- **`DUMP` & `CPWR` vs MIT** (NACA 2412, `Re=1e6`, `Ma=0.2`, `a=4°`): **PASS** — `182/182` stations
  - *Historical host-native build*: `rms|dCp| = 0.000370`, `max|dUe| = 0.000940`, `max|dD*| = 0.000004`, `max|dTh| = 0.000001`
  - *v1.0.0 portable multi-ISA build (`XFOIL_MIT_BIN` live diff)*: `rms|dCp| = 0.000351`, `max|dCp| = 0.001970`, `max|dUe| = 0.001300`, `max|dD*| = 0.000004`, `max|dTh| = 0.000001`
- **`GDES` Geometry Editing** (`FLAP`, `TSET`, `TFAC`, `LERA`, `TGAP`, `SCAL`, `NORM`, `ADEG`, `DERO`): **PASS** — `TSET` target `thick=0.1500, camb=0.0400`, `LERA` `rLE 0.0158 → 0.0237`, round-trip error `0.00000`
- **`QDES` Mixed-Inverse Design**: **PASS** — identity `max|dxy| = 7.62e-7` (portable) / `8.81e-7` (native), speed-bump target converged in 3 Newton iters (`max|Q_ach - Q_tgt| = 1.84e-4` portable / `9.31e-5` native)
- **`MDES` Conformal Full-Inverse Design vs MIT**: **PASS** — round-trip `dThick = 0.00000`, `PERT(2, 0.02, 0.01)` geometry vs MIT `max|dxy| = 0.000027` (portable) / `0.000026` (native), resulting `CL = 0.4761` vs MIT `0.4760`

---

## 6. Project Layout & Quick-Start Commands

### Key Files
- `src/` — Core C++20/AVX-512/CUDA implementation:
  - `xfoil_types.hpp`, `xfoil_spline.hpp`, `xfoil_linalg.hpp`, `xfoil_geom.hpp`, `xfoil_panel.hpp`, `xfoil_bl.hpp`, `xfoil_blsolv.hpp`, `xfoil_solver.hpp`
  - `xfoil_inverse.hpp` (`GDES`, `QDES`, `MDES`, `DUMP`, `CPWR`)
  - `xfoil_cuda_kernels.cuh`, `xfoil_cuda.hpp` (NVRTC CUDA GPU + Hybrid engine)
  - `xfoil_cli.cpp` (XFOIL-compatible CLI + `--batch` + `--bench`)
  - `xfoil_capi.cpp` (C ABI shared library)
- `python/xfoil_turbo.py` — Zero-dependency `ctypes` + NumPy Python package
- `build/` — Prebuilt binaries: `xfoil_turbo.exe`, `libxfoil_turbo.dll`, `xfoil_gfortran_o3.exe`, `verify_core.exe`, `verify_features.exe`, `verify_gpu.exe`
- `tests/` — Gold data & test/benchmark scripts: `compare_gold.py`, `test_python_api.py`, `bench_speedup.py`

### Quick Start (PowerShell, inside `xfoil-turbo/`)

1. **Drop-in XFOIL CLI (interactive / stdin script)**:
   ```powershell
   $env:PATH = "$PWD\toolchains\mingw64\bin;$env:PATH"
   "NACA 2412`nOPER`nVISC 1e6`nMACH 0.2`nITER 100`nASEQ 0 10 1`n`nQUIT" | .\build\xfoil_turbo.exe
   ```
2. **CLI High-Throughput Batch CSV / Built-in Benchmark**:
   ```powershell
   .\build\xfoil_turbo.exe --bench --backend hybrid --polars 16384
   .\build\xfoil_turbo.exe --batch input.csv output.csv --backend hybrid
   ```
3. **Python API (Single Polar, GDES/QDES/MDES, & Hybrid Batch)**:
   ```python
   import sys, numpy as np
   sys.path.insert(0, "python")
   import xfoil_turbo as xt

   af = xt.Airfoil.naca(2412)
   pts = xt.solve_polar(af, config=xt.PolarConfig(re=1e6, mach=0.2), alphas=np.linspace(0, 10, 21))

   jobs = [(0, xt.PolarConfig(re=re, mach=0.15), np.linspace(0, 10, 21)) for re in np.geomspace(3e5, 6e6, 4096)]
   polars, stats = xt.solve_batch([af], jobs, backend="hybrid")
   ```
4. **Reproduce All Verification, 6-Engine, & 4-Way FlexFoil Benchmarks**:
   ```powershell
   .\build\verify_features.exe
   .\build\verify_gpu.exe --gold
   python tests\test_python_api.py
   python -u tests\bench_speedup.py
   python -u tests\bench_compare_all.py
   ```

---

## 7. 4-Way Benchmark: `xfoil-turbo` vs Official MIT XFOIL 6.99 vs `gfortran -O3` vs Flexcompute `FlexFoil 1.1.6`

To ensure an unbiased comparison against **Flexcompute FlexFoil 1.1.6** (Rust `_rustfoil` native PyO3 extension, installed from PyPI `flexfoil==1.1.6`), we disabled FlexFoil's SQLite caching (`store=False`), called its raw Rust entrypoints directly (`analyze_faithful` and `analyze_faithful_batch`), and also built an external **48-process warm-pool wrapper (`RAYON_NUM_THREADS=1/worker`)** to bypass FlexFoil's GIL retention and give it full 48-thread saturation on the Xeon Gold 6248R.

Furthermore, because diagnostic probing uncovered **two convergence bugs in `FlexFoil 1.1.6`** — (1) non-convergence (`conv=False, it=100`) whenever `Ma > 0`, and (2) non-convergence whenever `Ncrit > 9` — we evaluated **three regimes** so FlexFoil is judged fairly on its 100%-working happy path as well as general aerodynamic grids.

Reproducible benchmark script: `tests/bench_compare_all.py` (writes `build/bench_compare_all.json` and `build/bench_flexfoil_happy.json`).

### 7.1 Single-Polar Interactive Latency (`NACA 2412, Re=1e6, Ma=0.0, Ncrit=9.0, 0..10°@0.5°`, 21 alphas)

All five runs converged **21/21 (100%)**:

| Engine | Wall Time (21 α) | Rate (`alpha/s`) | `xfoil-turbo 1T` Speedup |
|---|---:|---:|---:|
| **FlexFoil 1.1.6** (Rust 1T, `RAYON=1`) | `4,109.6 ms` | `5.1` | **53.3×** |
| **FlexFoil 1.1.6** (built-in Rayon `polar()`) | `3,542.4 ms` | `5.9` | **46.0×** |
| **Official MIT `xfoil.exe`** | `556.8 ms` | `37.7` | **7.2×** |
| **`gfortran 16.2 -O3 -march=native`** | `381.1 ms` | `55.1` | **4.9×** |
| **`xfoil-turbo`** (C++20 AVX-512 1T) | **`77.1 ms`** | **`272.5`** | `1.0×` |

### 7.2 FlexFoil Happy-Path Grid (`Ma = 0.0, Ncrit = 9.0, Re ∈ [3e5, 6e6]` — FlexFoil Best Case)

Zero FlexFoil solver bugs triggered (`94.0–96.9%` FlexFoil convergence):

| Engine | Throughput (`alpha/s`) | Conv Rate | vs MIT-PP | vs FF-1T | vs FF-Rayon | vs FF-48P |
|---|---:|---:|---:|---:|---:|---:|
| **FlexFoil 1.1.6** (1T, `RAYON=1`) | `3.1` | `79/84` (94.0%) | `0.11×` | `1.0×` | `0.9×` | `0.04×` |
| **FlexFoil 1.1.6** (built-in Rayon) | `3.3` | `79/84` (94.0%) | `0.12×` | `1.1×` | `1.0×` | `0.04×` |
| **Official MIT `xfoil.exe`** (PP / SS) | `27.1` / `27.9` | `329/336` (97.9%) | `1.0×` | `8.7×` | `8.2×` | `0.33×` |
| **`gfortran 16.2 -O3`** (SS) | `41.6` | `329/336` (97.9%) | `1.5×` | `13.4×` | `12.6×` | `0.51×` |
| **FlexFoil 1.1.6** (48-Proc warm pool) | `81.7` | `3,906/4,032` (96.9%) | `3.0×` | `26.3×` | `24.7×` | `1.0×` |
| **`xfoil-turbo` CPU 1T** (AVX-512) | `331.2` | `1,342/1,344` (99.9%) | **12.2×** | **106.4×** | **99.8×** | **4.1×** |
| **`xfoil-turbo` CPU 48T** (Xeon Gold 6248R) | `8,607.1` | `85,888/86,016` (99.85%) | **317.6×** | **2,764×** | **2,594.9×** | **105.4×** |
| **`xfoil-turbo` GPU-Only** (RTX A4000) | `21,056.9` | `344,058/344,064` (99.998%) | **777.0×** | **6,762×** | **6,348×** | **257.8×** |
| **`xfoil-turbo` Hybrid** (RTX A4000 + 46T Xeon) | **`27,647.8`** | **`343,897/344,064` (99.95%)** | **1,020.1×** | **8,879×** | **8,335.4×** | **338.5×** |

### 7.3 General Incompressible (`Ma = 0.0, Ncrit ∈ {6, 8, 10, 12}`) & Compressible (`Ma ∈ [0, 0.30]`) Grids

| Grid | MIT-PP / MIT-SS | `gfortran -O3` SS | FlexFoil 1.1.6 (48-Proc) | `xfoil-turbo` 48T | `xfoil-turbo` Hybrid | Hybrid vs FF-48P |
|---|---:|---:|---:|---:|---:|---:|
| **Grid A (`Ma=0`, `Ncrit∈{6,8,10,12}`)** | `29.5` / `31.0 α/s` (`98.8%`) | `44.7 α/s` (`98.6%`) | `17.0 α/s` (`45.9%` conv*) | `8,379.0 α/s` (`99.8%`) | **`27,123.1 α/s`** (`99.7%`) | **1,595.0×** |
| **Grid B (`Ma∈[0, 0.30]`, full grid)** | `26.8` / `27.9 α/s` (`97.9%`) | `42.7 α/s` (`98.1%`) | `9.7 α/s` (`6.8%` conv†) | `8,437.6 α/s` (`99.8%`) | **`27,209.9 α/s`** (`99.8%`) | **2,803.6×** |

\* On Grid A, FlexFoil 1.1.6 fails to converge on `Ncrit = 10, 12` (`Ncrit > 9` bug), cutting built-in Rayon to `0.76 alpha/s` and 48-Proc to `17.0 alpha/s`.
† On Grid B, FlexFoil 1.1.6 fails to converge for all `Ma > 0` (`0.10, 0.20, 0.30`), only converging on the `Ma = 0.0` subset (`Ncrit ≤ 9`).

### 7.4 Accuracy & Feature Parity: MIT XFOIL 6.99 vs FlexFoil 1.1.6 vs `xfoil-turbo`

- **20-Polar Grid A (`Ma = 0.0`) Accuracy vs MIT `xfoil.exe`**:
  - `xfoil-turbo` CPU: **415/415**, `max|dCL| = 0.000264`, `max|dCD| = 0.000018`, `max|dCM| = 0.000090`
  - `FlexFoil 1.1.6` (default `flexfoil.naca("2412")`): **189/415** converged, `max|dCL| = 0.000843`, `max|dCD| = 0.000028` (default `te_spacing_ratio=0.667` vs MIT `0.2`)
  - `FlexFoil 1.1.6` (fed exact MIT 160-panel coordinates): **188/415** converged, `max|dCL| = 0.000153`, `max|dCD| = 0.000009` (accurate when it converges on identical panels)
- **8-Case / 89-Point MIT XFOIL 6.99 Gold Reference Suite**:
  - `xfoil-turbo`: **89/89** converged (`max|dCL| = 0.00017`, `max|dCD| = 0.000009`)
  - `FlexFoil 1.1.6`: **42/89** converged (`19/19` NACA 0012 `Ma=0`, `18/18` NACA 2412 `Re=3e5 Ma=0` with `max|dCL|=0.00254`, `5/5` 10° flap `Ma=0`; **0/41** on all `Ma > 0` gold cases; `CSEQ` unsupported)

| Capability | MIT XFOIL 6.99 | FlexFoil 1.1.6 | `xfoil-turbo` |
|---|:---:|:---:|:---:|
| NACA 4-digit & `.dat` I/O + `PANE`/`PPAR` | Yes | Yes (diff TE ratio default) | Yes (exact MIT `PPAR`) |
| NACA 5-digit built-in generator (`NACA 23012`) | Yes | No | Yes |
| Compressible Karman-Tsien (`Ma > 0`) | Yes | Broken (`conv=False`) | Yes (exact through `Ma=0.50`) |
| Arbitrary `Ncrit` (`Ncrit = 5..12+`) | Yes | Broken for `Ncrit > 9` | Yes |
| Type 2 / Type 3 polars & `CSEQ` (`CL`-specified) | Yes | `re_type` only, no `CSEQ` | Yes |
| Full `GDES` (`FLAP/TSET/LERA/TGAP/DERO/...`) | Yes | `FLAP` only | Yes |
| `QDES` mixed-inverse & `MDES` full-inverse | Yes | No | Yes |
| Multi-core CPU & CUDA GPU / Hybrid batch | No (1T Fortran) | Partial Rayon (GIL held), no GPU | Yes (AVX-512 48T + CUDA + Hybrid) |

