---
title: 'xfoil-turbo: Exact Coupled Viscous-Inviscid Airfoil Analysis at 1,000× Throughput on Multi-Core CPUs and CUDA GPUs'
tags:
  - aerodynamics
  - airfoil
  - XFOIL
  - viscous-inviscid interaction
  - CUDA
  - AVX-512
  - C++
  - Python
authors:
  - name: Feng Tian
    # orcid: '<ADD-REAL-ORCID-BEFORE-JOSS-SUBMISSION>'
    corresponding: true
    affiliation: 1
affiliations:
  - name: 'Yuntu Aviation Technology (Shanghai) Co., Ltd. (Yuntu Aviation)'
    index: 1
date: 28 December 2026
bibliography: paper.bib
---

# Summary

`xfoil-turbo` is an open-source (GPL-3.0-or-later) C++20, SIMD, and CUDA implementation of MIT XFOIL 6.99 [@Drela1989] that accelerates exact coupled viscous-inviscid airfoil analysis by more than three orders of magnitude without introducing machine-learning surrogates or simplified boundary-layer approximations. The software preserves the full linear-vorticity panel method, Karman-Tsien compressibility correction [@Tsien1939], Drela-Giles two-equation integral boundary-layer formulation [@DrelaGiles1987], $e^N$ transition envelope, wake-gap treatment, and Newton convergence criterion ($\mathrm{RMSBL} < 10^{-4}$), alongside geometry editing (`GDES`), mixed-inverse design (`QDES`), and conformal full-inverse design (`MDES`). It provides a drop-in command-line executable, a C ABI shared library, and a zero-dependency NumPy-backed Python interface [@Harris2020NumPy] with runtime multi-ISA CPU dispatch (AVX-512, AVX2, SSE2) and dynamic CUDA Driver/NVRTC loading on Linux and Windows.

# Statement of need

Rapid, reliable two-dimensional airfoil polar evaluation remains a foundational bottleneck across multidisciplinary aircraft, propeller, wind-turbine, and ducted-fan design optimization [@MartinsNing2021; @Gray2019OpenMDAO; @MehrNing2024DuctAPE]. Evaluating blade-element momentum or lifting-line models across wide Reynolds number, Mach number, and geometric design spaces routinely requires $10^4$ to $10^6$ viscous polar solves. Although MIT XFOIL 6.99 is the community gold standard for subsonic low-to-moderate Reynolds number aerodynamics, its original single-threaded Fortran 77 implementation processes roughly $26$–$44\ \alpha/\mathrm{s}$ on modern workstations and relies on file/stdin scripting that scales poorly inside large optimization loops or dataset generation pipelines.

# State of the field

Existing airfoil analysis tools occupy distinct niches in accuracy, throughput, and completeness:

- **MIT XFOIL 6.99** [@Drela1989; @DrelaGiles1987] defines the reference coupled viscous-inviscid formulation, but its single-threaded Fortran 77 runtime and interactive I/O model limit large-scale batch studies.
- **Neural surrogates** such as `NeuralFoil` [@Sharpe2025NeuralFoil] offer fast differentiable predictions, but their accuracy depends on training-set coverage and can degrade for unusual geometries, deflected flaps, high-lift regimes, or non-standard transition settings.
- **Modern-language CPU ports** such as `FlexFoil` [@FlexFoil2026] improve interactivity in Python and WebAssembly, yet remain CPU-bound and do not target high-throughput GPU batch evaluation or full compressible/inverse parity in evaluated releases (v1.1.6).

`xfoil-turbo` fills this gap by delivering exact XFOIL 6.99 physics at GPU and many-core throughput, enabling researchers to sweep hundreds of thousands of angle-of-attack conditions in seconds while maintaining sub-0.2 drag-count fidelity against official MIT XFOIL across both incompressible and compressible regimes.

# Software design

Every optimization in `xfoil-turbo` solves the identical nonlinear viscous-inviscid residual $F(x) = 0$ of XFOIL 6.99:

1. **Inviscid Operator & Deduplicated Wake Caching.** The panel influence LU factorization (`AIJ`) and airfoil surface sensitivity matrix (`DIJ`) are computed once per geometry. Because wake trajectory and viscous-inviscid coupling depend only on `(airfoil, alpha, waklen)`, batch sweeps over `(Re, Ma, Ncrit, Xtr)` deduplicate and share read-only `WakeCache` structures across CPU threads and GPU warps.
2. **Exact Schur-Complement Newton Reduction.** Classic `BLSOLV` eliminates the coupled $3 \times N_{\mathrm{sys}}$ Jacobian directly. By algebraically eliminating the local $(\Delta C_\tau, \Delta\theta)$ equations via the $3\times 2$ station blocks (`VA`) and bidiagonal couplings (`VB`, `VZ`), `xfoil-turbo` reduces each Newton step exactly to an equilibrated $N_{\mathrm{sys}} \times N_{\mathrm{sys}}$ (typically $182 \times 182$, $139\ \mathrm{KB}$) dense Schur system in mass defect $\Delta m$. The reduced matrix fits inside private CPU L2 caches and GPU SM shared memory, cutting memory traffic and factorization work by approximately $3\times$.
3. **Exact Shamanskii Frozen-LU Reuse.** On smooth warm Newton iterations with unchanged stagnation and transition indices, the equilibrated Schur LU factors are reused to solve freshly evaluated exact nonlinear residuals [@Shamanskii1968; @Kelley1995]. Convergence is strictly governed by the exact residual norm ($\mathrm{RMSBL} < 10^{-4}$) with automatic fallback to full LU refactorization whenever residual reduction stalls, guaranteeing the same fixed point $F(x^*)=0$ as full Newton.
4. **Multi-ISA CPU and Dynamic CUDA Execution.** On x86-64 CPUs, `xfoil-turbo` compiles separate AVX-512 (`AVX512F/DQ/BW/VL + AVX2 + FMA`), AVX2 (`AVX2 + FMA`), and pure SSE2 translation units—explicitly disabling unchecked extensions such as BMI/BMI2—and verifies the exact matching feature set via `__builtin_cpu_supports` at runtime. On NVIDIA GPUs of compute capability $\ge 7.0$ (Volta/Turing and newer, including Google Colab T4), an atomic work-queue with per-step stream compaction executes shared-memory blocked Schur LU (`k_schur_lu_smem`) and fused Shamanskii solves across thousands of concurrent polars, while a hybrid scheduler overlaps GPU waves with concurrent OpenMP CPU threads. Systems with older GPUs ($\mathrm{SM} < 7.0$, whose $48\ \mathrm{KB}$ hardware shared-memory ceiling cannot hold the $58\ \mathrm{KB}$ `k_blsys` workspace) or without NVIDIA drivers automatically fall back to the multi-core CPU engine.

## Verification and Benchmarks

Accuracy was verified against official MIT XFOIL 6.99 across an 8-case, 89-point gold reference suite spanning NACA 4- and 5-digit airfoils (`0012`, `2412`, `4415`, `23012`), compressible flow up to $M = 0.50$, forced transition (`Xtr = 0.1`), Type 2 polars, lift-specified sweeps (`CSEQ`), and a $10^\circ$ trailing-edge flap (`GDES FLAP`). `xfoil-turbo` converges on **89/89** points: on the host-native (`-march=native`, GCC 16.2) benchmark build, $\max|\Delta C_L| = 1.70 \times 10^{-4}$, $\max|\Delta C_D| = 9 \times 10^{-6}$ ($0.09$ drag counts), and $\max|\Delta C_M| = 5.5 \times 10^{-5}$; on the v1.0.0 portable multi-ISA dispatch build (`-DXFOIL_USE_DISPATCH`), `verify_core` matches 89/89 to $\max|\Delta C_L| = 1.37 \times 10^{-4}$, $\max|\Delta C_D| = 1.4 \times 10^{-5}$, $\max|\Delta C_M| = 6.0 \times 10^{-5}$ and `libxfoil_turbo.dll` matches 89/89 to $\max|\Delta C_L| = 2.23 \times 10^{-4}$, $\max|\Delta C_D| = 1.8 \times 10^{-5}$, $\max|\Delta C_M| = 7.3 \times 10^{-5}$ due to minor float32 FMA instruction-scheduling differences (\autoref{fig:accuracy}). On the 85 alpha-sweep gold points (RTX A4000 `sm_86`), GPU and CPU results agree on **85/85** points to $\max|\Delta C_L| = 2.7 \times 10^{-5}$, $\max|\Delta C_D| = 1 \times 10^{-6}$ (historical native build) and $\max|\Delta C_L| = 6.5 \times 10^{-5}$, $\max|\Delta C_D| = 8 \times 10^{-6}$, $\max|\Delta C_M| = 7 \times 10^{-6}$, $\max|\Delta X_{\mathrm{tr}}| = 2.42 \times 10^{-3}$ (v1.0.0 portable NVRTC 12.9 build). Automated feature verification (`verify_features` against MIT `xfoil.exe` on v1.0.0 portable) validates `DUMP`/`CPWR` ($182/182$ stations, $\mathrm{rms}|\Delta C_p| = 3.51 \times 10^{-4}$), `GDES`, `QDES` ($\max|Q_{\mathrm{ach}} - Q_{\mathrm{tgt}}| = 1.84 \times 10^{-4}$), and `MDES` conformal design ($\max|\Delta xy| = 2.7 \times 10^{-5}$).

On a dual-mode workstation (Intel Xeon Gold 6248R, 24 cores / 48 threads, AVX-512; NVIDIA RTX A4000, `sm_86`) running an identical NACA 2412 grid ($\mathrm{Re} \in [3\times 10^5, 6\times 10^6]$, $M \in [0, 0.30]$, $N_{\mathrm{crit}} \in \{6, 8, 10, 12\}$, $0^\circ$–$10^\circ$ step $0.5^\circ$), `xfoil-turbo` achieves $406.4\ \alpha/\mathrm{s}$ on 1 CPU thread ($15.6\times$ vs. MIT per-polar), $9{,}540.8\ \alpha/\mathrm{s}$ on 48 CPU threads ($366.9\times$), $19{,}328.0\ \alpha/\mathrm{s}$ on GPU alone ($743.3\times$), and **$27{,}141.1\ \alpha/\mathrm{s}$** in hybrid mode ($1{,}043.8\times$ vs. MIT per-polar; $1{,}006.8\times$ vs. MIT single-session; $612.6\times$ vs. headless `gfortran 16.2 -O3 -march=native`), while matching MIT XFOIL on 410/410 sampled points to $\max|\Delta C_D| = 2.1 \times 10^{-5}$ (\autoref{fig:throughput}). On a heterogeneous 64-airfoil batch ($22{,}528$ solves including full paneling and wake setup), hybrid execution completes in $1.96\ \mathrm{s}$ ($11{,}511.2\ \alpha/\mathrm{s}$).

![Strict apples-to-apples throughput comparison against MIT XFOIL 6.99 and native gfortran -O3 on the NACA 2412 compressible parameter grid.\label{fig:throughput}](../docs/figures/fig1_throughput_speedup.png)

![Maximum drag-count and lift-coefficient deviations of xfoil-turbo against official MIT XFOIL 6.99 across the 8-case, 89-point gold reference suite.\label{fig:accuracy}](../docs/figures/fig2_gold_accuracy.png)

# Research impact statement

`xfoil-turbo` eliminates the 2D airfoil polar throughput barrier in aerodynamic research and engineering design workflows. By cutting $344{,}064$ viscous compressible solves from roughly $3.5$ hours in MIT XFOIL to $12.7$ seconds on a single workstation—without surrogate approximation error—the package enables direct exact-physics evaluation inside blade-element propeller and wind-turbine optimizers, large-scale aerodynamic surrogate training data generation, and coupled multidisciplinary design pipelines. (`[NOTE: Before formal JOSS submission after >6 months of public release, expand this section with documented citations, external/internal research studies, and downstream adoption metrics.]`)

# AI usage disclosure

Generative AI coding and writing assistants were used during software development, cross-platform build/packaging preparation, benchmark script authoring, and manuscript drafting:

- **Tools and model versions used:**
  - Google Antigravity CLI (`agy`) — exact underlying model snapshot/version identifier `[TO BE CONFIRMED FROM RELEASE LOGS BEFORE JOSS SUBMISSION]` — used for C++/CUDA cross-platform refactoring, CMake build recipes, benchmark/figure scripts, and initial English manuscript drafting.
  - Automated multi-agent peer review and packaging workflows (Raft collaborative workspace) — exact underlying model snapshot/version identifiers `[TO BE CONFIRMED FROM RELEASE LOGS BEFORE JOSS SUBMISSION]` — used for Python packaging, CI configuration, documentation editing, and pre-submission QA checks.
- **Nature and scope:** AI assistance was applied to source-code implementation, unit/regression tests, build/CI configuration, documentation, and prose drafting. All numerical accuracy checks against official MIT XFOIL 6.99 reference data and hardware timing benchmarks were executed deterministically on local workstation hardware.
- **Human oversight and verification (`[TO BE CONFIRMED BY HUMAN AUTHORS BEFORE SUBMISSION]`):** Before formal submission to JOSS, the named human authors must independently review, edit, and validate all source code, licensing notices, benchmark claims, citations, exact AI tool/model version identifiers, and manuscript text, and formally confirm primary architectural/design responsibility and complete accountability for the submission.

# Acknowledgements

`xfoil-turbo` is a derivative work of XFOIL 6.99, originally authored by Mark Drela and Harold Youngren at the Massachusetts Institute of Technology and distributed under the GNU General Public License. We gratefully acknowledge their foundational contributions to subsonic airfoil analysis and open-source aerodynamics software.

# References
