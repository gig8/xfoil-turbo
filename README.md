# xfoil-turbo

Compute 2D airfoil polars from Python or the command line. This C++ port of
the XFOIL 6.99 equations distributes independent sweeps across CPU threads
and, optionally, NVIDIA CUDA. Each sweep keeps its angle order so that a
point can start from the previous boundary-layer solution.

[Run the notebook](notebooks/xfoil_turbo_colab_demo.ipynb) ·
[Benchmarks](BENCHMARK_REPORT.md) · [Reproduce the checks](CONTRIBUTING.md) ·
[Software License (GPL-3.0)](LICENSE) · [Assets License (MITNC-1.0)](LICENSES/MITNC-1.0.txt)

## The 30-second tour

![Two timed CPU runs for NACA 2412 with 40 requested points per solver. The original executable wrote 38 rows in 2.814 s and xfoil-turbo wrote 40 in 0.469 s.](docs/assets/compare.gif)

The animation replays **eight timed launches per solver** at half speed,
recorded on a pre-release build.
On Windows x64 with a Xeon Gold 6248R, we launched each CLI once per polar
with one OpenMP thread and CUDA disabled. We alternated which program ran
first. The totals include startup and file I/O. This example measures a
small command-line job. The large-batch rates below use a different workload.

Both runs used NACA 2412, Mach 0.2, Re 800,000 to 1,500,000 in 100,000 steps,
Ncrit 9 and 100 iterations per point at 0°, 2°, 4°, 6° and 8°. XFOIL 6.99
did not write the 2° row at Re 1,000,000 and 1,200,000. Across the **38
shared rows**, the maximum absolute difference in the printed drag
coefficient was 0.00001. Missing rows are excluded from the difference
and counted separately.

## Install from source

Start in the repository root with Python 3.10+, a C++20 compiler and
CMake 3.18+. Use a fresh virtual environment. NumPy is a runtime dependency.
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

After the public v1.0.0 tag is available, [open the demo in Colab](https://colab.research.google.com/github/yuntu-aviation/xfoil-turbo/blob/v1.0.0/notebooks/xfoil_turbo_colab_demo.ipynb)
and run all cells. Its download step uses that tag. To use a local source archive, set `XFOIL_DEMO_SOURCE` to its path.
Select a T4 if available. [Colab capacity varies](https://research.google.com/colaboratory/faq.html).
The example also runs on CPU.

## One polar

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

## Many polars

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
- CPU builds can select a baseline, AVX2 or AVX-512 path at runtime.
  The CUDA path targets NVIDIA compute capability 7.0 or newer. It needs a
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

## How to read the numbers

The [benchmark report](BENCHMARK_REPORT.md) records an earlier optimized
Windows build on a Xeon Gold 6248R and RTX A4000. Each polar requested
21 angles, 0–10° in 0.5° steps. The workloads have **different batch sizes**.
Rates below count requested points per second. They describe throughput on
that machine, with no implied speedup for an individual call.

| Recorded run | Polars | Converged / requested | Points/s |
|---|---:|---:|---:|
| MIT Windows executable, separate launches | 20 | 410 / 420 | 26.00 |
| MIT Windows executable, single session | 20 | 410 / 420 | 26.96 |
| gfortran 16.2 rebuild, single session | 20 | 414 / 420 | 44.31 |
| xfoil-turbo, RTX A4000 plus 46 CPU threads | 16,384 | 343,427 / 344,064 | 27,141.1 |

The resulting peak throughput ratios are 1,043.8×, 1,006.8× and 612.6×,
respectively. For a new environment, use the notebook to time the same 704
requested points on both paths, with warm-up, GPU activity and coverage reported.

### Numerical checks and limits

The Windows portable build was checked against all 89 rows in
[eight reference cases](tests/gold/gold_reference.json). The maximum absolute
differences below are rounded. Native output and the installed Python wheel
are evaluated independently.

| Path | Matched | CL | CD | CM |
|---|---:|---:|---:|---:|
| Native `verify_core` output | 89/89 | 0.000137 | 0.000014 | 0.000060 |
| Installed wheel on CPU | 89/89 | 0.000223 | 0.000018 | 0.000073 |
| Acceptance limits | 89 required | 0.000500 | 0.000050 | 0.000200 |

The reference gate also checks the exact input grid, pressure drag (absolute
tolerance 0.00005), transition locations (0.01 chord) and angles recovered
from prescribed lift (0.005°). Nonfinite results on a matched row fail the check.

In two Windows checks on an RTX A4000, CPU, GPU and hybrid runs shared
5,595 or 5,596 converged points out of 5,632 requested. The set of shared
points can vary between runs. Report that count alongside error statistics.

A separate live sweep matched **367 of 368** points written by the reference
program. For NACA 0009 at Re 500,000, Mach 0, Ncrit 9 and a sweep from −4°
to 14° in 1° steps, only the original converged at 12°. Keep failed rows
visible. Paneling, initialization, angle order and floating-point differences
can change convergence, especially near separation. These are comparisons
between numerical solvers. Experimental validation and finite-wing analysis
require additional evidence.

## Credits and license

Based on [XFOIL 6.99 by Mark Drela and Harold Youngren](https://web.mit.edu/drela/Public/web/xfoil/).
Feng Tian is the author of xfoil-turbo. Yuntu Aviation Technology (Shanghai) Co., Ltd.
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
