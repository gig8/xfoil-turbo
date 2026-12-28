# Contributing to xfoil-turbo

Start with a small reproducer. A difference in convergence deserves its own
report even when the coefficients on shared points agree. See [SECURITY.md](SECURITY.md)
for sensitive reports.

## Build and verify

Use a clean Python 3.10+ virtual environment, CMake 3.18+, Ninja and a C++20
compiler. On Windows use a 64-bit MinGW-w64 UCRT toolchain. The following
commands use Bash, including Git Bash with the UCRT64 compiler on PATH.

```bash
export CXX=g++ CMAKE_GENERATOR=Ninja CMAKE_BUILD_PARALLEL_LEVEL=2
export OMP_NUM_THREADS=2 XFOIL_DISABLE_GPU=1
python -m pip install build ninja pytest nbformat
python -m build
python -I tests/check_artifacts.py dist
python -m pip install --force-reinstall dist/*.whl
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXFOIL_BUILD_TESTS=ON
cmake --build build
./build/xfoil_turbo --info
./build/verify_features
./build/verify_core > build/core.txt
python -I tests/check_reference.py --core build/core.txt
python -I tests/check_reference.py
python -I -m pytest -q -rs tests/test_installed.py tests/test_reference_guard.py
python -I tests/run_notebook.py
python -m pytest -q -rs tests/test_python_api.py \
  tests/test_release_regression.py::test_new_features_and_fallbacks
```

`python -m build` builds the wheel from the source archive. Start with an
empty dist directory. `verify_core` emits rows on stdout, so preserve the file
as UTF-8 when using PowerShell. Run the reference checks with assertions enabled.
The two 89-row checks exercise the native program and installed wheel separately.
The installed check also exercises a two-thread batch of three identical
polars. Windows CI starts one process per requested ISA with a system-only
PATH. Read the reported ISA to distinguish fallback from native execution.
The notebook replay uses the installed version and skips the download.
Linux CI also runs an emulated Haswell CPU through [QEMU user mode](https://www.qemu.org/docs/master/user/main.html).
It checks the guest CPU flags, automatic AVX2 selection, features and both
89-row paths. Emulated timings are unsuitable for performance comparisons.

### Optional hardware and live reference

Unset `XFOIL_DISABLE_GPU` and set `XFOIL_TEST_REQUIRE_GPU=1` before rerunning
the installed tests, API test and notebook replay on a CUDA host. A positive
`gpu_steps` counter proves that GPU work actually ran. Keep forced fallback
results separate.

For a live comparison, supply a trusted compatible XFOIL 6.99 executable via
`XFOIL_MIT_BIN`. Run `./build/verify_features` and the two tests below from the
repository root. The wider sweep reports unmatched points and deviations. Review
its warnings separately from the pass/fail gate for the eight fixed cases.

```bash
python -m pytest -s -rs tests/test_release_regression.py::test_live_fmom \
  tests/test_release_regression.py::test_diverse_airfoils_vs_mit
```

## Submitting changes

1. Make one focused branch per change. Include a regression test and a short
   explanation of the numerical or practical effect. Keep generated binaries,
   unpublished geometry, local paths and secrets out of the patch.
2. For numerical changes, report geometry, panel count, transition model,
   initial conditions, sweep order, solver flags, iteration limit and results
   on all shared converged points. Account for misses in both directions.
   Explain any reference update with the original data and its provenance.
3. For performance, report machine, build flags, revision, requested and
   converged counts, actual backend, cold vs warm runs and timing boundaries.
   Include a small reproducer. Separate throughput from latency.
4. Open a pull request for independent review. Identify any third-party work,
   retain original notices and confirm you have the right to contribute under
   GPL-3.0-or-later. Document any AI assistance and the checks performed.
