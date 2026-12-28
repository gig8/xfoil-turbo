# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Yuntu Aviation Technology (Shanghai) Co., Ltd. (see LICENSES/MITNC-1.0.txt)
"""
Reproducible 6-Engine Benchmark & Accuracy Verification for XFOIL-TURBO.

Compares on identical NACA 2412 viscous sweeps (0..10 deg @ 0.5 deg, 21 alphas/polar):
  1. Official MIT XFOIL 6.99 (xfoil.exe) - per-polar invocation
  2. Official MIT XFOIL 6.99 (xfoil.exe) - single-session multi-polar
  3. Recompiled MIT XFOIL 6.99 (gfortran 16.2 -O3 -march=native) - per-polar
  4. Recompiled MIT XFOIL 6.99 (gfortran 16.2 -O3 -march=native) - single-session
  5. xfoil-turbo CPU 1-thread (C++20 + AVX-512)
  6. xfoil-turbo CPU 48-thread (Xeon Gold 6248R AVX-512 OpenMP)
  7. xfoil-turbo GPU-only (NVIDIA RTX A4000 CUDA)
  8. xfoil-turbo Hybrid (RTX A4000 + 44T Xeon AVX-512)

Plus heterogeneous 64-airfoil batch benchmark & exact accuracy verification vs MIT XFOIL 6.99.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import xfoil_turbo as xt

MIT_EXE = ROOT / "third_party" / "mit_win" / "xfoil.exe"
GF_EXE = ROOT / "build" / "xfoil_gfortran_o3.exe"
MINGW_BIN = ROOT / "toolchains" / "mingw64" / "bin"


def make_polar_params(j: int) -> tuple[float, float, float]:
    """Deterministic log-Re x Mach x Ncrit grid (256 Re x 16 Ma x 4 Ncrit = 16,384 polars)."""
    nc_i = j % 4
    m_i = (j // 4) % 16
    r_i = (j // 64) % 256
    re = 3.0e5 * (10.0 ** (1.3 * r_i / 255.0))
    ma = 0.02 * m_i
    nc = 6.0 + 2.0 * nc_i
    return float(re), float(ma), float(nc)


def parse_mit_polar(path: Path) -> dict[float, tuple[float, float, float]]:
    pts = {}
    if not path.exists():
        return pts
    for line in path.read_text(errors="ignore").splitlines():
        toks = line.split()
        if len(toks) >= 7:
            try:
                a = round(float(toks[0]), 3)
                cl = float(toks[1])
                cd = float(toks[2])
                cm = float(toks[4])
                pts[a] = (cl, cd, cm)
            except ValueError:
                pass
    return pts


def run_fortran_per_polar(exe: Path, params_list: list[tuple[float, float, float]], env: dict):
    """Run one subprocess per polar (standard wrapper pattern)."""
    parsed = []
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        for idx, (re, ma, nc) in enumerate(params_list):
            pfile = Path(td) / f"p_{idx}.txt"
            script = (
                "PLOP\nG\n\n"
                "NACA 2412\n"
                "OPER\n"
                f"VISC {re:.1f}\n"
                f"MACH {ma:.5f}\n"
                "VPAR\n"
                f"N {nc:.3f}\n\n"
                "ITER 100\n"
                "PACC\n"
                f"{pfile}\n\n"
                "ASEQ 0 10 0.5\n"
                "PACC\n\n"
                "QUIT\n"
            )
            subprocess.run(
                [str(exe)],
                input=script,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=env,
                check=False,
            )
            parsed.append(parse_mit_polar(pfile))
    dt = time.perf_counter() - t0
    return dt, parsed


def run_fortran_single_session(exe: Path, params_list: list[tuple[float, float, float]], env: dict):
    """Run all polars inside a single persistent XFOIL process (amortizes startup)."""
    parsed = []
    with tempfile.TemporaryDirectory() as td:
        lines = ["PLOP", "G", "", "NACA 2412", "OPER", "ITER 100"]
        pfiles = []
        for idx, (re, ma, nc) in enumerate(params_list):
            pfile = Path(td) / f"s_{idx}.txt"
            pfiles.append(pfile)
            if idx == 0:
                lines.append(f"VISC {re:.1f}")
            else:
                lines.append("INIT")
                lines.append(f"RE {re:.1f}")
            lines.append(f"MACH {ma:.5f}")
            lines.append("VPAR")
            lines.append(f"N {nc:.3f}")
            lines.append("")
            lines.append("PACC")
            lines.append(str(pfile))
            lines.append("")
            lines.append("ASEQ 0 10 0.5")
            lines.append("PACC")
            lines.append("PDEL 1")
        lines.extend(["", "QUIT", ""])
        script = "\n".join(lines)

        t0 = time.perf_counter()
        subprocess.run(
            [str(exe)],
            input=script,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env,
            check=False,
        )
        dt = time.perf_counter() - t0
        for pf in pfiles:
            parsed.append(parse_mit_polar(pf))
    return dt, parsed


def main():
    env = os.environ.copy()
    env["PATH"] = str(MINGW_BIN) + os.pathsep + env.get("PATH", "")

    assert MIT_EXE.exists(), f"Missing {MIT_EXE}"
    assert GF_EXE.exists(), f"Missing {GF_EXE}"
    assert xt.cuda_init(), "CUDA init failed"

    print(f"=== XFOIL-TURBO 6-Engine Benchmark ===")
    print(f"GPU: {xt.cuda_device_name()}")

    alphas_05 = np.linspace(0.0, 10.0, 21, dtype=np.float32)
    n_alphas_per_polar = len(alphas_05)

    # Sample 20 representative polars evenly across the full 16,384-polar grid for Fortran baselines
    sample_indices = [int(round(k * 16383 / 19)) for k in range(20)]
    sample_params = [make_polar_params(idx) for idx in sample_indices]
    n_sample_alphas = len(sample_params) * n_alphas_per_polar

    # 1-4: Official MIT xfoil.exe and gfortran 16.2 -O3 baselines
    print(f"\nRunning Fortran baselines on {len(sample_params)} polars ({n_sample_alphas} alphas, NACA 2412 0..10@0.5)...")
    dt_mit_pp, mit_pp_pts = run_fortran_per_polar(MIT_EXE, sample_params, env)
    dt_mit_ss, mit_ss_pts = run_fortran_single_session(MIT_EXE, sample_params, env)
    dt_gf_pp, gf_pp_pts = run_fortran_per_polar(GF_EXE, sample_params, env)
    dt_gf_ss, gf_ss_pts = run_fortran_single_session(GF_EXE, sample_params, env)

    r_mit_pp = n_sample_alphas / dt_mit_pp
    r_mit_ss = n_sample_alphas / dt_mit_ss
    r_gf_pp = n_sample_alphas / dt_gf_pp
    r_gf_ss = n_sample_alphas / dt_gf_ss

    mit_conv = sum(len(p) for p in mit_ss_pts)
    gf_conv = sum(len(p) for p in gf_ss_pts)
    print(f"  MIT xfoil.exe   (per-polar):      {dt_mit_pp:6.2f} s | {r_mit_pp:7.2f} alpha/s | conv={sum(len(p) for p in mit_pp_pts)}/{n_sample_alphas}")
    print(f"  MIT xfoil.exe   (single-session): {dt_mit_ss:6.2f} s | {r_mit_ss:7.2f} alpha/s | conv={mit_conv}/{n_sample_alphas}")
    print(f"  gfortran -O3    (per-polar):      {dt_gf_pp:6.2f} s | {r_gf_pp:7.2f} alpha/s | conv={sum(len(p) for p in gf_pp_pts)}/{n_sample_alphas}")
    print(f"  gfortran -O3    (single-session): {dt_gf_ss:6.2f} s | {r_gf_ss:7.2f} alpha/s | conv={gf_conv}/{n_sample_alphas}")

    # Verify accuracy on the exact 20 benchmark polars (420 alphas): MIT vs gfortran vs Turbo CPU vs Turbo GPU
    af2412 = xt.Airfoil.naca(2412)
    sample_jobs = [
        (0, xt.PolarConfig(re=re, mach=ma, ncrit=nc, itmax=100), alphas_05)
        for (re, ma, nc) in sample_params
    ]
    res_cpu_s, _ = xt.solve_batch([af2412], sample_jobs, backend="cpu", num_threads=48)
    res_gpu_s, _ = xt.solve_batch([af2412], sample_jobs, backend="gpu")

    def diff_vs_mit(turbo_res, mit_parsed):
        dcl = dcd = dcm = 0.0
        n_m = 0
        for pol, mp in zip(turbo_res, mit_parsed):
            for pt in pol:
                a_key = round(float(pt["alpha_deg"]), 3)
                if pt["converged"] and a_key in mp:
                    mcl, mcd, mcm = mp[a_key]
                    dcl = max(dcl, abs(float(pt["cl"]) - mcl))
                    dcd = max(dcd, abs(float(pt["cd"]) - mcd))
                    dcm = max(dcm, abs(float(pt["cm"]) - mcm))
                    n_m += 1
        return n_m, dcl, dcd, dcm

    nm_c, dcl_c, dcd_c, dcm_c = diff_vs_mit(res_cpu_s, mit_ss_pts)
    nm_g, dcl_g, dcd_g, dcm_g = diff_vs_mit(res_gpu_s, mit_ss_pts)
    print(f"\nAccuracy on 20-polar benchmark grid ({n_sample_alphas} alphas):")
    print(f"  Turbo CPU vs MIT: {nm_c}/{mit_conv} matched | max|dCL|={dcl_c:.6f} max|dCD|={dcd_c:.6f} max|dCM|={dcm_c:.6f}")
    print(f"  Turbo GPU vs MIT: {nm_g}/{mit_conv} matched | max|dCL|={dcl_g:.6f} max|dCD|={dcd_g:.6f} max|dCM|={dcm_g:.6f}")

    # 5. xfoil-turbo CPU 1-thread (64 polars = 1,344 alphas)
    jobs_64 = [
        (0, xt.PolarConfig(re=make_polar_params(j)[0], mach=make_polar_params(j)[1],
                           ncrit=make_polar_params(j)[2], itmax=100), alphas_05)
        for j in range(64)
    ]
    t0 = time.perf_counter()
    res_1t, _ = xt.solve_batch([af2412], jobs_64, backend="cpu", num_threads=1)
    dt_1t = time.perf_counter() - t0
    tot_1t = 64 * n_alphas_per_polar
    conv_1t = sum(int(np.sum(p["converged"])) for p in res_1t)
    r_1t = tot_1t / dt_1t
    print(f"\n  Turbo CPU 1T    (64 polars):      {dt_1t:6.2f} s | {r_1t:8.1f} alpha/s | conv={conv_1t}/{tot_1t}")

    # 6. xfoil-turbo CPU 48-thread (4,096 polars = 86,016 alphas)
    jobs_4k = [
        (0, xt.PolarConfig(re=make_polar_params(j)[0], mach=make_polar_params(j)[1],
                           ncrit=make_polar_params(j)[2], itmax=100), alphas_05)
        for j in range(4096)
    ]
    t0 = time.perf_counter()
    res_48t, _ = xt.solve_batch([af2412], jobs_4k, backend="cpu", num_threads=48)
    dt_48t = time.perf_counter() - t0
    tot_48t = 4096 * n_alphas_per_polar
    conv_48t = sum(int(np.sum(p["converged"])) for p in res_48t)
    r_48t = tot_48t / dt_48t
    print(f"  Turbo CPU 48T   (4,096 polars):   {dt_48t:6.2f} s | {r_48t:8.1f} alpha/s | conv={conv_48t}/{tot_48t}")

    # 7 & 8. xfoil-turbo GPU-only & Hybrid (16,384 polars = 344,064 alphas)
    jobs_16k = [
        (0, xt.PolarConfig(re=make_polar_params(j)[0], mach=make_polar_params(j)[1],
                           ncrit=make_polar_params(j)[2], itmax=100), alphas_05)
        for j in range(16384)
    ]
    tot_16k = 16384 * n_alphas_per_polar

    t0 = time.perf_counter()
    res_gpu, st_gpu = xt.solve_batch([af2412], jobs_16k, backend="gpu", max_wave_slots=4096)
    dt_gpu = time.perf_counter() - t0
    conv_gpu = sum(int(np.sum(p["converged"])) for p in res_gpu)
    r_gpu = tot_16k / dt_gpu
    print(
        f"  Turbo GPU-only  (16,384 polars):  {dt_gpu:6.2f} s | {r_gpu:8.1f} alpha/s | conv={conv_gpu}/{tot_16k} "
        f"(prep={st_gpu.cpu_prep_ms:.0f}ms gpu={st_gpu.gpu_exec_ms:.0f}ms)"
    )

    t0 = time.perf_counter()
    res_hyb, st_hyb = xt.solve_batch([af2412], jobs_16k, backend="hybrid",
                                     num_threads=46, cpu_fraction=0.305, max_wave_slots=4096)
    dt_hyb = time.perf_counter() - t0
    conv_hyb = sum(int(np.sum(p["converged"])) for p in res_hyb)
    r_hyb = tot_16k / dt_hyb
    print(
        f"  Turbo Hybrid    (16,384 polars):  {dt_hyb:6.2f} s | {r_hyb:8.1f} alpha/s | conv={conv_hyb}/{tot_16k} "
        f"(prep={st_hyb.cpu_prep_ms:.0f}ms gpu={st_hyb.gpu_exec_ms:.0f}ms cpu={st_hyb.cpu_exec_ms:.0f}ms)"
    )

    # 9. Heterogeneous 64-airfoil batch (64 distinct NACA airfoils x 32 polars x 11 alphas @ 1 deg = 22,528 alphas)
    alphas_10 = np.linspace(0.0, 10.0, 11, dtype=np.float32)
    afs_64 = []
    for a in range(64):
        m = a % 5
        p = 2 + ((a // 5) % 4)
        t = 10 + ((a // 20) % 7) * 2
        afs_64.append(xt.Airfoil.naca(m * 1000 + p * 100 + t))
    jobs_het = []
    for j in range(2048):
        re = 4.0e5 + (4.6e6 * (j % 32)) / 31.0
        ma = 0.25 * ((j // 32) % 8) / 7.0
        nc = 7.0 + 4.0 * ((j // 256) % 2)
        jobs_het.append((j % 64, xt.PolarConfig(re=re, mach=ma, ncrit=nc, itmax=100), alphas_10))
    tot_het = 2048 * len(alphas_10)

    t0 = time.perf_counter()
    res_het_cpu, _ = xt.solve_batch(afs_64, jobs_het, backend="cpu", num_threads=48)
    dt_het_cpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_het_gpu, st_het_gpu = xt.solve_batch(afs_64, jobs_het, backend="gpu", max_wave_slots=4096)
    dt_het_gpu = time.perf_counter() - t0
    t0 = time.perf_counter()
    res_het_hyb, st_het_hyb = xt.solve_batch(afs_64, jobs_het, backend="hybrid",
                                             num_threads=46, cpu_fraction=0.30, max_wave_slots=4096)
    dt_het_hyb = time.perf_counter() - t0

    r_het_cpu = tot_het / dt_het_cpu
    r_het_gpu = tot_het / dt_het_gpu
    r_het_hyb = tot_het / dt_het_hyb
    conv_het_hyb = sum(int(np.sum(p["converged"])) for p in res_het_hyb)
    print(f"\nHeterogeneous 64-airfoil batch (2,048 polars = {tot_het} alphas @ 1 deg):")
    print(f"  CPU 48T: {dt_het_cpu:5.2f} s | {r_het_cpu:7.1f} alpha/s")
    print(f"  GPU:     {dt_het_gpu:5.2f} s | {r_het_gpu:7.1f} alpha/s (prep={st_het_gpu.cpu_prep_ms:.0f}ms gpu={st_het_gpu.gpu_exec_ms:.0f}ms)")
    print(f"  Hybrid:  {dt_het_hyb:5.2f} s | {r_het_hyb:7.1f} alpha/s | conv={conv_het_hyb}/{tot_het} (prep={st_het_hyb.cpu_prep_ms:.0f}ms gpu={st_het_hyb.gpu_exec_ms:.0f}ms cpu={st_het_hyb.cpu_exec_ms:.0f}ms)")

    # Print summary speedup table
    print("\n=== SUMMARY SPEEDUP TABLE (NACA 2412 0..10 deg @ 0.5 deg) ===")
    rows = [
        ("Official MIT xfoil.exe (per-polar)", r_mit_pp),
        ("Official MIT xfoil.exe (single-session)", r_mit_ss),
        ("gfortran 16.2 -O3 (per-polar)", r_gf_pp),
        ("gfortran 16.2 -O3 (single-session)", r_gf_ss),
        ("xfoil-turbo CPU 1T (AVX-512)", r_1t),
        ("xfoil-turbo CPU 48T (Xeon Gold 6248R)", r_48t),
        ("xfoil-turbo GPU-only (RTX A4000)", r_gpu),
        ("xfoil-turbo Hybrid (RTX A4000 + 46T Xeon)", r_hyb),
    ]
    print(f"{'Engine':<42} | {'alpha/s':>9} | {'vs MIT-PP':>9} | {'vs MIT-SS':>9} | {'vs GF-PP':>9} | {'vs GF-SS':>9}")
    print("-" * 102)
    for name, rate in rows:
        print(
            f"{name:<42} | {rate:9.1f} | {rate/r_mit_pp:8.1f}x | {rate/r_mit_ss:8.1f}x | "
            f"{rate/r_gf_pp:8.1f}x | {rate/r_gf_ss:8.1f}x"
        )

    out_json = ROOT / "build" / "bench_results.json"
    summary = {
        "gpu": xt.cuda_device_name(),
        "rates": {
            "mit_per_polar": r_mit_pp,
            "mit_single_session": r_mit_ss,
            "gfortran_per_polar": r_gf_pp,
            "gfortran_single_session": r_gf_ss,
            "turbo_cpu_1t": r_1t,
            "turbo_cpu_48t": r_48t,
            "turbo_gpu_16k": r_gpu,
            "turbo_hybrid_16k": r_hyb,
            "het64_cpu_48t": r_het_cpu,
            "het64_gpu": r_het_gpu,
            "het64_hybrid": r_het_hyb,
        },
        "timings_s": {
            "mit_per_polar": dt_mit_pp,
            "mit_single_session": dt_mit_ss,
            "gfortran_per_polar": dt_gf_pp,
            "gfortran_single_session": dt_gf_ss,
            "turbo_cpu_1t": dt_1t,
            "turbo_cpu_48t": dt_48t,
            "turbo_gpu_16k": dt_gpu,
            "turbo_hybrid_16k": dt_hyb,
            "het64_cpu_48t": dt_het_cpu,
            "het64_gpu": dt_het_gpu,
            "het64_hybrid": dt_het_hyb,
        },
        "convergence": {
            "mit_sample": [mit_conv, n_sample_alphas],
            "gfortran_sample": [gf_conv, n_sample_alphas],
            "turbo_cpu_1t": [conv_1t, tot_1t],
            "turbo_cpu_48t": [conv_48t, tot_48t],
            "turbo_gpu_16k": [conv_gpu, tot_16k],
            "turbo_hybrid_16k": [conv_hyb, tot_16k],
            "het64_hybrid": [conv_het_hyb, tot_het],
        },
        "accuracy_20polar": {
            "cpu_vs_mit": {"matched": nm_c, "max_dcl": dcl_c, "max_dcd": dcd_c, "max_dcm": dcm_c},
            "gpu_vs_mit": {"matched": nm_g, "max_dcl": dcl_g, "max_dcd": dcd_g, "max_dcm": dcm_g},
        },
        "gpu_16k_stats_ms": vars(st_gpu),
        "hybrid_16k_stats_ms": vars(st_hyb),
        "het64_gpu_stats_ms": vars(st_het_gpu),
        "het64_hybrid_stats_ms": vars(st_het_hyb),
    }
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full JSON results to {out_json}")


if __name__ == "__main__":
    main()
