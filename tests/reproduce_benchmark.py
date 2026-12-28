#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Yuntu Aviation Technology (Shanghai) Co., Ltd. (see LICENSES/MITNC-1.0.txt)
"""
One-command reproducible accuracy and throughput benchmark for xfoil-turbo.

Runs:
  1. 8-case / 89-point MIT XFOIL 6.99 gold reference verification (libxfoil_turbo)
  2. CPU 1-thread throughput (64 polars x 21 alphas = 1,344 alphas)
  3. Multi-core CPU throughput (scaled by hardware threads)
  4. Optional CUDA GPU-only and Hybrid CPU+GPU throughput (when sm_70+ GPU is available)
  5. Optional apples-to-apples comparison against local MIT xfoil / gfortran binaries
     when provided via --mit-bin / --gf-bin (or XFOIL_MIT_BIN / XFOIL_GF_BIN).

Outputs structured JSON to --output (default: build/reproduce_benchmark.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

import xfoil_turbo as xt  # noqa: E402


CANONICAL_GOLD_GRID = {
    "naca0012_re1e6_m0": ("alpha", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, -1.0, -2.0, -3.0, -4.0]),
    "naca2412_re3e5_m0": ("alpha", [0.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, -1.0, -2.0, -3.0, -4.0]),
    "naca4415_re5e5_m035": ("alpha", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, -1.0, -2.0, -3.0, -4.0]),
    "naca23012_re3e6_m050": ("alpha", [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, -1.0, -2.0]),
    "naca0012_xtr01_ncrit5": ("alpha", [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]),
    "naca2412_type2_m02": ("alpha", [2.0, 4.0, 6.0, 8.0, 10.0]),
    "naca2412_cseq_re1e6": ("CL", [0.2, 0.4, 0.6, 0.8, 1.0, 1.2]),
    "naca0012_flap10_re1e6": ("alpha", [0.0, 4.0, 6.0, 8.0, -2.0]),
}
GOLD_FIELDS = ("alpha", "CL", "CD", "CDp", "CM", "Top_Xtr", "Bot_Xtr")


def _finite_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def verify_gold_89(gold_path: Path, *, allow_subset: bool = False) -> dict:
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    ref_errors = []
    if not isinstance(gold, dict) or not gold:
        ref_errors.append("gold reference is empty or invalid")
        gold = {}
    elif not allow_subset:
        if set(gold.keys()) != set(CANONICAL_GOLD_GRID.keys()):
            missing = sorted(set(CANONICAL_GOLD_GRID.keys()) - set(gold.keys()))
            extra = sorted(set(gold.keys()) - set(CANONICAL_GOLD_GRID.keys()))
            if missing:
                ref_errors.append(f"missing canonical cases: {missing}")
            if extra:
                ref_errors.append(f"unexpected extra cases: {extra}")
        for cname, (axis, exp_coords) in CANONICAL_GOLD_GRID.items():
            pts = gold.get(cname, {}).get("points") if isinstance(gold.get(cname), dict) else None
            if not isinstance(pts, list) or len(pts) != len(exp_coords):
                ref_errors.append(f"canonical case '{cname}' missing or wrong length (expected {len(exp_coords)})")
                continue
            if all(isinstance(gp, dict) and _finite_num(gp.get(axis)) for gp in pts):
                got_coords = [round(float(gp[axis]), 4) for gp in pts]
                want_coords = [round(float(v), 4) for v in exp_coords]
                if got_coords != want_coords:
                    ref_errors.append(f"canonical case '{cname}' {axis} grid mismatch (duplicate/altered points)")

    summary = {}
    total_expected = 0
    total_matched = 0
    nonfinite_pts = 0
    max_dalpha_all = 0.0
    max_dcl_all = 0.0
    max_dcd_all = 0.0
    max_dcdp_all = 0.0
    max_dcm_all = 0.0
    max_dxtr_all = 0.0

    case_specs = {
        "naca0012_re1e6_m0": (12, xt.PolarConfig(re=1e6, mach=0.0, itmax=100), None, False),
        "naca2412_re3e5_m0": (2412, xt.PolarConfig(re=3e5, mach=0.0, itmax=100), None, False),
        "naca4415_re5e5_m035": (4415, xt.PolarConfig(re=5e5, mach=0.35, itmax=100), None, False),
        "naca23012_re3e6_m050": (23012, xt.PolarConfig(re=3e6, mach=0.50, itmax=100), None, False),
        "naca0012_xtr01_ncrit5": (
            12,
            xt.PolarConfig(re=5e5, mach=0.10, ncrit=5.0, xtr_top=0.1, xtr_bot=0.1, itmax=100),
            None,
            False,
        ),
        "naca2412_type2_m02": (2412, xt.PolarConfig(re=5e5, mach=0.20, retyp=2, matyp=2, itmax=100), None, False),
        "naca2412_cseq_re1e6": (2412, xt.PolarConfig(re=1e6, mach=0.0, itmax=100), None, True),
        "naca0012_flap10_re1e6": (12, xt.PolarConfig(re=1e6, mach=0.0, itmax=100), (0.75, 0.0, 10.0), False),
    }

    for name, gcase in gold.items():
        if name not in case_specs:
            continue
        code, cfg, flap, is_cseq = case_specs[name]
        gpts = gcase.get("points", []) if isinstance(gcase, dict) else []
        total_expected += len(gpts)
        for idx, gp in enumerate(gpts):
            if not isinstance(gp, dict) or not all(_finite_num(gp.get(k)) for k in GOLD_FIELDS):
                ref_errors.append(f"case '{name}' point {idx} has missing/non-finite gold fields")
        if ref_errors and not gpts:
            continue

        af = xt.Airfoil.naca(code)
        if flap is not None:
            af.flap(*flap)
        if is_cseq:
            cls = [float(gp["CL"]) for gp in gpts if _finite_num(gp.get("CL"))]
            res = xt.solve_polar(af, cls=cls, config=cfg) if cls else np.empty(0, dtype=xt.POLAR_DTYPE)
        else:
            pos = [float(gp["alpha"]) for gp in gpts if _finite_num(gp.get("alpha")) and float(gp["alpha"]) >= 0.0]
            neg = [float(gp["alpha"]) for gp in gpts if _finite_num(gp.get("alpha")) and float(gp["alpha"]) < 0.0]
            parts = []
            if pos:
                parts.append(xt.solve_polar(af, alphas=pos, config=cfg))
            if neg:
                parts.append(xt.solve_polar(af, alphas=neg, config=cfg))
            res = np.concatenate(parts) if len(parts) > 1 else (parts[0] if parts else np.empty(0, dtype=xt.POLAR_DTYPE))

        m_a = m_cl = m_cd = m_cdp = m_cm = m_xtr = 0.0
        matched = 0
        for gp in gpts:
            if not isinstance(gp, dict) or not all(_finite_num(gp.get(k)) for k in GOLD_FIELDS):
                nonfinite_pts += 1
                continue
            if res.size == 0:
                continue
            if is_cseq:
                diffs = np.where(np.isfinite(res["cl"]), np.abs(res["cl"] - gp["CL"]), np.inf)
                idx = int(np.argmin(diffs))
                ok = math.isfinite(float(diffs[idx])) and float(diffs[idx]) < 0.01
            else:
                diffs = np.where(np.isfinite(res["alpha_deg"]), np.abs(res["alpha_deg"] - gp["alpha"]), np.inf)
                idx = int(np.argmin(diffs))
                ok = math.isfinite(float(diffs[idx])) and float(diffs[idx]) < 0.05
            if ok and int(res["converged"][idx]) == 1:
                vals = (
                    float(res["alpha_deg"][idx]),
                    float(res["cl"][idx]),
                    float(res["cd"][idx]),
                    float(res["cdp"][idx]),
                    float(res["cm"][idx]),
                    float(res["top_xtr"][idx]),
                    float(res["bot_xtr"][idx]),
                )
                if not all(math.isfinite(v) for v in vals):
                    nonfinite_pts += 1
                    continue
                da = abs(vals[0] - gp["alpha"])
                dcl = abs(vals[1] - gp["CL"])
                dcd = abs(vals[2] - gp["CD"])
                dcdp = abs(vals[3] - gp["CDp"])
                dcm = abs(vals[4] - gp["CM"])
                dxtr = max(abs(vals[5] - gp["Top_Xtr"]), abs(vals[6] - gp["Bot_Xtr"]))
                m_a = max(m_a, da)
                if is_cseq and da > 0.05:
                    continue
                matched += 1
                m_cl = max(m_cl, dcl)
                m_cd = max(m_cd, dcd)
                m_cdp = max(m_cdp, dcdp)
                m_cm = max(m_cm, dcm)
                m_xtr = max(m_xtr, dxtr)
        total_matched += matched
        max_dalpha_all = max(max_dalpha_all, m_a)
        max_dcl_all = max(max_dcl_all, m_cl)
        max_dcd_all = max(max_dcd_all, m_cd)
        max_dcdp_all = max(max_dcdp_all, m_cdp)
        max_dcm_all = max(max_dcm_all, m_cm)
        max_dxtr_all = max(max_dxtr_all, m_xtr)
        summary[name] = {
            "matched": matched,
            "expected": len(gpts),
            "max_dalpha": m_a,
            "max_dcl": m_cl,
            "max_dcd": m_cd,
            "max_dcdp": m_cdp,
            "max_dcm": m_cm,
            "max_dxtr": m_xtr,
        }

    ref_ok = len(ref_errors) == 0
    passed = (
        ref_ok
        and total_expected > 0
        and nonfinite_pts == 0
        and total_matched == total_expected
        and all(math.isfinite(v) for v in (max_dalpha_all, max_dcl_all, max_dcd_all, max_dcdp_all, max_dcm_all))
        and max_dalpha_all <= 0.05
        and max_dcl_all <= 1e-3
        and max_dcd_all <= 1e-4
        and max_dcdp_all <= 1.5e-4
        and max_dcm_all <= 5e-4
    )
    return {
        "passed": passed,
        "ref_ok": ref_ok,
        "ref_errors": ref_errors,
        "matched": total_matched,
        "expected": total_expected,
        "nonfinite": nonfinite_pts,
        "max_dalpha": max_dalpha_all,
        "max_dcl": max_dcl_all,
        "max_dcd": max_dcd_all,
        "max_dcdp": max_dcdp_all,
        "max_dcm": max_dcm_all,
        "max_dxtr": max_dxtr_all,
        "cases": summary,
    }


def make_primary_grid(n_polars: int):
    """Deterministic NACA 2412 (Re, Ma, Ncrit) grid matching BENCHMARK_REPORT.md Section 4.1."""
    res = np.geomspace(3.0e5, 6.0e6, 64)
    machs = np.linspace(0.0, 0.30, 8)
    ncrits = [6.0, 8.0, 10.0, 12.0]
    alphas = np.linspace(0.0, 10.0, 21, dtype=np.float32)
    base_configs = [
        xt.PolarConfig(re=float(r), mach=float(m), ncrit=float(n), itmax=100)
        for r in res
        for m in machs
        for n in ncrits
    ]
    jobs = [(0, base_configs[i % len(base_configs)], alphas) for i in range(n_polars)]
    return jobs, alphas


def bench_backend(af: xt.Airfoil, n_polars: int, backend: str, threads: int = 0) -> dict:
    jobs, alphas = make_primary_grid(n_polars)
    n_pts = n_polars * len(alphas)
    # Warm up once (ensures CUBIN JIT / OpenMP pool is warm)
    _ = xt.solve_batch([af], jobs[: min(8, n_polars)], backend=backend, num_threads=threads)
    t0 = time.perf_counter()
    polars, stats = xt.solve_batch([af], jobs, backend=backend, num_threads=threads)
    wall_s = time.perf_counter() - t0
    conv = int(sum(int(np.sum(p["converged"])) for p in polars))
    return {
        "polars": n_polars,
        "points": n_pts,
        "converged": conv,
        "conv_pct": 100.0 * conv / max(1, n_pts),
        "wall_s": wall_s,
        "alpha_per_s": n_pts / max(1e-9, wall_s),
        "stats": stats.__dict__ if stats is not None else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproducible accuracy and throughput benchmark for xfoil-turbo.")
    ap.add_argument("--cpu-1t-polars", type=int, default=64)
    ap.add_argument("--cpu-mt-polars", type=int, default=1024)
    ap.add_argument("--gpu-polars", type=int, default=4096)
    ap.add_argument("--quick", action="store_true", help="Run fast CI/Colab sizing (16 / 128 / 512 polars).")
    ap.add_argument("--output", type=Path, default=ROOT / "build" / "reproduce_benchmark.json")
    args = ap.parse_args()

    if args.quick:
        args.cpu_1t_polars = 16
        args.cpu_mt_polars = 128
        args.gpu_polars = 512

    info = xt.system_info()
    print(f"xfoil-turbo {info['version']} | CPU ISA={info['cpu_isa']} ({info['cpu_threads']} threads) | "
          f"CUDA ready={info['cuda_ready']} ({info['cuda_device']})")

    gold = verify_gold_89(ROOT / "tests" / "gold" / "gold_reference.json")
    print(f"[Gold 89-pt] {gold['matched']}/{gold['expected']} matched (passed={gold['passed']}, nonfinite={gold['nonfinite']}) | "
          f"max|dA|={gold['max_dalpha']:.5f} max|dCL|={gold['max_dcl']:.6f} max|dCD|={gold['max_dcd']:.6f} "
          f"({gold['max_dcd']*1e4:.2f} counts) max|dCDp|={gold['max_dcdp']:.6f} max|dCM|={gold['max_dcm']:.6f}")

    af = xt.Airfoil.naca(2412)
    results = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "info": info,
        "gold_89": gold,
        "benchmarks": {},
    }

    b1 = bench_backend(af, args.cpu_1t_polars, backend="cpu", threads=1)
    results["benchmarks"]["cpu_1t"] = b1
    print(f"[CPU 1T]     {b1['points']:7d} pts in {b1['wall_s']:6.2f}s -> {b1['alpha_per_s']:9.1f} alpha/s ({b1['conv_pct']:.2f}% conv)")

    bmt = bench_backend(af, args.cpu_mt_polars, backend="cpu", threads=0)
    results["benchmarks"]["cpu_mt"] = bmt
    print(f"[CPU {info['cpu_threads']}T]    {bmt['points']:7d} pts in {bmt['wall_s']:6.2f}s -> {bmt['alpha_per_s']:9.1f} alpha/s ({bmt['conv_pct']:.2f}% conv)")

    if info["cuda_ready"]:
        bgpu = bench_backend(af, args.gpu_polars, backend="gpu")
        results["benchmarks"]["gpu"] = bgpu
        print(f"[GPU Only]   {bgpu['points']:7d} pts in {bgpu['wall_s']:6.2f}s -> {bgpu['alpha_per_s']:9.1f} alpha/s ({bgpu['conv_pct']:.2f}% conv)")

        bhyb = bench_backend(af, args.gpu_polars, backend="hybrid")
        results["benchmarks"]["hybrid"] = bhyb
        print(f"[Hybrid]     {bhyb['points']:7d} pts in {bhyb['wall_s']:6.2f}s -> {bhyb['alpha_per_s']:9.1f} alpha/s ({bhyb['conv_pct']:.2f}% conv)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved JSON report to {args.output}")

    if not gold["passed"]:
        print(f"ERROR: Gold reference accuracy gate failed! ref_errors={gold['ref_errors'][:5]}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
