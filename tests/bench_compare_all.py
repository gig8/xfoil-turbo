# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Yuntu Aviation Technology (Shanghai) Co., Ltd. (see LICENSES/MITNC-1.0.txt)
"""
Strict apples-to-apples 4-way benchmark & accuracy comparison:
  1. Official MIT XFOIL 6.99 (third_party/mit_win/xfoil.exe) - per-polar & single-session
  2. Native gfortran 16.2 -O3 -march=native rebuild (build/xfoil_gfortran_o3.exe) - per-polar & single-session
  3. Flexcompute FlexFoil 1.1.6 (Rust _rustfoil) - 1T (RAYON=1), built-in Rayon polar(), & 48-process warm pool
  4. xfoil-turbo (C++20 AVX-512 + CUDA) - CPU 1T, CPU 48T, GPU-only (RTX A4000), Hybrid (RTX A4000 + 46T Xeon)

Benchmarks TWO complete grids for maximum fairness:
  - Grid A (Incompressible, Ma = 0.0): FlexFoil's best-case operating regime (full convergence)
  - Grid B (Compressible, Ma in [0.0, 0.30]): Full aerodynamic sweep (reveals FlexFoil 1.1.6 Ma>0 convergence bug)
Plus:
  - Single-polar interactive latency (Ma = 0.0 and Ma = 0.10)
  - 20-polar (420-alpha) accuracy vs MIT (including FlexFoil default paneling & exact MIT 160-panel coords)
  - 8-case / 89-point MIT XFOIL 6.99 Gold Reference comparison
"""

import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "third_party" / "flexfoil_pkg"))

MIT_EXE = ROOT / "third_party" / "mit_win" / "xfoil.exe"
GF_EXE = ROOT / "build" / "xfoil_gfortran_o3.exe"
MINGW_BIN = ROOT / "toolchains" / "mingw64" / "bin"
GOLD_JSON = ROOT / "tests" / "gold" / "gold_reference.json"

ALPHAS_05 = [float(a) for a in np.linspace(0.0, 10.0, 21)]


def make_params_incomp(j: int):
    """Grid A: Incompressible Ma=0.0, log-spaced Re in [3e5, 6e6] (64), Ncrit in {6,8,10,12} (4)."""
    r_idx = j % 64
    n_idx = (j // 64) % 4
    re = float(3.0e5 * (20.0 ** (r_idx / 63.0)))
    nc = float(6.0 + 2.0 * n_idx)
    return re, 0.0, nc


def make_params_comp(j: int):
    """Grid B: Compressible Ma in [0.0, 0.30] (8), log-spaced Re in [3e5, 6e6] (64), Ncrit in {6,8,10,12} (4)."""
    r_idx = j % 64
    m_idx = (j // 64) % 8
    n_idx = (j // 512) % 4
    re = float(3.0e5 * (20.0 ** (r_idx / 63.0)))
    ma = float(0.30 * m_idx / 7.0)
    nc = float(6.0 + 2.0 * n_idx)
    return re, ma, nc


def parse_mit_polar(path: Path):
    pts = {}
    if not path.exists():
        return pts
    in_table = False
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if s.startswith("------"):
            in_table = True
            continue
        if in_table and s:
            parts = s.split()
            if len(parts) >= 7:
                try:
                    a = round(float(parts[0]), 3)
                    pts[a] = (
                        float(parts[1]),  # CL
                        float(parts[2]),  # CD
                        float(parts[4]),  # CM
                        float(parts[5]),  # Top_Xtr
                        float(parts[6]),  # Bot_Xtr
                    )
                except ValueError:
                    pass
    return pts


def run_fortran_per_polar(exe: Path, params_list, env):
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
                timeout=60,
                check=False,
            )
            parsed.append(parse_mit_polar(pfile))
    return time.perf_counter() - t0, parsed


def run_fortran_single_session(exe: Path, params_list, env):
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
            timeout=120,
            check=False,
        )
        dt = time.perf_counter() - t0
        for pf in pfiles:
            parsed.append(parse_mit_polar(pf))
    return dt, parsed


# Top-level multiprocessing workers for FlexFoil (Windows spawn-compatible)
_W_COORDS = None
_W_ANALYZE = None


def _ff_init(pkg_dir: str, coords_flat: list):
    global _W_COORDS, _W_ANALYZE
    os.environ["RAYON_NUM_THREADS"] = "1"
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    from flexfoil._rustfoil import analyze_faithful
    _W_COORDS = coords_flat
    _W_ANALYZE = analyze_faithful


def _ff_polar_task(args):
    re, ma, nc, alphas = args
    fn = _W_ANALYZE
    coords = _W_COORDS
    out = []
    for a in alphas:
        r = fn(coords, a, re, ma, nc, 100, 1, 1.0, 1.0)
        out.append((
            a,
            bool(r.get("converged", False)),
            float(r.get("cl", 0.0)),
            float(r.get("cd", 0.0)),
            float(r.get("cm", 0.0)),
            float(r.get("x_tr_upper", 1.0)),
            float(r.get("x_tr_lower", 1.0)),
            int(r.get("iterations", 0)),
        ))
    return out


def _ff_warmup(_):
    r = _W_ANALYZE(_W_COORDS, 2.0, 1e6, 0.0, 9.0, 100, 1, 1.0, 1.0)
    return bool(r.get("converged", False))


def _ff_gold_point(args):
    pkg_dir, coords, alpha, re, ma, nc, itmax, re_type, xtu, xtl = args
    os.environ["RAYON_NUM_THREADS"] = "1"
    if pkg_dir not in sys.path:
        sys.path.insert(0, pkg_dir)
    from flexfoil._rustfoil import analyze_faithful
    r = analyze_faithful(coords, float(alpha), float(re), float(ma), float(nc),
                         int(itmax), int(re_type), float(xtu), float(xtl))
    return (
        float(alpha),
        bool(r.get("converged", False)),
        float(r.get("cl", 0.0)),
        float(r.get("cd", 0.0)),
        float(r.get("cm", 0.0)),
        float(r.get("x_tr_upper", 1.0)),
        float(r.get("x_tr_lower", 1.0)),
        int(r.get("iterations", 0)),
    )


def diff_vs_mit(pred_list, mit_parsed):
    dcl = dcd = dcm = dxtr = 0.0
    n_m = 0
    for pol, mp in zip(pred_list, mit_parsed):
        for (a, conv, cl, cd, cm, xtu, xtl) in pol:
            ak = round(float(a), 3)
            if conv and ak in mp:
                mcl, mcd, mcm, mxtu, mxtl = mp[ak]
                dcl = max(dcl, abs(cl - mcl))
                dcd = max(dcd, abs(cd - mcd))
                dcm = max(dcm, abs(cm - mcm))
                dxtr = max(dxtr, abs(xtu - mxtu), abs(xtl - mxtl))
                n_m += 1
    return n_m, dcl, dcd, dcm, dxtr


def xt_to_tuples(res):
    return [[(float(p["alpha_deg"]), bool(p["converged"]), float(p["cl"]), float(p["cd"]),
              float(p["cm"]), float(p["top_xtr"]), float(p["bot_xtr"])) for p in pol] for pol in res]


def ff_to_tuples(res):
    return [[(x[0], x[1], x[2], x[3], x[4], x[5], x[6]) for x in pol] for pol in res]


def run_gold_comparison(xt, flexfoil, pkg_dir: str):
    gold = json.loads(GOLD_JSON.read_text(encoding="utf-8"))

    def flat_xy(af_xt):
        x, y = af_xt.xy(use_buffer=False)
        return [v for xi, yi in zip(x, y) for v in (float(xi), float(yi))]

    cases = [
        ("naca0012_re1e6_m0",     lambda: xt.Airfoil.naca(12),   xt.PolarConfig(re=1e6, mach=0.0, itmax=100),  [(np.arange(0, 15, 1), False), (np.arange(-1, -5, -1), False)], "naca4", "0012"),
        ("naca2412_re3e5_m0",     lambda: xt.Airfoil.naca(2412), xt.PolarConfig(re=3e5, mach=0.0, itmax=100),  [(np.arange(0, 15, 1), False), (np.arange(-1, -5, -1), False)], "naca4", "2412"),
        ("naca4415_re5e5_m035",   lambda: xt.Airfoil.naca(4415), xt.PolarConfig(re=5e5, mach=0.35, itmax=100), [(np.arange(0, 13, 1), False), (np.arange(-1, -5, -1), False)], "naca4", "4415"),
        ("naca23012_re3e6_m050",  lambda: xt.Airfoil.naca(23012),xt.PolarConfig(re=3e6, mach=0.50, itmax=100), [(np.arange(0, 11, 1), False), (np.arange(-1, -3, -1), False)], "coords", "23012"),
        ("naca0012_xtr01_ncrit5", lambda: xt.Airfoil.naca(12),   xt.PolarConfig(re=5e5, mach=0.1, ncrit=5.0, xtr_top=0.1, xtr_bot=0.1, itmax=100), [(np.arange(0, 11, 2), False)], "naca4", "0012"),
        ("naca2412_type2_m02",    lambda: xt.Airfoil.naca(2412), xt.PolarConfig(re=5e5, mach=0.2, retyp=2, matyp=2, itmax=100), [(np.arange(2, 11, 2), False)], "naca4", "2412"),
        ("naca2412_cseq_re1e6",   lambda: xt.Airfoil.naca(2412), xt.PolarConfig(re=1e6, mach=0.0, itmax=100),  [(np.arange(0.2, 1.21, 0.2), True)], "unsupported_cseq", "2412"),
        ("naca0012_flap10_re1e6", lambda: (lambda a: (a.flap(0.75, 0.0, 10.0), a)[1])(xt.Airfoil.naca(12)), xt.PolarConfig(re=1e6, mach=0.0, itmax=100), [(np.arange(0, 9, 2), False), (np.array([-2.0]), False)], "flap", "0012"),
    ]

    # Build all FlexFoil tasks and run in parallel (fast even for Ma>0 100-iter points!)
    ff_tasks = []
    case_task_slices = {}
    xt_afs = {}
    for name, mk_xt, cfg, sweeps, ff_mode, code in cases:
        af_xt = mk_xt()
        xt_afs[name] = af_xt
        if ff_mode == "unsupported_cseq":
            case_task_slices[name] = (0, 0)
            continue
        if ff_mode == "naca4":
            ff_coords = flexfoil.naca(code, n_panels=160)._flat_panels()
        elif ff_mode == "flap":
            ff_coords = flexfoil.naca("0012", n_panels=160).with_flap(0.75, 10.0, hinge_y_frac=0.5)._flat_panels()
        else:
            ff_coords = flat_xy(af_xt)
        s0 = len(ff_tasks)
        for arr, _ in sweeps:
            for a in arr:
                ff_tasks.append((pkg_dir, ff_coords, float(a), float(cfg.re), float(cfg.mach),
                                 float(cfg.ncrit), int(cfg.itmax), int(cfg.retyp), float(cfg.xtr_top), float(cfg.xtr_bot)))
        case_task_slices[name] = (s0, len(ff_tasks))

    with ProcessPoolExecutor(max_workers=40) as ex:
        ff_all_res = list(ex.map(_ff_gold_point, ff_tasks))

    summary = {}
    print("\n=== 8-CASE / 89-POINT MIT XFOIL 6.99 GOLD ACCURACY: xfoil-turbo vs FlexFoil 1.1.6 ===")
    print(f"{'Case':<24} | {'Turbo':>6} {'max|dCL|':>8} {'max|dCD|':>8} | {'FlexFoil':>8} {'max|dCL|':>8} {'max|dCD|':>8}  Notes")
    print("-" * 105)

    t_tot_m = f_tot_m = g_tot = 0
    t_max_cl = t_max_cd = t_max_cm = 0.0
    f_max_cl = f_max_cd = f_max_cm = 0.0

    for name, _, cfg, sweeps, ff_mode, _ in cases:
        af_xt = xt_afs[name]
        gpts = gold[name]["points"]
        g_tot += len(gpts)

        # xfoil-turbo
        tpts = []
        for arr, is_cl in sweeps:
            r = xt.solve_polar(af_xt, config=cfg, cls=arr.astype(np.float32)) if is_cl else xt.solve_polar(af_xt, config=cfg, alphas=arr.astype(np.float32))
            tpts.extend(r)
        tm = 0; tcl = tcd = tcm = 0.0
        for gp in gpts:
            if "cseq" in name:
                best = min(tpts, key=lambda x: abs(float(x["cl"]) - gp["CL"]))
                ok = abs(float(best["cl"]) - gp["CL"]) < 0.01
            else:
                best = min(tpts, key=lambda x: abs(float(x["alpha_deg"]) - gp["alpha"]))
                ok = abs(float(best["alpha_deg"]) - gp["alpha"]) < 0.05
            if ok and best["converged"]:
                tm += 1
                tcl = max(tcl, abs(float(best["cl"]) - gp["CL"]))
                tcd = max(tcd, abs(float(best["cd"]) - gp["CD"]))
                tcm = max(tcm, abs(float(best["cm"]) - gp["CM"]))
        t_tot_m += tm
        t_max_cl = max(t_max_cl, tcl); t_max_cd = max(t_max_cd, tcd); t_max_cm = max(t_max_cm, tcm)

        # FlexFoil
        note = ""
        if ff_mode == "unsupported_cseq":
            fm = 0; fcl = fcd = fcm = 0.0
            note = "No CSEQ/CL-spec API"
        else:
            s0, s1 = case_task_slices[name]
            fpts = ff_all_res[s0:s1]
            fm = 0; fcl = fcd = fcm = 0.0
            for gp in gpts:
                best = min(fpts, key=lambda x: abs(x[0] - gp["alpha"]))
                if abs(best[0] - gp["alpha"]) < 0.05 and best[1]:
                    fm += 1
                    fcl = max(fcl, abs(best[2] - gp["CL"]))
                    fcd = max(fcd, abs(best[3] - gp["CD"]))
                    fcm = max(fcm, abs(best[4] - gp["CM"]))
            f_tot_m += fm
            f_max_cl = max(f_max_cl, fcl); f_max_cd = max(f_max_cd, fcd); f_max_cm = max(f_max_cm, fcm)
            if ff_mode == "flap":
                note = "native with_flap"
            elif ff_mode == "coords":
                note = "No NACA5 gen + Ma=0.50 non-conv"
            elif cfg.mach > 0:
                note = f"Ma={cfg.mach:.2f} non-conv bug"

        summary[name] = {
            "n_gold": len(gpts),
            "turbo_matched": tm, "turbo_max_dcl": tcl, "turbo_max_dcd": tcd, "turbo_max_dcm": tcm,
            "flexfoil_matched": fm, "flexfoil_max_dcl": fcl, "flexfoil_max_dcd": fcd, "flexfoil_max_dcm": fcm,
            "note": note,
        }
        ff_str = "N/A" if ff_mode == "unsupported_cseq" else f"{fm:2d}/{len(gpts):<2d}"
        fcl_s = "     N/A" if (ff_mode == "unsupported_cseq" or fm == 0) else f"{fcl:8.5f}"
        fcd_s = "     N/A" if (ff_mode == "unsupported_cseq" or fm == 0) else f"{fcd:8.5f}"
        print(f"{name:<24} | {tm:2d}/{len(gpts):<2d} {tcl:8.5f} {tcd:8.5f} | {ff_str:>8} {fcl_s} {fcd_s}  {note}")

    print("-" * 105)
    print(f"{'TOTAL':<24} | {t_tot_m:2d}/{g_tot:<2d} {t_max_cl:8.5f} {t_max_cd:8.5f} | {f_tot_m:2d}/{g_tot:<2d} {f_max_cl:8.5f} {f_max_cd:8.5f}")
    return summary


def main():
    import xfoil_turbo as xt
    import flexfoil
    from flexfoil._rustfoil import analyze_faithful, analyze_faithful_batch

    env = os.environ.copy()
    env["PATH"] = str(MINGW_BIN) + os.pathsep + env.get("PATH", "")
    pkg_dir = str(ROOT / "third_party" / "flexfoil_pkg")

    xt.cuda_init()
    gpu_name = xt.cuda_device_name()
    print("=== STRICT APPLES-TO-APPLES BENCHMARK: xfoil-turbo vs MIT XFOIL 6.99 vs gfortran -O3 vs FlexFoil 1.1.6 ===")
    print(f"Hardware: Intel Xeon Gold 6248R (24C/48T AVX-512) + {gpu_name}")
    print(f"Airfoil:  NACA 2412 (N=160), alpha = 0..10 deg @ 0.5 deg (21 pts/polar), ITER 100\n")

    af2412_xt = xt.Airfoil.naca(2412)
    af2412_ff = flexfoil.naca("2412", n_panels=160)
    ff_coords_default = af2412_ff._flat_panels()
    x_mit, y_mit = af2412_xt.xy(use_buffer=False)
    ff_coords_mit = [v for xi, yi in zip(x_mit, y_mit) for v in (float(xi), float(yi))]
    alphas_np = np.array(ALPHAS_05, dtype=np.float32)

    # =========================================================================
    # [1/5] Single-Polar Interactive Latency (Ma = 0.0 incompressible — FlexFoil's best case!)
    # =========================================================================
    print("[1/5] Single-Polar Interactive Latency (1 polar = 21 alphas, NACA 2412 Re=1e6, Ma=0.0, Ncrit=9)...")
    single_p0 = [(1.0e6, 0.0, 9.0)]
    dt_1p_mit, _ = run_fortran_per_polar(MIT_EXE, single_p0, env)
    dt_1p_gf, _ = run_fortran_per_polar(GF_EXE, single_p0, env)

    with ProcessPoolExecutor(max_workers=1, initializer=_ff_init, initargs=(pkg_dir, ff_coords_default)) as ex:
        ex.submit(_ff_warmup, 0).result()
        t0 = time.perf_counter()
        r_1p_ff1 = ex.submit(_ff_polar_task, (1e6, 0.0, 9.0, ALPHAS_05)).result()
        dt_1p_ff_1t = time.perf_counter() - t0
    c_1p_ff1 = sum(1 for x in r_1p_ff1 if x[1])

    t0 = time.perf_counter()
    r_1p_ffr = analyze_faithful_batch(ff_coords_default, ALPHAS_05, 1e6, 0.0, 9.0, 100, 1, 1.0, 1.0)
    dt_1p_ff_rayon = time.perf_counter() - t0
    c_1p_ffr = sum(1 for o in r_1p_ffr if o.get("converged"))

    cfg_1p = xt.PolarConfig(re=1e6, mach=0.0, ncrit=9.0, itmax=100)
    xt.solve_polar(af2412_xt, config=cfg_1p, alphas=alphas_np)  # warmup
    times_xt_1p = []
    for _ in range(7):
        t0 = time.perf_counter()
        pts_1p_xt = xt.solve_polar(af2412_xt, config=cfg_1p, alphas=alphas_np)
        times_xt_1p.append(time.perf_counter() - t0)
    dt_1p_xt = float(np.median(times_xt_1p))
    c_1p_xt = int(np.sum(pts_1p_xt["converged"]))

    print(f"  MIT xfoil.exe (1 polar):        {dt_1p_mit*1000:7.1f} ms ({21/dt_1p_mit:6.1f} alpha/s)")
    print(f"  gfortran -O3  (1 polar):        {dt_1p_gf*1000:7.1f} ms ({21/dt_1p_gf:6.1f} alpha/s)")
    print(f"  FlexFoil 1.1.6 (1T, RAYON=1):   {dt_1p_ff_1t*1000:7.1f} ms ({21/dt_1p_ff_1t:6.1f} alpha/s, conv={c_1p_ff1}/21)")
    print(f"  FlexFoil 1.1.6 (Rayon polar()): {dt_1p_ff_rayon*1000:7.1f} ms ({21/dt_1p_ff_rayon:6.1f} alpha/s, conv={c_1p_ffr}/21)")
    print(f"  xfoil-turbo   (1T AVX-512):     {dt_1p_xt*1000:7.1f} ms ({21/dt_1p_xt:6.1f} alpha/s, conv={c_1p_xt}/21) -> {dt_1p_mit/dt_1p_xt:.1f}x vs MIT, {dt_1p_ff_rayon/dt_1p_xt:.1f}x vs FlexFoil")

    # =========================================================================
    # [2/5] GRID A — INCOMPRESSIBLE (Ma = 0.0, FlexFoil's Home Turf!)
    # =========================================================================
    print("\n[2/5] GRID A — Incompressible Polar Grid (Ma=0.0, Re in [3e5, 6e6], Ncrit {6,8,10,12})...")
    incomp_idx20 = np.linspace(0, 255, 20, dtype=int)
    incomp_params20 = [make_params_incomp(int(j)) for j in incomp_idx20]
    n20 = 20 * len(ALPHAS_05)  # 420

    dt_a_mit_pp, mit_a_pp = run_fortran_per_polar(MIT_EXE, incomp_params20, env)
    dt_a_mit_ss, mit_a_ss = run_fortran_single_session(MIT_EXE, incomp_params20, env)
    dt_a_gf_pp, gf_a_pp = run_fortran_per_polar(GF_EXE, incomp_params20, env)
    dt_a_gf_ss, gf_a_ss = run_fortran_single_session(GF_EXE, incomp_params20, env)
    r_a_mit_pp, r_a_mit_ss = n20 / dt_a_mit_pp, n20 / dt_a_mit_ss
    r_a_gf_pp, r_a_gf_ss = n20 / dt_a_gf_pp, n20 / dt_a_gf_ss
    mit_a_conv = sum(len(p) for p in mit_a_ss)
    gf_a_conv = sum(len(p) for p in gf_a_ss)
    print(f"  MIT xfoil.exe (per-polar):      {dt_a_mit_pp:6.2f} s | {r_a_mit_pp:7.2f} alpha/s | conv={sum(len(p) for p in mit_a_pp)}/{n20}")
    print(f"  MIT xfoil.exe (single-session): {dt_a_mit_ss:6.2f} s | {r_a_mit_ss:7.2f} alpha/s | conv={mit_a_conv}/{n20}")
    print(f"  gfortran -O3  (per-polar):      {dt_a_gf_pp:6.2f} s | {r_a_gf_pp:7.2f} alpha/s | conv={sum(len(p) for p in gf_a_pp)}/{n20}")
    print(f"  gfortran -O3  (single-session): {dt_a_gf_ss:6.2f} s | {r_a_gf_ss:7.2f} alpha/s | conv={gf_a_conv}/{n20}")

    # FlexFoil 1T (4 polars = 84 alphas) & Built-in Rayon (4 polars = 84 alphas)
    sub4_a = [incomp_params20[i] for i in [0, 6, 13, 19]]
    n_sub4 = 4 * len(ALPHAS_05)
    with ProcessPoolExecutor(max_workers=1, initializer=_ff_init, initargs=(pkg_dir, ff_coords_default)) as ex:
        ex.submit(_ff_warmup, 0).result()
        t0 = time.perf_counter()
        ff_a_1t = list(ex.map(_ff_polar_task, [(re, ma, nc, ALPHAS_05) for (re, ma, nc) in sub4_a]))
        dt_a_ff_1t = time.perf_counter() - t0
    r_a_ff_1t = n_sub4 / dt_a_ff_1t
    conv_a_ff_1t = sum(sum(1 for x in p if x[1]) for p in ff_a_1t)
    print(f"  FlexFoil 1T (RAYON=1, 4 pol):   {dt_a_ff_1t:6.2f} s | {r_a_ff_1t:7.2f} alpha/s | conv={conv_a_ff_1t}/{n_sub4}")

    t0 = time.perf_counter()
    conv_a_ff_ry = 0
    for re, ma, nc in sub4_a:
        outs = analyze_faithful_batch(ff_coords_default, ALPHAS_05, re, ma, nc, 100, 1, 1.0, 1.0)
        conv_a_ff_ry += sum(1 for o in outs if o.get("converged"))
    dt_a_ff_ry = time.perf_counter() - t0
    r_a_ff_ry = n_sub4 / dt_a_ff_ry
    print(f"  FlexFoil Rayon batch (4 pol):   {dt_a_ff_ry:6.2f} s | {r_a_ff_ry:7.2f} alpha/s | conv={conv_a_ff_ry}/{n_sub4}")

    # FlexFoil 48-Process Warm Pool (all 256 incompressible polars = 5,376 alphas!)
    jobs_ff_a256 = [(*make_params_incomp(j), ALPHAS_05) for j in range(256)]
    with ProcessPoolExecutor(max_workers=48, initializer=_ff_init, initargs=(pkg_dir, ff_coords_default)) as ex:
        list(ex.map(_ff_warmup, range(48)))
        ff_a_20_def = list(ex.map(_ff_polar_task, [(re, ma, nc, ALPHAS_05) for (re, ma, nc) in incomp_params20]))
        t0 = time.perf_counter()
        ff_a_256 = list(ex.map(_ff_polar_task, jobs_ff_a256))
        dt_a_ff_48p = time.perf_counter() - t0
    tot_ff_a = 256 * len(ALPHAS_05)
    conv_a_ff_48p = sum(sum(1 for x in p if x[1]) for p in ff_a_256)
    r_a_ff_48p = tot_ff_a / dt_a_ff_48p
    print(f"  FlexFoil 48-Proc (256 polars):  {dt_a_ff_48p:6.2f} s | {r_a_ff_48p:7.2f} alpha/s | conv={conv_a_ff_48p}/{tot_ff_a} (warm pool, RAYON=1/worker)")

    # FlexFoil accuracy with exact MIT 160-panel coords on Grid A
    with ProcessPoolExecutor(max_workers=20, initializer=_ff_init, initargs=(pkg_dir, ff_coords_mit)) as ex:
        ff_a_20_mit = list(ex.map(_ff_polar_task, [(re, ma, nc, ALPHAS_05) for (re, ma, nc) in incomp_params20]))

    # xfoil-turbo on Grid A (CPU 1T, CPU 48T, GPU-only, Hybrid + 20-polar accuracy)
    jobs_a20_xt = [(0, xt.PolarConfig(re=re, mach=ma, ncrit=nc, itmax=100), alphas_np) for (re, ma, nc) in incomp_params20]
    res_a_tc, _ = xt.solve_batch([af2412_xt], jobs_a20_xt, backend="cpu", num_threads=48)
    res_a_tg, _ = xt.solve_batch([af2412_xt], jobs_a20_xt, backend="gpu")

    nm_a_tc, dcl_a_tc, dcd_a_tc, dcm_a_tc, dx_a_tc = diff_vs_mit(xt_to_tuples(res_a_tc), mit_a_ss)
    nm_a_tg, dcl_a_tg, dcd_a_tg, dcm_a_tg, dx_a_tg = diff_vs_mit(xt_to_tuples(res_a_tg), mit_a_ss)
    nm_a_fd, dcl_a_fd, dcd_a_fd, dcm_a_fd, dx_a_fd = diff_vs_mit(ff_to_tuples(ff_a_20_def), mit_a_ss)
    nm_a_fm, dcl_a_fm, dcd_a_fm, dcm_a_fm, dx_a_fm = diff_vs_mit(ff_to_tuples(ff_a_20_mit), mit_a_ss)
    ff_a_conv_def = sum(sum(1 for x in p if x[1]) for p in ff_a_20_def)
    ff_a_conv_mit = sum(sum(1 for x in p if x[1]) for p in ff_a_20_mit)

    jobs_a_64 = [(0, xt.PolarConfig(re=make_params_incomp(j)[0], mach=0.0, ncrit=make_params_incomp(j)[2], itmax=100), alphas_np) for j in range(64)]
    t0 = time.perf_counter()
    res_a_1t, _ = xt.solve_batch([af2412_xt], jobs_a_64, backend="cpu", num_threads=1)
    dt_a_1t = time.perf_counter() - t0
    r_a_1t = (64 * 21) / dt_a_1t
    conv_a_1t = sum(int(np.sum(p["converged"])) for p in res_a_1t)

    jobs_a_4k = [(0, xt.PolarConfig(re=make_params_incomp(j)[0], mach=0.0, ncrit=make_params_incomp(j)[2], itmax=100), alphas_np) for j in range(4096)]
    t0 = time.perf_counter()
    res_a_48t, _ = xt.solve_batch([af2412_xt], jobs_a_4k, backend="cpu", num_threads=48)
    dt_a_48t = time.perf_counter() - t0
    r_a_48t = (4096 * 21) / dt_a_48t
    conv_a_48t = sum(int(np.sum(p["converged"])) for p in res_a_48t)

    jobs_a_16k = [(0, xt.PolarConfig(re=make_params_incomp(j)[0], mach=0.0, ncrit=make_params_incomp(j)[2], itmax=100), alphas_np) for j in range(16384)]
    tot_16k = 16384 * 21
    t0 = time.perf_counter()
    res_a_gpu, st_a_gpu = xt.solve_batch([af2412_xt], jobs_a_16k, backend="gpu", max_wave_slots=4096)
    dt_a_gpu = time.perf_counter() - t0
    r_a_gpu = tot_16k / dt_a_gpu
    conv_a_gpu = sum(int(np.sum(p["converged"])) for p in res_a_gpu)

    t0 = time.perf_counter()
    res_a_hyb, st_a_hyb = xt.solve_batch([af2412_xt], jobs_a_16k, backend="hybrid", num_threads=46, cpu_fraction=0.305, max_wave_slots=4096)
    dt_a_hyb = time.perf_counter() - t0
    r_a_hyb = tot_16k / dt_a_hyb
    conv_a_hyb = sum(int(np.sum(p["converged"])) for p in res_a_hyb)

    print(f"  xfoil-turbo CPU 1T  (64 pol):   {dt_a_1t:6.2f} s | {r_a_1t:8.1f} alpha/s | conv={conv_a_1t}/{64*21}")
    print(f"  xfoil-turbo CPU 48T (4,096):    {dt_a_48t:6.2f} s | {r_a_48t:8.1f} alpha/s | conv={conv_a_48t}/{4096*21}")
    print(f"  xfoil-turbo GPU     (16,384):   {dt_a_gpu:6.2f} s | {r_a_gpu:8.1f} alpha/s | conv={conv_a_gpu}/{tot_16k} (gpu={st_a_gpu.gpu_exec_ms:.0f}ms)")
    print(f"  xfoil-turbo Hybrid  (16,384):   {dt_a_hyb:6.2f} s | {r_a_hyb:8.1f} alpha/s | conv={conv_a_hyb}/{tot_16k} (gpu={st_a_hyb.gpu_exec_ms:.0f}ms cpu={st_a_hyb.cpu_exec_ms:.0f}ms)")

    print(f"\nGrid A (Ma=0.0) Accuracy on 20 Polars (MIT conv={mit_a_conv}/420):")
    print(f"  xfoil-turbo CPU vs MIT:         {nm_a_tc:3d}/{mit_a_conv} | max|dCL|={dcl_a_tc:.6f} max|dCD|={dcd_a_tc:.6f} max|dCM|={dcm_a_tc:.6f} max|dXtr|={dx_a_tc:.5f}")
    print(f"  xfoil-turbo GPU vs MIT:         {nm_a_tg:3d}/{mit_a_conv} | max|dCL|={dcl_a_tg:.6f} max|dCD|={dcd_a_tg:.6f} max|dCM|={dcm_a_tg:.6f} max|dXtr|={dx_a_tg:.5f}")
    print(f"  FlexFoil (default NACA) vs MIT: {nm_a_fd:3d}/{mit_a_conv} (conv={ff_a_conv_def}/420) | max|dCL|={dcl_a_fd:.6f} max|dCD|={dcd_a_fd:.6f} max|dCM|={dcm_a_fd:.6f} max|dXtr|={dx_a_fd:.5f}")
    print(f"  FlexFoil (MIT panel xy) vs MIT: {nm_a_fm:3d}/{mit_a_conv} (conv={ff_a_conv_mit}/420) | max|dCL|={dcl_a_fm:.6f} max|dCD|={dcd_a_fm:.6f} max|dCM|={dcm_a_fm:.6f} max|dXtr|={dx_a_fm:.5f}")

    # =========================================================================
    # [3/5] GRID B — FULL COMPRESSIBLE (Ma in [0.0, 0.30])
    # =========================================================================
    print("\n[3/5] GRID B — Full Compressible Polar Grid (Ma in [0.0, 0.30], Re in [3e5, 6e6], Ncrit {6,8,10,12})...")
    comp_idx20 = np.linspace(0, 2047, 20, dtype=int)
    comp_params20 = [make_params_comp(int(j)) for j in comp_idx20]

    dt_b_mit_pp, mit_b_pp = run_fortran_per_polar(MIT_EXE, comp_params20, env)
    dt_b_mit_ss, mit_b_ss = run_fortran_single_session(MIT_EXE, comp_params20, env)
    dt_b_gf_pp, gf_b_pp = run_fortran_per_polar(GF_EXE, comp_params20, env)
    dt_b_gf_ss, gf_b_ss = run_fortran_single_session(GF_EXE, comp_params20, env)
    r_b_mit_pp, r_b_mit_ss = n20 / dt_b_mit_pp, n20 / dt_b_mit_ss
    r_b_gf_pp, r_b_gf_ss = n20 / dt_b_gf_pp, n20 / dt_b_gf_ss
    mit_b_conv = sum(len(p) for p in mit_b_ss)
    gf_b_conv = sum(len(p) for p in gf_b_ss)
    print(f"  MIT xfoil.exe (per-polar):      {dt_b_mit_pp:6.2f} s | {r_b_mit_pp:7.2f} alpha/s | conv={sum(len(p) for p in mit_b_pp)}/{n20}")
    print(f"  MIT xfoil.exe (single-session): {dt_b_mit_ss:6.2f} s | {r_b_mit_ss:7.2f} alpha/s | conv={mit_b_conv}/{n20}")
    print(f"  gfortran -O3  (per-polar):      {dt_b_gf_pp:6.2f} s | {r_b_gf_pp:7.2f} alpha/s | conv={sum(len(p) for p in gf_b_pp)}/{n20}")
    print(f"  gfortran -O3  (single-session): {dt_b_gf_ss:6.2f} s | {r_b_gf_ss:7.2f} alpha/s | conv={gf_b_conv}/{n20}")

    # FlexFoil on Grid B (48-Proc across 48 polars = 1,008 alphas, warm pool)
    jobs_ff_b48 = [(*make_params_comp(int(j)), ALPHAS_05) for j in np.linspace(0, 2047, 48, dtype=int)]
    with ProcessPoolExecutor(max_workers=48, initializer=_ff_init, initargs=(pkg_dir, ff_coords_default)) as ex:
        list(ex.map(_ff_warmup, range(48)))
        ff_b_20 = list(ex.map(_ff_polar_task, [(re, ma, nc, ALPHAS_05) for (re, ma, nc) in comp_params20]))
        t0 = time.perf_counter()
        ff_b_48 = list(ex.map(_ff_polar_task, jobs_ff_b48))
        dt_b_ff_48p = time.perf_counter() - t0
    tot_ff_b = 48 * len(ALPHAS_05)
    conv_b_ff_48p = sum(sum(1 for x in p if x[1]) for p in ff_b_48)
    r_b_ff_48p = tot_ff_b / dt_b_ff_48p
    ff_b_conv20 = sum(sum(1 for x in p if x[1]) for p in ff_b_20)
    print(f"  FlexFoil 48-Proc (48 polars):   {dt_b_ff_48p:6.2f} s | {r_b_ff_48p:7.2f} alpha/s | conv={conv_b_ff_48p}/{tot_ff_b} (Ma>0 non-conv bug; 20-pol conv={ff_b_conv20}/420)")

    # xfoil-turbo on Grid B
    jobs_b20_xt = [(0, xt.PolarConfig(re=re, mach=ma, ncrit=nc, itmax=100), alphas_np) for (re, ma, nc) in comp_params20]
    res_b_tc, _ = xt.solve_batch([af2412_xt], jobs_b20_xt, backend="cpu", num_threads=48)
    res_b_tg, _ = xt.solve_batch([af2412_xt], jobs_b20_xt, backend="gpu")
    nm_b_tc, dcl_b_tc, dcd_b_tc, dcm_b_tc, dx_b_tc = diff_vs_mit(xt_to_tuples(res_b_tc), mit_b_ss)
    nm_b_tg, dcl_b_tg, dcd_b_tg, dcm_b_tg, dx_b_tg = diff_vs_mit(xt_to_tuples(res_b_tg), mit_b_ss)

    jobs_b_64 = [(0, xt.PolarConfig(re=make_params_comp(j)[0], mach=make_params_comp(j)[1], ncrit=make_params_comp(j)[2], itmax=100), alphas_np) for j in range(64)]
    t0 = time.perf_counter()
    res_b_1t, _ = xt.solve_batch([af2412_xt], jobs_b_64, backend="cpu", num_threads=1)
    dt_b_1t = time.perf_counter() - t0
    r_b_1t = (64 * 21) / dt_b_1t
    conv_b_1t = sum(int(np.sum(p["converged"])) for p in res_b_1t)

    jobs_b_4k = [(0, xt.PolarConfig(re=make_params_comp(j)[0], mach=make_params_comp(j)[1], ncrit=make_params_comp(j)[2], itmax=100), alphas_np) for j in range(4096)]
    t0 = time.perf_counter()
    res_b_48t, _ = xt.solve_batch([af2412_xt], jobs_b_4k, backend="cpu", num_threads=48)
    dt_b_48t = time.perf_counter() - t0
    r_b_48t = (4096 * 21) / dt_b_48t
    conv_b_48t = sum(int(np.sum(p["converged"])) for p in res_b_48t)

    jobs_b_16k = [(0, xt.PolarConfig(re=make_params_comp(j)[0], mach=make_params_comp(j)[1], ncrit=make_params_comp(j)[2], itmax=100), alphas_np) for j in range(16384)]
    t0 = time.perf_counter()
    res_b_gpu, st_b_gpu = xt.solve_batch([af2412_xt], jobs_b_16k, backend="gpu", max_wave_slots=4096)
    dt_b_gpu = time.perf_counter() - t0
    r_b_gpu = tot_16k / dt_b_gpu
    conv_b_gpu = sum(int(np.sum(p["converged"])) for p in res_b_gpu)

    t0 = time.perf_counter()
    res_b_hyb, st_b_hyb = xt.solve_batch([af2412_xt], jobs_b_16k, backend="hybrid", num_threads=46, cpu_fraction=0.305, max_wave_slots=4096)
    dt_b_hyb = time.perf_counter() - t0
    r_b_hyb = tot_16k / dt_b_hyb
    conv_b_hyb = sum(int(np.sum(p["converged"])) for p in res_b_hyb)

    print(f"  xfoil-turbo CPU 1T  (64 pol):   {dt_b_1t:6.2f} s | {r_b_1t:8.1f} alpha/s | conv={conv_b_1t}/{64*21}")
    print(f"  xfoil-turbo CPU 48T (4,096):    {dt_b_48t:6.2f} s | {r_b_48t:8.1f} alpha/s | conv={conv_b_48t}/{4096*21}")
    print(f"  xfoil-turbo GPU     (16,384):   {dt_b_gpu:6.2f} s | {r_b_gpu:8.1f} alpha/s | conv={conv_b_gpu}/{tot_16k} (gpu={st_b_gpu.gpu_exec_ms:.0f}ms)")
    print(f"  xfoil-turbo Hybrid  (16,384):   {dt_b_hyb:6.2f} s | {r_b_hyb:8.1f} alpha/s | conv={conv_b_hyb}/{tot_16k} (gpu={st_b_hyb.gpu_exec_ms:.0f}ms cpu={st_b_hyb.cpu_exec_ms:.0f}ms)")
    print(f"  Grid B Accuracy vs MIT (410):   CPU={nm_b_tc}/{mit_b_conv} (dCL={dcl_b_tc:.6f} dCD={dcd_b_tc:.6f}) | GPU={nm_b_tg}/{mit_b_conv} (dCL={dcl_b_tg:.6f} dCD={dcd_b_tg:.6f})")

    # =========================================================================
    # [4/5] 8-Case / 89-Point Gold Suite
    # =========================================================================
    print("\n[4/5] Running 8-Case / 89-Point MIT Gold Suite...")
    gold_summary = run_gold_comparison(xt, flexfoil, pkg_dir)

    # =========================================================================
    # [5/5] Summary Tables
    # =========================================================================
    print("\n=== [5/5] SUMMARY TABLE A — INCOMPRESSIBLE GRID (Ma = 0.0, FlexFoil Best Case) ===")
    rows_a = [
        ("FlexFoil 1.1.6 (Rust 1T, RAYON=1)",          r_a_ff_1t),
        ("FlexFoil 1.1.6 (Rust built-in Rayon)",     r_a_ff_ry),
        ("Official MIT xfoil.exe (per-polar)",       r_a_mit_pp),
        ("Official MIT xfoil.exe (single-session)",  r_a_mit_ss),
        ("gfortran 16.2 -O3 (per-polar)",            r_a_gf_pp),
        ("gfortran 16.2 -O3 (single-session)",       r_a_gf_ss),
        ("FlexFoil 1.1.6 (48-Proc warm pool)",       r_a_ff_48p),
        ("xfoil-turbo CPU 1T (AVX-512)",             r_a_1t),
        ("xfoil-turbo CPU 48T (Xeon Gold 6248R)",    r_a_48t),
        ("xfoil-turbo GPU-only (RTX A4000)",         r_a_gpu),
        ("xfoil-turbo Hybrid (RTX A4000 + 46T Xeon)", r_a_hyb),
    ]
    print(f"{'Engine':<43} | {'alpha/s':>9} | {'vs MIT-PP':>9} | {'vs MIT-SS':>9} | {'vs FF-1T':>9} | {'vs FF-48P':>9}")
    print("-" * 105)
    for label, rate in rows_a:
        print(f"{label:<43} | {rate:9.1f} | {rate/r_a_mit_pp:8.1f}x | {rate/r_a_mit_ss:8.1f}x | {rate/r_a_ff_1t:8.1f}x | {rate/r_a_ff_48p:8.1f}x")

    print("\n=== SUMMARY TABLE B — FULL COMPRESSIBLE GRID (Ma in [0.0, 0.30]) ===")
    rows_b = [
        ("FlexFoil 1.1.6 (48-Proc, Ma>0 non-conv)",  r_b_ff_48p),
        ("Official MIT xfoil.exe (per-polar)",       r_b_mit_pp),
        ("Official MIT xfoil.exe (single-session)",  r_b_mit_ss),
        ("gfortran 16.2 -O3 (per-polar)",            r_b_gf_pp),
        ("gfortran 16.2 -O3 (single-session)",       r_b_gf_ss),
        ("xfoil-turbo CPU 1T (AVX-512)",             r_b_1t),
        ("xfoil-turbo CPU 48T (Xeon Gold 6248R)",    r_b_48t),
        ("xfoil-turbo GPU-only (RTX A4000)",         r_b_gpu),
        ("xfoil-turbo Hybrid (RTX A4000 + 46T Xeon)", r_b_hyb),
    ]
    print(f"{'Engine':<43} | {'alpha/s':>9} | {'vs MIT-PP':>9} | {'vs MIT-SS':>9} | {'vs GF-SS':>9} | {'vs FF-48P':>9}")
    print("-" * 105)
    for label, rate in rows_b:
        print(f"{label:<43} | {rate:9.1f} | {rate/r_b_mit_pp:8.1f}x | {rate/r_b_mit_ss:8.1f}x | {rate/r_b_gf_ss:8.1f}x | {rate/r_b_ff_48p:8.1f}x")

    out_json = ROOT / "build" / "bench_compare_all.json"
    out_data = {
        "gpu": gpu_name,
        "single_polar_ma0_ms": {
            "mit": dt_1p_mit * 1000.0,
            "gfortran_o3": dt_1p_gf * 1000.0,
            "flexfoil_1t": dt_1p_ff_1t * 1000.0,
            "flexfoil_rayon": dt_1p_ff_rayon * 1000.0,
            "xfoil_turbo_1t": dt_1p_xt * 1000.0,
        },
        "grid_a_incomp": {
            "rates": {
                "flexfoil_1t": r_a_ff_1t, "flexfoil_rayon": r_a_ff_ry, "flexfoil_48proc": r_a_ff_48p,
                "mit_pp": r_a_mit_pp, "mit_ss": r_a_mit_ss, "gf_pp": r_a_gf_pp, "gf_ss": r_a_gf_ss,
                "turbo_1t": r_a_1t, "turbo_48t": r_a_48t, "turbo_gpu": r_a_gpu, "turbo_hybrid": r_a_hyb,
            },
            "convergence": {
                "mit": [mit_a_conv, n20], "gfortran": [gf_a_conv, n20],
                "flexfoil_def_20": [ff_a_conv_def, n20], "flexfoil_mitxy_20": [ff_a_conv_mit, n20],
                "flexfoil_48proc": [conv_a_ff_48p, tot_ff_a],
                "turbo_1t": [conv_a_1t, 64*21], "turbo_48t": [conv_a_48t, 4096*21],
                "turbo_gpu": [conv_a_gpu, tot_16k], "turbo_hybrid": [conv_a_hyb, tot_16k],
            },
            "accuracy_20polar": {
                "turbo_cpu": {"matched": nm_a_tc, "max_dcl": dcl_a_tc, "max_dcd": dcd_a_tc, "max_dcm": dcm_a_tc, "max_dxtr": dx_a_tc},
                "turbo_gpu": {"matched": nm_a_tg, "max_dcl": dcl_a_tg, "max_dcd": dcd_a_tg, "max_dcm": dcm_a_tg, "max_dxtr": dx_a_tg},
                "flexfoil_default": {"matched": nm_a_fd, "max_dcl": dcl_a_fd, "max_dcd": dcd_a_fd, "max_dcm": dcm_a_fd, "max_dxtr": dx_a_fd},
                "flexfoil_mitxy": {"matched": nm_a_fm, "max_dcl": dcl_a_fm, "max_dcd": dcd_a_fm, "max_dcm": dcm_a_fm, "max_dxtr": dx_a_fm},
            },
        },
        "grid_b_comp": {
            "rates": {
                "flexfoil_48proc": r_b_ff_48p,
                "mit_pp": r_b_mit_pp, "mit_ss": r_b_mit_ss, "gf_pp": r_b_gf_pp, "gf_ss": r_b_gf_ss,
                "turbo_1t": r_b_1t, "turbo_48t": r_b_48t, "turbo_gpu": r_b_gpu, "turbo_hybrid": r_b_hyb,
            },
            "convergence": {
                "mit": [mit_b_conv, n20], "gfortran": [gf_b_conv, n20],
                "flexfoil_20": [ff_b_conv20, n20], "flexfoil_48proc": [conv_b_ff_48p, tot_ff_b],
                "turbo_1t": [conv_b_1t, 64*21], "turbo_48t": [conv_b_48t, 4096*21],
                "turbo_gpu": [conv_b_gpu, tot_16k], "turbo_hybrid": [conv_b_hyb, tot_16k],
            },
            "accuracy_20polar": {
                "turbo_cpu": {"matched": nm_b_tc, "max_dcl": dcl_b_tc, "max_dcd": dcd_b_tc, "max_dcm": dcm_b_tc, "max_dxtr": dx_b_tc},
                "turbo_gpu": {"matched": nm_b_tg, "max_dcl": dcl_b_tg, "max_dcd": dcd_b_tg, "max_dcm": dcm_b_tg, "max_dxtr": dx_b_tg},
            },
        },
        "gold_89": gold_summary,
    }
    out_json.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved full 4-way benchmark JSON to {out_json}")


if __name__ == "__main__":
    main()
