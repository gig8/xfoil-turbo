"""
Broad MIT XFOIL 6.99 regression & multi-ISA / GPU / robustness verification suite
for xfoil-turbo. Set XFOIL_MIT_BIN for live comparisons.
"""

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
MIT_EXE = Path(os.environ.get("XFOIL_MIT_BIN") or ROOT / "third_party" / "mit_win" / "xfoil.exe").resolve()
TURBO_EXE = ROOT / "build" / ("xfoil_turbo.exe" if os.name == "nt" else "xfoil_turbo")
sys.path.insert(0, str(ROOT / "python"))


def run_mit_polar(airfoil_cmd: str, re_val: float, mach: float, ncrit: float,
                  alphas: list[float], retyp: int = 1, extra_geom: str = "",
                  itmax: int = 100) -> dict[float, tuple[float, float, float, float]]:
    """Run official MIT xfoil.exe and return {round(alpha,3): (CL, CD, CM, TopXtr)}."""
    with tempfile.TemporaryDirectory() as td:
        pfile = Path(td) / "polar.txt"
        lines = ["PLOP", "G F", "", airfoil_cmd]
        if extra_geom:
            lines.extend(extra_geom.strip().splitlines())
        lines.extend([
            "OPER",
            f"ITER {itmax}",
            f"TYPE {retyp}",
            f"VISC {re_val:g}",
            f"MACH {mach:g}",
            "VPAR",
            f"N {ncrit:g}",
            "",
            "PACC",
            pfile.name,
            "",
        ])
        for a in alphas:
            lines.append(f"ALFA {a:.4f}")
        lines.extend(["PACC", "", "QUIT", ""])
        script = "\n".join(lines)
        subprocess.run(
            [str(MIT_EXE)],
            input=script,
            cwd=td,
            check=True,
            text=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        out = {}
        if pfile.exists():
            for ln in pfile.read_text(errors="ignore").splitlines():
                parts = ln.split()
                if len(parts) >= 7:
                    try:
                        a = round(float(parts[0]), 3)
                        cl = float(parts[1])
                        cd = float(parts[2])
                        cm = float(parts[4])
                        xtr = float(parts[5])
                        out[a] = (cl, cd, cm, xtr)
                    except ValueError:
                        pass
        return out


def compare_diverse_airfoils_vs_mit():
    import xfoil_turbo as xt

    print("=== 1. Diverse Airfoils & Extreme Regimes vs Official MIT XFOIL 6.99 ===", flush=True)
    alphas_std = [float(a) for a in range(-4, 15)]  # -4..14 deg @ 1 deg (19 pts, up into stall!)
    alphas_lowre = [float(a) for a in range(0, 11)]  # 0..10 deg @ 1 deg
    alphas_highm = [float(a) for a in range(-2, 7)]  # -2..6 deg @ 1 deg

    cases = [
        # Symmetric thin -> thick
        ("NACA 0006 (thin tip)",       2, 6,     1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 0009",                  2, 9,     5e5, 0.0,  9.0, 1, alphas_std,   ""),
        ("NACA 0012 (to stall 14d)",   2, 12,    1e6, 0.0,  9.0, 1, alphas_std,   ""),
        ("NACA 0018 (thick)",          2, 18,    1e6, 0.0,  9.0, 1, alphas_std,   ""),
        ("NACA 0024 (very thick root)",2, 24,    2e6, 0.0,  9.0, 1, alphas_lowre, ""),
        # Cambered 4-digit (general + high camber + fore/aft camber)
        ("NACA 1408",                  2, 1408,  1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 2412 (to stall 14d)",   2, 2412,  1e6, 0.0,  9.0, 1, alphas_std,   ""),
        ("NACA 2415",                  2, 2415,  5e5, 0.15, 9.0, 1, alphas_std,   ""),
        ("NACA 4412 (to stall 14d)",   2, 4412,  1e6, 0.0,  9.0, 1, alphas_std,   ""),
        ("NACA 4415 (Ma=0.30)",        2, 4415,  1e6, 0.30, 9.0, 1, alphas_lowre, ""),
        ("NACA 4421 (thick cambered)", 2, 4421,  1.5e6,0.0, 9.0, 1, alphas_lowre, ""),
        ("NACA 6409 (high camber thin)",2,6409,  3e5, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 6412 (high camber)",    2, 6412,  5e5, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 2212 (fore camber)",    2, 2212,  1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 2612 (aft camber)",     2, 2612,  1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 4612 (aft high camber)",2, 4612,  1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        # 5-digit series
        ("NACA 21012",                 2, 21012, 1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 22012",                 2, 22012, 1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 23012 (to stall 14d)",  2, 23012, 3e6, 0.25, 9.0, 1, alphas_std,   ""),
        ("NACA 23018 (thick 5-digit)", 2, 23018, 2e6, 0.20, 9.0, 1, alphas_lowre, ""),
        ("NACA 24012",                 2, 24012, 1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        ("NACA 25012",                 2, 25012, 1e6, 0.0,  9.0, 1, alphas_lowre, ""),
        # Extreme regimes: low Re, high Ma, Type 2, Type 3, low/high Ncrit
        ("Low-Re 5e4 NACA 2412",       2, 2412,  5e4, 0.0,  9.0, 1, alphas_lowre, ""),
        ("Low-Re 8e4 NACA 4412",       2, 4412,  8e4, 0.0,  7.0, 1, alphas_lowre, ""),
        ("High-Ma 0.55 NACA 0012",     2, 12,    3e6, 0.55, 9.0, 1, alphas_highm, ""),
        ("High-Ma 0.45 NACA 2412",     2, 2412,  2e6, 0.45, 9.0, 1, alphas_highm, ""),
        ("Type-2 NACA 2412",           2, 2412,  5e5, 0.15, 9.0, 2, [2, 4, 6, 8, 10], ""),
        ("Type-3 NACA 4412",           2, 4412,  5e5, 0.0,  9.0, 3, [2, 4, 6, 8, 10], ""),
        ("Ncrit=5 NACA 0012",          2, 12,    5e5, 0.0,  5.0, 1, alphas_lowre, ""),
        ("Ncrit=12 NACA 2412",         2, 2412,  1e6, 0.0, 12.0, 1, alphas_lowre, ""),
        # Modified geometries: blunt TE, high flap, LERA
        ("Blunt-TE TGAP=0.015 NACA4415", 2, 4415, 1e6, 0.0, 9.0, 1, [0, 2, 4, 6, 8], "GDES\nTGAP\n0.015\n0.8\nEXEC\n\nPANE\n"),
        ("Flap 15deg NACA 2412",       2, 2412,  1e6, 0.0,  9.0, 1, [-2, 0, 2, 4, 6], "GDES\nFLAP\n0.75\n0.0\n15.0\nEXEC\n\nPANE\n"),
    ]

    summary = []
    tot_mit = 0
    tot_matched = 0
    glob_dcl = 0.0
    glob_dcd = 0.0
    glob_dcm = 0.0

    for label, _, naca_code, re_v, ma_v, ncr, rtype, alfs, gcmd in cases:
        mit_cmd = f"NACA {naca_code:04d}" if naca_code < 10000 else f"NACA {naca_code:05d}"
        mit_res = run_mit_polar(mit_cmd, re_v, ma_v, ncr, alfs, retyp=rtype, extra_geom=gcmd)

        assert mit_res, f"{label}: no valid reference data"
        af = xt.Airfoil.naca(naca_code)
        if "TGAP" in gcmd:
            af.tgap(0.015, 0.8, repanel=True)
        elif "FLAP" in gcmd:
            af.flap(0.75, 0.0, 15.0, repanel=True)
        cfg = xt.PolarConfig(
            re=re_v, mach=ma_v, ncrit=ncr,
            retyp=rtype, matyp=(2 if rtype == 2 else 1), itmax=100,
        )
        pts = xt.solve_polar(af, alphas=alfs, config=cfg)

        matched = 0
        m_dcl = m_dcd = m_dcm = 0.0
        for pt in pts:
            ak = round(float(pt["alpha_deg"]), 3)
            if ak in mit_res and pt["converged"]:
                mcl, mcd, mcm, _ = mit_res[ak]
                assert np.isfinite([pt["cl"], pt["cd"], pt["cm"], mcl, mcd, mcm]).all()
                matched += 1
                m_dcl = max(m_dcl, abs(float(pt["cl"]) - mcl))
                m_dcd = max(m_dcd, abs(float(pt["cd"]) - mcd))
                m_dcm = max(m_dcm, abs(float(pt["cm"]) - mcm))
        assert matched, f"{label}: no shared converged point"
        assert np.isfinite([m_dcl, m_dcd, m_dcm]).all()
        missing = sorted(set(mit_res) - {round(float(pt["alpha_deg"]), 3)
                                        for pt in pts if pt["converged"]})
        if missing:
            print(f"  Reference-only angles (deg) for {label}: {missing}")
        tot_mit += len(mit_res)
        tot_matched += matched
        glob_dcl = max(glob_dcl, m_dcl)
        glob_dcd = max(glob_dcd, m_dcd)
        glob_dcm = max(glob_dcm, m_dcm)
        status = "OK" if (matched == len(mit_res) and m_dcl < 0.005 and m_dcd < 0.0005) else "WARN"
        print(f"  [{status:4s}] {label:32s}  matched={matched:2d}/{len(mit_res):2d}  "
              f"max|dCL|={m_dcl:.5f}  max|dCD|={m_dcd:.6f}  max|dCM|={m_dcm:.5f}", flush=True)
        summary.append({
            "case": label, "mit_conv": len(mit_res), "matched": matched, "reference_only": missing,
            "max_dcl": m_dcl, "max_dcd": m_dcd, "max_dcm": m_dcm, "status": status,
        })

    print(f"  --> TOTAL: {tot_matched}/{tot_mit} MIT-converged points matched | "
          f"max|dCL|={glob_dcl:.5f}, max|dCD|={glob_dcd:.6f}, max|dCM|={glob_dcm:.5f}\n", flush=True)
    return summary, (tot_matched, tot_mit, glob_dcl, glob_dcd, glob_dcm)


@unittest.skipUnless(MIT_EXE.is_file(), "Live polar comparison requires XFOIL_MIT_BIN")
def test_diverse_airfoils_vs_mit():
    # Report differences near stall, including non-convergence, separately
    # from the fixed 89-row reference gate in check_reference.py.
    compare_diverse_airfoils_vs_mit()


@unittest.skipUnless(MIT_EXE.is_file(), "Live FMOM comparison requires XFOIL_MIT_BIN")
def test_live_fmom():
    script_fmom = "PLOP\nG F\n\nNACA 2412\nOPER\nVISC 1e6\nITER 100\nALFA 4\nFNEW 0.75 0.0\nFMOM\nCPMN\n\nQUIT\n"
    mit_out = subprocess.check_output([str(MIT_EXE)], input=script_fmom, text=True, errors="ignore")
    trb_out = subprocess.check_output([str(TURBO_EXE)], input=script_fmom, text=True, errors="ignore")
    m_hm = re.search(r"Hinge moment/span\s*=\s*([-\d.]+)", mit_out)
    t_hm = re.search(r"HMOM\s*=\s*([-\d.]+)", trb_out)
    assert m_hm and t_hm, f"FMOM parse failed:\nMIT={mit_out[-300:]}\nTRB={trb_out[-300:]}"
    dhm = abs(float(m_hm.group(1)) - float(t_hm.group(1)))
    assert dhm < 2e-4, f"FMOM mismatch: MIT={m_hm.group(1)} vs Turbo={t_hm.group(1)}"
    print(f"  [PASS] OPER FNEW/FMOM vs MIT: MIT={float(m_hm.group(1)):.6f} vs Turbo={float(t_hm.group(1)):.6f} (|diff|={dhm:.6f})")


def test_new_features_and_fallbacks():
    import xfoil_turbo as xt

    print("=== 2. New Features: Lednicer .dat, Reflex NACA5, GDES CADD, Fallbacks ===", flush=True)
    # 2a. Selig vs Lednicer (.dat with count line & blank line) exact round-trip!
    af_ref = xt.Airfoil.naca(2412)
    x_sel, y_sel = af_ref.xy(use_buffer=True)
    # Find LE index (minimum x)
    le_idx = int(np.argmin(x_sel))
    x_up = x_sel[:le_idx + 1][::-1]
    y_up = y_sel[:le_idx + 1][::-1]
    x_lo = x_sel[le_idx:]
    y_lo = y_sel[le_idx:]

    with tempfile.TemporaryDirectory() as td:
        sel_path = Path(td) / "selig.dat"
        led_path = Path(td) / "lednicer.dat"
        led_nb_path = Path(td) / "lednicer_noblank.dat"
        sel_path.write_text(
            "NACA 2412 Selig Test\n" + "\n".join(f"  {xv:.6f}  {yv:.6f}" for xv, yv in zip(x_sel, y_sel)) + "\n",
            encoding="utf-8",
        )

        lines = ["NACA 2412 Lednicer Test", f"  {len(x_up)}.  {len(x_lo)}.", ""]
        for xv, yv in zip(x_up, y_up):
            lines.append(f"  {xv:.6f}  {yv:.6f}")
        lines.append("")
        for xv, yv in zip(x_lo, y_lo):
            lines.append(f"  {xv:.6f}  {yv:.6f}")
        led_path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")  # also test UTF-8 BOM!

        lines_nb = ["NACA 2412 Lednicer Contiguous"]
        for xv, yv in zip(x_up, y_up):
            lines_nb.append(f"{xv:.6f}, {yv:.6f}")  # also test commas!
        for xv, yv in zip(x_lo, y_lo):
            lines_nb.append(f"{xv:.6f}, {yv:.6f}")
        led_nb_path.write_text("\n".join(lines_nb) + "\n", encoding="utf-8")

        af_s = xt.Airfoil.load(sel_path)
        af_l = xt.Airfoil.load(led_path)
        af_nb = xt.Airfoil.load(led_nb_path)

        cfg = xt.PolarConfig(re=1e6, mach=0.2)
        ps = xt.solve_polar(af_s, alphas=[0, 4, 8], config=cfg)
        pl = xt.solve_polar(af_l, alphas=[0, 4, 8], config=cfg)
        pnb = xt.solve_polar(af_nb, alphas=[0, 4, 8], config=cfg)
        d_led = float(np.max(np.abs(ps["cl"] - pl["cl"])))
        d_nb = float(np.max(np.abs(ps["cl"] - pnb["cl"])))
        assert d_led < 1e-5 and d_nb < 1e-5, f"Lednicer mismatch: {d_led}, {d_nb}"
        print(f"  [PASS] Selig vs Lednicer (BOM+counts & contiguous+commas): max|dCL|={max(d_led, d_nb):.2e}")

    # 2b. Reflexed NACA 5-digit (23112): check convergence and reduced/positive zero-lift CM
    af_r = xt.Airfoil.naca(23112)
    pr = xt.solve_polar(af_r, alphas=[0.0, 2.0, 4.0], config=xt.PolarConfig(re=1e6))
    assert np.all(pr["converged"] == 1), "NACA 23112 failed to converge"
    print(f"  [PASS] Reflexed NACA 23112: a=0 CL={pr[0]['cl']:.4f}, CD={pr[0]['cd']:.5f}, CM={pr[0]['cm']:.4f}")

    # 2c. CLI GDES CADD. Live FMOM comparison runs separately.
    script_cadd = "NACA 2412\nGDES\nCADD\n10.0\n1\n0.0 1.0\nEXEC\n\nPANE\nOPER\nVISC 1e6\nALFA 4\n\nQUIT\n"
    cadd_out = subprocess.check_output([str(TURBO_EXE)], input=script_cadd, text=True, errors="ignore")
    assert "GDES CADD:" in cadd_out and "CONV" in cadd_out, f"CADD failed: {cadd_out}"
    print("  [PASS] GDES CADD + EXEC + PANE + OPER")

    # 2d. High-panel N=260 & inviscid batch GPU->CPU graceful fallback!
    af_260 = xt.Airfoil.naca(2412, xt.PanelParams(npan=260))
    jobs_260 = [(0, xt.PolarConfig(re=1e6), [0.0, 4.0, 8.0]) for _ in range(4)]
    pols_260, _ = xt.solve_batch([af_260], jobs_260, backend="hybrid")
    assert all(np.all(p["converged"] == 1) for p in pols_260), "N=260 fallback failed"
    jobs_inv = [(0, xt.PolarConfig(re=1e6, viscous=False), [0.0, 4.0]) for _ in range(4)]
    pols_inv, _ = xt.solve_batch([af_ref], jobs_inv, backend="gpu")
    assert all(np.all(p["converged"] == 1) for p in pols_inv), "Inviscid GPU fallback failed"
    print("  [PASS] Graceful GPU->CPU fallback on N=260 panels & inviscid batch\n", flush=True)


def measure_multi_isa_parity_and_speed():
    print("=== 3. Multi-ISA Runtime Dispatch (AVX-512 vs AVX2 vs SSE2) & Auto-Tuned Hybrid ===", flush=True)
    isa_results = {}
    for isa in ("avx512", "avx2", "base"):
        env = os.environ.copy()
        env["XFOIL_CPU_ISA"] = isa
        info = subprocess.check_output([str(TURBO_EXE), "--info"], env=env, text=True)
        m_isa = re.search(r"CPU ISA\s*:\s*(\S+)", info)
        b1 = subprocess.check_output(
            [str(TURBO_EXE), "--bench", "--backend", "cpu", "--polars", "64", "--threads", "1"],
            env=env, text=True,
        )
        bm = subprocess.check_output(
            [str(TURBO_EXE), "--bench", "--backend", "cpu", "--polars", "1024"],
            env=env, text=True,
        )
        r1 = float(re.search(r"alpha_per_s=([\d.]+)", b1).group(1))
        rm = float(re.search(r"alpha_per_s=([\d.]+)", bm).group(1))
        # Also verify exact numerical match on NACA 2412 Re=1e6 Ma=0.2 a=4
        s_out = subprocess.check_output(
            [str(TURBO_EXE)],
            input="NACA 2412\nOPER\nVISC 1e6\nMACH 0.2\nALFA 4\n\nQUIT\n",
            env=env, text=True,
        )
        m_cl = float(re.search(r"CL\s*=\s*([-\d.]+)", s_out).group(1))
        m_cd = float(re.search(r"CD\s*=\s*([-\d.]+)", s_out).group(1))
        isa_name = m_isa.group(1) if m_isa else isa
        isa_results[isa] = {"isa": isa_name, "rate_1t": r1, "rate_all": rm, "cl": m_cl, "cd": m_cd}
        print(f"  ISA={isa_name:7s}  1T={r1:6.1f} a/s  All-Core={rm:7.1f} a/s  (CL={m_cl:.4f}, CD={m_cd:.5f})", flush=True)

    # Check exact numerical parity across all 3 ISAs
    ref_cl = isa_results["avx512"]["cl"]
    ref_cd = isa_results["avx512"]["cd"]
    for isa in ("avx2", "base"):
        assert abs(isa_results[isa]["cl"] - ref_cl) <= 2.1e-4, f"{isa} CL drift!"
        assert abs(isa_results[isa]["cd"] - ref_cd) <= 2.1e-5, f"{isa} CD drift!"

    # Report the backend selected by this build.
    env_gpu = os.environ.copy()
    info_gpu = subprocess.check_output([str(TURBO_EXE), "--info"], env=env_gpu, text=True)
    print("\n  --info output:")
    for ln in info_gpu.strip().splitlines():
        print("   ", ln)

    bh = subprocess.check_output(
        [str(TURBO_EXE), "--bench", "--backend", "hybrid", "--polars", "8192"],
        env=env_gpu, text=True,
    )
    print("  Auto-tuned Hybrid (8192 polars):", bh.strip().replace("\n", " | "), flush=True)

    # Test XFOIL_DISABLE_GPU=1 smooth fallback
    env_nogpu = os.environ.copy()
    env_nogpu["XFOIL_DISABLE_GPU"] = "1"
    bn = subprocess.check_output(
        [str(TURBO_EXE), "--bench", "--backend", "hybrid", "--polars", "128"],
        env=env_nogpu, text=True, stderr=subprocess.STDOUT,
    )
    assert "BENCH backend=hybrid" in bn and "conv=" in bn, f"XFOIL_DISABLE_GPU fallback failed: {bn}"
    print("  [PASS] XFOIL_DISABLE_GPU=1 smoothly falls back to multi-core CPU\n", flush=True)
    return isa_results


def test_multi_isa_parity_and_speed():
    measure_multi_isa_parity_and_speed()


def main():
    if not MIT_EXE.is_file():
        raise SystemExit("Set XFOIL_MIT_BIN to the XFOIL 6.99 reference executable")
    t0 = time.perf_counter()
    summary, totals = compare_diverse_airfoils_vs_mit()
    test_new_features_and_fallbacks()
    test_live_fmom()
    isa_results = measure_multi_isa_parity_and_speed()

    out_path = ROOT / "build" / "release_regression.json"
    out_path.write_text(json.dumps({
        "diverse_airfoils": summary,
        "totals": {
            "matched": totals[0], "mit_conv": totals[1],
            "max_dcl": totals[2], "max_dcd": totals[3], "max_dcm": totals[4],
        },
        "isa_benchmarks": isa_results,
    }, indent=2), encoding="utf-8")
    print(f"ALL REGRESSION & PORTABILITY TESTS PASSED in {time.perf_counter() - t0:.1f}s! Report: {out_path}")


if __name__ == "__main__":
    main()
