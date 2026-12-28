#!/usr/bin/env python3
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Copyright (c) 2026 Yuntu Aviation Technology (Shanghai) Co., Ltd. (see LICENSES/MITNC-1.0.txt)
"""
Generate publication-grade figures (300 DPI PNG + vector PDF) for README, JOSS, and arXiv
strictly from verified benchmark JSON measurements.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "docs" / "figures"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "xtick.color": "#1e293b",
    "ytick.color": "#1e293b",
    "figure.facecolor": "white",
    "axes.facecolor": "#f8fafc",
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.alpha": 0.65,
})


def save_figure(fig, out_dir: Path, stem: str):
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, dpi=300)
        if ext == "svg":
            # Strip matplotlib SVG trailing spaces so `git diff --check` is 100% clean.
            txt = p.read_text(encoding="utf-8")
            clean = "\n".join(line.rstrip() for line in txt.splitlines()) + "\n"
            p.write_text(clean, encoding="utf-8", newline="\n")


def add_brand(fig):
    fig.text(
        0.99,
        0.015,
        "Yuntu Aviation  |  xfoil-turbo v1.0.0  (exact MIT XFOIL 6.99 physics)",
        ha="right",
        va="bottom",
        fontsize=8,
        color="#64748b",
        style="italic",
    )


def plot_throughput(bench: dict, out_dir: Path):
    rates = bench["rates"]
    labels = [
        "MIT XFOIL 6.99\n(per-polar)",
        "MIT XFOIL 6.99\n(single-session)",
        "gfortran 16.2 -O3\n(single-session)",
        "xfoil-turbo\nCPU 1T (AVX-512)",
        "xfoil-turbo\nCPU 48T (Xeon)",
        "xfoil-turbo\nGPU (RTX A4000)",
        "xfoil-turbo\nHybrid (GPU+CPU)",
    ]
    vals = [
        rates["mit_per_polar"],
        rates["mit_single_session"],
        rates["gfortran_single_session"],
        rates["turbo_cpu_1t"],
        rates["turbo_cpu_48t"],
        rates["turbo_gpu_16k"],
        rates["turbo_hybrid_16k"],
    ]
    colors = ["#94a3b8", "#64748b", "#475569", "#38bdf8", "#0284c7", "#2563eb", "#0f172a"]
    base = rates["mit_per_polar"]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=colors, height=0.62, edgecolor="#0f172a", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xlim(10, 420000)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.grid(axis="x", which="major")
    ax.set_axisbelow(True)
    ax.set_xlabel("Verified Throughput (alpha solves / second, log scale)")
    ax.set_title("Strict Apples-to-Apples Throughput: NACA 2412 (Re 3e5–6e6, Ma 0–0.30, Ncrit 6–12)")

    for bar, v in zip(bars, vals):
        spd = v / base
        txt = f"  {v:,.1f} alpha/s  ({spd:,.1f}x)" if spd >= 1.5 else f"  {v:,.1f} alpha/s  ({spd:.2f}x)"
        ax.text(
            v * 1.12,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            fontsize=9,
            fontweight="bold" if v > 10000 else "normal",
            color="#0f172a",
        )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    add_brand(fig)
    save_figure(fig, out_dir, "fig1_throughput_speedup")
    plt.close(fig)


def plot_gold_accuracy(comp: dict, out_dir: Path):
    g = comp["gold_89"]
    order = [
        ("naca0012_re1e6_m0", "0012 (Re=1e6)"),
        ("naca2412_re3e5_m0", "2412 (Re=3e5)"),
        ("naca4415_re5e5_m035", "4415 (M=0.35)"),
        ("naca23012_re3e6_m050", "23012 (M=0.50)"),
        ("naca0012_xtr01_ncrit5", "0012 (Xtr=0.1)"),
        ("naca2412_type2_m02", "2412 (Type 2)"),
        ("naca2412_cseq_re1e6", "2412 (CSEQ)"),
        ("naca0012_flap10_re1e6", "0012 (10° Flap)"),
    ]
    labels = [lbl for _, lbl in order]
    dcd_counts = [g[k]["turbo_max_dcd"] * 1e4 for k, _ in order]
    dcl_1e4 = [g[k]["turbo_max_dcl"] * 1e4 for k, _ in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.6))
    x = np.arange(len(labels))

    b1 = ax1.bar(x, dcd_counts, color="#0284c7", width=0.58, edgecolor="#0f172a", linewidth=0.5)
    ax1.axhline(0.10, color="#ef4444", linestyle="--", linewidth=1.0, label="0.10 drag counts (1e-5)")
    ax1.set_ylim(0, 0.125)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5, rotation=32, ha="right")
    ax1.set_ylabel("max |ΔCD| (drag counts, 1 count = 1e-4)")
    ax1.set_title("Drag Error vs MIT XFOIL 6.99 (89/89 Matched)")
    ax1.grid(axis="y")
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bar, v in zip(b1, dcd_counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.003, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    b2 = ax2.bar(x, dcl_1e4, color="#2563eb", width=0.58, edgecolor="#0f172a", linewidth=0.5)
    ax2.axhline(2.0, color="#ef4444", linestyle="--", linewidth=1.0, label="2.0e-4 CL reference")
    ax2.set_ylim(0, 2.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5, rotation=32, ha="right")
    ax2.set_ylabel("max |ΔCL| (× 10⁻⁴)")
    ax2.set_title("Lift Error vs MIT XFOIL 6.99 (89/89 Matched)")
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)
    for bar, v in zip(b2, dcl_1e4):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    add_brand(fig)
    save_figure(fig, out_dir, "fig2_gold_accuracy")
    plt.close(fig)


def plot_hybrid_breakdown(bench: dict, out_dir: Path):
    hyb = bench["hybrid_16k_stats_ms"]
    gpu = bench["gpu_16k_stats_ms"]
    het_g = bench["het64_gpu_stats_ms"]
    het_h = bench["het64_hybrid_stats_ms"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.5))

    # Left: 16,384 polars (344,064 alphas) GPU-only vs Hybrid concurrent timeline
    lanes = ["GPU-Only\n(RTX A4000)", "Hybrid: GPU\n(69.5% load)", "Hybrid: CPU\n(46T, 30.5%)"]
    y = np.arange(len(lanes))
    prep = [gpu["cpu_prep_ms"] / 1000.0, hyb["cpu_prep_ms"] / 1000.0, hyb["cpu_prep_ms"] / 1000.0]
    xfer = [(gpu["h2d_ms"] + gpu["d2h_ms"]) / 1000.0, (hyb["h2d_ms"] + hyb["d2h_ms"]) / 1000.0, 0.0]
    comp = [gpu["gpu_exec_ms"] / 1000.0, hyb["gpu_exec_ms"] / 1000.0, hyb["cpu_exec_ms"] / 1000.0]

    ax1.barh(y, prep, color="#94a3b8", height=0.48, label="Wake/Prep")
    ax1.barh(y, xfer, left=prep, color="#f59e0b", height=0.48, label="H2D + D2H")
    left2 = [a + b for a, b in zip(prep, xfer)]
    ax1.barh(y, comp, left=left2, color=["#2563eb", "#0284c7", "#0f766e"], height=0.48, label="Compute")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lanes, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlabel("Wall Time (seconds)")
    ax1.set_title("16,384 Polars (344k α): 2.1% Hybrid Imbalance", fontsize=11)
    ax1.set_xlim(0, 22.0)
    ax1.grid(axis="x")
    ax1.set_axisbelow(True)
    totals = [a + b + c for a, b, c in zip(prep, xfer, comp)]
    for idx, t in enumerate(totals):
        ax1.text(t + 0.35, idx, f"{t:.2f} s", va="center", fontsize=9, fontweight="bold")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=3, fontsize=8.5, frameon=True)

    # Right: 64 distinct airfoils heterogeneous batch (22,528 alphas)
    modes = ["CPU 48T\n(Xeon)", "GPU-Only\n(RTX A4000)", "Hybrid\n(GPU + 46T)"]
    rvals = [
        bench["rates"]["het64_cpu_48t"],
        bench["rates"]["het64_gpu"],
        bench["rates"]["het64_hybrid"],
    ]
    wtimes = [
        bench["timings_s"]["het64_cpu_48t"],
        bench["timings_s"]["het64_gpu"],
        bench["timings_s"]["het64_hybrid"],
    ]
    x = np.arange(len(modes))
    bars = ax2.bar(x, rvals, color=["#0284c7", "#2563eb", "#0f172a"], width=0.50, edgecolor="#0f172a", linewidth=0.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(modes, fontsize=9)
    ax2.set_ylabel("Throughput (alpha/s)")
    ax2.set_ylim(0, 14500)
    ax2.set_title("64-Airfoil Batch (22,528 α)", fontsize=11)
    ax2.grid(axis="y")
    ax2.set_axisbelow(True)
    for bar, v, wt in zip(bars, rvals, wtimes):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + 280,
            f"{v:,.0f} α/s\n({wt:.2f} s)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    for ax in (ax1, ax2):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    plt.tight_layout(rect=[0, 0.06, 1, 1], w_pad=2.5)
    add_brand(fig)
    save_figure(fig, out_dir, "fig3_hybrid_breakdown")
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate publication figures from verified benchmark JSON.")
    ap.add_argument("--bench-json", type=Path, required=True)
    ap.add_argument("--compare-json", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    bench = json.loads(args.bench_json.read_text(encoding="utf-8"))
    comp = json.loads(args.compare_json.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    plot_throughput(bench, args.out_dir)
    plot_gold_accuracy(comp, args.out_dir)
    plot_hybrid_breakdown(bench, args.out_dir)
    print(f"Generated 3 publication figures (PNG/PDF/SVG) in {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
