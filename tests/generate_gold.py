import os
import re
import json
import time
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
XFOIL_EXE = Path(os.environ.get("XFOIL_MIT_BIN", str(ROOT / "third_party" / "mit_win" / "xfoil.exe")))
OUT_DIR = ROOT / "tests" / "gold"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_xfoil_polar(case_name, commands, polar_filename):
    pfile = OUT_DIR / polar_filename
    if pfile.exists():
        pfile.unlink()
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(XFOIL_EXE)],
        input=commands,
        text=True,
        capture_output=True,
        cwd=str(OUT_DIR),
        timeout=60,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    rows = []
    if pfile.exists():
        for line in pfile.read_text(errors="ignore").splitlines():
            m = re.match(
                r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)",
                line,
            )
            if m:
                vals = [float(x) for x in m.groups()]
                rows.append({
                    "alpha": vals[0],
                    "CL": vals[1],
                    "CD": vals[2],
                    "CDp": vals[3],
                    "CM": vals[4],
                    "Top_Xtr": vals[5],
                    "Bot_Xtr": vals[6],
                })
    print(f"[{case_name}] {len(rows)} pts, {elapsed_ms:.1f} ms")
    return {"name": case_name, "elapsed_ms": elapsed_ms, "points": rows}


cases = [
    (
        "naca0012_re1e6_m0",
        """PLOP
G

NACA 0012
PANE
OPER
VISC 1e6
ITER 100
PACC
gold_0012.txt

ASEQ 0 14 1
PACC
INIT
PACC
gold_0012.txt

ASEQ -1 -4 -1
PACC

QUIT
""",
        "gold_0012.txt",
    ),
    (
        "naca2412_re3e5_m0",
        """PLOP
G

NACA 2412
PANE
OPER
VISC 3e5
ITER 100
PACC
gold_2412.txt

ASEQ 0 14 1
PACC
INIT
PACC
gold_2412.txt

ASEQ -1 -4 -1
PACC

QUIT
""",
        "gold_2412.txt",
    ),
    (
        "naca4415_re5e5_m035",
        """PLOP
G

NACA 4415
PANE
OPER
VISC 5e5
MACH 0.35
ITER 100
PACC
gold_4415.txt

ASEQ 0 12 1
PACC
INIT
PACC
gold_4415.txt

ASEQ -1 -4 -1
PACC

QUIT
""",
        "gold_4415.txt",
    ),
    (
        "naca23012_re3e6_m050",
        """PLOP
G

NACA 23012
PANE
OPER
VISC 3e6
MACH 0.50
ITER 100
PACC
gold_23012.txt

ASEQ 0 10 1
PACC
INIT
PACC
gold_23012.txt

ASEQ -1 -2 -1
PACC

QUIT
""",
        "gold_23012.txt",
    ),
    (
        "naca0012_xtr01_ncrit5",
        """PLOP
G

NACA 0012
PANE
OPER
VISC 5e5
MACH 0.1
VPAR
XTR 0.1 0.1
N 5.0

ITER 100
PACC
gold_xtr.txt

ASEQ 0 10 2
PACC

QUIT
""",
        "gold_xtr.txt",
    ),
    (
        "naca2412_type2_m02",
        """PLOP
G

NACA 2412
PANE
OPER
TYPE 2
VISC 5e5
MACH 0.2
ITER 100
PACC
gold_type2.txt

ASEQ 2 10 2
PACC

QUIT
""",
        "gold_type2.txt",
    ),
    (
        "naca2412_cseq_re1e6",
        """PLOP
G

NACA 2412
PANE
OPER
VISC 1e6
ITER 100
PACC
gold_cseq.txt

CSEQ 0.2 1.2 0.2
PACC

QUIT
""",
        "gold_cseq.txt",
    ),
    (
        "naca0012_flap10_re1e6",
        """PLOP
G

NACA 0012
GDES
FLAP
0.75
0.0
10.0
EXEC

PANE
OPER
VISC 1e6
ITER 100
PACC
gold_flap.txt

ASEQ 0 8 2
PACC
INIT
PACC
gold_flap.txt

ASEQ -2 -2 -2
PACC

QUIT
""",
        "gold_flap.txt",
    ),
]

results = {}
for name, cmds, fname in cases:
    results[name] = run_xfoil_polar(name, cmds, fname)

(OUT_DIR / "gold_reference.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print("Saved gold_reference.json successfully.")
