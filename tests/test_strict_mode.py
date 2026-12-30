"""Strict mode must give the same bits as MIT XFOIL 6.99 and leave the original mode alone."""

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

import xfoil_turbo as xt

GOLD = json.loads((ROOT / "tests/gold/strict_mit_bits.json").read_text(encoding="utf-8"))
FIELDS = ("rmsbl", "cl", "cm", "cd", "cdf")


def bits(value):
    """The 32 bits of a value. Any two results that are not a number count as the same."""
    return "7FC00000" if value != value else "%08X" % struct.unpack("I", struct.pack("f", value))[0]


def config(case, **more):
    names = {"re_type": "retyp", "ma_type": "matyp"}
    keys = ("re", "mach", "ncrit", "idamp", "xtr_top", "xtr_bot", "re_type", "ma_type")
    settings = {names.get(k, k): case[k] for k in keys if k in case}
    if "ncrit" in settings:
        settings["ncrit"] = float(settings["ncrit"])
    return xt.PolarConfig(itmax=40, mode="windows-6.99", **{**settings, **more})  # a sweep adds 5, as ASEQ does


def geometry(case):
    airfoil = xt.Airfoil.naca(case["naca"], xt.PanelParams(npan=case.get("npan", 160)))
    for name, *values in case.get("edit", []):
        getattr(airfoil, name)(*values)
    return airfoil


def solve(case, airfoil=None, **more):
    airfoil = airfoil or geometry(case)
    sweep = {k: case[k] for k in ("alphas", "cls") if k in case}
    return xt.solve_polar(airfoil, config=config(case, **more), **sweep)


def test_same_bits_as_mit():
    """Every value of every point, solved or not, against XFOIL's own source.

    The last case trips the lower side at 0.5% chord. Once the stagnation point has passed the trip, that side has no
    transition before its trailing edge, and XFOIL uses its laminar equations at a station of the wake.
    """
    for case in GOLD["cases"]:
        got = [[int(p["iters"])] + [bits(p[f]) for f in FIELDS] for p in solve(case)]
        assert got == case["mit"], {k: v for k, v in case.items() if k != "mit"}


def test_unset_ueps():
    """XFOIL reaches a zero edge velocity here and prints NaN. With UEPS at 1e-7 it gives numbers."""
    case = GOLD["coordinates"]
    points = solve(case, xt.Airfoil.from_xy(case["x"], case["y"]))
    got = [[int(p["iters"])] + [bits(p[f]) for f in FIELDS] for p in points]
    assert got == case["mit"]


def test_batch_same_as_single():
    cases = [c for c in GOLD["cases"] if "alphas" in c]
    airfoils = [geometry(c) for c in cases]
    batch, _ = xt.solve_batch(airfoils, [(i, config(c), c["alphas"]) for i, c in enumerate(cases)],
                              backend="cpu", num_threads=4)
    for case, polar in zip(cases, batch):
        assert polar.tobytes() == solve(case).tobytes()


def test_original_mode_untouched():
    """A strict run in the same batch, or before on the same airfoil, must not change the original mode."""
    alphas = [0.0, 4.0, 8.0]
    plain, strict = xt.PolarConfig(re=1e6), xt.PolarConfig(re=1e6, mode="windows-6.99")
    fresh = xt.solve_polar(xt.Airfoil.naca(2412), alphas=alphas, config=plain)
    used = xt.Airfoil.naca(2412)
    xt.solve_polar(used, alphas=alphas, config=strict)
    assert xt.solve_polar(used, alphas=alphas, config=plain).tobytes() == fresh.tobytes()
    mixed, _ = xt.solve_batch([used], [(0, strict, alphas), (0, plain, alphas)], backend="cpu", num_threads=2)
    alone, _ = xt.solve_batch([xt.Airfoil.naca(2412)], [(0, plain, alphas)], backend="cpu", num_threads=2)
    assert mixed[1].tobytes() == alone[0].tobytes()
    assert mixed[0].tobytes() != mixed[1].tobytes()


def test_sweep_rules():
    """XFOIL adds 5 iterations and stops after four failures in a row, but only in a sweep."""
    bad = xt.PolarConfig(re=1e6, itmax=1, mode="windows-6.99")
    airfoil = xt.Airfoil.naca(2412)
    assert int(xt.solve_polar(airfoil, alphas=[4.0], config=bad)["iters"][0]) == 1
    iters = xt.solve_polar(airfoil, alphas=np.arange(40, 52, 2.0), config=bad)["iters"]
    assert list(iters) == [6, 6, 6, 6, 0, 0]


def test_edited_naca_airfoil_is_not_regenerated():
    case = {"naca": 2412, "re": 1e6, "alphas": [2.0]}
    edited = xt.Airfoil.naca(2412).tset(thick=0.15)
    assert solve(case, edited)["cd"][0] != solve(case)["cd"][0]
    # The same shape given as plain points agrees closely. Not bit for bit: those points carry the original edit's rounding.
    x, y = edited.xy(use_buffer=True)
    assert abs(solve(case, xt.Airfoil.from_xy(x, y))["cd"][0] - solve(case, edited)["cd"][0]) < 1e-5


def command_line():
    folder = Path(os.environ.get("XFOIL_TURBO_LIB", ROOT / "build" / "lib")).resolve().parent
    return next((p for p in (folder / "xfoil_turbo", folder / "xfoil_turbo.exe") if p.exists()), None)


def test_too_many_points_on_one_side():
    """XFOIL stops when one side does not fit its arrays. Here the point fails and the next airfoil solves."""
    program = command_line()
    if program is None:
        print("no command line program beside the library, long sides not tested")
        return
    points = [(i / 470, 0.1 * i / 470 * (1 - i / 470)) for i in range(470, -1, -1)]
    points += [(i / 20, -0.1 * i / 20 * (1 - i / 20)) for i in range(1, 21)]
    script = "PLOP\nG F\n\nLOAD a.dat\n\nPCOP\nOPER\nVISC 1e6\nALFA 2\n\nNACA 2412\n\nOPER\nALFA 2\n\nQUIT\n"
    for mode in ([], ["--mode", "windows-6.99"]):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "a.dat").write_text("one side\n" + "".join("%.6f %.6f\n" % p for p in points))
            out = subprocess.run([str(program), *mode], input=script, text=True, cwd=d, capture_output=True, check=True, timeout=60).stdout
        rows = [line for line in out.splitlines() if "CL =" in line and "CD =" in line]
        assert "NOT_CONV" in rows[0] and "NOT_CONV" not in rows[-1], rows


def test_sessions_same_as_mit():
    """Whole command scripts through the command line program, compared by the polar files they write."""
    program = command_line()
    if program is None:
        print("no command line program beside the library, sessions not tested")
        return
    for case in GOLD["sessions"]:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run([str(program), "--mode", "windows-6.99"], input="PLOP\nG F\n\n" + case["script"] + "QUIT\n", text=True,
                           cwd=d, capture_output=True, check=True, timeout=60)
            text = [(Path(d) / n).read_text() for n in "pq" if (Path(d) / n).exists()]
        rows = [line.split() for t in text for line in t.split("------\n")[-1].splitlines() if line.strip()]
        assert rows == [r.split() for r in case["polar"]], case["script"]


def test_flap_with_too_many_points_is_refused():
    """A hinge far below the airfoil asks for more points than there is room for."""
    for y in (-50.0, -1e9, float("nan")):
        airfoil = xt.Airfoil.naca(2412)
        before = [v.copy() for v in airfoil.xy(use_buffer=True)]
        airfoil.flap(0.7, y, 40.0, repanel=False)
        assert all(np.array_equal(p, q) for p, q in zip(before, airfoil.xy(use_buffer=True)))


def test_unknown_mode_is_refused():
    try:
        xt.solve_polar(xt.Airfoil.naca(12), alphas=[0.0], config=xt.PolarConfig(mode="another"))
    except ValueError:
        return
    raise AssertionError("an unknown mode was accepted")


def test_fast_is_a_flag_of_its_own():
    c = lambda **k: xt.PolarConfig(re=1e6, **k).to_c().lvisc
    assert c(mode="windows-6.99", fast=True) == c(mode="windows-6.99-fast") != c(mode="windows-6.99")
    try:
        c(fast=True)
    except ValueError:
        return
    raise AssertionError("fast=True was accepted for the original solver")


def test_gpu_gives_the_same_bits():
    if not xt.cuda_init():
        return  # no GPU here
    airfoils = [xt.Airfoil.naca(code) for code in (12, 2412, 4415, 23012)]
    airfoils.append(xt.Airfoil.naca(12, panel=xt.PanelParams(npan=300)))  # too many stations: solved on the CPU
    settings = [dict(re=1e6), dict(re=2e5, ncrit=5.0), dict(re=3e6, mach=0.3), dict(re=1e6, xtr_top=0.1, xtr_bot=0.4),
                dict(re=5e5, retyp=2), dict(re=1e5, idamp=1)]
    jobs = [(i, xt.PolarConfig(mode="windows-6.99", itmax=20, **kw), [-2.0, 0.0, 3.0, 6.0])
            for i in range(len(airfoils)) for kw in settings]
    cpu, _ = xt.solve_batch(airfoils, jobs, backend="cpu")
    gpu, stats = xt.solve_batch(airfoils, jobs, backend="gpu")
    assert stats.gpu_steps > 0, "the GPU was not used"
    # The same jobs in another order meet other neighbours on the GPU
    order = list(range(len(jobs)))[::-1]
    back, _ = xt.solve_batch(airfoils, [jobs[j] for j in order], backend="gpu")
    again = [back[order.index(j)] for j in range(len(jobs))]
    # And with the CPU's threads beside the GPU
    shared, stats = xt.solve_batch(airfoils, jobs * 10, backend="hybrid")
    assert stats.gpu_steps > 0, "the GPU was not used"
    for a, *others in zip(cpu, gpu, again, *(shared[i:i + len(jobs)] for i in range(0, len(shared), len(jobs)))):
        for name in a.dtype.names:
            nans = a[name].dtype.kind == "f"
            for b in others:
                assert np.array_equal(a[name], b[name], equal_nan=nans), name


def test_fast_mode_on_the_gpu():
    if not xt.cuda_init():
        return  # no GPU here
    airfoils = [xt.Airfoil.naca(code) for code in (12, 2412, 4415, 23012)]
    settings = [dict(re=1e6), dict(re=2e5, ncrit=5.0), dict(re=3e6, mach=0.3), dict(re=1e6, xtr_top=0.1, xtr_bot=0.4)]
    modes = ("windows-6.99", "windows-6.99-fast", "original")
    jobs = [(i, xt.PolarConfig(mode=mode, itmax=40, **kw), [-2.0, 0.0, 3.0, 6.0])
            for i in range(len(airfoils)) for kw in settings for mode in modes]
    results, stats = xt.solve_batch(airfoils, jobs, backend="gpu")  # the three modes in one batch
    assert stats.gpu_steps > 0, "the GPU was not used"
    solved = 0
    for exact, fast in zip(results[0::3], results[1::3]):
        both = exact["converged"].astype(bool) & fast["converged"].astype(bool)
        solved += both.sum()
        for name in ("cl", "cd", "cm"):  # equal so far, but only this much is promised
            assert np.allclose(exact[name][both], fast[name][both], rtol=1e-3, atol=1e-5), name
    assert solved >= 50


def test_every_processor_path_gives_the_same_bits():
    # The original solver runs first and leaves its threads rounding very small numbers to zero.
    code = """
import sys; sys.path.insert(0, sys.argv[1]); import xfoil_turbo as xt
foils = [xt.Airfoil.naca(c) for c in (12, 4412, 23015)]
def jobs(mode):
    return [(i, xt.PolarConfig(mode=mode, itmax=30, **kw), [-4.0, 0.0, 4.0, 8.0, 12.0]) for i in range(3)
            for kw in (dict(re=3e4), dict(re=3e5, mach=0.3), dict(re=5e6, xtr_top=0.2), dict(re=1e5, ncrit=4.0, retyp=2))]
xt.solve_batch(foils, jobs("original"), backend="cpu")
print(b"".join(p.tobytes() for p in xt.solve_batch(foils, jobs("windows-6.99"), backend="cpu")[0]).hex())
"""
    out = {subprocess.run([sys.executable, "-c", code, str(ROOT / "python")], check=True, text=True,
                          capture_output=True, env={**os.environ, "XFOIL_CPU_ISA": isa}).stdout
           for isa in ("base", "avx2")}
    assert len(out) == 1


def test_a_wake_is_shared_only_by_equal_angles():
    foil, config = xt.Airfoil.naca(2412), xt.PolarConfig(re=1e6, mode="windows-6.99")
    near = [3.0, 3.00004]
    together, _ = xt.solve_batch([foil], [(0, config, [a]) for a in near], backend="cpu")
    for a, got in zip(near, together):
        assert np.array_equal(got, xt.solve_polar(foil, alphas=[a], config=config)), a


def test_jobs_in_a_batch_do_not_touch_each_other():
    foil = xt.Airfoil.naca(2412)
    def config(**kw):
        return xt.PolarConfig(re=1e6, mode="windows-6.99", **kw)
    # Two wake lengths that differ in the fourth place, and an inviscid job after viscous ones on the same thread
    configs = [config(waklen=1.0), config(waklen=1.0002), config(viscous=False), config(itmax=0), config()]
    for backend in ("cpu", "gpu", "hybrid"):
        together, _ = xt.solve_batch([foil], [(0, c, [3.0]) for c in configs], backend=backend, num_threads=1)
        for c, got in zip(configs, together):
            alone, _ = xt.solve_batch([foil], [(0, c, [3.0])], backend="cpu")
            for name in got.dtype.names:
                assert np.array_equal(got[name], alone[0][name], equal_nan=got[name].dtype.kind == "f"), (backend, name, c)

if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
