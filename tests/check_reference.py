"""Check the installed wheel or a verify_core transcript against all 89 XFOIL rows."""

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = {
    # NACA, Reynolds, Mach, positive alpha grid, negative alpha grid, expected reference rows
    "naca0012_re1e6_m0": (12, 1e6, 0, range(15), range(-1, -5, -1), 19),
    "naca2412_re3e5_m0": (2412, 3e5, 0, range(15), range(-1, -5, -1), 18),
    "naca4415_re5e5_m035": (4415, 5e5, .35, range(13), range(-1, -5, -1), 17),
    "naca23012_re3e6_m050": (23012, 3e6, .50, range(11), [-1, -2], 13),
    "naca0012_xtr01_ncrit5": (12, 5e5, .1, range(0, 11, 2), [], 6),
    "naca2412_type2_m02": (2412, 5e5, .2, range(2, 11, 2), [], 5),
    "naca2412_cseq_re1e6": (2412, 1e6, 0, [], [], 6),
    "naca0012_flap10_re1e6": (12, 1e6, 0, range(0, 9, 2), [-2], 5),
}
LIMITS = {"CL": 5e-4, "CD": 5e-5, "CDp": 5e-5, "CM": 2e-4,
          "alpha": 0.005, "Top_Xtr": 0.01, "Bot_Xtr": 0.01}
# Two requested points have no row in the upstream reference files.
MISSING = {"naca2412_re3e5_m0": 1, "naca0012_flap10_re1e6": 2}


def reference_axes(name):
    if "cseq" in name:
        return [i / 5 for i in range(1, 7)]
    positive, negative = CASES[name][3:5]
    return [a for a in (*positive, *negative) if a != MISSING.get(name)]


def check_batch(xt):
    # Single-polar reference paths can pass even if the dispatched batch kernel crashes.
    foil = xt.Airfoil.naca(2412)
    flow = xt.PolarConfig(re=1e6, mach=.2)
    angles = [0, 2, 4, 6, 8]
    batches, stats = xt.solve_batch([foil], [(0, flow, angles)] * 3, "cpu", num_threads=2)
    assert len(batches) == 3 and stats.gpu_steps == 0
    for polar in batches:
        assert len(polar) == 5 and polar["converged"].all()
        np.testing.assert_allclose(polar["alpha_deg"], angles, rtol=0, atol=1e-5)
        assert np.isfinite(polar["cl"]).all() and np.isfinite(polar["cd"]).all()
        assert abs(polar["cl"][2] - .7314) < 5e-4 and abs(polar["cd"][2] - .00707) < 5e-5
    print("CPU batch: 15/15 converged, 4-degree CL and CD verified", flush=True)


def run_installed(expected_isa=None):
    from importlib.metadata import distribution
    import xfoil_turbo as xt

    package = Path(xt.__file__).resolve().parent
    dist = distribution("xfoil-turbo")
    assert dist.version == xt.__version__ == "1.2.1+gig8"
    assert package == Path(dist.locate_file("xfoil_turbo")).resolve()
    assert (package / "xfoil_cuda_kernels.cuh").is_file()
    assert any((package / ("libxfoil_turbo." + ext)).is_file() for ext in ("dll", "so"))
    info = xt.info()
    assert info["version"] == xt.__version__, info
    print(info, flush=True)
    if expected_isa:
        assert info["cpu_isa"].lower() == expected_isa.lower(), (expected_isa, info)
    rows = {}
    for key, (naca, re, mach, positive, negative, _) in CASES.items():
        foil = xt.Airfoil.naca(naca)
        if "flap" in key:
            foil.flap(.75, 0., 10.)
        config = xt.PolarConfig(re=re, mach=mach)
        if "xtr01" in key:
            config.ncrit = 5.
            config.xtr_top = config.xtr_bot = .1
        if "type2" in key:
            config.retyp = config.matyp = 2
        if "cseq" in key:
            polar = xt.solve_polar(foil, cls=[i / 5 for i in range(1, 7)], config=config)
        else:
            polar = np.concatenate([xt.solve_polar(foil, alphas=list(a), config=config)
                                    for a in (positive, negative) if a])
        rows[key] = [dict(alpha=float(p["alpha_deg"]), CL=float(p["cl"]), CD=float(p["cd"]),
                          CDp=float(p["cdp"]), CM=float(p["cm"]), Top_Xtr=float(p["top_xtr"]),
                          Bot_Xtr=float(p["bot_xtr"]), converged=int(p["converged"])) for p in polar]
    check_batch(xt)
    return rows


def read_core(path):
    result = {}
    lines = iter(path.read_text(encoding="utf-8-sig").splitlines())
    for line in lines:
        tag, name, count = line.split()
        assert tag == "CASE" and name not in result
        points = []
        for _ in range(int(count)):
            ok, a, cl, cd, cdp, cm, top, bot, _ = next(lines).split()
            points.append(dict(converged=int(ok), alpha=float(a), CL=float(cl), CD=float(cd),
                               CDp=float(cdp), CM=float(cm), Top_Xtr=float(top), Bot_Xtr=float(bot)))
        result[name] = points
    return result


def compare(actual, gold_path=ROOT / "tests/gold/gold_reference.json"):
    gold = json.loads(gold_path.read_text(encoding="utf-8"))
    assert gold.keys() == actual.keys() == CASES.keys()
    worst = dict.fromkeys(LIMITS, 0.0)
    total = 0
    for name, group in gold.items():
        refs = group["points"]
        assert len(refs) == CASES[name][-1]
        axis = "CL" if "cseq" in name else "alpha"
        assert group["name"] == name
        assert [r[axis] for r in refs] == reference_axes(name), (name, "reference sweep changed")
        for r in refs:
            assert all(type(r[k]) in (int, float) and math.isfinite(r[k]) for k in LIMITS), (name, r)
        for row in actual[name]:
            assert row["converged"] in (0, 1)
            if row["converged"]:
                assert all(math.isfinite(row[key]) for key in LIMITS), (name, row)
        seen = set()
        for ref in refs:
            matches = [(i, row) for i, row in enumerate(actual[name])
                       if abs(row[axis] - ref[axis]) < 5e-4]
            assert len(matches) == 1, (name, ref, matches)
            i, row = matches[0]
            assert i not in seen and row["converged"] == 1, (name, ref, row)
            seen.add(i)
            for key, limit in LIMITS.items():
                err = abs(row[key] - ref[key])
                assert math.isfinite(err) and err <= limit, (name, ref, row, key, err)
                worst[key] = max(err, worst[key])
            total += 1
        # Only the two requested angles missing in the upstream polar files may be unpaired.
        extra = [row for i, row in enumerate(actual[name]) if i not in seen]
        if extra:
            assert len(extra) == 1 and name in MISSING, (name, extra)
            assert abs(extra[0]["alpha"] - MISSING[name]) < 5e-4, (name, extra)
    assert total == 89
    print(f"{total}/89 reference rows matched. Max absolute differences: {worst}")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Reference checks require assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, help="Verify a C++ transcript instead of the installed wheel")
    parser.add_argument("--expect-isa", help="Require the installed library to select this ISA")
    args = parser.parse_args()
    if args.core and args.expect_isa:
        parser.error("--expect-isa requires running the installed package")
    compare(read_core(args.core) if args.core else run_installed(args.expect_isa))
