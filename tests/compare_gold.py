import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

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


def _finite_number(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def validate_gold_reference(gold: object, *, allow_subset: bool = False) -> tuple[bool, list[str]]:
    errors: list[str] = []
    if not isinstance(gold, dict) or not gold:
        return False, ["gold reference is empty or not a JSON object"]
    if not allow_subset:
        if set(gold.keys()) != set(CANONICAL_GOLD_GRID.keys()):
            missing = sorted(set(CANONICAL_GOLD_GRID.keys()) - set(gold.keys()))
            extra = sorted(set(gold.keys()) - set(CANONICAL_GOLD_GRID.keys()))
            if missing:
                errors.append(f"missing canonical cases: {missing}")
            if extra:
                errors.append(f"unexpected extra cases: {extra}")
        for cname, (axis, exp_coords) in CANONICAL_GOLD_GRID.items():
            if cname not in gold:
                continue
            pts = gold[cname].get("points") if isinstance(gold[cname], dict) else None
            if not isinstance(pts, list) or len(pts) != len(exp_coords):
                errors.append(
                    f"canonical case '{cname}' has {len(pts) if isinstance(pts, list) else 'invalid'} points (expected {len(exp_coords)})"
                )
                continue
            if all(isinstance(gp, dict) and _finite_number(gp.get(axis)) for gp in pts):
                got_coords = [round(float(gp[axis]), 4) for gp in pts]
                want_coords = [round(float(v), 4) for v in exp_coords]
                if got_coords != want_coords:
                    errors.append(f"canonical case '{cname}' {axis} grid mismatch (duplicate/altered points)")
    total_pts = 0
    for cname, gcase in gold.items():
        pts = gcase.get("points") if isinstance(gcase, dict) else None
        if not isinstance(pts, list) or not pts:
            errors.append(f"case '{cname}' has empty/invalid points list")
            continue
        total_pts += len(pts)
        axis = "CL" if "cseq" in cname else "alpha"
        seen = set()
        for idx, gp in enumerate(pts):
            if not isinstance(gp, dict):
                errors.append(f"case '{cname}' point {idx} is not a dict")
                continue
            for key in GOLD_FIELDS:
                if key not in gp or not _finite_number(gp[key]):
                    errors.append(f"case '{cname}' point {idx} has missing/non-finite '{key}'")
            if _finite_number(gp.get(axis)):
                coord = round(float(gp[axis]), 4)
                if coord in seen:
                    errors.append(f"case '{cname}' duplicate {axis}={coord}")
                seen.add(coord)
    if total_pts == 0:
        errors.append("gold reference contains 0 points")
    return len(errors) == 0, errors


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Compare verify_core output against MIT XFOIL 6.99 gold reference."
    )
    ap.add_argument("--gold", type=Path, default=ROOT / "tests" / "gold" / "gold_reference.json")
    ap.add_argument("--input", type=Path, default=ROOT / "build" / "verify_out.txt")
    ap.add_argument("--strict", action="store_true", help="Exit non-zero if tolerances, finiteness, or suite completeness fail.")
    ap.add_argument("--allow-subset", action="store_true", help="Allow non-canonical custom gold subsets (not for standard 89-pt acceptance).")
    args = ap.parse_args()

    gold = json.loads(args.gold.read_text(encoding="utf-8"))
    ref_ok, ref_errors = validate_gold_reference(gold, allow_subset=args.allow_subset)
    if not ref_ok:
        for err in ref_errors[:10]:
            print(f"ERROR [gold reference]: {err}", file=sys.stderr)
        if args.strict:
            return 1

    raw = args.input.read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        out_lines = raw.decode("utf-16").splitlines()
    else:
        out_lines = raw.decode("utf-8-sig").splitlines()

    turbo = {}
    i = 0
    while i < len(out_lines):
        parts = out_lines[i].split()
        if parts and parts[0] == "CASE":
            name = parts[1]
            n = int(parts[2])
            pts = []
            for j in range(1, n + 1):
                p = out_lines[i + j].split()
                pts.append({
                    "conv": int(p[0]) == 1,
                    "alpha": float(p[1]),
                    "CL": float(p[2]),
                    "CD": float(p[3]),
                    "CDp": float(p[4]),
                    "CM": float(p[5]),
                    "Top_Xtr": float(p[6]),
                    "Bot_Xtr": float(p[7]),
                    "iters": int(p[8]),
                })
            turbo[name] = pts
            i += n + 1
        else:
            i += 1

    print(
        f"{'Case':<26} {'Match':>6} {'max|dA|':>9} {'max|dCL|':>10} {'max|dCD|':>10} "
        f"{'max|dCDp|':>10} {'max|dCM|':>10} {'max|dXtr|':>10} {'avgIter':>8}"
    )
    print("-" * 109)
    expected_pts = 0
    total_pts = 0
    nonfinite_pts = 0
    max_alpha_all = 0.0
    max_cl_all = 0.0
    max_cd_all = 0.0
    max_cdp_all = 0.0
    max_cm_all = 0.0
    for name, gcase in gold.items():
        gpts = gcase.get("points", []) if isinstance(gcase, dict) else []
        expected_pts += len(gpts)
        tpts = turbo.get(name, [])
        m_a = m_cl = m_cd = m_cdp = m_cm = m_xtr = 0.0
        matched = 0
        iters_sum = 0
        for gp in gpts:
            if not all(_finite_number(gp.get(k)) for k in GOLD_FIELDS):
                nonfinite_pts += 1
                continue
            if "cseq" in name:
                best = (
                    min(tpts, key=lambda x: abs(x["CL"] - gp["CL"]) if math.isfinite(x["CL"]) else float("inf"))
                    if tpts
                    else None
                )
                ok = best is not None and math.isfinite(best["CL"]) and abs(best["CL"] - gp["CL"]) < 0.01
            else:
                best = (
                    min(tpts, key=lambda x: abs(x["alpha"] - gp["alpha"]) if math.isfinite(x["alpha"]) else float("inf"))
                    if tpts
                    else None
                )
                ok = best is not None and math.isfinite(best["alpha"]) and abs(best["alpha"] - gp["alpha"]) < 0.05
            if ok and best["conv"]:
                vals = (best["alpha"], best["CL"], best["CD"], best["CDp"], best["CM"], best["Top_Xtr"], best["Bot_Xtr"])
                if not all(math.isfinite(v) for v in vals):
                    nonfinite_pts += 1
                    print(f"  [NON-FINITE] {name} a={gp['alpha']:5.1f}: {best}")
                    continue
                da = abs(best["alpha"] - gp["alpha"])
                dcl = abs(best["CL"] - gp["CL"])
                dcd = abs(best["CD"] - gp["CD"])
                dcdp = abs(best["CDp"] - gp["CDp"])
                dcm = abs(best["CM"] - gp["CM"])
                dxtr = max(abs(best["Top_Xtr"] - gp["Top_Xtr"]), abs(best["Bot_Xtr"] - gp["Bot_Xtr"]))
                m_a = max(m_a, da)
                if "cseq" in name and da > 0.05:
                    print(f"  [CSEQ-ALPHA] {name} CL={gp['CL']:.4f}: gold a={gp['alpha']:.4f} vs turbo a={best['alpha']:.4f}")
                    continue
                matched += 1
                iters_sum += best["iters"]
                m_cl = max(m_cl, dcl)
                m_cd = max(m_cd, dcd)
                m_cdp = max(m_cdp, dcdp)
                m_cm = max(m_cm, dcm)
                m_xtr = max(m_xtr, dxtr)
                if dcl > 0.005 or dcd > 0.0005:
                    print(
                        f"  [DIFF] {name} a={gp['alpha']:5.1f}: "
                        f"gold(CL={gp['CL']:.4f}, CD={gp['CD']:.5f}, Xtr={gp['Top_Xtr']:.4f}/{gp['Bot_Xtr']:.4f}) vs "
                        f"turbo(CL={best['CL']:.4f}, CD={best['CD']:.5f}, Xtr={best['Top_Xtr']:.4f}/{best['Bot_Xtr']:.4f})"
                    )
        total_pts += matched
        max_alpha_all = max(max_alpha_all, m_a)
        max_cl_all = max(max_cl_all, m_cl)
        max_cd_all = max(max_cd_all, m_cd)
        max_cdp_all = max(max_cdp_all, m_cdp)
        max_cm_all = max(max_cm_all, m_cm)
        avg_it = iters_sum / max(1, matched)
        print(
            f"{name:<26} {matched:2d}/{len(gpts):<3d} {m_a:9.5f} {m_cl:10.6f} {m_cd:10.6f} "
            f"{m_cdp:10.6f} {m_cm:10.6f} {m_xtr:10.6f} {avg_it:8.2f}"
        )

    print("-" * 109)
    print(
        f"TOTAL MATCHED: {total_pts}/{expected_pts} points (non-finite={nonfinite_pts}, ref_ok={ref_ok}) | "
        f"max|dA|={max_alpha_all:.5f}, max|dCL|={max_cl_all:.6f}, max|dCD|={max_cd_all:.6f}, "
        f"max|dCDp|={max_cdp_all:.6f}, max|dCM|={max_cm_all:.6f}"
    )
    if args.strict:
        if (
            not ref_ok
            or expected_pts == 0
            or nonfinite_pts > 0
            or total_pts != expected_pts
            or not all(math.isfinite(v) for v in (max_alpha_all, max_cl_all, max_cd_all, max_cdp_all, max_cm_all))
            or max_alpha_all > 0.05
            or max_cl_all > 0.001
            or max_cd_all > 0.0001
            or max_cdp_all > 0.00015
            or max_cm_all > 0.0005
        ):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
