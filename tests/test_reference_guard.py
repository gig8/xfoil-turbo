"""Exercise the reference gate independently of the native solver."""
import json

import pytest
from check_reference import LIMITS, ROOT, compare


def sample():
    refs = json.loads((ROOT / "tests/gold/gold_reference.json").read_text(encoding="utf-8"))
    return {name: [dict(p, converged=1) for p in case["points"]] for name, case in refs.items()}


@pytest.mark.parametrize("column", list(LIMITS))
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 90.0])
@pytest.mark.parametrize("corrupt", ["actual", "reference"])
def test_cseq_and_reference_integrity(column, value, corrupt, tmp_path):
    gold = json.loads((ROOT / "tests/gold/gold_reference.json").read_text(encoding="utf-8"))
    path = tmp_path / "reference.json"
    rows = sample()
    key = "naca2412_cseq_re1e6"
    target = rows[key] if corrupt == "actual" else gold[key]["points"]
    target[0][column] = value
    path.write_text(json.dumps(gold), encoding="utf-8")
    with pytest.raises(AssertionError):
        compare(rows, path)


@pytest.mark.parametrize("mode", ["delete_case", "short", "replace_point", "duplicate"])
def test_exact_reference_grid(mode, tmp_path):
    gold = json.loads((ROOT / "tests/gold/gold_reference.json").read_text(encoding="utf-8"))
    path = tmp_path / "reference.json"
    key = "naca2412_re3e5_m0"
    points = gold[key]["points"]
    if mode == "delete_case":
        del gold[key]
    elif mode == "short":
        points.pop()
    elif mode == "replace_point":
        points[1]["alpha"] = 1.0
    else:
        points[1] = points[0].copy()
    path.write_text(json.dumps(gold), encoding="utf-8")
    with pytest.raises(AssertionError):
        compare(sample(), path)


@pytest.mark.parametrize("angle,count,allowed", [(1, 1, True), (1, 2, False), (22, 1, False)])
def test_unmatched_rows(angle, count, allowed):
    rows = sample()
    target = rows["naca2412_re3e5_m0"]
    target.extend(dict(target[0], alpha=angle) for _ in range(count))
    if allowed:
        compare(rows)
    else:
        with pytest.raises(AssertionError):
            compare(rows)


def test_reference_identity():
    compare(sample())


@pytest.mark.parametrize("key", list(LIMITS))
@pytest.mark.parametrize("value", [float("nan"), float("inf"), 42.0])
def test_bad_output(key, value):
    rows = sample()
    next(iter(rows.values()))[0][key] = value
    with pytest.raises(AssertionError):
        compare(rows)


@pytest.mark.parametrize("mode", ["absent", "duplicate", "unconverged", "missing_case", "empty_gold"])
def test_missing_or_ambiguous_reference(mode, tmp_path):
    rows = sample()
    first = next(iter(rows.values()))
    if mode == "absent":
        first.pop()
    elif mode == "duplicate":
        first.append(first[0].copy())
    elif mode == "unconverged":
        first[0]["converged"] = 0
    elif mode == "missing_case":
        rows.pop(next(iter(rows)))
    else:
        path = tmp_path / "empty.json"
        path.write_text("{}", encoding="utf-8")
        with pytest.raises(AssertionError):
            compare(rows, path)
        return
    with pytest.raises(AssertionError):
        compare(rows)
