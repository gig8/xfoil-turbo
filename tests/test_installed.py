"""Exercise a wheel in a clean interpreter even if a source test imports the wrapper."""
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


def installed(tmp_path, code, **settings):
    env = {k: v for k, v in os.environ.items() if k not in
           ("XFOIL_TURBO_LIB", "XFOIL_CUDA_KERNEL_PATH", "XFOIL_DISABLE_GPU")}
    env.update(settings)
    if sys.platform == "win32" and settings.get("XFOIL_DISABLE_GPU") == "1":
        root = Path(os.environ["SystemRoot"])
        env["PATH"] = os.pathsep.join(map(str, (root / "System32", root)))
    subprocess.run([sys.executable, "-I", "-c", textwrap.dedent(code)],
                   cwd=tmp_path, env=env, check=True, timeout=180)


def test_standalone_and_cpu_fallback(tmp_path):
    installed(tmp_path, """
        import numpy as np
        import xfoil_turbo as xt
        from importlib.metadata import version
        info = xt.info()
        assert info == xt.system_info()
        assert info["version"] == version("xfoil-turbo") == xt.__version__
        assert not info["cuda_ready"] and info["cpu_threads"] > 0
        foil = xt.Airfoil.naca(2412)
        cfg = xt.PolarConfig(re=1e6, mach=.2)
        angles = [0, 2, 4, 6, 8]
        base = xt.solve_polar(foil, alphas=angles, config=cfg)
        assert base["converged"].all()
        assert abs(base["cl"][2] - .7314) < 5e-4
        assert abs(base["cd"][2] - .00707) < 5e-5
        for backend in ("cpu", "gpu", "hybrid"):
            rows, stats = xt.solve_batch([foil], [(0, cfg, angles)]*3, backend, num_threads=2)
            assert stats.gpu_steps == 0 and len(rows) == 3
            for row in rows:
                assert row["converged"].all()
                np.testing.assert_allclose(row["cl"], base["cl"], rtol=0, atol=5e-4)
                np.testing.assert_allclose(row["cd"], base["cd"], rtol=0, atol=5e-5)
    """, XFOIL_DISABLE_GPU="1")


def test_batch_threads_do_not_change_callers_default(tmp_path):
    installed(tmp_path, """
        import xfoil_turbo as xt
        foil = xt.Airfoil.naca(2412)
        cfg = xt.PolarConfig(re=1e6, mach=.2)
        default_threads = xt.info()["cpu_threads"]
        assert default_threads == 2
        for backend in ("cpu", "gpu", "hybrid"):
            for limit in (1, 0):
                rows, stats = xt.solve_batch([foil], [(0, cfg, [0, 2, 4])]*2, backend,
                                             num_threads=limit)
                assert len(rows) == 2 and stats.gpu_steps == 0
                assert all(p["converged"].all() for p in rows)
                assert xt.info()["cpu_threads"] == default_threads, backend
    """, OMP_NUM_THREADS="2", XFOIL_DISABLE_GPU="1")


def test_explicit_library_override(tmp_path):
    installed(tmp_path, """
        import xfoil_turbo as xt
        try:
            xt.info()
        except FileNotFoundError as exc:
            assert "XFOIL_TURBO_LIB" in str(exc)
        else:
            raise AssertionError("bad override was silently ignored")
    """, XFOIL_TURBO_LIB=str(tmp_path / "missing"), XFOIL_DISABLE_GPU="1")


def test_invalid_parameters(tmp_path):
    installed(tmp_path, """
        import xfoil_turbo as xt
        from unittest import TestCase
        t = TestCase()
        foil = xt.Airfoil.naca(2412)
        cfg = xt.PolarConfig()
        t.assertRaises(ValueError, xt.solve_polar, foil, alphas=[1], cls=[1])
        t.assertRaises(ValueError, xt.solve_batch, [foil], [])
        for sweep in ([], [[2]], [float("inf")], [float("nan")]):
            t.assertRaises(ValueError, xt.solve_polar, foil, alphas=sweep)
            t.assertRaises(ValueError, xt.solve_batch, [foil], [(0, cfg, sweep)])
        for i in (-1, 1):
            t.assertRaises(IndexError, xt.solve_batch, [foil], [(i, cfg, [1])])
    """, XFOIL_DISABLE_GPU="1")


@pytest.mark.skipif(os.environ.get("XFOIL_TEST_REQUIRE_GPU") != "1", reason="optional CUDA hardware")
def test_installed_cuda(tmp_path):
    installed(tmp_path, """
        import xfoil_turbo as xt
        assert xt.info()["cuda_ready"]
        jobs = [(0, xt.PolarConfig(re=1e6, mach=.2), [0, 2, 4, 6, 8])] * 64
        results, stats = xt.solve_batch([xt.Airfoil.naca(2412)], jobs, "gpu")
        assert stats.gpu_steps > 0 and len(results) == len(jobs)
        for p in results:
            assert p["converged"].all()
            assert abs(p["cd"][2] - .00707) < 5e-5
            assert abs(p["cl"][2] - .7314) < 5e-4
    """)
