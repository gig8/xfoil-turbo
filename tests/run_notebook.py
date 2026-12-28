"""Validate and replay the example against an installed wheel without a network install."""
import os
from pathlib import Path

import nbformat

if not __debug__:
    raise SystemExit("Run with assertions enabled")

path = Path(__file__).resolve().parents[1] / "notebooks/xfoil_turbo_colab_demo.ipynb"
notebook = nbformat.read(path, as_version=4)
nbformat.validate(notebook)
os.environ["XFOIL_DEMO_USE_INSTALLED"] = "1"
scope = {"__name__": "__main__"}
for cell in notebook.cells:
    if cell.cell_type == "code":
        assert not cell.outputs and cell.execution_count is None
        exec(compile(cell.source, f"{path.name}#{cell.id}", "exec"), scope)
if os.getenv("XFOIL_TEST_REQUIRE_GPU") == "1":
    assert scope["stats"].gpu_steps > 0
if os.getenv("XFOIL_DISABLE_GPU") == "1":
    assert not scope["device"]["cuda_ready"] and scope["stats"].gpu_steps == 0
