"""Check exactly one source archive and its platform-specific wheel before installation."""
from email.parser import BytesParser
from pathlib import Path
import sys
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]


# The windows-6.99 kernels are compiled on first use from the solver's own headers.
STRICT = {"xfoil_turbo/xfoil_" + n for n in (
    "cuda_strict.cuh", "cuda_std.hpp", "cuda_strict_abi.hpp", "types.hpp", "math_strict.hpp", "spline.hpp", "linalg.hpp",
    "panel.hpp", "bl.hpp", "closures_strict.hpp", "blsys_strict.hpp", "blsolv.hpp", "march_strict.hpp",
    "iterate_strict.hpp", "solver.hpp")}


def main(folder):
    archive, = folder.glob("*.tar.gz")
    wheel, = folder.glob("*.whl")
    with tarfile.open(archive) as src:
        files = {p.name.split("/", 1)[1] for p in src if p.isfile()}
        assert {"CMakeLists.txt", "python/CMakeLists.txt", "python/xfoil_turbo.py",
                "src/xfoil_cuda_kernels.cuh", "src/xfoil_capi.cpp", "LICENSE",
                "NOTICE", "pyproject.toml", "tests/gold/gold_reference.json"} <= files
        for name in files:
            parts = Path(name).parts
            assert not ({"AGENTS.md", ".github", "build", "dist", ".git", "toolchains",
                         "third_party", "deliveries", "..", "__pycache__"} & set(parts)), name
            assert not any(part.startswith(".env") for part in parts), name
            assert not name.endswith((".dll", ".exe", ".so", ".cubin", ".pyc", ".o")), name
    native = "libxfoil_turbo." + ("dll" if sys.platform == "win32" else "so")
    with zipfile.ZipFile(wheel) as whl:
        names = whl.namelist()
        assert len(set(names)) == len(names)
        metadata, = [p for p in names if p.endswith(".dist-info/METADATA")]
        prefix = metadata.rsplit("/", 1)[0] + "/"
        payload = {n for n in names if not n.startswith(prefix)}
        assert payload == {"xfoil_turbo/__init__.py", "xfoil_turbo/" + native,
                           "xfoil_turbo/xfoil_cuda_kernels.cuh"} | STRICT, payload
        assert "Root-Is-Purelib: false" in whl.read(prefix + "WHEEL").decode()
        meta = BytesParser().parsebytes(whl.read(metadata))
        assert meta["License-Expression"] == "GPL-3.0-or-later"
        assert meta["Name"] == "xfoil-turbo" and meta["Version"] == "1.2.0+gig8"
        assert "Repository, https://github.com/yuntu-aviation/xfoil-turbo" in meta.get_all("Project-URL", [])
        for doc in ("LICENSE", "NOTICE"):
            assert whl.read(prefix + "licenses/" + doc).splitlines() == (ROOT / doc).read_bytes().splitlines()
    print(archive.name, wheel.name, "verified")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    main(Path(sys.argv[1]))
