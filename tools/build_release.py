"""
Reproducible build script for xfoil-turbo Windows x64 portable binaries:
  - Multi-ISA runtime CPU dispatch: AVX-512F + AVX2+FMA + SSE2 baseline (zero SIGILL on any x86-64 CPU!)
  - Embedded multi-arch CUDA CUBINs (sm_70/75/80/86/89/90/120) + universal compute_75 PTX
  - Fully statically linked MinGW runtime (libstdc++, libgcc, libgomp, libwinpthread) -> zero external DLLs!
"""

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINGW_BIN = Path(os.environ.get("XFOIL_MINGW_BIN", str(ROOT / "toolchains" / "mingw64" / "bin")))
SRC = ROOT / "src"
BUILD = ROOT / "build"
OBJ = BUILD / "obj_portable"


def run(cmd, env):
    print("  >", " ".join(str(x) for x in cmd), flush=True)
    t0 = time.perf_counter()
    res = subprocess.run([str(x) for x in cmd], env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd}")
    print(f"    ok ({time.perf_counter() - t0:.2f}s)", flush=True)


def main():
    t_all = time.perf_counter()
    OBJ.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["PATH"] = f"{MINGW_BIN};{env.get('PATH', '')}"
    gxx = MINGW_BIN / "g++.exe"

    has_embedded = (SRC / "xfoil_cuda_embedded.cpp").exists()
    common = ["-std=c++20", "-O3", "-fopenmp", f"-I{SRC}", "-DXFOIL_USE_DISPATCH", "-DNDEBUG"]
    if has_embedded:
        common.append("-DXFOIL_USE_EMBEDDED_CUDA")

    # 1. Compile 3 ISA-specific compute kernel objects
    units = [
        (SRC / "xfoil_kernels_avx512.cpp", OBJ / "k_avx512.o",
         ["-fvisibility=hidden", "-fvisibility-inlines-hidden", "-march=x86-64",
          "-mavx512f", "-mavx512dq", "-mavx512bw", "-mavx512vl", "-mavx2", "-mfma",
          "-mno-bmi", "-mno-bmi2", "-mno-f16c", "-mno-movbe", "-mno-lzcnt", "-Wa,-muse-unaligned-vector-move"]),
        (SRC / "xfoil_kernels_avx2.cpp", OBJ / "k_avx2.o",
         ["-fvisibility=hidden", "-fvisibility-inlines-hidden", "-march=x86-64",
          "-mavx2", "-mfma",
          "-mno-bmi", "-mno-bmi2", "-mno-f16c", "-mno-movbe", "-mno-lzcnt", "-Wa,-muse-unaligned-vector-move"]),
        (SRC / "xfoil_kernels_base.cpp", OBJ / "k_base.o",
         ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma"]),
        # 2. Compile dispatcher, CLI, and C API strictly as pure x86-64 SSE2!
        (SRC / "xfoil_dispatch.cpp", OBJ / "dispatch.o",
         ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma"]),
        (SRC / "xfoil_cli.cpp", OBJ / "cli.o",
         ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma"]),
        (SRC / "xfoil_capi.cpp", OBJ / "capi.o",
         ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma"]),
    ]
    if has_embedded:
        units.append(
            (SRC / "xfoil_cuda_embedded.cpp", OBJ / "cuda_emb.o",
             ["-march=x86-64", "-mno-avx", "-mno-avx2", "-mno-fma"])
        )

    max_hdr_mtime = max(p.stat().st_mtime for p in SRC.glob("*.hpp"))
    for src_f, obj_f, extra in units:
        need_mtime = src_f.stat().st_mtime if obj_f.name == "cuda_emb.o" else max(src_f.stat().st_mtime, max_hdr_mtime)
        if obj_f.exists() and obj_f.stat().st_mtime >= need_mtime and "--rebuild" not in sys.argv:
            print(f"  > [cached] {obj_f.name}", flush=True)
            continue
        run([gxx, *common, *extra, "-c", src_f, "-o", obj_f], env)

    # Baseline objects MUST be linked BEFORE AVX2 and AVX-512 objects (ascending ISA order)
    # so every shared COMDAT template/inline instantiation (e.g. std::vector, SolverState)
    # resolves to the SSE2 baseline copy on both ELF and PE/COFF.
    shared_objs = [OBJ / "dispatch.o", OBJ / "k_base.o", OBJ / "k_avx2.o", OBJ / "k_avx512.o"]
    if has_embedded:
        shared_objs.append(OBJ / "cuda_emb.o")
    static_link_flags = [
        "-static",
        "-static-libgcc",
        "-static-libstdc++",
        "-fopenmp",
        "-lstdc++",
        "-lgomp",
        "-lpthread",
    ]

    # 3. Link standalone xfoil_turbo.exe
    exe_out = BUILD / "xfoil_turbo.exe"
    run([gxx, "-O3", "-fopenmp", OBJ / "cli.o", *shared_objs, "-o", exe_out, *static_link_flags], env)

    # 4. Link standalone libxfoil_turbo.dll
    dll_out = BUILD / "libxfoil_turbo.dll"
    run([gxx, "-O3", "-fopenmp", "-shared", OBJ / "capi.o", *shared_objs, "-o", dll_out, *static_link_flags], env)

    # 5. Verify ZERO external MinGW DLL dependencies via objdump!
    objdump = MINGW_BIN / "objdump.exe"
    for bin_f in (exe_out, dll_out):
        out = subprocess.check_output([str(objdump), "-p", str(bin_f)], env=env, text=True, errors="ignore")
        dlls = [line.strip().split()[-1] for line in out.splitlines() if "DLL Name:" in line]
        print(f"  [{bin_f.name}] size={bin_f.stat().st_size/1e6:.2f} MB  DLLs={dlls}")
        bad = [d for d in dlls if any(k in d.lower() for k in ("gcc", "stdc++", "gomp", "winpthread", "nvrtc", "libdl"))]
        if bad:
            raise RuntimeError(f"Unexpected external DLL dependency in {bin_f.name}: {bad}")

    # 6. Verify ZERO AVX/AVX2/AVX-512 instructions leaked into baseline objects!
    for base_obj in (OBJ / "dispatch.o", OBJ / "cli.o", OBJ / "capi.o", OBJ / "k_base.o"):
        dis = subprocess.check_output([str(objdump), "-d", str(base_obj)], env=env, text=True, errors="ignore")
        bad_insns = [ln for ln in dis.splitlines() if ("%ymm" in ln or "%zmm" in ln)]
        if bad_insns:
            raise RuntimeError(f"AVX/AVX-512 instruction leaked into {base_obj.name}: {bad_insns[:5]}")
        print(f"  [{base_obj.name}] ISA hygiene check PASS (0 ymm/zmm instructions)")

    # Also verify k_avx2.o has ZERO AVX-512 (%zmm) or BMI/BMI2 instructions, and k_avx512.o has ZERO BMI/BMI2!
    bmi_ops = ("shlx", "shrx", "sarx", "bzhi", "andn", "rorx", "mulx", "pdep", "pext", "bextr", "blsi", "blsmsk", "blsr")
    dis_avx2 = subprocess.check_output([str(objdump), "-d", str(OBJ / "k_avx2.o")], env=env, text=True, errors="ignore")
    bad_zmm = [ln for ln in dis_avx2.splitlines() if ("%zmm" in ln or "{k" in ln or any(f"\t{op}" in ln or f" {op} " in ln for op in bmi_ops))]
    if bad_zmm:
        raise RuntimeError(f"Unchecked AVX-512/BMI instruction leaked into k_avx2.o: {bad_zmm[:5]}")
    print("  [k_avx2.o] ISA hygiene check PASS (0 zmm/BMI/BMI2 instructions)")

    dis_512 = subprocess.check_output([str(objdump), "-d", str(OBJ / "k_avx512.o")], env=env, text=True, errors="ignore")
    bad_512 = [ln for ln in dis_512.splitlines() if any(f"\t{op}" in ln or f" {op} " in ln for op in bmi_ops)]
    if bad_512:
        raise RuntimeError(f"Unchecked BMI/BMI2 instruction leaked into k_avx512.o: {bad_512[:5]}")
    print("  [k_avx512.o] ISA hygiene check PASS (0 BMI/BMI2 instructions)")

    # 7. Final-binary COMDAT VEX/EVEX leak audit: ensure ZERO EVEX (0x62/%zmm) outside *avx512*
    #    and ZERO VEX/EVEX (0xC4/0xC5/0x62/%ymm/%zmm) outside *avx2*/*avx512* in linked outputs!
    for bin_f in (exe_out, dll_out):
        dis_bin = subprocess.check_output([str(objdump), "-d", "-C", str(bin_f)], env=env, text=True, errors="replace")
        cur_fn = ""
        bad_evex = []
        bad_vex = []
        for ln in dis_bin.splitlines():
            if ln.endswith(">:"):
                cur_fn = ln
                continue
            parts = ln.split("\t")
            if len(parts) < 3:
                continue
            hex_bytes = parts[1].strip().split()
            asm = parts[2].strip()
            if not hex_bytes or asm.startswith("(bad)") or asm.startswith(".byte"):
                continue
            b0 = hex_bytes[0].lower()
            is_evex = (b0 == "62") or ("%zmm" in asm)
            is_vex = (b0 in ("c4", "c5")) or ("%ymm" in asm)
            fn_l = cur_fn.lower()
            if is_evex and "avx512" not in fn_l:
                bad_evex.append(f"{cur_fn} :: {ln.strip()}")
            if (is_vex or is_evex) and ("avx512" not in fn_l and "avx2" not in fn_l):
                bad_vex.append(f"{cur_fn} :: {ln.strip()}")
        if bad_evex or bad_vex:
            raise RuntimeError(f"Final-binary COMDAT ISA leak in {bin_f.name}: evex={bad_evex[:3]} vex={bad_vex[:3]}")
        print(f"  [{bin_f.name}] Final-binary VEX/EVEX COMDAT hygiene check PASS (0 leaked instructions)")

    print(f"Portable build complete in {time.perf_counter() - t_all:.2f}s!", flush=True)


if __name__ == "__main__":
    main()
