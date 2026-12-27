#!/usr/bin/env python3
"""Cross-platform builder for Noesis-Halo native backends (C++17 core, CUDA/CPU kernels, Rust).

Outputs compiled shared libraries into `o1_engram_retrofit/native/bin/` so PyTorch automatically
picks them up with zero Python-version ABI lock-in (works across Python 3.10–3.14, CPU & CUDA).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN_DIR = ROOT / "o1_engram_retrofit" / "native" / "bin"


def _run(cmd: list[str] | str, *, cwd: Path | None = None, shell: bool = False) -> None:
    print(f"[build] {cmd}")
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, shell=shell, check=True)


def _find_vcvars64() -> str | None:
    for p in (
        r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat",
        r"C:\Program Files\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
    ):
        if Path(p).is_file():
            return p
    return None


def _lib_name(stem: str) -> str:
    if sys.platform == "win32":
        return f"{stem}.dll"
    if sys.platform == "darwin":
        return f"lib{stem}.dylib"
    return f"lib{stem}.so"


def build_cpp_core(run_tests: bool = True) -> None:
    build_dir = ROOT / "cpp" / "build"
    _run([
        "cmake",
        "-S", str(ROOT / "cpp"),
        "-B", str(build_dir),
        f"-DNOESIS_NATIVE_OUT_DIR={BIN_DIR}",
        f"-DNOESIS_BUILD_TESTS={'ON' if run_tests else 'OFF'}",
    ])
    _run(["cmake", "--build", str(build_dir), "--config", "Release", "--parallel"])
    if run_tests:
        exe = build_dir / ("Release/test-noesis-halo.exe" if sys.platform == "win32" else "test-noesis-halo")
        if exe.is_file():
            _run([str(exe)])


def build_kernels(cuda_archs: str = "86;89;120") -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    src = ROOT / "cpp" / "kernels" / "noesis_halo_kernels.cu"
    inc = ROOT / "cpp" / "kernels"
    out = BIN_DIR / _lib_name("noesis_halo_kernels")
    nvcc = shutil.which("nvcc")

    if nvcc:
        gencodes = " ".join(f"-gencode arch=compute_{a},code=sm_{a}" for a in cuda_archs.split(";") if a.strip())
        first_arch = cuda_archs.split(";")[0].strip()
        gencodes += f" -gencode arch=compute_{first_arch},code=compute_{first_arch}"
        if sys.platform == "win32":
            vcvars = _find_vcvars64()
            if not vcvars:
                raise RuntimeError("MSVC vcvars64.bat not found for nvcc build")
            cmd = (
                f'"{vcvars}" && nvcc -O3 -std=c++17 --shared -allow-unsupported-compiler '
                f'-I"{inc}" -Xcompiler "/O2 /openmp /EHsc /MD" {gencodes} "{src}" -o "{out}"'
            )
            _run(cmd, shell=True)
        else:
            cmd = (
                f'nvcc -O3 -std=c++17 --shared -I"{inc}" -Xcompiler "-O3,-fPIC,-fopenmp" '
                f'{gencodes} "{src}" -o "{out}"'
            )
            _run(cmd, shell=True)
    else:
        # CPU-only fallback compilation of the exact same kernel file as C++17
        if sys.platform == "win32":
            vcvars = _find_vcvars64()
            if not vcvars:
                raise RuntimeError("MSVC vcvars64.bat not found for CPU kernel build")
            cmd = f'"{vcvars}" && cl /LD /O2 /openmp /std:c++17 /EHsc /MD /Tp"{src}" /I"{inc}" /Fe:"{out}"'
            _run(cmd, shell=True)
        else:
            cxx = os.environ.get("CXX", "c++")
            _run([cxx, "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp", "-x", "c++", f"-I{inc}", str(src), "-o", str(out)])


def build_rust(run_tests: bool = True) -> None:
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    crate = ROOT / "rust" / "noesis_halo_rust"
    if run_tests:
        _run(["cargo", "test", "--release"], cwd=crate)
    _run(["cargo", "build", "--release"], cwd=crate)
    name = _lib_name("noesis_halo_rust")
    shutil.copy2(crate / "target" / "release" / name, BIN_DIR / name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Noesis-Halo native backends (C++17, CUDA/CPU kernels, Rust)")
    ap.add_argument("--skip-cpp", action="store_true")
    ap.add_argument("--skip-kernels", action="store_true")
    ap.add_argument("--skip-rust", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--cuda-archs", default="86;89;120")
    args = ap.parse_args()

    BIN_DIR.mkdir(parents=True, exist_ok=True)
    if not args.skip_rust:
        build_rust(run_tests=not args.no_tests)
    if not args.skip_cpp:
        build_cpp_core(run_tests=not args.no_tests)
    if not args.skip_kernels:
        build_kernels(cuda_archs=args.cuda_archs)
    print(f"[build] Done. Artifacts in: {BIN_DIR}")


if __name__ == "__main__":
    main()
