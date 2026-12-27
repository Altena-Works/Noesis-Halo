"""Cross-platform native shared library loader for Noesis-Halo (C++17 core, CUDA/CPU kernels, Rust)."""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

_NATIVE_DIR = Path(__file__).resolve().parent
_BIN_DIR = _NATIVE_DIR / "bin"
_REPO_ROOT = _NATIVE_DIR.parents[1]

_CUDA_DIR_ADDED = False


def native_disabled() -> bool:
    return os.environ.get("NOESIS_HALO_DISABLE_NATIVE", "").strip().lower() in {"1", "true", "yes"}


def _ensure_windows_dll_dirs() -> None:
    global _CUDA_DIR_ADDED
    if _CUDA_DIR_ADDED or sys.platform != "win32":
        return
    _CUDA_DIR_ADDED = True
    add_dir = getattr(os, "add_dll_directory", None)
    if add_dir is None:
        return
    candidates: list[Path] = []
    if _BIN_DIR.is_dir():
        candidates.append(_BIN_DIR)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
        candidates.append(Path(cuda_path) / "bin" / "x64")
    nv_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if nv_root.is_dir():
        for ver in sorted(nv_root.iterdir(), reverse=True):
            candidates.append(ver / "bin")
            candidates.append(ver / "bin" / "x64")
    for p in candidates:
        if p.is_dir():
            try:
                add_dir(str(p))
            except OSError:
                pass


def _lib_filenames(stem: str) -> list[str]:
    if sys.platform == "win32":
        return [f"{stem}.dll", f"lib{stem}.dll"]
    if sys.platform == "darwin":
        return [f"lib{stem}.dylib", f"{stem}.dylib"]
    return [f"lib{stem}.so", f"{stem}.so"]


def find_native_library(stem: str) -> Path | None:
    names = _lib_filenames(stem)
    search_dirs = [
        _BIN_DIR,
        _REPO_ROOT / "cpp" / "build" / "Release",
        _REPO_ROOT / "cpp" / "build",
        _REPO_ROOT / "rust" / "noesis_halo_rust" / "target" / "release",
    ]
    for d in search_dirs:
        if not d.is_dir():
            continue
        for name in names:
            p = d / name
            if p.is_file():
                return p
    return None


def load_native_library(stem: str) -> tuple[ctypes.CDLL | None, Path | None]:
    if native_disabled():
        return None, None
    _ensure_windows_dll_dirs()
    path = find_native_library(stem)
    if path is None:
        return None, None
    try:
        return ctypes.CDLL(str(path)), path
    except OSError:
        return None, path
