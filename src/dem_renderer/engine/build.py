"""Builds the C++17 + OpenMP raytracer shared library (libraytracer.so)."""

from __future__ import annotations

import subprocess
from pathlib import Path

ENGINE_DIR = Path(__file__).resolve().parent
SRC_FILE = ENGINE_DIR / "raytracer.cpp"
LIB_FILE = ENGINE_DIR / "libraytracer.so"


def ensure_built(force: bool = False) -> Path:
    """Compile libraytracer.so if missing or older than raytracer.cpp."""
    if not force and LIB_FILE.exists():
        if LIB_FILE.stat().st_mtime >= SRC_FILE.stat().st_mtime:
            return LIB_FILE

    cmd = [
        "g++",
        "-std=c++17",
        "-O3",
        "-fopenmp",
        "-fPIC",
        "-shared",
        "-march=native",
        str(SRC_FILE),
        "-o",
        str(LIB_FILE),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to compile {SRC_FILE}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    return LIB_FILE


if __name__ == "__main__":
    p = ensure_built(force=True)
    print(f"Built {p}")
