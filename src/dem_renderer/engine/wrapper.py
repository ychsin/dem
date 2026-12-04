"""Python ctypes wrapper around the C++ OpenMP heightfield ray tracer."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from dem_renderer.engine.build import ensure_built
from dem_renderer.geo.grid_builder import ENUHeightGrid


class _CGridInput(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("x0", ctypes.c_double),
        ("y0", ctypes.c_double),
        ("dx", ctypes.c_double),
        ("dy", ctypes.c_double),
        ("z_curved", ctypes.POINTER(ctypes.c_float)),
        ("z_raw", ctypes.POINTER(ctypes.c_float)),
    ]


@dataclass
class TraceResult:
    """Per-pixel ray tracing output in Local ENU space."""

    hit: np.ndarray        # (H, W) uint8 (1=terrain, 0=sky)
    enu_e: np.ndarray      # (H, W) float32
    enu_n: np.ndarray      # (H, W) float32
    enu_zc: np.ndarray     # (H, W) float32 (curvature-adjusted z)
    distance: np.ndarray   # (H, W) float32 (slant distance in meters)
    normal: np.ndarray     # (H, W, 3) float32 (smooth unit terrain normal)


_LIB: ctypes.CDLL | None = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib_path = ensure_built()
        lib = ctypes.CDLL(str(lib_path))
        lib.trace_rays_batch.argtypes = [
            ctypes.POINTER(_CGridInput),
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.trace_rays_batch.restype = None
        _LIB = lib
    return _LIB


def trace_scene(
    grids: Sequence[ENUHeightGrid],
    origin_enu: tuple[float, float, float],
    ray_dirs: np.ndarray,
    t_min: float = 1.0,
    t_max: float = 120_000.0,
) -> TraceResult:
    """Trace all pixel rays through nested ENU grids using C++ OpenMP engine."""
    if not grids:
        raise ValueError("At least one ENUHeightGrid is required.")

    ray_dirs = np.ascontiguousarray(ray_dirs, dtype=np.float64)
    h, w, c = ray_dirs.shape
    if c != 3:
        raise ValueError(f"ray_dirs must have shape (H, W, 3), got {ray_dirs.shape}")

    c_grids = (_CGridInput * len(grids))()
    keep_refs: List[np.ndarray] = []
    for i, g in enumerate(grids):
        zc = np.ascontiguousarray(g.z_curved, dtype=np.float32)
        zr = np.ascontiguousarray(g.z_raw, dtype=np.float32)
        keep_refs.extend([zc, zr])
        c_grids[i] = _CGridInput(
            nx=g.nx,
            ny=g.ny,
            x0=g.x0,
            y0=g.y0,
            dx=g.dx,
            dy=g.dy,
            z_curved=zc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            z_raw=zr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

    out_hit = np.zeros((h, w), dtype=np.uint8)
    out_e = np.full((h, w), np.nan, dtype=np.float32)
    out_n = np.full((h, w), np.nan, dtype=np.float32)
    out_zc = np.full((h, w), np.nan, dtype=np.float32)
    out_dist = np.full((h, w), np.nan, dtype=np.float32)
    out_norm = np.zeros((h, w, 3), dtype=np.float32)

    lib = _get_lib()
    lib.trace_rays_batch(
        c_grids,
        len(grids),
        float(origin_enu[0]),
        float(origin_enu[1]),
        float(origin_enu[2]),
        ray_dirs.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(w),
        int(h),
        float(t_min),
        float(t_max),
        out_hit.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_e.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_n.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_zc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_dist.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out_norm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )

    return TraceResult(
        hit=out_hit,
        enu_e=out_e,
        enu_n=out_n,
        enu_zc=out_zc,
        distance=out_dist,
        normal=out_norm,
    )
