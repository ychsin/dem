"""Builds nested (Near/Far LOD) local ENU elevation grids with Earth curvature applied."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine
from rasterio.warp import transform_bounds

from dem_renderer.camera import CameraSpec, horizontal_fov_span_deg
from dem_renderer.dem.base import BBoxWGS84
from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.geo.enu import LocalENU, frustum_enu_bounds

if TYPE_CHECKING:
    from dem_renderer.imagery import OrthophotoSource


@dataclass
class ENUHeightGrid:
    """Regular 2D elevation grid in Local ENU (bottom-up: iy=0 is y0/South, ix=0 is x0/West)."""

    x0: float
    y0: float
    dx: float
    dy: float
    z_raw: np.ndarray      # shape (ny, nx), float32, true elevation (m)
    z_curved: np.ndarray   # shape (ny, nx), float32, curvature+refraction adjusted (m)
    valid: np.ndarray      # shape (ny, nx), bool
    sources_used: List[str]
    rgb_texture: Optional[np.ndarray] = None  # shape (ny, nx, 3), uint8

    @property
    def ny(self) -> int:
        return int(self.z_curved.shape[0])

    @property
    def nx(self) -> int:
        return int(self.z_curved.shape[1])

    def sample_raw_elevation(self, e: float, n: float) -> float:
        """Bilinearly sample true (uncurved) elevation at ENU (e, n)."""
        fx = (e - self.x0) / self.dx
        fy = (n - self.y0) / self.dy
        ix = int(np.floor(fx))
        iy = int(np.floor(fy))
        if ix < 0 or iy < 0 or ix >= self.nx - 1 or iy >= self.ny - 1:
            return float("nan")
        tx = fx - ix
        ty = fy - iy
        z00 = float(self.z_raw[iy, ix])
        z10 = float(self.z_raw[iy, ix + 1])
        z01 = float(self.z_raw[iy + 1, ix])
        z11 = float(self.z_raw[iy + 1, ix + 1])
        return (
            z00 * (1.0 - tx) * (1.0 - ty)
            + z10 * tx * (1.0 - ty)
            + z01 * (1.0 - tx) * ty
            + z11 * tx * ty
        )

    def sample_texture_batch(self, es: np.ndarray, ns: np.ndarray) -> np.ndarray:
        """Bilinearly sample RGB texture in [0, 1] for array of ENU (e, n) points.

        Returns:
            rgb: float32 array of shape (len(es), 3)
        """
        n_pts = len(es)
        if self.rgb_texture is None:
            return np.full((n_pts, 3), 0.5, dtype=np.float32)
        if n_pts == 0:
            return np.empty((0, 3), dtype=np.float32)

        tex_ny, tex_nx = self.rgb_texture.shape[:2]
        total_span_x = (self.nx - 1) * self.dx
        total_span_y = (self.ny - 1) * self.dy
        tex_dx = total_span_x / max(1, tex_nx - 1)
        tex_dy = total_span_y / max(1, tex_ny - 1)

        fx = np.clip((es - self.x0) / tex_dx, 0.0, float(tex_nx - 1) - 1e-4)
        fy = np.clip((ns - self.y0) / tex_dy, 0.0, float(tex_ny - 1) - 1e-4)
        ix0 = fx.astype(np.int64)
        iy0 = fy.astype(np.int64)
        ix1 = np.minimum(ix0 + 1, tex_nx - 1)
        iy1 = np.minimum(iy0 + 1, tex_ny - 1)
        tx = (fx - ix0)[:, None].astype(np.float32)
        ty = (fy - iy0)[:, None].astype(np.float32)

        tex = self.rgb_texture.astype(np.float32) * (1.0 / 255.0)
        c00 = tex[iy0, ix0]
        c10 = tex[iy0, ix1]
        c01 = tex[iy1, ix0]
        c11 = tex[iy1, ix1]

        return (
            c00 * (1.0 - tx) * (1.0 - ty)
            + c10 * tx * (1.0 - ty)
            + c01 * (1.0 - tx) * ty
            + c11 * tx * ty
        )


def _build_single_layer(
    enu: LocalENU,
    registry: DEMRegistry,
    e_min: float,
    n_min: float,
    e_max: float,
    n_max: float,
    res_m: float,
    max_cells_per_axis: int = 2400,
    fill_nodata_zero: bool = True,
    ortho_source: Optional[OrthophotoSource] = None,
    tex_res_m: Optional[float] = None,
    max_tex_cells_per_axis: int = 4096,
) -> ENUHeightGrid:
    span_x = max(res_m * 4.0, e_max - e_min)
    span_y = max(res_m * 4.0, n_max - n_min)

    # Cap resolution so node count (intervals + 1) strictly stays <= max_cells_per_axis
    max_intervals = max(1, max_cells_per_axis - 1)
    eff_res = max(res_m, span_x / max_intervals, span_y / max_intervals)
    nx = min(max_cells_per_axis, int(np.ceil(span_x / eff_res - 1e-9)) + 1)
    ny = min(max_cells_per_axis, int(np.ceil(span_y / eff_res - 1e-9)) + 1)
    dx = eff_res
    dy = eff_res

    # Node (ix=0..nx-1, iy=0..ny-1) has center (x0 + ix*dx, y0 + iy*dy).
    # In rasterio (top-down), row 0 is iy = ny-1 -> center y = y0 + (ny-1)*dy.
    dst_crs = CRS.from_proj4(enu.ortho_proj4())
    dst_transform = Affine(dx, 0.0, e_min - 0.5 * dx, 0.0, -dy, n_min + (ny - 0.5) * dy)

    b_wgs = transform_bounds(
        dst_crs,
        CRS.from_epsg(4326),
        e_min,
        n_min,
        e_min + (nx - 1) * dx,
        n_min + (ny - 1) * dy,
        densify_pts=16,
    )
    bbox = BBoxWGS84(b_wgs[0], b_wgs[1], b_wgs[2], b_wgs[3])

    raster_elev, raster_valid, used = registry.sample_merged(
        dst_shape=(ny, nx),
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        bbox_wgs84=bbox,
        target_res_m=eff_res,
    )

    # Flip vertically to bottom-up ENU array: iy=0 is South (y0), iy=ny-1 is North
    z_raw = np.ascontiguousarray(np.flipud(raster_elev), dtype=np.float32)
    valid = np.ascontiguousarray(np.flipud(raster_valid), dtype=bool)

    if fill_nodata_zero:
        z_raw = np.where(valid, z_raw, np.float32(0.0))

    # Apply Earth curvature + refraction drop
    es = (e_min + np.arange(nx, dtype=np.float64) * dx)[None, :]
    ns = (n_min + np.arange(ny, dtype=np.float64) * dy)[:, None]
    drop = enu.curvature_drop(es, ns).astype(np.float32)
    z_curved = np.ascontiguousarray(z_raw - drop, dtype=np.float32)
    if not fill_nodata_zero:
        z_curved = np.where(valid, z_curved, np.float32(np.nan))

    rgb_texture = None
    if ortho_source is not None:
        target_tex_res = float(tex_res_m) if tex_res_m is not None else float(eff_res)
        max_tex_intervals = max(1, max_tex_cells_per_axis - 1)
        eff_tex_res = max(target_tex_res, span_x / max_tex_intervals, span_y / max_tex_intervals)
        tex_nx = min(max_tex_cells_per_axis, int(np.ceil(span_x / eff_tex_res - 1e-9)) + 1)
        tex_ny = min(max_tex_cells_per_axis, int(np.ceil(span_y / eff_tex_res - 1e-9)) + 1)
        tex_transform = Affine(
            eff_tex_res, 0.0, e_min - 0.5 * eff_tex_res,
            0.0, -eff_tex_res, n_min + (tex_ny - 0.5) * eff_tex_res,
        )
        rgb_texture = ortho_source.sample_to_grid(
            dst_shape=(tex_ny, tex_nx),
            dst_transform=tex_transform,
            dst_crs=dst_crs,
            bbox_wgs84=bbox,
            target_res_m=eff_tex_res,
        )

    return ENUHeightGrid(
        x0=float(e_min),
        y0=float(n_min),
        dx=float(dx),
        dy=float(dy),
        z_raw=z_raw,
        z_curved=z_curved,
        valid=valid,
        sources_used=used,
        rgb_texture=rgb_texture,
    )


def build_nested_grids(
    cam: CameraSpec,
    enu: LocalENU,
    registry: DEMRegistry,
    max_distance_m: float = 75_000.0,
    near_distance_m: float = 28_000.0,
    near_res_m: float = 20.0,
    far_res_m: float = 60.0,
    fill_nodata_zero: bool = True,
    ortho_source: Optional[OrthophotoSource] = None,
    near_tex_res_m: Optional[float] = None,
    far_tex_res_m: Optional[float] = None,
    fg_distance_m: Optional[float] = None,
) -> List[ENUHeightGrid]:
    """Build nested ENU grids (finest first) covering the camera frustum."""
    span_deg = horizontal_fov_span_deg(cam)
    grids: List[ENUHeightGrid] = []

    # 3-tier LOD when high-resolution foreground texture (<= 2.2m) is requested
    has_ultra_fg = (
        ortho_source is not None
        and near_tex_res_m is not None
        and near_tex_res_m <= 2.2
        and max_distance_m >= 7000.0
    )

    if has_ultra_fg:
        fg_r = min(float(fg_distance_m or 5000.0), near_distance_m * 0.4)
        b_fg = frustum_enu_bounds(cam.azimuth_deg, span_deg, fg_r, margin_m=max(400.0, near_res_m * 10))
        grids.append(
            _build_single_layer(
                enu, registry, *b_fg, res_m=near_res_m, fill_nodata_zero=fill_nodata_zero,
                ortho_source=ortho_source, tex_res_m=near_tex_res_m
            )
        )
        mid_tex_res = max(3.5, near_tex_res_m * 2.5)
        b_near = frustum_enu_bounds(cam.azimuth_deg, span_deg, near_distance_m, margin_m=max(600.0, near_res_m * 15))
        grids.append(
            _build_single_layer(
                enu, registry, *b_near, res_m=near_res_m, fill_nodata_zero=fill_nodata_zero,
                ortho_source=ortho_source, tex_res_m=mid_tex_res
            )
        )
        b_far = frustum_enu_bounds(cam.azimuth_deg, span_deg, max_distance_m, margin_m=max(1000.0, far_res_m * 10))
        grids.append(
            _build_single_layer(
                enu, registry, *b_far, res_m=far_res_m, fill_nodata_zero=fill_nodata_zero,
                ortho_source=ortho_source, tex_res_m=far_tex_res_m
            )
        )
        return grids

    if max_distance_m <= near_distance_m * 1.15:
        b = frustum_enu_bounds(cam.azimuth_deg, span_deg, max_distance_m, margin_m=max(500.0, near_res_m * 10))
        grids.append(
            _build_single_layer(
                enu, registry, *b, res_m=near_res_m, fill_nodata_zero=fill_nodata_zero,
                ortho_source=ortho_source, tex_res_m=near_tex_res_m
            )
        )
        return grids

    # Standard 2-tier LOD
    b_near = frustum_enu_bounds(
        cam.azimuth_deg, span_deg, near_distance_m, margin_m=max(600.0, near_res_m * 15)
    )
    grids.append(
        _build_single_layer(
            enu, registry, *b_near, res_m=near_res_m, fill_nodata_zero=fill_nodata_zero,
            ortho_source=ortho_source, tex_res_m=near_tex_res_m
        )
    )

    b_far = frustum_enu_bounds(
        cam.azimuth_deg, span_deg, max_distance_m, margin_m=max(1000.0, far_res_m * 10)
    )
    grids.append(
        _build_single_layer(
            enu, registry, *b_far, res_m=far_res_m, fill_nodata_zero=fill_nodata_zero,
            ortho_source=ortho_source, tex_res_m=far_tex_res_m
        )
    )
    return grids
