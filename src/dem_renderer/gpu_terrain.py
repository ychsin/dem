"""GPU terrain package builder and cache manager for real-time WebGL/WebGPU viewing."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image

from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.geo.enu import LocalENU
from dem_renderer.geo.grid_builder import _build_single_layer
from dem_renderer.imagery import OrthophotoSource

GPU_CACHE_VERSION = 2


def _encode_north_up_jpeg(bottom_up_rgb: np.ndarray, quality: int = 90) -> bytes:
    """Flip a bottom-up ENU RGB array to standard North-up top-down JPEG bytes."""
    topdown_rgb = np.ascontiguousarray(np.flipud(bottom_up_rgb))
    im = Image.fromarray(topdown_rgb, mode="RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


@dataclass
class GPUTerrainPackage:
    scene_id: str
    lat0: float
    lon0: float
    alt0: float
    cam_z_enu: float
    x0: float
    y0: float
    x1: float
    y1: float
    z_min: float
    z_max: float
    nx: int
    ny: int
    dx: float
    dy: float
    height_f32: np.ndarray      # shape (ny, nx), float32 true elevation (far)
    texture_rgb: np.ndarray     # shape (tex_ny, tex_nx, 3), uint8 (far)
    r_eff: float
    camera_meta: Dict[str, Any]
    shading_meta: Dict[str, Any]
    # Optional high-resolution nested clipmap layers (near & foreground)
    near_bounds: Optional[Tuple[float, float, float, float]] = None
    near_height_f32: Optional[np.ndarray] = None
    near_texture_rgb: Optional[np.ndarray] = None
    fg_bounds: Optional[Tuple[float, float, float, float]] = None
    fg_texture_rgb: Optional[np.ndarray] = None
    _bytes_cache: Dict[str, bytes] = field(default_factory=dict, repr=False, compare=False)

    def height_bytes(self) -> bytes:
        """Return raw little-endian float32 bytes for WebGL R32F far height texture."""
        if "height" not in self._bytes_cache:
            f32 = np.ascontiguousarray(self.height_f32, dtype=np.float32)
            self._bytes_cache["height"] = f32.tobytes()
        return self._bytes_cache["height"]

    def near_height_bytes(self) -> Optional[bytes]:
        """Return raw little-endian float32 bytes for WebGL R32F near (20m) height texture."""
        if self.near_height_f32 is None:
            return None
        if "near_height" not in self._bytes_cache:
            f32 = np.ascontiguousarray(self.near_height_f32, dtype=np.float32)
            self._bytes_cache["near_height"] = f32.tobytes()
        return self._bytes_cache["near_height"]

    def texture_jpeg_bytes(self, quality: int = 90) -> bytes:
        """Encode far orthophoto texture to North-up JPEG bytes."""
        key = f"tex_{quality}"
        if key not in self._bytes_cache:
            self._bytes_cache[key] = _encode_north_up_jpeg(self.texture_rgb, quality=quality)
        return self._bytes_cache[key]

    def near_texture_jpeg_bytes(self, quality: int = 90) -> Optional[bytes]:
        """Encode near-field high-res orthophoto texture to North-up JPEG bytes."""
        if self.near_texture_rgb is None:
            return None
        key = f"near_tex_{quality}"
        if key not in self._bytes_cache:
            self._bytes_cache[key] = _encode_north_up_jpeg(self.near_texture_rgb, quality=quality)
        return self._bytes_cache[key]

    def fg_texture_jpeg_bytes(self, quality: int = 92) -> Optional[bytes]:
        """Encode foreground ultra-high-res orthophoto texture to North-up JPEG bytes."""
        if self.fg_texture_rgb is None:
            return None
        key = f"fg_tex_{quality}"
        if key not in self._bytes_cache:
            self._bytes_cache[key] = _encode_north_up_jpeg(self.fg_texture_rgb, quality=quality)
        return self._bytes_cache[key]

    def metadata_dict(self) -> Dict[str, Any]:
        """Metadata JSON for WebGL shader setup."""
        out: Dict[str, Any] = {
            "scene_id": self.scene_id,
            "enu_origin": {"lat": self.lat0, "lon": self.lon0, "alt_msl": self.alt0},
            "cam_z_enu": self.cam_z_enu,
            "bounds": {
                "x0": self.x0, "y0": self.y0,
                "x1": self.x1, "y1": self.y1,
                "z_min": self.z_min, "z_max": self.z_max,
                "nx": self.nx, "ny": self.ny,
                "dx": self.dx, "dy": self.dy,
                "tex_nx": int(self.texture_rgb.shape[1]),
                "tex_ny": int(self.texture_rgb.shape[0]),
            },
            "r_eff": self.r_eff,
            "camera": self.camera_meta,
            "shading": self.shading_meta,
        }
        if self.near_bounds is not None:
            nb: Dict[str, Any] = {
                "x0": float(self.near_bounds[0]),
                "y0": float(self.near_bounds[1]),
                "x1": float(self.near_bounds[2]),
                "y1": float(self.near_bounds[3]),
            }
            if self.near_height_f32 is not None:
                nb["nx"] = int(self.near_height_f32.shape[1])
                nb["ny"] = int(self.near_height_f32.shape[0])
            if self.near_texture_rgb is not None:
                nb["tex_nx"] = int(self.near_texture_rgb.shape[1])
                nb["tex_ny"] = int(self.near_texture_rgb.shape[0])
            out["near_bounds"] = nb
        if self.fg_bounds is not None and self.fg_texture_rgb is not None:
            out["fg_bounds"] = {
                "x0": float(self.fg_bounds[0]),
                "y0": float(self.fg_bounds[1]),
                "x1": float(self.fg_bounds[2]),
                "y1": float(self.fg_bounds[3]),
                "tex_nx": int(self.fg_texture_rgb.shape[1]),
                "tex_ny": int(self.fg_texture_rgb.shape[0]),
            }
        return out


def build_gpu_terrain(
    scene_id: str,
    meta: Dict[str, Any],
    registry: DEMRegistry,
    ortho_source: Optional[OrthophotoSource] = None,
    cache_dir: Optional[Path] = None,
    radius_m: float = 45000.0,
    res_m: float = 40.0,
    tex_res_m: float = 22.5,
    near_radius_m: float = 12000.0,
    near_res_m: float = 20.0,
    near_tex_res_m: float = 6.0,
    fg_radius_m: float = 4000.0,
    fg_tex_res_m: float = 2.0,
) -> GPUTerrainPackage:
    """Build or load cached 3-level nested clipmap GPU terrain package."""
    if cache_dir is not None:
        cache_path = cache_dir / f"{scene_id}.gpu_cache.npz"
        if cache_path.exists():
            try:
                pkg = _load_cached_gpu_terrain(scene_id, cache_path, meta)
                if pkg is not None:
                    return pkg
            except Exception:
                pass

    cam = meta.get("camera", {})
    render = meta.get("render", {})

    lat = float(cam.get("lat", 23.4875))
    lon = float(cam.get("lon", 120.9594))
    alt_msl = float(cam.get("altitude_msl_m", 3860.0))
    refraction_k = float(render.get("refraction_k", 0.13))
    enu = LocalENU(lat, lon, refraction_k=refraction_k)

    max_dist = float(render.get("max_distance_m", radius_m))
    r = min(radius_m, max(15000.0, max_dist))
    r = float(np.ceil(r / 360.0) * 360.0)

    x0, y0 = -r, -r
    x1, y1 = r, r

    if ortho_source is None:
        ortho_source = OrthophotoSource.default()

    grid = _build_single_layer(
        enu=enu,
        registry=registry,
        e_min=x0,
        n_min=y0,
        e_max=x1,
        n_max=y1,
        res_m=res_m,
        ortho_source=ortho_source,
        tex_res_m=tex_res_m,
        max_tex_cells_per_axis=4096,
    )

    z_raw = grid.z_raw
    z_min = float(np.nanmin(z_raw))
    z_max = float(np.nanmax(z_raw))

    tex = grid.rgb_texture
    if tex is None:
        tex = np.full((grid.ny, grid.nx, 3), 128, dtype=np.uint8)

    # Near layer: native 20m DEM + 6m/px high-res orthophoto (±12 km)
    r_near = float(np.ceil(min(near_radius_m, r * 0.5) / 120.0) * 120.0)
    nx0, ny0, nx1, ny1 = -r_near, -r_near, r_near, r_near
    grid_near = _build_single_layer(
        enu=enu,
        registry=registry,
        e_min=nx0,
        n_min=ny0,
        e_max=nx1,
        n_max=ny1,
        res_m=near_res_m,
        ortho_source=ortho_source,
        tex_res_m=near_tex_res_m,
        max_tex_cells_per_axis=4096,
    )
    near_h = grid_near.z_raw
    near_tex = grid_near.rgb_texture
    near_bounds = (
        float(nx0),
        float(ny0),
        float(nx0 + (grid_near.nx - 1) * grid_near.dx),
        float(ny0 + (grid_near.ny - 1) * grid_near.dy),
    )

    # Foreground layer: 2.0m/px ultra-sharp orthophoto (±4 km = 8km x 8km)
    r_fg = float(np.ceil(min(fg_radius_m, r_near * 0.5) / 100.0) * 100.0)
    fx0, fy0 = -r_fg, -r_fg
    fg_tex: Optional[np.ndarray] = None
    fg_bounds: Optional[Tuple[float, float, float, float]] = None
    if ortho_source is not None:
        from rasterio.crs import CRS
        from rasterio.transform import Affine
        from rasterio.warp import transform_bounds
        from dem_renderer.dem.base import BBoxWGS84

        span_fg = 2.0 * r_fg
        eff_fg_res = max(float(fg_tex_res_m), span_fg / 4096.0)
        fg_nx = int(np.ceil(span_fg / eff_fg_res)) + 1
        fg_ny = int(np.ceil(span_fg / eff_fg_res)) + 1
        fg_x1_exact = fx0 + (fg_nx - 1) * eff_fg_res
        fg_y1_exact = fy0 + (fg_ny - 1) * eff_fg_res
        dst_crs = CRS.from_proj4(enu.ortho_proj4())
        fg_transform = Affine(
            eff_fg_res, 0.0, fx0 - 0.5 * eff_fg_res,
            0.0, -eff_fg_res, fy0 + (fg_ny - 0.5) * eff_fg_res,
        )
        b_wgs = transform_bounds(
            dst_crs, CRS.from_epsg(4326),
            fx0, fy0, fg_x1_exact, fg_y1_exact, densify_pts=16,
        )
        fg_tex = ortho_source.sample_to_grid(
            dst_shape=(fg_ny, fg_nx),
            dst_transform=fg_transform,
            dst_crs=dst_crs,
            bbox_wgs84=BBoxWGS84(b_wgs[0], b_wgs[1], b_wgs[2], b_wgs[3]),
            target_res_m=eff_fg_res,
        )
        if fg_tex is not None:
            fg_bounds = (float(fx0), float(fy0), float(fg_x1_exact), float(fg_y1_exact))

    shading_meta = {
        "haze_distance_m": float(render.get("haze_distance_m", 110000.0)),
        "haze_density": float(render.get("haze_density", 0.5)),
        "haze_max_opacity": 0.85,
        "haze_color": [0.722, 0.820, 0.922],
        "sky_horizon": [0.741, 0.851, 0.949],
        "sky_zenith": [0.149, 0.380, 0.722],
        "sky_below": [0.639, 0.741, 0.839],
    }

    far_x1_exact = float(x0 + (grid.nx - 1) * grid.dx)
    far_y1_exact = float(y0 + (grid.ny - 1) * grid.dy)

    pkg = GPUTerrainPackage(
        scene_id=scene_id,
        lat0=lat,
        lon0=lon,
        alt0=alt_msl,
        cam_z_enu=alt_msl,
        x0=x0,
        y0=y0,
        x1=far_x1_exact,
        y1=far_y1_exact,
        z_min=z_min,
        z_max=z_max,
        nx=grid.nx,
        ny=grid.ny,
        dx=grid.dx,
        dy=grid.dy,
        height_f32=z_raw,
        texture_rgb=tex,
        r_eff=enu.r_eff,
        camera_meta=cam,
        shading_meta=shading_meta,
        near_bounds=near_bounds,
        near_height_f32=near_h,
        near_texture_rgb=near_tex,
        fg_bounds=fg_bounds,
        fg_texture_rgb=fg_tex,
    )

    if cache_dir is not None:
        try:
            cache_path = cache_dir / f"{scene_id}.gpu_cache.npz"
            save_kw: Dict[str, Any] = {
                "version": np.array([GPU_CACHE_VERSION], dtype=np.int32),
                "height": pkg.height_f32,
                "texture": pkg.texture_rgb,
                "bounds": np.array([
                    pkg.x0, pkg.y0, pkg.x1, pkg.y1,
                    z_min, z_max, grid.nx, grid.ny,
                    grid.dx, grid.dy, enu.r_eff,
                ]),
            }
            if pkg.near_bounds is not None and pkg.near_height_f32 is not None:
                save_kw["near_bounds"] = np.array(pkg.near_bounds, dtype=np.float64)
                save_kw["near_height"] = pkg.near_height_f32
            if pkg.near_texture_rgb is not None:
                save_kw["near_texture"] = pkg.near_texture_rgb
            if pkg.fg_bounds is not None and pkg.fg_texture_rgb is not None:
                save_kw["fg_bounds"] = np.array(pkg.fg_bounds, dtype=np.float64)
                save_kw["fg_texture"] = pkg.fg_texture_rgb
            np.savez_compressed(cache_path, **save_kw)
        except Exception:
            pass

    return pkg


def _load_cached_gpu_terrain(scene_id: str, cache_path: Path, meta: Dict[str, Any]) -> Optional[GPUTerrainPackage]:
    with np.load(cache_path, allow_pickle=False) as d:
        ver = int(d["version"][0]) if "version" in d else 1
        if ver < GPU_CACHE_VERSION:
            return None
        h = d["height"]
        t = d["texture"]
        b = d["bounds"]
        near_bounds = tuple(float(v) for v in d["near_bounds"]) if "near_bounds" in d else None
        near_h = d["near_height"] if "near_height" in d else None
        near_t = d["near_texture"] if "near_texture" in d else None
        fg_bounds = tuple(float(v) for v in d["fg_bounds"]) if "fg_bounds" in d else None
        fg_t = d["fg_texture"] if "fg_texture" in d else None

        cam = meta.get("camera", {})
        render = meta.get("render", {})
        lat = float(cam.get("lat", 23.4875))
        lon = float(cam.get("lon", 120.9594))
        alt_msl = float(cam.get("altitude_msl_m", 3860.0))
        shading_meta = {
            "haze_distance_m": float(render.get("haze_distance_m", 110000.0)),
            "haze_density": float(render.get("haze_density", 0.5)),
            "haze_max_opacity": 0.85,
            "haze_color": [0.722, 0.820, 0.922],
            "sky_horizon": [0.741, 0.851, 0.949],
            "sky_zenith": [0.149, 0.380, 0.722],
            "sky_below": [0.639, 0.741, 0.839],
        }
        return GPUTerrainPackage(
            scene_id=scene_id,
            lat0=lat,
            lon0=lon,
            alt0=alt_msl,
            cam_z_enu=alt_msl,
            x0=float(b[0]),
            y0=float(b[1]),
            x1=float(b[2]),
            y1=float(b[3]),
            z_min=float(b[4]),
            z_max=float(b[5]),
            nx=int(b[6]),
            ny=int(b[7]),
            dx=float(b[8]),
            dy=float(b[9]),
            height_f32=h,
            texture_rgb=t,
            r_eff=float(b[10]),
            camera_meta=cam,
            shading_meta=shading_meta,
            near_bounds=near_bounds,
            near_height_f32=near_h,
            near_texture_rgb=near_t,
            fg_bounds=fg_bounds,
            fg_texture_rgb=fg_t,
        )
