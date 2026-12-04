"""GPU terrain package builder and cache manager for real-time WebGL/WebGPU viewing."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from PIL import Image

from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.geo.enu import LocalENU
from dem_renderer.geo.grid_builder import _build_single_layer
from dem_renderer.imagery import OrthophotoSource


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
    height_f32: np.ndarray      # shape (ny, nx), float32 true elevation
    texture_rgb: np.ndarray     # shape (tex_ny, tex_nx, 3), uint8
    r_eff: float
    camera_meta: Dict[str, Any]
    shading_meta: Dict[str, Any]

    def height_bytes(self) -> bytes:
        """Return raw little-endian float32 bytes for WebGL R32F texture."""
        f32 = np.ascontiguousarray(self.height_f32, dtype=np.float32)
        return f32.tobytes()

    def texture_jpeg_bytes(self, quality: int = 85) -> bytes:
        """Encode texture to optimized JPEG bytes for fast browser transmission.

        Note: self.texture_rgb is stored as a bottom-up array (iy=0 is South, iy=ny-1 is North)
        matching ENU coordinate indexing. In standard image files and browser <img> elements,
        row 0 is the top of the image (North). We flip vertically with np.flipud so that the
        JPEG is a standard North-up image. When uploaded in WebGL with UNPACK_FLIP_Y_WEBGL=true,
        texture coordinate v=0 correctly maps to South (iy=0, u_bounds.y) and v=1 maps to
        North (iy=ny-1, u_bounds.w), aligning perfectly with heightfield raymarching.
        """
        topdown_rgb = np.ascontiguousarray(np.flipud(self.texture_rgb))
        im = Image.fromarray(topdown_rgb, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality, optimize=True)
        return buf.getvalue()

    def metadata_dict(self) -> Dict[str, Any]:
        """Metadata JSON for WebGL shader setup."""
        return {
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


def build_gpu_terrain(
    scene_id: str,
    meta: Dict[str, Any],
    registry: DEMRegistry,
    ortho_source: Optional[OrthophotoSource] = None,
    cache_dir: Optional[Path] = None,
    radius_m: float = 45000.0,
    res_m: float = 40.0,
    tex_res_m: float = 25.0,
) -> GPUTerrainPackage:
    """Build or load cached GPU terrain package for real-time WebGL/WebGPU viewing."""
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
    # Snap radius to a multiple of 200m so both res_m (40m) and tex_res_m (25m)
    # divide 2*r evenly with identical exact outer boundaries.
    r = float(np.ceil(r / 200.0) * 200.0)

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
    )

    z_raw = grid.z_raw
    z_min = float(np.nanmin(z_raw))
    z_max = float(np.nanmax(z_raw))

    tex = grid.rgb_texture
    if tex is None:
        tex = np.full((grid.ny, grid.nx, 3), 128, dtype=np.uint8)

    shading_meta = {
        "haze_distance_m": float(render.get("haze_distance_m", 110000.0)),
        "haze_density": float(render.get("haze_density", 0.5)),
        "haze_max_opacity": 0.85,
        "haze_color": [0.722, 0.820, 0.922],
        "sky_horizon": [0.741, 0.851, 0.949],
        "sky_zenith": [0.149, 0.380, 0.722],
        "sky_below": [0.639, 0.741, 0.839],
    }

    pkg = GPUTerrainPackage(
        scene_id=scene_id,
        lat0=lat,
        lon0=lon,
        alt0=alt_msl,
        cam_z_enu=alt_msl,
        x0=x0,
        y0=y0,
        x1=x1,
        y1=y1,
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
    )

    if cache_dir is not None:
        try:
            cache_path = cache_dir / f"{scene_id}.gpu_cache.npz"
            np.savez_compressed(
                cache_path,
                height=pkg.height_f32,
                texture=pkg.texture_rgb,
                bounds=np.array([x0, y0, x1, y1, z_min, z_max, grid.nx, grid.ny, grid.dx, grid.dy, enu.r_eff]),
            )
        except Exception:
            pass

    return pkg


def _load_cached_gpu_terrain(scene_id: str, cache_path: Path, meta: Dict[str, Any]) -> Optional[GPUTerrainPackage]:
    with np.load(cache_path, allow_pickle=False) as d:
        h = d["height"]
        t = d["texture"]
        b = d["bounds"]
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
        )
