"""End-to-end rendering pipeline: DEM grid -> ray tracing -> geodetic mapping -> shading."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from dem_renderer.camera import (
    CameraSpec,
    enu_dir_to_az_el_deg,
    generate_ray_directions_rows,
)
from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.engine.wrapper import trace_scene
from dem_renderer.geo.enu import LocalENU
from dem_renderer.geo.grid_builder import ENUHeightGrid, build_nested_grids
from dem_renderer.imagery import OrthophotoSource
from dem_renderer.io_format import SceneBundle
from dem_renderer.shading import ShadingConfig, shade_scene
from dem_renderer.water import WaterMask


@dataclass
class RenderOptions:
    max_distance_m: float = 100_000.0
    near_distance_m: float = 28_000.0
    near_res_m: float = 20.0
    far_res_m: float = 60.0
    refraction_k: float = 0.13
    t_min_m: float = 1.0
    fill_nodata_zero: bool = True
    shading: ShadingConfig = field(default_factory=ShadingConfig)


def render_from_grids(
    cam: CameraSpec,
    enu: LocalENU,
    grids: List[ENUHeightGrid],
    opts: RenderOptions = RenderOptions(),
    timings: Optional[Dict[str, float]] = None,
    water_mask: Optional[WaterMask] = None,
) -> SceneBundle:
    """Render a scene given pre-built ENUHeightGrids (useful for testing & custom DEMs)."""
    cam.validate()
    if timings is None:
        timings = {}

    # Resolve observer altitude MSL vs AGL
    ground_at_cam = grids[0].sample_raw_elevation(0.0, 0.0)
    if cam.altitude_mode == "agl":
        base_g = ground_at_cam if np.isfinite(ground_at_cam) else 0.0
        obs_alt_msl = base_g + cam.altitude_m
    else:
        obs_alt_msl = cam.altitude_m

    h, w = cam.height, cam.width
    rgb = np.empty((h, w, 3), dtype=np.uint8)
    hit = np.zeros((h, w), dtype=np.uint8)
    lat = np.full((h, w), np.nan, dtype=np.float32)
    lon = np.full((h, w), np.nan, dtype=np.float32)
    elev = np.full((h, w), np.nan, dtype=np.float32)
    distance = np.full((h, w), np.nan, dtype=np.float32)
    az_deg = np.empty((h, w), dtype=np.float32)
    el_deg = np.empty((h, w), dtype=np.float32)

    # Process in row strips for very large images (>4M px) to bound peak RAM
    strip_rows = h if (w * h <= 4_000_000) else max(64, min(h, 4_000_000 // max(1, w)))
    t_rays = t_trace = t_geo = t_shade = 0.0

    for y0 in range(0, h, strip_rows):
        y1 = min(h, y0 + strip_rows)

        t0 = time.perf_counter()
        ray_dirs = generate_ray_directions_rows(cam, y0, y1)
        az_s, el_s = enu_dir_to_az_el_deg(ray_dirs[:, :, 0], ray_dirs[:, :, 1], ray_dirs[:, :, 2])
        az_deg[y0:y1] = az_s.astype(np.float32)
        el_deg[y0:y1] = el_s.astype(np.float32)
        t_rays += time.perf_counter() - t0

        t0 = time.perf_counter()
        tr = trace_scene(
            grids=grids,
            origin_enu=(0.0, 0.0, obs_alt_msl),
            ray_dirs=ray_dirs,
            t_min=opts.t_min_m,
            t_max=opts.max_distance_m,
        )
        t_trace += time.perf_counter() - t0

        t0 = time.perf_counter()
        hit[y0:y1] = tr.hit
        distance[y0:y1] = tr.distance
        hit_mask = tr.hit.astype(bool)
        if np.any(hit_mask):
            h_lat, h_lon, h_elev = enu.curved_hit_to_geodetic(
                tr.enu_e[hit_mask].astype(np.float64),
                tr.enu_n[hit_mask].astype(np.float64),
                tr.enu_zc[hit_mask].astype(np.float64),
            )
            lat_slice = lat[y0:y1]
            lon_slice = lon[y0:y1]
            elev_slice = elev[y0:y1]
            lat_slice[hit_mask] = h_lat.astype(np.float32)
            lon_slice[hit_mask] = h_lon.astype(np.float32)
            elev_slice[hit_mask] = h_elev.astype(np.float32)
        t_geo += time.perf_counter() - t0

        t0 = time.perf_counter()
        water_strip = None
        if opts.shading.water_enabled and water_mask is not None:
            water_strip = np.zeros((y1 - y0, w), dtype=np.uint8)
            if np.any(hit_mask):
                w_vals = water_mask.sample_ground_hits(
                    lat[y0:y1][hit_mask],
                    lon[y0:y1][hit_mask],
                    elev[y0:y1][hit_mask],
                    tr.normal[hit_mask, 2],
                )
                water_strip[hit_mask] = w_vals

        tex_strip = None
        if any(g.rgb_texture is not None for g in grids) and np.any(hit_mask):
            e_hit = tr.enu_e[hit_mask]
            n_hit = tr.enu_n[hit_mask]
            tex_strip = np.full((len(e_hit), 3), 0.5, dtype=np.float32)
            for g in reversed(grids):
                if g.rgb_texture is None:
                    continue
                in_g = (
                    (e_hit >= g.x0) & (e_hit <= g.x0 + (g.nx - 1) * g.dx)
                    & (n_hit >= g.y0) & (n_hit <= g.y0 + (g.ny - 1) * g.dy)
                )
                if np.any(in_g):
                    tex_strip[in_g] = g.sample_texture_batch(e_hit[in_g], n_hit[in_g])

        rgb[y0:y1] = shade_scene(
            hit=tr.hit,
            elev_m=elev[y0:y1],
            distance_m=tr.distance,
            normal=tr.normal,
            ray_dirs=ray_dirs,
            cfg=opts.shading,
            water_class=water_strip,
            texture_rgb=tex_strip,
        )
        t_shade += time.perf_counter() - t0

    timings["rays_s"] = t_rays
    timings["raytrace_s"] = t_trace
    timings["geodetic_s"] = t_geo
    timings["shading_s"] = t_shade

    used_sources = sorted({s for g in grids for s in g.sources_used})
    metadata = {
        "camera": {
            "lat": cam.lat,
            "lon": cam.lon,
            "altitude_input_m": cam.altitude_m,
            "altitude_mode": cam.altitude_mode,
            "altitude_msl_m": float(obs_alt_msl),
            "ground_elev_at_camera_m": float(ground_at_cam) if np.isfinite(ground_at_cam) else None,
            "azimuth_deg": cam.azimuth_deg,
            "elevation_deg": cam.elevation_deg,
            "hfov_deg": cam.hfov_deg,
            "vfov_deg": cam.vfov_deg,
            "width": cam.width,
            "height": cam.height,
            "projection": cam.projection,
        },
        "render": {
            "max_distance_m": opts.max_distance_m,
            "near_distance_m": opts.near_distance_m,
            "near_res_m": opts.near_res_m,
            "far_res_m": opts.far_res_m,
            "refraction_k": opts.refraction_k,
            "light_azimuth_deg": opts.shading.light_azimuth_deg,
            "light_elevation_deg": opts.shading.light_elevation_deg,
            "haze_distance_m": opts.shading.haze_distance_m,
            "haze_density": opts.shading.haze_density,
            "color_mode": opts.shading.color_mode,
            "ortho_blend": opts.shading.ortho_blend,
            "imagery_source": opts.shading.imagery_source if opts.shading.color_mode == "orthophoto" else None,
            "elevation_colors": opts.shading.elevation_stops_hex(),
            "water_enabled": opts.shading.water_enabled,
            "water_sources": water_mask.sources if water_mask is not None else [],
            "sources_used": used_sources,
            "grids": [
                {
                    "nx": g.nx,
                    "ny": g.ny,
                    "dx": g.dx,
                    "dy": g.dy,
                    "tex_shape": list(g.rgb_texture.shape[:2]) if g.rgb_texture is not None else None,
                }
                for g in grids
            ],
            "timings_s": {k: round(v, 4) for k, v in timings.items()},
        },
    }

    return SceneBundle(
        rgb=rgb,
        hit=hit,
        lat=lat,
        lon=lon,
        elev=elev,
        distance=distance,
        az_deg=az_deg,
        el_deg=el_deg,
        metadata=metadata,
    )


def render_scene(
    cam: CameraSpec,
    registry: DEMRegistry,
    opts: RenderOptions = RenderOptions(),
    water_mask: Optional[WaterMask] = None,
    ortho_source: Optional[OrthophotoSource] = None,
) -> SceneBundle:
    """Full pipeline from DEMRegistry to rendered SceneBundle."""
    cam.validate()
    timings: Dict[str, float] = {}
    enu = LocalENU(cam.lat, cam.lon, refraction_k=opts.refraction_k)

    near_tex_res, far_tex_res = None, None
    if opts.shading.color_mode == "orthophoto":
        near_tex_res, far_tex_res, max_z = opts.shading.effective_texture_resolutions()
        if ortho_source is None:
            ortho_source = OrthophotoSource(name=opts.shading.imagery_source, max_zoom=max_z)

    t0 = time.perf_counter()
    grids = build_nested_grids(
        cam=cam,
        enu=enu,
        registry=registry,
        max_distance_m=opts.max_distance_m,
        near_distance_m=opts.near_distance_m,
        near_res_m=opts.near_res_m,
        far_res_m=opts.far_res_m,
        fill_nodata_zero=opts.fill_nodata_zero,
        ortho_source=ortho_source,
        near_tex_res_m=near_tex_res,
        far_tex_res_m=far_tex_res,
        fg_distance_m=opts.shading.imagery_fg_dist_m,
    )
    timings["dem_grid_s"] = time.perf_counter() - t0

    return render_from_grids(
        cam=cam, enu=enu, grids=grids, opts=opts, timings=timings, water_mask=water_mask
    )
