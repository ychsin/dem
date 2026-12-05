"""Command-line interface for DEM Terrain Ray Tracer."""

from __future__ import annotations

import argparse
from dataclasses import replace
import time
from pathlib import Path

from dem_renderer.camera import CameraSpec
from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.io_format import save_scene
from dem_renderer.pipeline import RenderOptions, render_scene
from dem_renderer.shading import ShadingConfig
from dem_renderer.water import WaterMask


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Ray-trace terrain landscape from DEM elevation data."
    )
    p.add_argument("--lat", type=float, required=True, help="Observer latitude (WGS84 deg)")
    p.add_argument("--lon", type=float, required=True, help="Observer longitude (WGS84 deg)")
    p.add_argument("--alt", type=float, required=True, help="Observer altitude in meters")
    p.add_argument(
        "--alt-mode",
        choices=["msl", "agl"],
        default="msl",
        help="Altitude reference: msl (above sea level, default) or agl (above ground level)",
    )
    p.add_argument("--azimuth", type=float, required=True, help="View azimuth deg (0=N, 90=E, 180=S, 270=W)")
    p.add_argument("--elevation", type=float, default=0.0, help="View elevation/pitch deg (-90..90)")
    p.add_argument("--hfov", type=float, default=60.0, help="Horizontal FOV in degrees")
    p.add_argument("--vfov", type=float, default=35.0, help="Vertical FOV in degrees")
    p.add_argument("--width", type=int, default=1280, help="Output image width in pixels")
    p.add_argument("--height", type=int, default=720, help="Output image height in pixels")
    p.add_argument(
        "--projection",
        choices=["pinhole", "equirectangular"],
        default="pinhole",
        help="Camera projection model",
    )
    p.add_argument(
        "--max-dist",
        type=float,
        default=None,
        help="Max view distance in meters (default: default_range_m in config/dem_sources.yaml, 75000m)",
    )
    p.add_argument("--near-dist", type=float, default=28_000.0, help="Near high-res grid radius (m)")
    p.add_argument("--near-res", type=float, default=20.0, help="Near grid resolution (m)")
    p.add_argument("--far-res", type=float, default=60.0, help="Far grid resolution (m)")
    p.add_argument("--refraction-k", type=float, default=0.13, help="Atmospheric refraction coeff (0=none)")
    p.add_argument(
        "--shading-config",
        type=str,
        default="config/shading.yaml",
        help="Path to shading & elevation color YAML config (default: config/shading.yaml)",
    )
    p.add_argument("--light-az", type=float, default=None, help="Override hillshade light azimuth deg")
    p.add_argument("--light-el", type=float, default=None, help="Override hillshade light elevation deg")
    p.add_argument("--haze-dist", type=float, default=None, help="Override aerial haze distance m (0=off)")
    p.add_argument("--haze-density", type=float, default=None, help="Override haze density (0=none, 0.72=default, 2.0=thick)")
    p.add_argument("--haze-max", type=float, default=None, help="Override max haze opacity (0.0..1.0)")
    p.add_argument(
        "--color-mode",
        choices=["orthophoto", "hypsometric", "earth"],
        default=None,
        help="Ground coloring mode (orthophoto=NLSC aerial imagery, hypsometric=elevation ramp)",
    )
    p.add_argument(
        "--imagery-source",
        choices=["nlsc_photo2", "esri"],
        default=None,
        help="Aerial/satellite imagery source for orthophoto mode (default: nlsc_photo2)",
    )
    p.add_argument(
        "--ortho-blend",
        type=float,
        default=None,
        help="Blend factor between orthophoto (1.0) and hypsometric elevation tint (0.0)",
    )
    p.add_argument(
        "--imagery-quality",
        choices=["extreme", "ultra", "high", "medium", "low"],
        default=None,
        help="Near texture resolution quality preset (extreme=~1m, ultra=~1.8m, high=~4m, medium=~8m, low=~20m)",
    )
    p.add_argument(
        "--ortho-res",
        type=float,
        default=None,
        help="Explicit near orthophoto texture resolution in meters (e.g. 0.8, 1.0, 2.0 or 4.0)",
    )
    p.add_argument(
        "--ortho-far-res",
        type=float,
        default=None,
        help="Explicit far orthophoto texture resolution in meters (e.g. 15.0 or 20.0)",
    )
    p.add_argument(
        "--ortho-fg-dist",
        type=float,
        default=None,
        help="Foreground ultra/extreme sub-meter LOD radius in meters (default: 5000)",
    )
    p.add_argument(
        "--ortho-hillshade",
        action="store_true",
        default=None,
        help="Enable DEM gradient hillshading on orthophoto texture (default: False, pure texture)",
    )
    p.add_argument(
        "--config",
        type=str,
        default="config/dem_sources.yaml",
        help="Path to DEM sources YAML config",
    )
    p.add_argument(
        "--water-mask",
        type=str,
        nargs="*",
        default=None,
        help="Optional water mask GeoTIFF files/dirs (default: data/water/)",
    )
    p.add_argument("--no-water", action="store_true", help="Disable ocean/river/lake water coloring")
    p.add_argument(
        "-o",
        "--output",
        type=str,
        default="output/landscape",
        help="Output path prefix (writes <prefix>.png and <prefix>.demview.npz)",
    )
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    t_total = time.perf_counter()

    cam = CameraSpec(
        lat=args.lat,
        lon=args.lon,
        altitude_m=args.alt,
        altitude_mode=args.alt_mode,
        azimuth_deg=args.azimuth,
        elevation_deg=args.elevation,
        hfov_deg=args.hfov,
        vfov_deg=args.vfov,
        width=args.width,
        height=args.height,
        projection=args.projection,
    )
    shading_path = Path(args.shading_config)
    if shading_path.exists():
        shading_cfg = ShadingConfig.from_yaml(shading_path)
    elif args.shading_config != "config/shading.yaml":
        raise FileNotFoundError(f"Shading config not found: {shading_path}")
    else:
        shading_cfg = ShadingConfig()

    overrides = {}
    if args.light_az is not None:
        overrides["light_azimuth_deg"] = args.light_az
    if args.light_el is not None:
        overrides["light_elevation_deg"] = args.light_el
    if args.haze_dist is not None:
        overrides["haze_distance_m"] = args.haze_dist
    if args.haze_density is not None:
        overrides["haze_density"] = max(0.0, args.haze_density)
    if args.haze_max is not None:
        overrides["haze_max_opacity"] = max(0.0, min(1.0, args.haze_max))
    if args.color_mode is not None:
        overrides["color_mode"] = args.color_mode
    if args.imagery_source is not None:
        overrides["imagery_source"] = args.imagery_source
    if args.ortho_blend is not None:
        overrides["ortho_blend"] = float(np.clip(args.ortho_blend, 0.0, 1.0))
    if args.imagery_quality is not None:
        overrides["imagery_quality"] = args.imagery_quality
    if args.ortho_res is not None:
        overrides["imagery_near_res_m"] = max(0.4, float(args.ortho_res))
    if args.ortho_far_res is not None:
        overrides["imagery_far_res_m"] = max(1.0, float(args.ortho_far_res))
    if args.ortho_fg_dist is not None:
        overrides["imagery_fg_dist_m"] = max(500.0, float(args.ortho_fg_dist))
    if args.ortho_hillshade is not None:
        overrides["ortho_hillshade"] = bool(args.ortho_hillshade)
    if args.no_water:
        overrides["water_enabled"] = False
    if overrides:
        shading_cfg = replace(shading_cfg, **overrides)

    water_mask: WaterMask | None = None
    if shading_cfg.water_enabled:
        if args.water_mask:
            water_mask = WaterMask.from_paths([Path(x) for x in args.water_mask])
        else:
            water_mask = WaterMask.default()

    cfg_path = Path(args.config)
    registry = DEMRegistry.from_yaml(cfg_path)
    max_dist_m = float(args.max_dist) if args.max_dist is not None else registry.default_range_m

    opts = RenderOptions(
        max_distance_m=max_dist_m,
        near_distance_m=args.near_dist,
        near_res_m=args.near_res,
        far_res_m=args.far_res,
        refraction_k=args.refraction_k,
        shading=shading_cfg,
    )

    avail = [s.name for s in registry.available_sources()]
    print(f"[DEM] Available sources (priority order): {avail} | range={max_dist_m:.0f}m")
    print(
        f"[Camera] ({cam.lat:.5f}, {cam.lon:.5f}) alt={cam.altitude_m}m ({cam.altitude_mode}) "
        f"az={cam.azimuth_deg}° el={cam.elevation_deg}° fov={cam.hfov_deg}°x{cam.vfov_deg}° "
        f"size={cam.width}x{cam.height} proj={cam.projection}"
    )

    if water_mask is not None:
        print(f"[Water Mask] {water_mask.sources or ['global sea-level fallback only']}")

    bundle = render_scene(cam=cam, registry=registry, opts=opts, water_mask=water_mask)

    t_save = time.perf_counter()
    png_path, npz_path = save_scene(bundle, args.output)
    save_s = time.perf_counter() - t_save
    total_s = time.perf_counter() - t_total

    meta_r = bundle.metadata["render"]
    meta_c = bundle.metadata["camera"]
    hit_pct = 100.0 * float(bundle.hit.mean())
    print(f"[Sources Used] {meta_r['sources_used']}")
    print(f"[Ground @ Camera] {meta_c['ground_elev_at_camera_m']} m -> Observer MSL: {meta_c['altitude_msl_m']:.1f} m")
    print(f"[Grids] {meta_r['grids']}")
    print(f"[Hit Coverage] terrain={hit_pct:.1f}%, sky={100.0 - hit_pct:.1f}%")
    print(f"[Timings] {meta_r['timings_s']} | save={save_s:.3f}s | total={total_s:.3f}s")
    print(f"[Saved] Image: {png_path}")
    print(f"[Saved] Data : {npz_path}")


if __name__ == "__main__":
    main()
