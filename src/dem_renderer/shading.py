"""Terrain gradient hillshading, configurable elevation color ramp, haze, and sky gradient."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

import numpy as np
import yaml

from dem_renderer.camera import az_el_to_enu_dir

RGBFloat = Tuple[float, float, float]
ColorStop = Tuple[float, RGBFloat]

DEFAULT_ELEVATION_STOPS: Tuple[ColorStop, ...] = (
    (0.0, (0.24, 0.66, 0.24)),     # 0m: 綠色 (#3da83d)
    (2500.0, (0.06, 0.28, 0.14)),  # 2500m: 墨綠色 (#0f4724)
    (4000.0, (0.98, 0.99, 1.00)),  # 4000m: 白色 (#fafcff)
)


def parse_hex_color(value: str) -> RGBFloat:
    """Parse '#RGB' or '#RRGGBB' (with or without leading '#') into RGB floats in [0, 1]."""
    s = str(value).strip()
    if s.startswith("#"):
        s = s[1:]
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        raise ValueError(f"Invalid hex color '{value}': expected #RGB or #RRGGBB")
    try:
        return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)
    except ValueError as exc:
        raise ValueError(f"Invalid hex color '{value}'") from exc


def rgb_to_hex(rgb: RGBFloat) -> str:
    r, g, b = (int(round(max(0.0, min(1.0, c)) * 255.0)) for c in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def parse_elevation_stops(items: Iterable[Any]) -> Tuple[ColorStop, ...]:
    """Parse list of [elev_m, '#RGB'] or {'elev': m, 'color': '#RGB'} into sorted stops."""
    stops: list[ColorStop] = []
    for item in items:
        if isinstance(item, dict):
            elev, col = float(item["elev"]), parse_hex_color(item["color"])
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            elev, col = float(item[0]), parse_hex_color(item[1])
        else:
            raise ValueError(f"Invalid elevation color stop: {item!r}")
        stops.append((elev, col))
    if not stops:
        raise ValueError("elevation_colors must contain at least one (elevation, #RGB) stop")
    stops.sort(key=lambda x: x[0])
    return tuple(stops)


@dataclass(frozen=True)
class ShadingConfig:
    """Parameters controlling terrain hillshade, elevation color stops, haze, and sky."""

    light_azimuth_deg: float = 315.0
    light_elevation_deg: float = 40.0
    ambient: float = 0.28
    diffuse: float = 0.78
    slope_accent: float = 0.15
    haze_distance_m: float = 110_000.0
    haze_density: float = 0.72
    haze_max_opacity: float = 0.85
    haze_color: RGBFloat = (0.72, 0.82, 0.92)
    sky_horizon: RGBFloat = (0.74, 0.85, 0.95)
    sky_zenith: RGBFloat = (0.15, 0.38, 0.72)
    sky_below_horizon: RGBFloat = (0.64, 0.74, 0.84)
    water_enabled: bool = True
    water_ocean: RGBFloat = (0.106, 0.345, 0.549)   # #1b588c
    water_river: RGBFloat = (0.176, 0.525, 0.784)   # #2d86c8
    water_lake: RGBFloat = (0.133, 0.443, 0.690)    # #2271b0
    color_mode: str = "orthophoto"
    ortho_blend: float = 1.0                         # 1.0 = 100% orthophoto, 0.0 = 100% hypsometric
    ortho_hillshade: bool = False                    # If False, pure aerial texture without DEM slope shading
    ortho_water_texture: bool = True                 # If True, rivers/lakes use aerial texture directly
    imagery_source: str = "nlsc_photo2"
    imagery_quality: str = "high"                    # "extreme" (~1m), "ultra" (~1.8m), "high" (~4m), "medium" (~8m), "low" (~20m)
    imagery_near_res_m: Optional[float] = None       # Explicit near texture resolution in meters
    imagery_far_res_m: Optional[float] = None        # Explicit far texture resolution in meters
    imagery_fg_dist_m: float = 5000.0                # Radius (m) for ultra/extreme sub-meter foreground LOD
    imagery_max_zoom: Optional[int] = None           # Max zoom cap
    elevation_stops: Tuple[ColorStop, ...] = DEFAULT_ELEVATION_STOPS

    def effective_texture_resolutions(self) -> Tuple[float, float, int]:
        """Return (near_res_m, far_res_m, max_zoom) based on quality or explicit overrides."""
        presets = {
            "extreme": (1.0, 15.0, 19),
            "ultra": (1.8, 15.0, 18),
            "high": (4.0, 20.0, 17),
            "medium": (8.0, 30.0, 15),
            "low": (20.0, 60.0, 13),
        }
        def_near, def_far, def_z = presets.get(self.imagery_quality.lower(), presets["high"])
        near_r = float(self.imagery_near_res_m) if self.imagery_near_res_m is not None else def_near
        far_r = float(self.imagery_far_res_m) if self.imagery_far_res_m is not None else def_far
        mz = int(self.imagery_max_zoom) if self.imagery_max_zoom is not None else def_z
        return near_r, far_r, mz

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ShadingConfig":
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        light = data.get("light", {}) or {}
        haze = data.get("haze", {}) or {}
        sky = data.get("sky", {}) or {}
        water = data.get("water", {}) or {}
        imagery = data.get("imagery", {}) or {}
        kw: Dict[str, Any] = {}
        for src_k, dst_k in (
            ("azimuth_deg", "light_azimuth_deg"),
            ("elevation_deg", "light_elevation_deg"),
            ("ambient", "ambient"),
            ("diffuse", "diffuse"),
            ("slope_accent", "slope_accent"),
        ):
            if src_k in light:
                kw[dst_k] = float(light[src_k])
        if "distance_m" in haze:
            kw["haze_distance_m"] = float(haze["distance_m"])
        if "density" in haze:
            kw["haze_density"] = max(0.0, float(haze["density"]))
        if "max_opacity" in haze:
            kw["haze_max_opacity"] = float(np.clip(float(haze["max_opacity"]), 0.0, 1.0))
        if "color" in haze:
            kw["haze_color"] = parse_hex_color(haze["color"])
        if "horizon" in sky:
            kw["sky_horizon"] = parse_hex_color(sky["horizon"])
        if "zenith" in sky:
            kw["sky_zenith"] = parse_hex_color(sky["zenith"])
        if "below_horizon" in sky:
            kw["sky_below_horizon"] = parse_hex_color(sky["below_horizon"])
        if "enabled" in water:
            kw["water_enabled"] = bool(water["enabled"])
        if "ocean" in water:
            kw["water_ocean"] = parse_hex_color(water["ocean"])
        if "river" in water:
            kw["water_river"] = parse_hex_color(water["river"])
        if "lake" in water:
            kw["water_lake"] = parse_hex_color(water["lake"])
        if "color_mode" in data:
            kw["color_mode"] = str(data["color_mode"])
        if "ortho_blend" in data:
            kw["ortho_blend"] = float(np.clip(float(data["ortho_blend"]), 0.0, 1.0))
        elif "blend" in imagery:
            kw["ortho_blend"] = float(np.clip(float(imagery["blend"]), 0.0, 1.0))
        if "ortho_hillshade" in data:
            kw["ortho_hillshade"] = bool(data["ortho_hillshade"])
        elif "hillshade" in imagery:
            kw["ortho_hillshade"] = bool(imagery["hillshade"])
        if "ortho_water_texture" in data:
            kw["ortho_water_texture"] = bool(data["ortho_water_texture"])
        elif "water_texture" in imagery:
            kw["ortho_water_texture"] = bool(imagery["water_texture"])
        if "source" in imagery:
            kw["imagery_source"] = str(imagery["source"])
        if "quality" in imagery:
            kw["imagery_quality"] = str(imagery["quality"])
        if "near_res_m" in imagery:
            kw["imagery_near_res_m"] = float(imagery["near_res_m"])
        if "far_res_m" in imagery:
            kw["imagery_far_res_m"] = float(imagery["far_res_m"])
        if "fg_dist_m" in imagery:
            kw["imagery_fg_dist_m"] = float(imagery["fg_dist_m"])
        if "max_zoom" in imagery:
            kw["imagery_max_zoom"] = int(imagery["max_zoom"])
        if "elevation_colors" in data:
            kw["elevation_stops"] = parse_elevation_stops(data["elevation_colors"])
        return replace(cls(), **kw)

    def elevation_stops_hex(self) -> list[list[Any]]:
        return [[float(e), rgb_to_hex(c)] for e, c in self.elevation_stops]


def _hypsometric_albedo(
    elev: np.ndarray, stops: Sequence[ColorStop] = DEFAULT_ELEVATION_STOPS
) -> np.ndarray:
    """Map elevation (m) to RGB albedo in [0, 1], shape (..., 3)."""
    stop_e = np.array([s[0] for s in stops], dtype=np.float32)
    stop_c = np.array([s[1] for s in stops], dtype=np.float32)
    out = np.empty(elev.shape + (3,), dtype=np.float32)
    e = np.nan_to_num(elev, nan=0.0).astype(np.float32)
    for c in range(3):
        out[..., c] = np.interp(e, stop_e, stop_c[:, c])
    return out


def shade_scene(
    hit: np.ndarray,
    elev_m: np.ndarray,
    distance_m: np.ndarray,
    normal: np.ndarray,
    ray_dirs: np.ndarray,
    cfg: ShadingConfig = ShadingConfig(),
    water_class: np.ndarray | None = None,
    texture_rgb: np.ndarray | None = None,
) -> np.ndarray:
    """Render RGB uint8 image (H, W, 3) from ray tracing results."""
    h, w = hit.shape
    rgb = np.empty((h, w, 3), dtype=np.float32)

    # 1. Sky gradient
    du = np.clip(ray_dirs[:, :, 2].astype(np.float32), -1.0, 1.0)
    sky_t = np.power(np.clip(du, 0.0, 1.0), 0.55)
    horizon_col = np.array(cfg.sky_horizon, dtype=np.float32)
    zenith_col = np.array(cfg.sky_zenith, dtype=np.float32)
    below_horizon_col = np.array(cfg.sky_below_horizon, dtype=np.float32)

    sky = horizon_col[None, None, :] * (1.0 - sky_t[:, :, None]) + zenith_col[None, None, :] * sky_t[:, :, None]
    below = du < 0.0
    if np.any(below):
        bt = np.clip(-du[below] * 4.0, 0.0, 1.0)[:, None]
        sky[below] = horizon_col * (1.0 - bt) + below_horizon_col * bt
    rgb[:] = sky

    # 2. Ground shading via DEM gradient normal (Lambertian Hillshade)
    ground = hit.astype(bool)
    if np.any(ground):
        lx, ly, lz = az_el_to_enu_dir(
            np.radians(cfg.light_azimuth_deg), np.radians(cfg.light_elevation_deg)
        )
        n_g = normal[ground]
        ndotl = np.clip(n_g[:, 0] * lx + n_g[:, 1] * ly + n_g[:, 2] * lz, 0.0, 1.0)
        nz = np.clip(n_g[:, 2], 0.0, 1.0)
        slope_factor = 1.0 - cfg.slope_accent * (1.0 - nz)
        shade = (cfg.ambient + cfg.diffuse * ndotl) * slope_factor

        e_g = elev_m[ground]
        if cfg.color_mode == "orthophoto" and texture_rgb is not None:
            if cfg.ortho_blend >= 0.999:
                albedo = texture_rgb
            else:
                hypso = _hypsometric_albedo(e_g, cfg.elevation_stops)
                albedo = texture_rgb * float(cfg.ortho_blend) + hypso * float(1.0 - cfg.ortho_blend)
        elif cfg.color_mode == "earth":
            albedo = np.full((e_g.shape[0], 3), [0.56, 0.49, 0.40], dtype=np.float32)
            albedo[e_g <= 0.2] = [0.14, 0.34, 0.52]
        else:
            albedo = _hypsometric_albedo(e_g, cfg.elevation_stops)

        has_texture = (cfg.color_mode == "orthophoto" and texture_rgb is not None)
        if has_texture and not cfg.ortho_hillshade:
            lit = albedo.copy()
        else:
            lit = albedo * shade[:, None]

        # Override water pixels with water colors
        # In orthophoto mode with texture: rivers and lakes use aerial textures directly;
        # only open ocean (where aerial flights end or far offshore) is colored with water_ocean.
        # In hypsometric/earth mode: all water surfaces (ocean, river, lake) use styled water colors.
        if cfg.water_enabled and water_class is not None:
            wc = water_class[ground]
            if np.any(wc > 0):
                is_ocean = wc == 1
                is_river = wc == 2
                is_lake = wc == 3
                if has_texture and cfg.ortho_water_texture:
                    if np.any(is_ocean):
                        lit[is_ocean] = np.array(cfg.water_ocean, dtype=np.float32)
                else:
                    w_shade = np.clip(0.82 + 0.18 * ndotl, 0.75, 1.05)[:, None]
                    if np.any(is_ocean):
                        lit[is_ocean] = np.array(cfg.water_ocean, dtype=np.float32) * w_shade[is_ocean]
                    if np.any(is_river):
                        lit[is_river] = np.array(cfg.water_river, dtype=np.float32) * w_shade[is_river]
                    if np.any(is_lake):
                        lit[is_lake] = np.array(cfg.water_lake, dtype=np.float32) * w_shade[is_lake]

        if cfg.haze_distance_m > 0.0 and cfg.haze_density > 0.0 and cfg.haze_max_opacity > 0.0:
            dist_g = np.nan_to_num(distance_m[ground], nan=0.0).astype(np.float32)
            haze = 1.0 - np.exp(-(dist_g * float(cfg.haze_density)) / float(cfg.haze_distance_m))
            haze = np.clip(haze, 0.0, float(cfg.haze_max_opacity))[:, None]
            haze_col = np.array(cfg.haze_color, dtype=np.float32)
            lit = lit * (1.0 - haze) + haze_col * haze

        rgb[ground] = np.clip(lit, 0.0, 1.0)

    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)
