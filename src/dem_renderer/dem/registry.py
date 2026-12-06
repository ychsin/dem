"""Multi-source DEM registry: loads YAML config and merges sources by priority."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import yaml
from rasterio.crs import CRS
from rasterio.transform import Affine

from dem_renderer.dem.base import BBoxWGS84, DEMSource
from dem_renderer.dem.cog_source import RemoteCOGSource
from dem_renderer.dem.geotiff_source import LocalGeoTIFFSource
from dem_renderer.dem.xyz_source import XYZElevationSource

DEFAULT_DEM_RANGE_M = 75_000.0


@dataclass(frozen=True)
class GPUTerrainConfig:
    """Configurable multi-LOD parameters for real-time WebGL GPU terrain."""

    radius_m: float = DEFAULT_DEM_RANGE_M
    res_m: float = 40.0
    tex_res_m: float = 22.5
    near_radius_m: float = 12_000.0
    near_res_m: float = 20.0
    near_tex_res_m: float = 6.0
    fg_radius_m: float = 4_000.0
    fg_tex_res_m: float = 2.0
    vt_max_layers: int = 1024
    vt_max_zoom: int = 17
    vt_zoom_bias: float = 1.0
    vt_max_concurrent: int = 10
    vt_default_source: str = "esri"

    def vt_config_dict(self) -> Dict[str, Any]:
        return {
            "max_layers": int(self.vt_max_layers),
            "max_zoom": int(self.vt_max_zoom),
            "zoom_bias": float(self.vt_zoom_bias),
            "max_concurrent": int(self.vt_max_concurrent),
            "default_source": str(self.vt_default_source),
        }


class DEMRegistry:
    """Manages prioritized DEM sources and merges them onto requested target grids."""

    def __init__(
        self,
        sources: List[DEMSource],
        cache_dir: Path,
        default_range_m: float = DEFAULT_DEM_RANGE_M,
        gpu_terrain: Optional[GPUTerrainConfig] = None,
    ) -> None:
        self.sources = sorted(sources, key=lambda s: s.priority, reverse=True)
        self.cache_dir = cache_dir
        self.default_range_m = max(1_000.0, float(default_range_m))
        self.gpu_terrain = gpu_terrain or GPUTerrainConfig(radius_m=self.default_range_m)

    @classmethod
    def from_yaml(cls, config_path: str | Path, base_dir: Optional[str | Path] = None) -> "DEMRegistry":
        cfg_file = Path(config_path).resolve()
        root = Path(base_dir).resolve() if base_dir else cfg_file.parent.parent
        data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

        cache_raw = data.get("cache_dir", "data/cache")
        cache_dir = Path(cache_raw) if Path(cache_raw).is_absolute() else (root / cache_raw)

        default_range_m = max(1_000.0, float(data.get("default_range_m", DEFAULT_DEM_RANGE_M)))
        gpu_raw = data.get("gpu_terrain") or {}
        if not isinstance(gpu_raw, dict):
            gpu_raw = {}
        gpu_radius_raw = gpu_raw.get("radius_m")
        vt_src_raw = str(gpu_raw.get("vt_default_source", "esri")).strip().lower()
        if vt_src_raw not in ("esri", "auto", "nlsc", "gsi"):
            vt_src_raw = "esri"
        gpu_cfg = GPUTerrainConfig(
            radius_m=max(1_000.0, float(gpu_radius_raw if gpu_radius_raw is not None else default_range_m)),
            res_m=max(5.0, float(gpu_raw.get("res_m", 40.0))),
            tex_res_m=max(1.0, float(gpu_raw.get("tex_res_m", 22.5))),
            near_radius_m=max(1_000.0, float(gpu_raw.get("near_radius_m", 12_000.0))),
            near_res_m=max(2.0, float(gpu_raw.get("near_res_m", 20.0))),
            near_tex_res_m=max(0.5, float(gpu_raw.get("near_tex_res_m", 6.0))),
            fg_radius_m=max(500.0, float(gpu_raw.get("fg_radius_m", 4_000.0))),
            fg_tex_res_m=max(0.5, float(gpu_raw.get("fg_tex_res_m", 2.0))),
            vt_max_layers=max(64, min(2048, int(gpu_raw.get("vt_max_layers", 1024)))),
            vt_max_zoom=max(11, min(17, int(gpu_raw.get("vt_max_zoom", 17)))),
            vt_zoom_bias=max(-2.0, min(2.0, float(gpu_raw.get("vt_zoom_bias", 1.0)))),
            vt_max_concurrent=max(2, min(24, int(gpu_raw.get("vt_max_concurrent", 10)))),
            vt_default_source=vt_src_raw,
        )

        sources: List[DEMSource] = []
        for item in data.get("sources", []):
            if not item.get("enabled", True):
                continue
            stype = item["type"]
            name = item["name"]
            prio = int(item.get("priority", 10))

            if stype == "local_geotiff":
                p = Path(item["path"])
                if not p.is_absolute():
                    p = root / p
                sources.append(
                    LocalGeoTIFFSource(
                        name=name,
                        path=p,
                        priority=prio,
                        enabled=True,
                        default_crs=item.get("crs"),
                    )
                )
            elif stype == "cog":
                sources.append(
                    RemoteCOGSource(
                        name=name,
                        url=item["url"],
                        priority=prio,
                        enabled=True,
                        default_crs=item.get("crs"),
                    )
                )
            elif stype in ("xyz_terrarium", "xyz_terrain_rgb"):
                enc = "terrarium" if stype == "xyz_terrarium" else "terrain_rgb"
                sources.append(
                    XYZElevationSource(
                        name=name,
                        url_template=item["url_template"],
                        cache_dir=cache_dir,
                        encoding=enc,
                        priority=prio,
                        enabled=True,
                        min_zoom=int(item.get("min_zoom", 1)),
                        max_zoom=int(item.get("max_zoom", 14)),
                        tile_size=int(item.get("tile_size", 256)),
                        timeout=int(item.get("timeout", 15)),
                        max_workers=int(item.get("max_workers", 6)),
                    )
                )
            else:
                raise ValueError(f"Unsupported DEM source type: {stype}")

        return cls(
            sources=sources,
            cache_dir=cache_dir,
            default_range_m=default_range_m,
            gpu_terrain=gpu_cfg,
        )

    def available_sources(self) -> List[DEMSource]:
        return [s for s in self.sources if s.is_available()]

    def sample_merged(
        self,
        dst_shape: Tuple[int, int],
        dst_transform: Affine,
        dst_crs: CRS,
        bbox_wgs84: BBoxWGS84,
        target_res_m: float,
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Sample and merge DEM sources in descending priority order.

        Returns:
            elev: float32 (ny, nx), NaN where no source had data
            filled: bool (ny, nx)
            used_sources: list of source names that contributed data
        """
        elev = np.full(dst_shape, np.nan, dtype=np.float32)
        filled = np.zeros(dst_shape, dtype=bool)
        used: List[str] = []

        for src in self.available_sources():
            src_elev, src_valid = src.sample_to_grid(
                dst_shape=dst_shape,
                dst_transform=dst_transform,
                dst_crs=dst_crs,
                bbox_wgs84=bbox_wgs84,
                target_res_m=target_res_m,
            )
            take = src_valid & (~filled)
            if np.any(take):
                elev[take] = src_elev[take]
                filled[take] = True
                used.append(src.name)
            if np.all(filled):
                break

        return elev, filled, used
