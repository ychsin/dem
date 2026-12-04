"""Multi-source DEM registry: loads YAML config and merges sources by priority."""

from __future__ import annotations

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


class DEMRegistry:
    """Manages prioritized DEM sources and merges them onto requested target grids."""

    def __init__(self, sources: List[DEMSource], cache_dir: Path) -> None:
        self.sources = sorted(sources, key=lambda s: s.priority, reverse=True)
        self.cache_dir = cache_dir

    @classmethod
    def from_yaml(cls, config_path: str | Path, base_dir: Optional[str | Path] = None) -> "DEMRegistry":
        cfg_file = Path(config_path).resolve()
        root = Path(base_dir).resolve() if base_dir else cfg_file.parent.parent
        data = yaml.safe_load(cfg_file.read_text(encoding="utf-8")) or {}

        cache_raw = data.get("cache_dir", "data/cache")
        cache_dir = Path(cache_raw) if Path(cache_raw).is_absolute() else (root / cache_raw)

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

        return cls(sources=sources, cache_dir=cache_dir)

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
