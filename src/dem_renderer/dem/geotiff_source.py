"""Local GeoTIFF / directory of GeoTIFFs / VRT DEM source."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds

from dem_renderer.dem.base import BBoxWGS84, DEMSource


class LocalGeoTIFFSource(DEMSource):
    """Reads a single GeoTIFF/VRT file or a directory of GeoTIFF files."""

    def __init__(
        self,
        name: str,
        path: str | Path,
        priority: int = 100,
        enabled: bool = True,
        default_crs: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, priority=priority, enabled=enabled)
        self.path = Path(path)
        self.default_crs = CRS.from_string(default_crs) if default_crs else None
        self._index: Optional[List[Tuple[Path, BBoxWGS84]]] = None

    def _build_index(self) -> List[Tuple[Path, BBoxWGS84]]:
        if self._index is not None:
            return self._index
        entries: List[Tuple[Path, BBoxWGS84]] = []
        if not self.path.exists():
            self._index = entries
            return entries

        if self.path.is_file():
            files = [self.path]
        else:
            files = sorted(
                p
                for p in self.path.rglob("*")
                if p.is_file() and p.suffix.lower() in {".tif", ".tiff", ".vrt"}
            )

        wgs84 = CRS.from_epsg(4326)
        for fp in files:
            try:
                with rasterio.open(fp) as ds:
                    src_crs = ds.crs or self.default_crs
                    if src_crs is None:
                        continue
                    b = transform_bounds(src_crs, wgs84, *ds.bounds, densify_pts=8)
                    entries.append((fp, BBoxWGS84(b[0], b[1], b[2], b[3])))
            except Exception:
                continue
        self._index = entries
        return entries

    def is_available(self) -> bool:
        return self.enabled and len(self._build_index()) > 0

    def sample_to_grid(
        self,
        dst_shape: Tuple[int, int],
        dst_transform: Affine,
        dst_crs: CRS,
        bbox_wgs84: BBoxWGS84,
        target_res_m: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        elev = np.full(dst_shape, np.nan, dtype=np.float32)
        valid = np.zeros(dst_shape, dtype=bool)
        index = self._build_index()
        if not index:
            return elev, valid

        expanded = bbox_wgs84.expanded(0.02)
        candidates = [fp for fp, b in index if b.intersects(expanded)]
        if not candidates:
            return elev, valid

        tmp = np.empty(dst_shape, dtype=np.float32)
        for fp in candidates:
            with rasterio.open(fp) as ds:
                src_crs = ds.crs or self.default_crs
                if src_crs is None:
                    continue
                tmp.fill(np.nan)
                reproject(
                    source=rasterio.band(ds, 1),
                    destination=tmp,
                    src_transform=ds.transform,
                    src_crs=src_crs,
                    src_nodata=ds.nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                    num_threads=4,
                )
                # Treat extreme invalid values (e.g. -9999, -32768) as nodata
                good = np.isfinite(tmp) & (tmp > -500.0) & (tmp < 9500.0)
                fill = good & (~valid)
                if np.any(fill):
                    elev[fill] = tmp[fill]
                    valid[fill] = True
                if np.all(valid):
                    break
        return elev, valid
