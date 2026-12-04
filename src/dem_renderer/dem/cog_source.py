"""Remote Cloud Optimized GeoTIFF (COG) DEM source via HTTP range requests."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject, transform_bounds

from dem_renderer.dem.base import BBoxWGS84, DEMSource


class RemoteCOGSource(DEMSource):
    """Streams only the needed window/overview from a remote COG URL."""

    def __init__(
        self,
        name: str,
        url: str,
        priority: int = 50,
        enabled: bool = True,
        default_crs: Optional[str] = None,
    ) -> None:
        super().__init__(name=name, priority=priority, enabled=enabled)
        self.url = url
        self.default_crs = CRS.from_string(default_crs) if default_crs else None
        self._bounds_wgs84: Optional[BBoxWGS84] = None

    def is_available(self) -> bool:
        return self.enabled and bool(self.url)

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
        if not self.is_available():
            return elev, valid

        vsi_path = self.url if self.url.startswith("/vsicurl/") else f"/vsicurl/{self.url}"
        env_opts = {
            "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
            "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif,.tiff,.vrt",
            "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
        }
        with rasterio.Env(**env_opts):
            with rasterio.open(vsi_path) as ds:
                src_crs = ds.crs or self.default_crs
                if src_crs is None:
                    return elev, valid
                if self._bounds_wgs84 is None:
                    b = transform_bounds(src_crs, CRS.from_epsg(4326), *ds.bounds, densify_pts=8)
                    self._bounds_wgs84 = BBoxWGS84(b[0], b[1], b[2], b[3])
                if not self._bounds_wgs84.intersects(bbox_wgs84.expanded(0.02)):
                    return elev, valid

                reproject(
                    source=rasterio.band(ds, 1),
                    destination=elev,
                    src_transform=ds.transform,
                    src_crs=src_crs,
                    src_nodata=ds.nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                    num_threads=4,
                )
        valid = np.isfinite(elev) & (elev > -500.0) & (elev < 9500.0)
        elev[~valid] = np.nan
        return elev, valid
