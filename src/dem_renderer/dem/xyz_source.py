"""Web Mercator XYZ elevation tile source (Terrarium & Terrain-RGB) with disk cache."""

from __future__ import annotations

import math
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path
from typing import Literal, Optional, Tuple

import numpy as np
import requests
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

from dem_renderer.dem.base import BBoxWGS84, DEMSource

MERCATOR_HALF_WORLD = 20037508.342789244
MERCATOR_WORLD = 2.0 * MERCATOR_HALF_WORLD


def _lonlat_to_tile(lon: float, lat: float, z: int) -> Tuple[int, int]:
    lat_c = max(-85.05112878, min(85.05112878, lat))
    n = 1 << z
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    ty = int(math.floor((1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) / 2.0 * n))
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


class XYZElevationSource(DEMSource):
    """Downloads, caches, and decodes XYZ PNG elevation tiles."""

    def __init__(
        self,
        name: str,
        url_template: str,
        cache_dir: str | Path,
        encoding: Literal["terrarium", "terrain_rgb"] = "terrarium",
        priority: int = 10,
        enabled: bool = True,
        min_zoom: int = 1,
        max_zoom: int = 14,
        tile_size: int = 256,
        timeout: int = 15,
        max_workers: int = 6,
        max_tiles_per_query: int = 256,
    ) -> None:
        super().__init__(name=name, priority=priority, enabled=enabled)
        self.url_template = url_template
        self.cache_dir = Path(cache_dir) / name
        self.encoding = encoding
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom
        self.tile_size = tile_size
        self.timeout = timeout
        self.max_workers = max_workers
        self.max_tiles_per_query = max_tiles_per_query
        self._tls = threading.local()

    def _get_session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return sess

    def is_available(self) -> bool:
        return self.enabled and bool(self.url_template)

    def _choose_zoom(self, bbox: BBoxWGS84, target_res_m: float) -> Tuple[int, int, int, int, int]:
        cos_lat = max(0.05, math.cos(math.radians(0.5 * (bbox.min_lat + bbox.max_lat))))
        desired = math.log2(max(1e-6, MERCATOR_WORLD * cos_lat / (self.tile_size * target_res_m)))
        z = max(self.min_zoom, min(self.max_zoom, int(math.ceil(desired))))
        while z > self.min_zoom:
            x0, y0 = _lonlat_to_tile(bbox.min_lon, bbox.max_lat, z)
            x1, y1 = _lonlat_to_tile(bbox.max_lon, bbox.min_lat, z)
            if (x1 - x0 + 1) * (y1 - y0 + 1) <= self.max_tiles_per_query:
                return z, x0, y0, x1, y1
            z -= 1
        x0, y0 = _lonlat_to_tile(bbox.min_lon, bbox.max_lat, z)
        x1, y1 = _lonlat_to_tile(bbox.max_lon, bbox.min_lat, z)
        return z, x0, y0, x1, y1

    def _decode_rgb(self, arr: np.ndarray) -> np.ndarray:
        r, g, b = arr[:, :, 0].astype(np.float32), arr[:, :, 1].astype(np.float32), arr[:, :, 2].astype(np.float32)
        if self.encoding == "terrarium":
            return (r * 256.0 + g + b / 256.0) - 32768.0
        return -10000.0 + (r * 65536.0 + g * 256.0 + b) * 0.1

    def _fetch_tile(self, z: int, x: int, y: int) -> Optional[np.ndarray]:
        tp = self.cache_dir / str(z) / str(x) / f"{y}.png"
        if tp.exists():
            try:
                with Image.open(tp) as img:
                    return self._decode_rgb(np.asarray(img.convert("RGB")))
            except Exception:
                tp.unlink(missing_ok=True)
        sess = self._get_session()
        url = self.url_template.format(z=z, x=x, y=y)
        for attempt in range(3):
            try:
                resp = sess.get(url, timeout=self.timeout)
                if resp.status_code == 404:
                    return None
                if resp.status_code != 200:
                    if attempt < 2:
                        time.sleep(0.25 * (attempt + 1))
                        continue
                    return None
                raw = resp.content
                with Image.open(BytesIO(raw)) as img:
                    rgb = np.asarray(img.convert("RGB"))
                tp.parent.mkdir(parents=True, exist_ok=True)
                tmp = tp.with_suffix(".tmp")
                tmp.write_bytes(raw)
                tmp.replace(tp)
                return self._decode_rgb(rgb)
            except Exception:
                if attempt < 2:
                    time.sleep(0.25 * (attempt + 1))
                    continue
                return None
        return None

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

        z, x0, y0, x1, y1 = self._choose_zoom(bbox_wgs84.expanded(0.01), target_res_m)
        ts = self.tile_size
        mosaic = np.full(((y1 - y0 + 1) * ts, (x1 - x0 + 1) * ts), np.nan, dtype=np.float32)
        coords = [(tx, ty) for ty in range(y0, y1 + 1) for tx in range(x0, x1 + 1)]
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(self._fetch_tile, z, tx, ty): (tx, ty) for tx, ty in coords}
            for fut in as_completed(futs):
                tx, ty = futs[fut]
                tile = fut.result()
                if tile is not None and tile.shape == (ts, ts):
                    mosaic[(ty - y0) * ts : (ty - y0 + 1) * ts, (tx - x0) * ts : (tx - x0 + 1) * ts] = tile

        if not np.any(np.isfinite(mosaic)):
            return elev, valid

        span = MERCATOR_WORLD / (1 << z)
        px = span / ts
        src_tf = Affine(px, 0.0, -MERCATOR_HALF_WORLD + x0 * span, 0.0, -px, MERCATOR_HALF_WORLD - y0 * span)
        reproject(
            source=mosaic, destination=elev, src_transform=src_tf, src_crs=CRS.from_epsg(3857),
            src_nodata=np.nan, dst_transform=dst_transform, dst_crs=dst_crs,
            dst_nodata=np.nan, resampling=Resampling.bilinear, num_threads=4,
        )
        valid = np.isfinite(elev) & (elev > -500.0) & (elev < 9500.0)
        elev[~valid] = np.nan
        return elev, valid
