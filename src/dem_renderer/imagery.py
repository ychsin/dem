"""Satellite & aerial orthophoto imagery source (Taiwan MOI NLSC & global fallback)."""

from __future__ import annotations

import io
import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import requests
from PIL import Image
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.warp import reproject

from dem_renderer.dem.base import BBoxWGS84

MERCATOR_WORLD = 40075016.68557849
MERCATOR_HALF = MERCATOR_WORLD / 2.0
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "imagery"

# NLSC WMTS uses {z}/{y}/{x} where y=TileRow (lat), x=TileCol (lon)
NLSC_PHOTO2_URL = "https://wmts.nlsc.gov.tw/wmts/PHOTO2/default/GoogleMapsCompatible/{z}/{y}/{x}"
ESRI_IMAGERY_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def lonlat_to_tile(lon: float, lat: float, z: int) -> Tuple[int, int]:
    lat_c = max(-85.05112878, min(85.05112878, lat))
    n = 1 << z
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    lat_r = math.radians(lat_c)
    ty = int(math.floor((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n))
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


class OrthophotoSource:
    """Fetches, caches, and stitches orthophoto imagery tiles into local ENU texture grids."""

    def __init__(
        self,
        name: str = "nlsc_photo2",
        url_template: str = NLSC_PHOTO2_URL,
        fallback_template: Optional[str] = ESRI_IMAGERY_URL,
        cache_dir: Optional[Path] = None,
        min_zoom: int = 6,
        max_zoom: int = 19,
        max_tiles_per_query: int = 2400,
        timeout: int = 12,
        max_workers: int = 16,
    ) -> None:
        self.name = name
        self.url_template = url_template
        self.fallback_template = fallback_template
        self.cache_dir = (cache_dir or (DEFAULT_CACHE_DIR / name)).resolve()
        self.min_zoom = min_zoom
        self.max_zoom = max_zoom
        self.max_tiles_per_query = max_tiles_per_query
        self.timeout = timeout
        self.max_workers = max_workers
        self._tls = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(HTTP_HEADERS)
            self._tls.session = sess
        return sess

    @classmethod
    def default(cls) -> "OrthophotoSource":
        return cls(name="nlsc_photo2")

    def _choose_zoom(self, bbox: BBoxWGS84, target_res_m: float) -> Tuple[int, int, int, int, int]:
        mid_lat = 0.5 * (bbox.min_lat + bbox.max_lat)
        cos_lat = max(0.05, math.cos(math.radians(mid_lat)))
        desired = math.log2(max(1e-6, MERCATOR_WORLD * cos_lat / (256.0 * target_res_m)))
        z = max(self.min_zoom, min(self.max_zoom, int(math.ceil(desired))))
        while z > self.min_zoom:
            x0, y0 = lonlat_to_tile(bbox.min_lon, bbox.max_lat, z)
            x1, y1 = lonlat_to_tile(bbox.max_lon, bbox.min_lat, z)
            if (x1 - x0 + 1) * (y1 - y0 + 1) <= self.max_tiles_per_query:
                return z, x0, y0, x1, y1
            z -= 1
        x0, y0 = lonlat_to_tile(bbox.min_lon, bbox.max_lat, z)
        x1, y1 = lonlat_to_tile(bbox.max_lon, bbox.min_lat, z)
        return z, x0, y0, x1, y1

    def _fetch_single_tile(self, z: int, x: int, y: int) -> Optional[np.ndarray]:
        tile_file = self.cache_dir / str(z) / str(x) / f"{y}.jpg"
        if tile_file.exists():
            try:
                with Image.open(tile_file) as img:
                    rgb = img.convert("RGB")
                    return np.asarray(rgb, dtype=np.uint8)
            except Exception:
                tile_file.unlink(missing_ok=True)

        # Primary request (NLSC WMTS) with connection reuse and 1 retry on transient error
        url = self.url_template.format(z=z, x=x, y=y)
        sess = self._session()
        primary_transient_err = False
        for attempt in range(2):
            try:
                r = sess.get(url, timeout=self.timeout)
                if r.status_code == 200 and len(r.content) > 2000:
                    raw = r.content
                    with Image.open(io.BytesIO(raw)) as img:
                        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    tile_file.parent.mkdir(parents=True, exist_ok=True)
                    tile_file.write_bytes(raw)
                    return arr
                if r.status_code >= 500 or r.status_code == 429:
                    primary_transient_err = True
                    continue
                break
            except Exception:
                primary_transient_err = True

        # Fallback request (ESRI World Imagery); avoid poisoning primary cache on transient NLSC timeouts
        if self.fallback_template:
            try:
                url_fb = self.fallback_template.format(z=z, x=x, y=y)
                r_fb = sess.get(url_fb, timeout=self.timeout)
                if r_fb.status_code == 200 and len(r_fb.content) > 1000:
                    raw = r_fb.content
                    with Image.open(io.BytesIO(raw)) as img:
                        arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
                    if not primary_transient_err:
                        tile_file.parent.mkdir(parents=True, exist_ok=True)
                        tile_file.write_bytes(raw)
                    return arr
            except Exception:
                pass
        return None

    def sample_to_grid(
        self,
        dst_shape: Tuple[int, int],
        dst_transform: Affine,
        dst_crs: CRS,
        bbox_wgs84: BBoxWGS84,
        target_res_m: float,
    ) -> Optional[np.ndarray]:
        """Fetch tiles and reproject to bottom-up ENU RGB array of shape (ny, nx, 3) uint8."""
        ny, nx = dst_shape
        span_deg = max(
            bbox_wgs84.max_lon - bbox_wgs84.min_lon,
            bbox_wgs84.max_lat - bbox_wgs84.min_lat,
        )
        pad_deg = min(0.01, max(0.0005, span_deg * 0.02))
        z, x0, y0, x1, y1 = self._choose_zoom(bbox_wgs84.expanded(pad_deg), target_res_m)
        nx_tiles = x1 - x0 + 1
        ny_tiles = y1 - y0 + 1
        mosaic = np.zeros((3, ny_tiles * 256, nx_tiles * 256), dtype=np.uint8)

        coords = [(x, y) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]
        downloaded = 0
        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = {pool.submit(self._fetch_single_tile, z, x, y): (x, y) for x, y in coords}
            for fut in as_completed(futs):
                x, y = futs[fut]
                tile = fut.result()
                if tile is not None and tile.shape == (256, 256, 3):
                    row = (y - y0) * 256
                    col = (x - x0) * 256
                    mosaic[:, row : row + 256, col : col + 256] = tile.transpose(2, 0, 1)
                    downloaded += 1

        if downloaded == 0:
            return None

        tile_span = MERCATOR_WORLD / (1 << z)
        px_span = tile_span / 256.0
        src_tf = Affine(
            px_span, 0.0, -MERCATOR_HALF + x0 * tile_span,
            0.0, -px_span, MERCATOR_HALF - y0 * tile_span,
        )

        dst_rgb_topdown = np.zeros((3, ny, nx), dtype=np.uint8)
        reproject(
            source=mosaic,
            destination=dst_rgb_topdown,
            src_transform=src_tf,
            src_crs=CRS.from_epsg(3857),
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear,
            num_threads=4,
        )

        # Flip vertically to match bottom-up ENU layout (iy=0 is South, iy=ny-1 is North)
        dst_rgb_bottomup = np.ascontiguousarray(
            dst_rgb_topdown[:, ::-1, :].transpose(1, 2, 0)
        )
        return dst_rgb_bottomup
