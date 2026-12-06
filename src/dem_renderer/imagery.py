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
GSI_SEAMLESSPHOTO_URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
ESRI_IMAGERY_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def lonlat_to_tile(lon: float, lat: float, z: int) -> Tuple[int, int]:
    lat_c = max(-85.05112878, min(85.05112878, lat))
    n = 1 << z
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    lat_r = math.radians(lat_c)
    ty = int(math.floor((1.0 - math.asinh(math.tan(lat_r)) / math.pi) / 2.0 * n))
    return max(0, min(n - 1, tx)), max(0, min(n - 1, ty))


def tile_center_lonlat(z: int, x: int, y: int) -> Tuple[float, float]:
    n = 1 << z
    lon = (x + 0.5) / n * 360.0 - 180.0
    lat = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y + 0.5) / n))))
    return lon, lat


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
        self._inflight_lock = threading.Lock()
        self._inflight: dict[Tuple[str, int, int, int], threading.Event] = {}
        self._regional_routing = (url_template == NLSC_PHOTO2_URL)

    def _session(self) -> requests.Session:
        sess = getattr(self._tls, "session", None)
        if sess is None:
            sess = requests.Session()
            sess.headers.update(HTTP_HEADERS)
            adapter = requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24)
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            self._tls.session = sess
        return sess

    def _resolve_tile_source(
        self, z: int, x: int, y: int, provider: str = "auto"
    ) -> Tuple[Path, Optional[str], Optional[str]]:
        """Choose primary/fallback URL and cache path for tile (z, x, y) and provider."""
        prov = str(provider or "auto").strip().lower()
        if not self._regional_routing and prov == "auto":
            return self.cache_dir / str(z) / str(x) / f"{y}.jpg", self.url_template, self.fallback_template
        if prov == "esri":
            fb = self.fallback_template or ESRI_IMAGERY_URL
            return self.cache_dir.parent / "esri_world" / str(z) / str(x) / f"{y}.jpg", fb, None
        if prov == "gsi":
            jp_cache = self.cache_dir.parent / "gsi_seamlessphoto" / str(z) / str(x) / f"{y}.jpg"
            if 2 <= z <= 18:
                return jp_cache, GSI_SEAMLESSPHOTO_URL, self.fallback_template or ESRI_IMAGERY_URL
            return self.cache_dir.parent / "esri_world" / str(z) / str(x) / f"{y}.jpg", self.fallback_template or ESRI_IMAGERY_URL, None
        if prov == "nlsc":
            return self.cache_dir / str(z) / str(x) / f"{y}.jpg", NLSC_PHOTO2_URL, self.fallback_template or ESRI_IMAGERY_URL

        # "auto": Taiwan -> NLSC PHOTO2 (Esri fallback); Japan & global -> Esri World Imagery
        lon, lat = tile_center_lonlat(z, x, y)
        if 21.4 <= lat <= 26.5 and 118.0 <= lon <= 122.5:
            return self.cache_dir / str(z) / str(x) / f"{y}.jpg", NLSC_PHOTO2_URL, self.fallback_template
        if self.fallback_template:
            glb_cache = self.cache_dir.parent / "esri_world" / str(z) / str(x) / f"{y}.jpg"
            return glb_cache, self.fallback_template, None
        return self.cache_dir / str(z) / str(x) / f"{y}.jpg", self.url_template, None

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

    def _validate_and_normalize_jpeg(self, raw: bytes) -> Optional[bytes]:
        try:
            with Image.open(io.BytesIO(raw)) as img:
                if img.size != (256, 256):
                    img = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=88)
                    return buf.getvalue()
                if img.format == "JPEG" and img.mode == "RGB":
                    return raw
                buf = io.BytesIO()
                img.convert("RGB").save(buf, format="JPEG", quality=88)
                return buf.getvalue()
        except Exception:
            return None

    def fetch_tile_jpeg_bytes(self, z: int, x: int, y: int, provider: str = "auto") -> Optional[bytes]:
        """Fetch raw 256x256 JPEG bytes for tile (z, x, y) with disk cache & single-flight dedup."""
        prov = str(provider or "auto").strip().lower()
        tile_file, primary_tpl, fallback_tpl = self._resolve_tile_source(z, x, y, provider=prov)
        if tile_file.exists():
            try:
                raw = tile_file.read_bytes()
                if len(raw) > 512:
                    return raw
            except Exception:
                pass

        key = (prov, z, x, y)
        is_owner = False
        with self._inflight_lock:
            ev = self._inflight.get(key)
            if ev is None:
                ev = threading.Event()
                self._inflight[key] = ev
                is_owner = True

        if not is_owner:
            ev.wait(timeout=self.timeout + 2.0)
            if tile_file.exists():
                try:
                    raw = tile_file.read_bytes()
                    if len(raw) > 512:
                        return raw
                except Exception:
                    pass
            return None

        try:
            sess = self._session()
            primary_transient_err = False
            if primary_tpl:
                url = primary_tpl.format(z=z, x=x, y=y)
                min_bytes = 2000 if primary_tpl == NLSC_PHOTO2_URL else 800
                for attempt in range(2):
                    try:
                        r = sess.get(url, timeout=self.timeout)
                        if r.status_code == 200 and len(r.content) > min_bytes:
                            norm = self._validate_and_normalize_jpeg(r.content)
                            if norm is not None:
                                tile_file.parent.mkdir(parents=True, exist_ok=True)
                                tmp = tile_file.with_name(f"{tile_file.name}.{threading.get_ident()}.tmp")
                                tmp.write_bytes(norm)
                                tmp.replace(tile_file)
                                return norm
                        if r.status_code >= 500 or r.status_code == 429:
                            primary_transient_err = True
                            continue
                        break
                    except Exception:
                        primary_transient_err = True

            if fallback_tpl:
                try:
                    url_fb = fallback_tpl.format(z=z, x=x, y=y)
                    r_fb = sess.get(url_fb, timeout=self.timeout)
                    if r_fb.status_code == 200 and len(r_fb.content) > 800:
                        norm = self._validate_and_normalize_jpeg(r_fb.content)
                        if norm is not None:
                            if not primary_transient_err:
                                tile_file.parent.mkdir(parents=True, exist_ok=True)
                                tmp = tile_file.with_name(f"{tile_file.name}.{threading.get_ident()}.tmp")
                                tmp.write_bytes(norm)
                                tmp.replace(tile_file)
                            return norm
                except Exception:
                    pass
            return None
        finally:
            with self._inflight_lock:
                self._inflight.pop(key, None)
            ev.set()

    def _fetch_single_tile(self, z: int, x: int, y: int) -> Optional[np.ndarray]:
        raw = self.fetch_tile_jpeg_bytes(z, x, y)
        if raw is None:
            return None
        try:
            with Image.open(io.BytesIO(raw)) as img:
                return np.asarray(img.convert("RGB"), dtype=np.uint8)
        except Exception:
            tile_file, _, _ = self._resolve_tile_source(z, x, y)
            tile_file.unlink(missing_ok=True)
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
