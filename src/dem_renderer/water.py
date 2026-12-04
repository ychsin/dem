"""Water body classification mask (ocean, rivers, lakes/reservoirs) for terrain shading."""

from __future__ import annotations

from dataclasses import dataclass
import json
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import rasterio
import rasterio.windows
from pyproj import Transformer
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

WATER_LAND = 0
WATER_OCEAN = 1
WATER_RIVER = 2
WATER_LAKE = 3

DEFAULT_WATER_DIR = Path(__file__).resolve().parents[2] / "data" / "water"


@dataclass
class _WaterRaster:
    path: Path
    crs: CRS
    bounds_wgs84: Tuple[float, float, float, float]
    to_crs: Transformer
    width: int
    height: int
    tf_a: float
    tf_c: float
    tf_e: float
    tf_f: float


class WaterMask:
    """Samples water classes (0=land, 1=ocean, 2=river, 3=lake/reservoir) for hit coordinates."""

    def __init__(self, rasters: List[_WaterRaster]) -> None:
        self._rasters = rasters

    @classmethod
    def from_paths(cls, paths: Sequence[Path]) -> "WaterMask":
        rasters: List[_WaterRaster] = []
        wgs84 = CRS.from_epsg(4326)
        for p in paths:
            files = sorted(p.glob("*.tif")) + sorted(p.glob("*.tiff")) if p.is_dir() else ([p] if p.is_file() else [])
            for fp in files:
                if "_ids_" in fp.name:
                    continue
                try:
                    with rasterio.open(fp) as ds:
                        if ds.crs is None:
                            continue
                        b = transform_bounds(ds.crs, wgs84, *ds.bounds, densify_pts=8)
                        tf = ds.transform
                        rasters.append(
                            _WaterRaster(
                                path=fp,
                                crs=ds.crs,
                                bounds_wgs84=(b[0], b[1], b[2], b[3]),
                                to_crs=Transformer.from_crs(wgs84, ds.crs, always_xy=True),
                                width=ds.width,
                                height=ds.height,
                                tf_a=float(tf.a),
                                tf_c=float(tf.c),
                                tf_e=float(tf.e),
                                tf_f=float(tf.f),
                            )
                        )
                except Exception:
                    continue
        return cls(rasters)

    @classmethod
    def default(cls) -> "WaterMask":
        if DEFAULT_WATER_DIR.exists():
            return cls.from_paths([DEFAULT_WATER_DIR])
        return cls([])

    @property
    def sources(self) -> List[str]:
        return [r.path.name for r in self._rasters]

    def sample_ground_hits(
        self,
        lat: np.ndarray,
        lon: np.ndarray,
        elev: np.ndarray,
        normal_z: np.ndarray,
        ocean_fallback: bool = True,
    ) -> np.ndarray:
        """Return uint8 water class array (0=land, 1=ocean, 2=river, 3=lake) for 1D hit arrays."""
        n = len(lat)
        out = np.zeros(n, dtype=np.uint8)
        if n == 0:
            return out
        covered = np.zeros(n, dtype=bool)

        min_lon, max_lon = float(np.nanmin(lon)), float(np.nanmax(lon))
        min_lat, max_lat = float(np.nanmin(lat)), float(np.nanmax(lat))

        for r in self._rasters:
            b = r.bounds_wgs84
            if max_lon < b[0] or min_lon > b[2] or max_lat < b[1] or min_lat > b[3]:
                continue
            x, y = r.to_crs.transform(lon, lat)
            col = np.floor((x - r.tf_c) / r.tf_a).astype(np.int64)
            row = np.floor((y - r.tf_f) / r.tf_e).astype(np.int64)
            in_b = (col >= 0) & (col < r.width) & (row >= 0) & (row < r.height) & (~covered)
            if not np.any(in_b):
                continue

            c_sub = col[in_b]
            r_sub = row[in_b]
            c0, c1 = int(c_sub.min()), int(c_sub.max()) + 1
            r0, r1 = int(r_sub.min()), int(r_sub.max()) + 1
            win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
            with rasterio.open(r.path) as ds:
                patch = ds.read(1, window=win)
            vals = patch[r_sub - r0, c_sub - c0]
            valid = vals != 255
            idx_all = np.flatnonzero(in_b)
            idx_ok = idx_all[valid]
            out[idx_ok] = vals[valid]
            covered[idx_ok] = True

        # Outside local water mask rasters (e.g. open sea or global DEM), detect flat sea level
        if ocean_fallback:
            uncov = ~covered
            if np.any(uncov):
                is_sea = uncov & (elev <= 0.25) & (normal_z >= 0.9992)
                out[is_sea] = WATER_OCEAN

        return out


def _ocean_region_name(lat: float, lon: float) -> str:
    """Friendly sea/ocean name around Taiwan, falling back to generic ocean globally."""
    if 20.5 <= lat <= 26.8 and 117.5 <= lon <= 124.0:
        if lat >= 25.30:
            return "東海"
        if lat <= 21.95:
            return "巴士海峽"
        spine_lon = 120.85 + (lat - 22.0) * 0.30
        return "台灣海峽" if lon < spine_lon else "太平洋"
    return "海域"


class WaterNameLookup:
    """Fast thread-safe single-point lookup for river, lake/reservoir, and ocean names."""

    def __init__(
        self,
        id_tif: Optional[Path] = None,
        names_json: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._ds: Optional[rasterio.DatasetReader] = None
        self._to_crs: Optional[Transformer] = None
        self._names: Dict[int, Dict[str, str]] = {}
        self._width = 0
        self._height = 0
        self._tf_a = self._tf_c = self._tf_e = self._tf_f = 0.0

        if id_tif and id_tif.exists() and names_json and names_json.exists():
            ds = rasterio.open(id_tif)
            if ds.crs is not None:
                self._ds = ds
                self._to_crs = Transformer.from_crs(CRS.from_epsg(4326), ds.crs, always_xy=True)
                self._width, self._height = ds.width, ds.height
                tf = ds.transform
                self._tf_a, self._tf_c = float(tf.a), float(tf.c)
                self._tf_e, self._tf_f = float(tf.e), float(tf.f)
                raw = json.loads(names_json.read_text(encoding="utf-8"))
                self._names = {int(k): v for k, v in raw.items()}
            else:
                ds.close()

    @classmethod
    def default(cls) -> "WaterNameLookup":
        id_tif = DEFAULT_WATER_DIR / "taiwan_water_ids_20m.tif"
        names_json = DEFAULT_WATER_DIR / "taiwan_water_names.json"
        if id_tif.exists() and names_json.exists():
            return cls(id_tif=id_tif, names_json=names_json)
        return cls()

    @property
    def is_loaded(self) -> bool:
        return self._ds is not None

    def close(self) -> None:
        with self._lock:
            if self._ds is not None:
                self._ds.close()
                self._ds = None

    def lookup(
        self, lat: float, lon: float, elev: Optional[float] = None
    ) -> Optional[Dict[str, str]]:
        """Look up water body info at WGS84 (lat, lon). Returns None if on land."""
        if not (np.isfinite(lat) and np.isfinite(lon)):
            return None

        in_raster = False
        if self._ds is not None and self._to_crs is not None:
            x, y = self._to_crs.transform(lon, lat)
            col = int(np.floor((x - self._tf_c) / self._tf_a))
            row = int(np.floor((y - self._tf_f) / self._tf_e))
            if 0 <= col < self._width and 0 <= row < self._height:
                in_raster = True
                with self._lock:
                    if self._ds is None:
                        return None
                    val = int(self._ds.read(1, window=rasterio.windows.Window(col, row, 1, 1))[0, 0])
                if val == 0 or val == 65535:
                    return None
                if val == 1:
                    return {"name": _ocean_region_name(lat, lon), "basin": "", "kind": "ocean", "kind_label": "海域"}
                info = self._names.get(val)
                if info:
                    return dict(info)
                return {"name": "水域", "basin": "", "kind": "river", "kind_label": "水域"}

        # Outside Taiwan raster extent: identify sea-level ocean
        if not in_raster and elev is not None and np.isfinite(elev) and elev <= 0.25:
            return {"name": _ocean_region_name(lat, lon), "basin": "", "kind": "ocean", "kind_label": "海域"}
        return None

