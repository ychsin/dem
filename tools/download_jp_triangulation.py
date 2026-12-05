#!/usr/bin/env python3
"""Download & update Japan Triangulation Points from GSI (国土地理院 地理院タイル 基準点).

Data source:
- Control points (GeoJSON tiles): https://maps.gsi.go.jp/xyz/cp/{z}/{x}/{y}.geojson
- Elevation (10m DEM PNG tiles):  https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png
- Tile index (Cocotile CSV):      https://cyberjapandata.gsi.go.jp/xyz/cocotile/{z}/{x}/{y}.csv

Attribution: 出典：国土地理院（地理院タイル 基準点・標高タイル）
"""

from __future__ import annotations

import argparse
import io
import json
import math
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import requests
from PIL import Image

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}
GSI_CP_URL = "https://maps.gsi.go.jp/xyz/cp/{z}/{x}/{y}.geojson"
GSI_DEM_PNG_URL = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png"
GSI_COCOTILE_URL = "https://cyberjapandata.gsi.go.jp/xyz/cocotile/{z}/{x}/{y}.csv"

# Japan bounding box covering Hokkaido, Honshu, Shikoku, Kyushu, Ryukyu/Okinawa, Izu/Ogasawara
JAPAN_BBOX = (122.5, 20.0, 154.5, 46.0)  # (min_lon, min_lat, max_lon, max_lat)

GSI_GRADE_MAP: Dict[str, Tuple[int, str]] = {
    "一等三角点": (1, "一等三角點"),
    "二等三角点": (2, "二等三角點"),
    "三等三角点": (3, "三等三角點"),
    "四等三角点": (4, "四等三角點"),
    "電子基準点": (6, "電子基準點"),
}

_TLS = threading.local()


def _session() -> requests.Session:
    sess = getattr(_TLS, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(HTTP_HEADERS)
        adapter = requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        _TLS.session = sess
    return sess


def lonlat_to_tile_xy(lon: float, lat: float, z: int) -> Tuple[int, int]:
    """Convert WGS84/JGD2011 (lon, lat) to slippy tile (x, y) at zoom z."""
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    x = int(math.floor((lon + 180.0) / 360.0 * n))
    y = int(math.floor((1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) * 0.5 * n))
    return max(0, min(n - 1, x)), max(0, min(n - 1, y))


def lonlat_to_tile_pixel(lon: float, lat: float, x: int, y: int, z: int, size: int = 256) -> Tuple[float, float]:
    """Return fractional (px, py) inside a 256x256 tile for (lon, lat)."""
    n = 1 << z
    lat_c = max(-85.05112878, min(85.05112878, lat))
    xf = (lon + 180.0) / 360.0 * n
    yf = (1.0 - math.asinh(math.tan(math.radians(lat_c))) / math.pi) * 0.5 * n
    return max(0.0, min(size - 1.0, (xf - x) * size)), max(0.0, min(size - 1.0, (yf - y) * size))


def decode_gsi_dem_png(raw_png: bytes) -> Optional[np.ndarray]:
    """Decode GSI 24-bit RGB DEM PNG tile into float32 meters (NaN for nodata)."""
    try:
        with Image.open(io.BytesIO(raw_png)) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.int32)
    except Exception:
        return None
    val = (arr[:, :, 0] << 16) | (arr[:, :, 1] << 8) | arr[:, :, 2]
    nodata = val == (1 << 23)
    elev = np.where(val < (1 << 23), val * 0.01, (val - (1 << 24)) * 0.01).astype(np.float32)
    elev[nodata] = np.nan
    return elev


def sample_dem_tile(dem: Optional[np.ndarray], lon: float, lat: float, x: int, y: int, z: int) -> Optional[float]:
    """Sample elevation (m) at (lon, lat) from decoded GSI DEM tile."""
    if dem is None or dem.size == 0:
        return None
    h, w = dem.shape
    px, py = lonlat_to_tile_pixel(lon, lat, x, y, z, size=w)
    ix, iy = min(w - 1, max(0, int(round(px)))), min(h - 1, max(0, int(round(py))))
    v = float(dem[iy, ix])
    if math.isfinite(v):
        return round(v, 1)
    patch = dem[max(0, iy - 1) : min(h, iy + 2), max(0, ix - 1) : min(w, ix + 2)]
    valid = patch[np.isfinite(patch)]
    return round(float(np.mean(valid)), 1) if valid.size > 0 else None


def classify_gsi_cp(props: Dict[str, Any], include_grades: Set[int]) -> Optional[Tuple[int, str]]:
    """Map GSI 基準点種別 to project (grade, grade_label) or None if excluded."""
    kind = str(props.get("基準点種別", "")).strip()
    mapped = GSI_GRADE_MAP.get(kind)
    if mapped is None:
        mapped = (6, kind) if "水準点" in kind else None
    if mapped is None or mapped[0] not in include_grades:
        return None
    return mapped


def parse_gsi_cp_geojson(
    raw_bytes: bytes,
    include_grades: Set[int],
    dem_arr: Optional[np.ndarray] = None,
    tile_xyz: Optional[Tuple[int, int, int]] = None,
) -> List[Dict[str, Any]]:
    """Parse one GSI cp GeoJSON tile into standardized triangulation point dicts."""
    try:
        data = json.loads(raw_bytes.decode("utf-8"))
    except Exception:
        return []
    out: List[Dict[str, Any]] = []
    for feat in data.get("features") or []:
        geom = feat.get("geometry") or {}
        if geom.get("type") != "Point":
            continue
        coords = geom.get("coordinates") or []
        if len(coords) < 2:
            continue
        try:
            lon, lat = float(coords[0]), float(coords[1])
        except Exception:
            continue
        props = feat.get("properties") or {}
        classified = classify_gsi_cp(props, include_grades)
        if classified is None:
            continue
        grade, grade_label = classified
        name = str(props.get("点名", "")).strip()
        code = str(props.get("基準点コード", "")).strip()
        number = str(props.get("点番号", "")).strip() or code
        if not name:
            name = number or grade_label
        status_jp = str(props.get("成果状態", "")).strip()
        if status_jp == "正常":
            status_code, status_label = "V", "尚存"
        elif status_jp:
            status_code, status_label = "X", status_jp
        else:
            status_code, status_label = "?", "未知"

        elev: Optional[float] = None
        if len(coords) >= 3 and coords[2] is not None:
            try:
                fv = float(coords[2])
                if math.isfinite(fv):
                    elev = round(fv, 1)
            except Exception:
                elev = None
        if elev is None and dem_arr is not None and tile_xyz is not None:
            elev = sample_dem_tile(dem_arr, lon, lat, tile_xyz[0], tile_xyz[1], tile_xyz[2])

        out.append({
            "name": name, "grade": grade, "grade_label": grade_label,
            "number": number, "stone_type": "国土地理院",
            "status_code": status_code, "status": status_label,
            "map_name": code[:8] if code else "",
            "lat": round(lat, 7), "lon": round(lon, 7), "elev": elev,
        })
    return out


def _get_with_retry(url: str, timeout: float = 12.0, retries: int = 2) -> Optional[bytes]:
    sess = _session()
    for attempt in range(retries + 1):
        try:
            r = sess.get(url, timeout=timeout)
            if r.status_code == 200:
                return r.content
            if r.status_code == 404:
                return None
            if r.status_code >= 500 or r.status_code == 429:
                continue
            return None
        except Exception:
            if attempt >= retries:
                return None
    return None


def _cocotile_has_land(z: int, x: int, y: int, timeout: float) -> bool:
    raw = _get_with_retry(GSI_COCOTILE_URL.format(z=z, x=x, y=y), timeout=timeout, retries=1)
    if not raw:
        return False
    tokens = set(raw.decode("ascii", errors="ignore").strip().split(","))
    return bool(tokens & {"cp", "dem_png", "dem"})


def _expand_tiles(tiles: Iterable[Tuple[int, int]], z_from: int, z_to: int) -> List[Tuple[int, int]]:
    factor = 1 << (z_to - z_from)
    return [
        (x * factor + dx, y * factor + dy)
        for x, y in tiles
        for dx in range(factor)
        for dy in range(factor)
    ]


def discover_japan_tiles(
    target_z: int,
    bbox: Tuple[float, float, float, float] = JAPAN_BBOX,
    workers: int = 24,
    timeout: float = 12.0,
) -> List[Tuple[int, int]]:
    """Discover GSI land/control-point tiles at target_z using cocotile quadtree pruning."""
    min_lon, min_lat, max_lon, max_lat = bbox
    x0, y1 = lonlat_to_tile_xy(min_lon, min_lat, 8)
    x1, y0 = lonlat_to_tile_xy(max_lon, max_lat, 8)
    z8_all = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]

    def filter_level(z: int, candidates: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        kept: List[Tuple[int, int]] = []
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_cocotile_has_land, z, x, y, timeout): (x, y) for x, y in candidates}
            for fut in as_completed(futs):
                if fut.result():
                    kept.append(futs[fut])
        kept.sort()
        return kept

    z8 = filter_level(8, z8_all)
    print(f"  [Discover] z=8: {len(z8)}/{len(z8_all)} land tiles", flush=True)
    if target_z <= 8:
        return z8

    z10_cand = _expand_tiles(z8, 8, 10)
    z10 = filter_level(10, z10_cand)
    print(f"  [Discover] z=10: {len(z10)}/{len(z10_cand)} land tiles", flush=True)
    if target_z <= 10:
        return z10

    z12_cand = _expand_tiles(z10, 10, target_z)
    print(f"  [Discover] z={target_z}: {len(z12_cand)} candidate tiles to fetch", flush=True)
    return z12_cand


def _fetch_one_tile(
    z: int,
    x: int,
    y: int,
    include_grades: Set[int],
    fetch_dem: bool,
    timeout: float,
) -> List[Dict[str, Any]]:
    raw_geo = _get_with_retry(GSI_CP_URL.format(z=z, x=x, y=y), timeout=timeout, retries=2)
    if not raw_geo:
        return []
    prelim = parse_gsi_cp_geojson(raw_geo, include_grades=include_grades)
    if not prelim or not fetch_dem:
        return prelim
    raw_dem = _get_with_retry(GSI_DEM_PNG_URL.format(z=z, x=x, y=y), timeout=timeout, retries=1)
    dem_arr = decode_gsi_dem_png(raw_dem) if raw_dem else None
    if dem_arr is None:
        return prelim
    return parse_gsi_cp_geojson(raw_geo, include_grades=include_grades, dem_arr=dem_arr, tile_xyz=(x, y, z))


def download_japan_triangulation(
    include_grades: Set[int],
    bbox: Tuple[float, float, float, float] = JAPAN_BBOX,
    fetch_dem: bool = True,
    workers: int = 24,
    timeout: float = 12.0,
) -> List[Dict[str, Any]]:
    """Download and deduplicate Japan triangulation points from GSI tiles."""
    target_z = 8 if include_grades <= {1, 6} else 12
    tiles = discover_japan_tiles(target_z=target_z, bbox=bbox, workers=workers, timeout=timeout)

    raw_points: List[Dict[str, Any]] = []
    done = 0
    total = len(tiles)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [
            ex.submit(_fetch_one_tile, target_z, x, y, include_grades, fetch_dem, timeout)
            for x, y in tiles
        ]
        for fut in as_completed(futs):
            done += 1
            pts = fut.result()
            if pts:
                raw_points.extend(pts)
            if done % 500 == 0 or done == total:
                print(f"  [Fetch] {done}/{total} tiles processed ({len(raw_points)} raw pts)", flush=True)

    seen: Set[Tuple[str, float, float, int]] = set()
    unique: List[Dict[str, Any]] = []
    for pt in raw_points:
        key = (pt["name"], round(pt["lat"], 5), round(pt["lon"], 5), pt["grade"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(pt)

    unique.sort(
        key=lambda x: (
            x["grade"],
            0 if x["status_code"] == "V" else 1,
            -(x["elev"] if x["elev"] is not None else -9999.0),
        )
    )
    return unique


def main() -> None:
    p = argparse.ArgumentParser(description="Download Japan triangulation points from GSI (国土地理院).")
    p.add_argument("--output", type=str, default="data/triangulation/japan_triangulation.json")
    p.add_argument(
        "--grades",
        type=str,
        default="1,2,3",
        help="Comma-separated grades: 1=一等, 2=二等, 3=三等, 4=四等, 6=電子基準点/水準点 (default: 1,2,3)",
    )
    p.add_argument("--no-dem", action="store_true", help="Skip fetching GSI DEM PNG tiles for elevations")
    p.add_argument("--workers", type=int, default=24)
    p.add_argument("--timeout", type=float, default=12.0)
    p.add_argument("--bbox", type=str, default=None, help="Optional bbox 'min_lon,min_lat,max_lon,max_lat'")
    args = p.parse_args()

    include_grades = {int(tok.strip()) for tok in args.grades.split(",") if tok.strip().isdigit()}
    if not include_grades:
        raise SystemExit("No valid grades specified.")

    bbox = JAPAN_BBOX
    if args.bbox:
        parts = [float(x.strip()) for x in args.bbox.split(",")]
        if len(parts) != 4:
            raise SystemExit("--bbox must be min_lon,min_lat,max_lon,max_lat")
        bbox = (parts[0], parts[1], parts[2], parts[3])

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Download] Japan GSI triangulation points (grades={sorted(include_grades)}, dem={not args.no_dem})...", flush=True)
    points = download_japan_triangulation(
        include_grades=include_grades,
        bbox=bbox,
        fetch_dem=not args.no_dem,
        workers=args.workers,
        timeout=args.timeout,
    )
    by_grade = Counter(pt["grade"] for pt in points)
    by_status = Counter(pt["status"] for pt in points)
    with_elev = sum(1 for pt in points if pt["elev"] is not None)
    print(
        f"  parsed {len(points)} unique points ({with_elev} with elev) | "
        f"by grade: {dict(sorted(by_grade.items()))} | status: {dict(by_status)}",
        flush=True,
    )

    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "国土地理院 基準点 (GSI Control Points)",
        "attribution": "出典：国土地理院（地理院タイル 基準点・標高タイル）",
        "source_url": "https://maps.gsi.go.jp/xyz/cp/{z}/{x}/{y}.geojson",
        "crs": "EPSG:4326",
        "datum_note": "JGD2011 (compatible with WGS84); elevations sampled from GSI dem_png tiles",
        "count": len(points),
        "grade_counts": {str(k): v for k, v in sorted(by_grade.items())},
        "points": points,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"[Done] Saved {len(points)} Japan triangulation points to {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
