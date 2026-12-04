#!/usr/bin/env python3
"""Download official Taiwan WRA water polygons and build a 20m water mask GeoTIFF.

Sources (經濟部水利署 gic.wra.gov.tw):
  - RIVERPOLY : 全台河川面 (class 2)
  - RESERVOIR : 全台水庫蓄水範圍 (class 3)
  - LAKE      : 全台湖泊埤塘 (class 3)
Combined with Taiwan 20M DTM NoData ocean mask (class 1) -> data/water/taiwan_water_20m.tif
  0 = Land, 1 = Ocean, 2 = River, 3 = Lake / Reservoir
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import rasterio
import rasterio.features
import rasterio.windows
import requests
import shapefile
from pyproj import CRS, Transformer
from rasterio.enums import Resampling

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}
WRA_BASE = "https://gic.wra.gov.tw/Gis/gic/API/Google/DownLoad.aspx?fname={fname}&filetype=SHP"
WRA_LAYERS: List[Tuple[str, int, str]] = [
    ("RIVERPOLY", 2, "全台河川面"),
    ("LAKE", 3, "全台湖泊與水庫"),
]


def download_zip(url: str, dst: Path, timeout: int = 60, max_retries: int = 4) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=HTTP_HEADERS) as r:
                r.raise_for_status()
                total = 0
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=256 * 1024):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
            tmp.replace(dst)
            return total
        except Exception as exc:
            print(f"  [Warn] attempt {attempt}/{max_retries} failed: {exc}", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(2.0)
    return 0


def _transform_coords(coords: Any, tr: Transformer) -> Any:
    if not coords:
        return coords
    if isinstance(coords[0], (int, float)):
        return tr.transform(coords[0], coords[1])
    return [_transform_coords(c, tr) for c in coords]


def _detect_shp_crs(shp_path: Path) -> CRS:
    prj = shp_path.with_suffix(".prj")
    if prj.exists():
        txt = prj.read_text(encoding="utf-8", errors="ignore").strip()
        if txt:
            try:
                return CRS.from_wkt(txt)
            except Exception:
                pass
    return CRS.from_epsg(3826)


def _detect_shp_encoding(shp_path: Path) -> str:
    cpg = shp_path.with_suffix(".cpg")
    if cpg.exists():
        enc = cpg.read_text(encoding="utf-8", errors="ignore").strip()
        if enc:
            return enc
    return "cp950"


def iter_shp_features(
    shp_path: Path, target_crs: CRS, layer_code: int
) -> Iterable[Tuple[Dict[str, Any], str, str]]:
    """Yield (geom, name, basin) from a WRA Shapefile, reprojected to target_crs."""
    src_crs = _detect_shp_crs(shp_path)
    enc = _detect_shp_encoding(shp_path)
    tr = Transformer.from_crs(src_crs, target_crs, always_xy=True) if src_crs != target_crs else None
    with shapefile.Reader(str(shp_path), encoding=enc, encodingErrors="replace") as sf:
        fields = [f[0] for f in sf.fields[1:]]
        for sr in sf.iterShapeRecords():
            shape = sr.shape
            if shape.shapeType not in (shapefile.POLYGON, shapefile.POLYGONZ, shapefile.POLYGONM):
                continue
            geom = shape.__geo_interface__
            if not geom or not geom.get("coordinates"):
                continue
            if tr is not None:
                geom = {"type": geom["type"], "coordinates": _transform_coords(geom["coordinates"], tr)}
            rec = dict(zip(fields, sr.record))
            if layer_code == 2:
                name = str(rec.get("RIVER_NAME") or "").strip() or "未命名河道"
                basin = str(rec.get("RIVER_FROM") or "").strip()
            else:
                name = str(rec.get("NAME") or "").strip() or "未命名湖泊"
                alias = str(rec.get("ALIAS") or "").strip()
                basin = alias if (alias and alias != name) else ""
            yield geom, name, basin


def build_water_mask(
    dem_tif: Path,
    layer_zips: List[Tuple[Path, int, str]],
    out_tif: Path,
    out_id_tif: Path,
    out_names_json: Path,
) -> Dict[str, Any]:
    with rasterio.open(dem_tif) as dem:
        h, w = dem.height, dem.width
        tf, dst_crs, dem_nodata = dem.transform, dem.crs, dem.nodata
        print(f"[Mask] Initializing {w}x{h} ocean mask from {dem_tif.name}...", flush=True)
        mask = np.zeros((h, w), dtype=np.uint8)
        id_mask = np.zeros((h, w), dtype=np.uint16)
        for r0 in range(0, h, 512):
            rows = min(512, h - r0)
            arr = dem.read(1, window=rasterio.windows.Window(0, r0, w, rows))
            is_nd = (~np.isfinite(arr)) | (arr <= -500.0)
            if dem_nodata is not None and np.isfinite(dem_nodata):
                is_nd |= arr == dem_nodata
            mask[r0 : r0 + rows, :] = np.where(is_nd, np.uint8(1), np.uint8(0))
            id_mask[r0 : r0 + rows, :] = np.where(is_nd, np.uint16(1), np.uint16(0))

    stats: Dict[str, Any] = {}
    name_to_id: Dict[Tuple[int, str, str], int] = {}
    id_table: Dict[str, Dict[str, str]] = {}
    next_id = 2

    with tempfile.TemporaryDirectory(prefix="tw_water_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for zp, code, label in layer_zips:
            sub = tmp_root / zp.stem
            sub.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(sub)
            shapes_id: List[Tuple[Dict[str, Any], int]] = []
            for shp in sorted(sub.rglob("*.shp")):
                for geom, name, basin in iter_shp_features(shp, dst_crs, code):
                    key = (code, name, basin)
                    wid = name_to_id.get(key)
                    if wid is None:
                        wid = next_id
                        next_id += 1
                        name_to_id[key] = wid
                        id_table[str(wid)] = {
                            "name": name,
                            "basin": basin,
                            "kind": "river" if code == 2 else "lake",
                            "kind_label": "河道" if code == 2 else "湖泊 / 水庫",
                        }
                    shapes_id.append((geom, wid))
            print(f"[Rasterize] {label} ({zp.name}): {len(shapes_id)} polygons -> class {code}", flush=True)
            if shapes_id:
                burned_id = rasterio.features.rasterize(
                    shapes=shapes_id, out_shape=(h, w), transform=tf,
                    fill=0, dtype="uint16", all_touched=True,
                )
                take = (burned_id > 0) & (mask != 1)
                mask = np.where(take, np.uint8(code), mask)
                id_mask = np.where(take, burned_id, id_mask)
            stats[label] = {"polygons": len(shapes_id), "class": code}

    out_tif.parent.mkdir(parents=True, exist_ok=True)
    for target, data_arr, dtype_str, nd_val in (
        (out_tif, mask, "uint8", 255),
        (out_id_tif, id_mask, "uint16", 65535),
    ):
        tmp_tif = target.with_suffix(".tif.tmp")
        profile = {
            "driver": "GTiff", "height": h, "width": w, "count": 1, "dtype": dtype_str,
            "crs": dst_crs, "transform": tf, "nodata": nd_val,
            "tiled": True, "blockxsize": 256, "blockysize": 256, "compress": "deflate",
        }
        print(f"[Save] Writing {target} with overviews...", flush=True)
        with rasterio.open(tmp_tif, "w", **profile) as dst:
            dst.write(data_arr, 1)
            factors = [f for f in (2, 4, 8, 16, 32) if min(h, w) // f >= 64]
            if factors:
                dst.build_overviews(factors, Resampling.nearest)
        tmp_tif.replace(target)

    out_names_json.write_text(json.dumps(id_table, ensure_ascii=False, indent=2), encoding="utf-8")
    stats["named_bodies"] = len(id_table)
    stats["pixel_counts"] = {
        "land_px": int(np.sum(mask == 0)),
        "ocean_px": int(np.sum(mask == 1)),
        "river_px": int(np.sum(mask == 2)),
        "lake_px": int(np.sum(mask == 3)),
    }
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Download Taiwan WRA water polygons and build 20m water mask.")
    p.add_argument("--dem", type=str, default="data/taiwan_20m/dem_20m.tif")
    p.add_argument("--output-dir", type=str, default="data/water")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    dem_tif = Path(args.dem)
    if not dem_tif.exists():
        raise SystemExit(f"Reference DEM not found: {dem_tif}. Run tools/download_tw_dem.py first.")

    out_dir = Path(args.output_dir)
    dl_dir = out_dir / "_downloads"
    out_tif = out_dir / "taiwan_water_20m.tif"
    out_id_tif = out_dir / "taiwan_water_ids_20m.tif"
    out_names_json = out_dir / "taiwan_water_names.json"

    layer_zips: List[Tuple[Path, int, str]] = []
    for fname, code, label in WRA_LAYERS:
        zp = dl_dir / f"{fname}.zip"
        if args.force or not zp.exists():
            print(f"[Download] {label} ({fname})...", flush=True)
            nb = download_zip(WRA_BASE.format(fname=fname), zp)
            print(f"  downloaded {nb / 1e6:.2f} MB", flush=True)
        layer_zips.append((zp, code, label))

    stats = build_water_mask(dem_tif, layer_zips, out_tif, out_id_tif, out_names_json)
    manifest = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "source": "經濟部水利署 gic.wra.gov.tw (RIVERPOLY + LAKE) + MOI 20M DTM Ocean Mask",
        "classes": {"0": "land", "1": "ocean", "2": "river", "3": "lake_or_reservoir"},
        "file": out_tif.name,
        "id_file": out_id_tif.name,
        "names_file": out_names_json.name,
        "stats": stats,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(dl_dir, ignore_errors=True)
    print(
        f"[Done] Built {out_tif.name} ({out_tif.stat().st_size / 1e6:.2f} MB) & "
        f"{out_id_tif.name} ({out_id_tif.stat().st_size / 1e6:.2f} MB) | "
        f"{stats['named_bodies']} named water bodies | {stats['pixel_counts']}"
    )


if __name__ == "__main__":
    main()
