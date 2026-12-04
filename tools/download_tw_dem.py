#!/usr/bin/env python3
"""Standalone downloader & updater for Taiwan MOI 20M DTM open data (data.gov.tw #35430)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import rasterio
import rasterio.windows
import requests
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.transform import Affine

DATA_GOV_API = "https://data.gov.tw/api/v2/rest/dataset/{dataset_id}"
DEFAULT_DATASET_ID = 35430
DEFAULT_MOI_CSV_URL = (
    "https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/"
    "84CF211B-4788-4FEF-B296-0F292C1DCBB8/resource/"
    "279E125C-24C9-41C5-ABE4-B4E8EE506748/download"
)
HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}


def fetch_catalog(
    dataset_id: int, timeout: int = 4, csv_url_override: str | None = None
) -> Tuple[str, List[Dict[str, str]]]:
    """Fetch dataset metadata and CSV resource catalog (with automatic MOI direct fallback)."""
    modified = ""
    csv_url = csv_url_override
    if not csv_url:
        try:
            resp = requests.get(
                DATA_GOV_API.format(dataset_id=dataset_id),
                timeout=timeout,
                headers=HTTP_HEADERS,
            )
            resp.raise_for_status()
            payload = resp.json()["result"]
            modified = str(payload.get("modifiedDate", ""))
            for dist in payload.get("distribution", []):
                if dist.get("resourceFormat", "").upper() == "CSV" and dist.get("resourceDownloadUrl"):
                    csv_url = dist["resourceDownloadUrl"]
                    break
        except Exception as exc:
            if dataset_id == DEFAULT_DATASET_ID:
                print(f"  [Info] data.gov.tw API unreachable ({exc}); using direct MOI CSV URL.")
                csv_url = DEFAULT_MOI_CSV_URL
            else:
                raise
    if not csv_url:
        raise RuntimeError(f"No CSV resource found in dataset {dataset_id}")
    csv_resp = requests.get(csv_url, timeout=max(timeout, 20), headers=HTTP_HEADERS)
    csv_resp.raise_for_status()
    if not modified:
        modified = csv_resp.headers.get("Last-Modified") or csv_resp.headers.get("ETag") or "unknown"
    text = csv_resp.content.decode("utf-8-sig", errors="replace")
    return modified, list(csv.DictReader(io.StringIO(text)))


import time


def download_file(url: str, dst: Path, timeout: int = 60, max_retries: int = 8) -> Tuple[int, str]:
    """Stream-download URL to dst with HTTP Range resume & auto-retry; returns (bytes, sha256)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")

    expected = 0
    try:
        hr = requests.head(url, timeout=15, allow_redirects=True, headers=HTTP_HEADERS)
        if hr.status_code == 200 and hr.headers.get("Content-Length"):
            expected = int(hr.headers["Content-Length"])
    except Exception:
        pass

    for attempt in range(1, max_retries + 1):
        existing = tmp.stat().st_size if tmp.exists() else 0
        if expected > 0 and existing == expected:
            break
        headers = dict(HTTP_HEADERS)
        if existing > 0:
            headers["Range"] = f"bytes={existing}-"
            print(f"  resuming from {existing / 1e6:.1f} MB (attempt {attempt}/{max_retries})...", flush=True)
        try:
            with requests.get(url, stream=True, timeout=timeout, headers=headers) as r:
                if r.status_code == 416 and expected > 0 and existing >= expected:
                    break
                r.raise_for_status()
                if r.status_code == 206:
                    mode = "ab"
                    total = existing
                    cr = r.headers.get("Content-Range", "")
                    if "/" in cr and cr.split("/")[-1].isdigit():
                        expected = int(cr.split("/")[-1])
                else:
                    mode = "wb"
                    total = 0
                    if r.headers.get("Content-Length"):
                        expected = int(r.headers["Content-Length"])
                last_pct = int(total * 100 / expected) - 10 if expected > 0 else -10
                with open(tmp, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if not chunk:
                            continue
                        f.write(chunk)
                        total += len(chunk)
                        if expected > 0:
                            pct = int(total * 100 / expected)
                            if pct >= last_pct + 10:
                                print(
                                    f"  downloading: {pct:3d}% ({total / 1e6:.1f}/{expected / 1e6:.1f} MB)",
                                    flush=True,
                                )
                                last_pct = pct
            if expected == 0 or tmp.stat().st_size >= expected:
                break
        except (requests.exceptions.RequestException, OSError) as exc:
            got = tmp.stat().st_size if tmp.exists() else 0
            print(f"  [Warn] connection interrupted at {got / 1e6:.1f} MB ({exc}); retrying...", flush=True)
            if attempt == max_retries:
                raise
            time.sleep(2.0)

    h = hashlib.sha256()
    total = 0
    with open(tmp, "rb") as f:
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    tmp.replace(dst)
    return total, h.hexdigest()


def _parse_moi_grd_xyz(grd_path: Path) -> Tuple[np.ndarray, Affine, float]:
    """Fallback parser for Taiwan MOI ASCII .grd (E N Z per line) if GDAL cannot open it."""
    data = np.loadtxt(grd_path, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] < 3:
        raise ValueError(f"Unrecognized .grd layout in {grd_path}")
    xs = np.unique(np.round(data[:, 0], 3))
    ys = np.unique(np.round(data[:, 1], 3))
    dx = float(np.median(np.diff(xs)))
    dy = float(np.median(np.diff(ys)))
    x0, y_max = float(xs[0]), float(ys[-1])
    nx, ny = len(xs), len(ys)
    arr = np.full((ny, nx), -9999.0, dtype=np.float32)
    ix = np.round((data[:, 0] - x0) / dx).astype(np.int64)
    iy = np.round((y_max - data[:, 1]) / dy).astype(np.int64)
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    arr[iy[ok], ix[ok]] = data[ok, 2].astype(np.float32)
    return arr, Affine(dx, 0.0, x0 - 0.5 * dx, 0.0, -dy, y_max + 0.5 * dy), -9999.0


def convert_raster_to_tiled_geotiff(
    src_path: Path, dst_tif: Path, default_crs: str = "EPSG:3826"
) -> None:
    """Convert any GDAL-readable raster or MOI ASCII .grd to tiled north-up GeoTIFF + overviews.

    Streams in 256-row strips when opened via GDAL to keep peak RAM low even for full-Taiwan DEM.
    """
    dst_tif.parent.mkdir(parents=True, exist_ok=True)
    crs = CRS.from_string(default_crs)
    tmp = dst_tif.with_suffix(".tif.tmp")

    try:
        with rasterio.open(src_path) as src:
            h, w = src.height, src.width
            tf = src.transform
            if src.crs is not None:
                crs = src.crs
            nodata = float(src.nodata) if src.nodata is not None else -9999.0
            flip_y = tf.e > 0
            dst_tf = (
                Affine(tf.a, tf.b, tf.c, tf.d, -tf.e, tf.f + tf.e * h)
                if flip_y
                else tf
            )
            profile = {
                "driver": "GTiff",
                "height": h,
                "width": w,
                "count": 1,
                "dtype": "float32",
                "crs": crs,
                "transform": dst_tf,
                "nodata": nodata,
                "tiled": True,
                "blockxsize": 256,
                "blockysize": 256,
                "compress": "deflate",
                "predictor": 3,
                "BIGTIFF": "IF_SAFER",
            }
            strip = 256
            with rasterio.open(tmp, "w", **profile) as dst:
                for dst_row in range(0, h, strip):
                    rows = min(strip, h - dst_row)
                    src_row = (h - dst_row - rows) if flip_y else dst_row
                    win_src = rasterio.windows.Window(0, src_row, w, rows)
                    win_dst = rasterio.windows.Window(0, dst_row, w, rows)
                    chunk = src.read(1, window=win_src).astype(np.float32, copy=False)
                    if flip_y:
                        chunk = np.ascontiguousarray(chunk[::-1, :])
                    dst.write(chunk, 1, window=win_dst)
                factors = [f for f in (2, 4, 8, 16, 32) if min(h, w) // f >= 64]
                if factors:
                    dst.build_overviews(factors, Resampling.average)
                    dst.update_tags(ns="rio_overview", resampling="average")
        tmp.replace(dst_tif)
        return
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        if src_path.suffix.lower() != ".grd":
            raise

    arr, tf, nodata = _parse_moi_grd_xyz(src_path)
    if tf.e > 0:
        arr = np.ascontiguousarray(arr[::-1, :])
        tf = Affine(tf.a, tf.b, tf.c, tf.d, -tf.e, tf.f + tf.e * arr.shape[0])
    profile = {
        "driver": "GTiff",
        "height": arr.shape[0],
        "width": arr.shape[1],
        "count": 1,
        "dtype": "float32",
        "crs": crs,
        "transform": tf,
        "nodata": float(nodata),
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "deflate",
        "predictor": 3,
        "BIGTIFF": "IF_SAFER",
    }
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.write(arr, 1)
        factors = [f for f in (2, 4, 8, 16, 32) if min(arr.shape) // f >= 64]
        if factors:
            dst.build_overviews(factors, Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")
    tmp.replace(dst_tif)


def ingest_zip(zip_path: Path, out_dir: Path, default_crs: str = "EPSG:3826") -> List[str]:
    """Extract DEM files from ZIP and convert them to tiled GeoTIFFs inside out_dir."""
    converted: List[str] = []
    with tempfile.TemporaryDirectory(prefix="tw_dem_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(tmp_root)

        exts = {".tif", ".tiff", ".grd", ".asc", ".bil", ".flt"}
        candidates = sorted(p for p in tmp_root.rglob("*") if p.is_file() and p.suffix.lower() in exts)
        if not candidates:
            raise RuntimeError(f"No supported DEM rasters ({exts}) found inside {zip_path}")

        for idx, fp in enumerate(candidates, 1):
            dst_tif = out_dir / f"{fp.stem}.tif"
            print(f"  converting [{idx}/{len(candidates)}] {fp.name} -> {dst_tif.name}", flush=True)
            convert_raster_to_tiled_geotiff(fp, dst_tif, default_crs=default_crs)
            converted.append(dst_tif.name)
    return converted


def main() -> None:
    p = argparse.ArgumentParser(description="Download/update Taiwan MOI 20M DTM open data.")
    p.add_argument("--dataset-id", type=int, default=DEFAULT_DATASET_ID, help="data.gov.tw dataset ID")
    p.add_argument("--csv-url", type=str, default=None, help="Direct CSV catalog URL override")
    p.add_argument("--list", action="store_true", help="List available DEM regions from API and exit")
    p.add_argument("--region", type=str, default="不分幅_全台及澎湖DEM", help="Region name substring")
    p.add_argument("--output-dir", type=str, default="data/taiwan_20m", help="Target GeoTIFF directory")
    p.add_argument("--crs", type=str, default="EPSG:3826", help="Default CRS if missing (EPSG:3826)")
    p.add_argument("--local-zip", type=str, default=None, help="Convert an already-downloaded ZIP file")
    p.add_argument("--force", action="store_true", help="Re-download even if manifest matches")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}

    if args.local_zip:
        zp = Path(args.local_zip)
        print(f"[Ingest] Converting local ZIP: {zp}")
        files = ingest_zip(zp, out_dir, default_crs=args.crs)
        manifest["local_zip"] = {
            "source": str(zp.resolve()),
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "files": files,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Done] Converted {len(files)} GeoTIFF(s) into {out_dir}")
        return

    print(f"[API] Fetching catalog from data.gov.tw dataset {args.dataset_id}...")
    modified, rows = fetch_catalog(args.dataset_id, csv_url_override=args.csv_url)
    if args.list:
        print(f"Dataset modifiedDate: {modified}")
        for i, r in enumerate(rows, 1):
            print(f"  {i:2d}. {r.get('圖資名稱', '')} -> {r.get('連結網址', '')}")
        return

    matches = [r for r in rows if args.region in r.get("圖資名稱", "")]
    if not matches:
        raise SystemExit(f"No region matched '{args.region}'. Run with --list to see available names.")

    target = matches[0]
    name, url = target["圖資名稱"], target["連結網址"]
    prev = manifest.get(name, {})
    if not args.force and prev.get("url") == url and prev.get("dataset_modified") == modified:
        existing = [f for f in prev.get("files", []) if (out_dir / f).exists()]
        if existing:
            print(f"[Up-to-date] '{name}' (modified {modified}) already installed: {existing}")
            return

    print(f"[Download] {name}\n  URL: {url}")
    cache_zip = out_dir / "_downloads" / f"{name}.zip"
    nbytes, sha = download_file(url, cache_zip)
    print(f"[Downloaded] {nbytes / 1e6:.2f} MB (sha256={sha[:12]}...)")

    files = ingest_zip(cache_zip, out_dir, default_crs=args.crs)
    manifest[name] = {
        "dataset_id": args.dataset_id, "dataset_modified": modified, "url": url,
        "bytes": nbytes, "sha256": sha,
        "updated_utc": datetime.now(timezone.utc).isoformat(), "files": files,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(out_dir / "_downloads", ignore_errors=True)
    print(f"[Done] Installed {len(files)} GeoTIFF(s) into {out_dir}")


if __name__ == "__main__":
    main()
