#!/usr/bin/env python3
"""Download & update Taiwan MOI triangulation points (1st/2nd/3rd order) in WGS84."""

from __future__ import annotations

import argparse
import csv
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
from pyproj import CRS, Transformer

HTTP_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; dem-renderer/0.1)"}
DATA_GOV_API = "https://data.gov.tw/api/v2/rest/dataset/{dataset_id}"

MOI_DATASETS: List[Tuple[int, int, str, str]] = [
    (
        26479, 1, "一等三角點",
        "https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/"
        "2253379D-D53E-41C0-8172-6C4FEA1662D8/resource/"
        "C0ABE79D-370D-46DA-BC5A-C06D93D8D4D9/download",
    ),
    (
        26483, 2, "二等三角點",
        "https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/"
        "6FB68EA9-F3E4-470B-8905-A9400AC69CC5/resource/"
        "26A7204C-4416-4DB9-893F-9458174385FC/download",
    ),
    (
        26485, 3, "三等三角點",
        "https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/"
        "C4B25E17-FE57-4879-87E0-4C7BBEA16EB5/resource/"
        "EB54A84E-54A9-4D68-9457-4BD82E4854B4/download",
    ),
]

TWD67_CRS = CRS.from_proj4(
    "+proj=longlat +ellps=aust_SA "
    "+towgs84=-752,-358,-179,-0.0000011698,0.0000018398,0.0000009822,0.00002329 +no_defs"
)
TWD67_TO_WGS84 = Transformer.from_crs(TWD67_CRS, "EPSG:4326", always_xy=True)


def decode_csv_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp950", "big5"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _safe_float(val: str) -> Optional[float]:
    s = val.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def resolve_csv_url(dataset_id: int, fallback_url: str, timeout: int = 4) -> Tuple[str, str]:
    try:
        resp = requests.get(DATA_GOV_API.format(dataset_id=dataset_id), timeout=timeout, headers=HTTP_HEADERS)
        resp.raise_for_status()
        res = resp.json()["result"]
        modified = str(res.get("modifiedDate", ""))
        for dist in res.get("distribution", []):
            if dist.get("resourceFormat", "").upper() == "CSV" and dist.get("resourceDownloadUrl"):
                return dist["resourceDownloadUrl"], modified
    except Exception:
        pass
    return fallback_url, ""


def parse_moi_triangulation_csv(
    raw: bytes, default_grade: int, grade_label: str
) -> List[Dict[str, Any]]:
    text = decode_csv_bytes(raw)
    reader = csv.reader(io.StringIO(text))
    if not next(reader, None):
        return []
    points: List[Dict[str, Any]] = []
    for rec in reader:
        if len(rec) < 13:
            continue
        name = rec[1].strip()
        if not name:
            continue
        vals = [_safe_float(rec[i]) for i in (6, 7, 8, 9, 10, 11)]
        if any(v is None for v in vals):
            continue
        lon67 = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        lat67 = vals[3] + vals[4] / 60.0 + vals[5] / 3600.0
        if not (118.0 <= lon67 <= 123.5 and 21.0 <= lat67 <= 26.5):
            continue
        lon84, lat84 = TWD67_TO_WGS84.transform(lon67, lat67)
        elev = _safe_float(rec[12])
        try:
            grade = int(rec[2].strip())
        except ValueError:
            grade = default_grade
        points.append({
            "name": name, "grade": grade, "grade_label": grade_label,
            "number": rec[4].strip(), "stone_type": rec[5].strip(), "map_name": rec[0].strip(),
            "lat": round(float(lat84), 7), "lon": round(float(lon84), 7),
            "elev": round(float(elev), 2) if elev is not None else None,
        })
    return points


def main() -> None:
    p = argparse.ArgumentParser(description="Download Taiwan MOI 1st/2nd/3rd order triangulation points.")
    p.add_argument("--output", type=str, default="data/triangulation/taiwan_triangulation.json")
    p.add_argument("--timeout", type=int, default=20)
    args = p.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_points: List[Dict[str, Any]] = []
    sources_meta: List[Dict[str, Any]] = []

    for did, grade, label, fallback_url in MOI_DATASETS:
        url, modified = resolve_csv_url(did, fallback_url)
        print(f"[Download] {label} (dataset {did})...", flush=True)
        resp = requests.get(url, timeout=args.timeout, headers=HTTP_HEADERS)
        resp.raise_for_status()
        pts = parse_moi_triangulation_csv(resp.content, default_grade=grade, grade_label=label)
        print(f"  parsed {len(pts)} points", flush=True)
        all_points.extend(pts)
        sources_meta.append({"dataset_id": did, "grade": grade, "label": label, "url": url, "modified": modified, "count": len(pts)})

    all_points.sort(key=lambda x: (x["grade"], -(x["elev"] if x["elev"] is not None else -9999.0)))
    payload = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "crs": "EPSG:4326",
        "datum_note": "Converted from MOI TWD67 DMS to WGS84 via Taiwan 7-parameter Helmert transform",
        "count": len(all_points),
        "sources": sources_meta,
        "points": all_points,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[Done] Saved {len(all_points)} triangulation points to {out_path}")


if __name__ == "__main__":
    main()
