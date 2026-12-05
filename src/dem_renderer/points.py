"""Load triangulation / landmark point databases and project visible points onto a SceneBundle."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np

from dem_renderer.camera import az_el_to_enu_dir, enu_dir_to_az_el_deg
from dem_renderer.geo.enu import LocalENU
from dem_renderer.io_format import SceneBundle


def load_points_file(path: Path) -> List[Dict[str, Any]]:
    """Load points from a JSON or CSV file into standardized dicts."""
    if not path.exists():
        return []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        raw_pts = data.get("points", data) if isinstance(data, dict) else data
        return [item for item in raw_pts if "lat" in item and "lon" in item and item.get("name")]
    if path.suffix.lower() == ".csv":
        out: List[Dict[str, Any]] = []
        with open(path, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                try:
                    lat, lon = float(row["lat"]), float(row["lon"])
                    elev = float(row["elev"]) if row.get("elev") else None
                except Exception:
                    continue
                out.append({
                    "name": row.get("name", "").strip() or "Point",
                    "grade": int(row["grade"]) if row.get("grade", "").isdigit() else 9,
                    "grade_label": row.get("grade_label", "點位").strip(),
                    "number": row.get("number", "").strip(),
                    "stone_type": row.get("stone_type", "").strip(),
                    "map_name": row.get("map_name", "").strip(),
                    "lat": lat, "lon": lon, "elev": elev,
                })
        return out
    return []


def load_points_from_paths(paths: Sequence[Path]) -> List[Dict[str, Any]]:
    pts: List[Dict[str, Any]] = []
    seen: set[tuple[str, float, float, int]] = set()
    for p in paths:
        files = (
            sorted(p.glob("*.json")) + sorted(p.glob("*.csv"))
            if p.is_dir()
            else ([p] if p.is_file() else [])
        )
        for f in files:
            for item in load_points_file(f):
                key = (
                    str(item.get("name", "")),
                    round(float(item["lat"]), 4),
                    round(float(item["lon"]), 4),
                    int(item.get("grade", 9)),
                )
                if key not in seen:
                    seen.add(key)
                    pts.append(item)
    return pts


def project_visible_points(
    scene: SceneBundle,
    points: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Project points into scene pixel space and keep only visible (unoccluded) ones."""
    if not points:
        return []

    cam = scene.metadata.get("camera", {})
    ren = scene.metadata.get("render", {})
    h, w = scene.hit.shape

    lat0, lon0 = float(cam["lat"]), float(cam["lon"])
    alt0 = float(cam["altitude_msl_m"])
    az0_deg, el0_deg = float(cam["azimuth_deg"]), float(cam["elevation_deg"])
    hfov_deg, vfov_deg = float(cam["hfov_deg"]), float(cam["vfov_deg"])
    proj = str(cam.get("projection", "pinhole"))
    max_dist = float(ren.get("max_distance_m", 120_000.0))
    ref_k = float(ren.get("refraction_k", 0.13))

    enu = LocalENU(lat0, lon0, refraction_k=ref_k)
    lats = np.array([float(p["lat"]) for p in points], dtype=np.float64)
    lons = np.array([float(p["lon"]) for p in points], dtype=np.float64)
    elevs = np.array(
        [float(p["elev"]) if p.get("elev") is not None else 0.0 for p in points],
        dtype=np.float64,
    )

    e, n, _ = enu.geodetic_to_enu(lats, lons, 0.0)
    r_horiz = np.hypot(e, n)
    z_curved = elevs - enu.curvature_drop(e, n)
    dz = z_curved - alt0
    dist_3d = np.sqrt(e * e + n * n + dz * dz)

    idxs = np.flatnonzero((r_horiz >= 5.0) & (dist_3d <= max_dist * 1.05))
    if len(idxs) == 0:
        return []

    dx, dy, dz_u = e[idxs] / dist_3d[idxs], n[idxs] / dist_3d[idxs], dz[idxs] / dist_3d[idxs]
    az0, el0 = math.radians(az0_deg), math.radians(el0_deg)

    if proj == "pinhole":
        fx, fy, fz = az_el_to_enu_dir(az0, el0)
        rx, ry, rz = math.cos(az0), -math.sin(az0), 0.0
        ux, uy, uz = ry * fz - rz * fy, rz * fx - rx * fz, rx * fy - ry * fx
        z_cam = dx * fx + dy * fy + dz_u * fz
        front = z_cam > 1e-4
        idxs = idxs[front]
        dx, dy, dz_u, z_cam = dx[front], dy[front], dz_u[front], z_cam[front]
        if len(idxs) == 0:
            return []
        u = ((dx * rx + dy * ry + dz_u * rz) / z_cam) / math.tan(math.radians(hfov_deg) * 0.5)
        v = ((dx * ux + dy * uy + dz_u * uz) / z_cam) / math.tan(math.radians(vfov_deg) * 0.5)
    else:
        az = np.arctan2(dx, dy)
        el = np.arcsin(np.clip(dz_u, -1.0, 1.0))
        d_az = ((az - az0 + math.pi) % (2.0 * math.pi)) - math.pi
        u = d_az / math.radians(hfov_deg * 0.5)
        v = (el - el0) / math.radians(vfov_deg * 0.5)

    px_f = (u + 1.0) * 0.5 * w - 0.5
    py_f = (1.0 - v) * 0.5 * h - 0.5

    margin = 24.0
    in_frame = (px_f >= -margin) & (px_f < w + margin) & (py_f >= -margin) & (py_f < h + margin)
    idxs, px_f, py_f = idxs[in_frame], px_f[in_frame], py_f[in_frame]
    dx, dy, dz_u = dx[in_frame], dy[in_frame], dz_u[in_frame]
    if len(idxs) == 0:
        return []

    az_pts, el_pts = enu_dir_to_az_el_deg(dx, dy, dz_u)
    rad_per_px = math.radians(hfov_deg) / max(1, w)
    visible: List[Dict[str, Any]] = []

    for k, pt_i in enumerate(idxs):
        pt = points[int(pt_i)]
        d_pt = float(dist_3d[pt_i])
        m_per_px = max(1.0, d_pt * rad_per_px)
        cx, cy = int(round(px_f[k])), int(round(py_f[k]))
        rx_w = max(8, min(32, int(math.ceil(140.0 / m_per_px))))
        ry_w = max(14, min(48, int(math.ceil(220.0 / m_per_px))))
        x0, x1 = max(0, cx - rx_w), min(w, cx + rx_w + 1)
        y0, y1 = max(0, cy - ry_w), min(h, cy + ry_w + 1)
        if x0 >= x1 or y0 >= y1:
            continue

        hit_w = scene.hit[y0:y1, x0:x1] == 1
        if not np.any(hit_w):
            continue

        pt_lat, pt_lon = float(pt["lat"]), float(pt["lon"])
        cos_lat = math.cos(math.radians(pt_lat))
        dlat_m = (scene.lat[y0:y1, x0:x1] - pt_lat) * 111320.0
        dlon_m = (scene.lon[y0:y1, x0:x1] - pt_lon) * 111320.0 * cos_lat
        err_m = np.where(hit_w, np.hypot(dlat_m, dlon_m), 1e12)

        flat_min = int(np.argmin(err_m))
        best_err = float(err_m.ravel()[flat_min])
        if best_err > max(120.0, 2.5 * m_per_px):
            continue

        by, bx = divmod(flat_min, x1 - x0)
        best_px, best_py = x0 + bx, y0 + by
        pix_dist = float(scene.distance[best_py, best_px])
        if abs(pix_dist - d_pt) > max(250.0, 0.05 * d_pt):
            continue

        visible.append({
            "name": pt["name"],
            "grade": int(pt.get("grade", 9)),
            "grade_label": pt.get("grade_label", "三角點"),
            "number": pt.get("number", ""),
            "stone_type": pt.get("stone_type", ""),
            "status_code": pt.get("status_code", ""),
            "status": pt.get("status", ""),
            "map_name": pt.get("map_name", ""),
            "lat": pt_lat,
            "lon": pt_lon,
            "elev": pt.get("elev"),
            "dem_elev": round(float(scene.elev[best_py, best_px]), 1),
            "distance": round(d_pt, 1),
            "az_deg": round(float(az_pts[k]), 2),
            "el_deg": round(float(el_pts[k]), 2),
            "px": int(best_px),
            "py": int(best_py),
            "match_err_m": round(best_err, 1),
        })

    visible.sort(key=lambda x: (x["grade"], x["distance"]))
    return visible


def extract_gpu_terrain_points(
    points: List[Dict[str, Any]],
    lat0: float,
    lon0: float,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    refraction_k: float = 0.13,
) -> List[Dict[str, Any]]:
    """Filter triangulation points inside GPU terrain ENU bounds and return compact ENU records."""
    if not points:
        return []

    enu = LocalENU(lat0, lon0, refraction_k=refraction_k)
    lats = np.array([float(p["lat"]) for p in points], dtype=np.float64)
    lons = np.array([float(p["lon"]) for p in points], dtype=np.float64)
    e, n, _ = enu.geodetic_to_enu(lats, lons, 0.0)

    margin = 50.0
    in_box = (e >= x0 + margin) & (e <= x1 - margin) & (n >= y0 + margin) & (n <= y1 - margin)
    idxs = np.flatnonzero(in_box)
    if len(idxs) == 0:
        return []

    out: List[Dict[str, Any]] = []
    for idx in idxs:
        pt = points[int(idx)]
        raw_elev = pt.get("elev")
        elev_val: float | None = None
        if raw_elev is not None:
            try:
                fv = float(raw_elev)
                if math.isfinite(fv):
                    elev_val = round(fv, 1)
            except Exception:
                elev_val = None
        out.append({
            "name": pt["name"],
            "grade": int(pt.get("grade", 9)),
            "grade_label": pt.get("grade_label", "三角點"),
            "number": pt.get("number", ""),
            "status_code": pt.get("status_code", ""),
            "lat": round(float(pt["lat"]), 6),
            "lon": round(float(pt["lon"]), 6),
            "elev": elev_val,
            "e": round(float(e[idx]), 1),
            "n": round(float(n[idx]), 1),
        })

    # Prioritize higher-grade and higher-elevation peaks for clean label placement
    out.sort(key=lambda x: (x["grade"], -(x["elev"] if x["elev"] is not None else -9999.0)))
    return out
