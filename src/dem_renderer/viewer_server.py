"""Interactive Web Viewer server with Scene Management, Web Rendering, and Optional Auth."""

from __future__ import annotations

import argparse
import base64
import gzip
import hmac
import json
import os
import socket
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
from urllib.parse import parse_qs, urljoin, urlparse
import urllib.error
import urllib.request

from dem_renderer.io_format import SceneBundle
from dem_renderer.scene_manager import (
    BINARY_MODE_MAX_PIXELS,
    SceneManager,
    pack_binary_buffers as _pack_binary_buffers,
)
from dem_renderer.water import WaterNameLookup

STATIC_DIR = Path(__file__).resolve().parent / "viewer_static"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POINTS_DIR = PROJECT_ROOT / "data" / "triangulation"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "output"


def _detect_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return str(s.getsockname()[0])
    except Exception:
        return "127.0.0.1"


def _parse_auth_pair(raw: Optional[str]) -> Optional[tuple[str, str]]:
    if not raw:
        return None
    if ":" not in raw:
        raise ValueError("Auth credential must be in 'username:password' format")
    u, p = raw.split(":", 1)
    if not u or not p:
        raise ValueError("Username and password must both be non-empty")
    return (u, p)


_ALLOWED_GMAPS_HOSTS = {
    "maps.app.goo.gl",
    "goo.gl",
    "google.com",
    "www.google.com",
    "maps.google.com",
    "earth.google.com",
    "google.com.tw",
    "www.google.com.tw",
    "maps.google.com.tw",
    "google.co.jp",
    "www.google.co.jp",
    "maps.google.co.jp",
}


def _is_allowed_gmaps_url(raw_url: str) -> bool:
    try:
        p = urlparse(raw_url.strip())
    except Exception:
        return False
    if p.scheme not in ("http", "https"):
        return False
    if p.username or p.password:
        return False
    host = (p.hostname or "").lower().rstrip(".")
    if not host:
        return False
    return (
        host in _ALLOWED_GMAPS_HOSTS
        or host.endswith(".google.com")
        or host.endswith(".google.com.tw")
        or host.endswith(".google.co.jp")
    )


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _resolve_google_maps_url(raw_url: str, max_hops: int = 5, timeout_s: float = 6.0) -> str:
    """Safely follow redirects for allowlisted Google Maps/Earth URLs without SSRF."""
    current = raw_url.strip()
    if not _is_allowed_gmaps_url(current):
        raise ValueError("Only Google Maps / Google Earth URLs are allowed")
    # Fast-path: already contains camera/coordinate marker
    if "/@" in current and "goo.gl" not in (urlparse(current).hostname or "").lower():
        return current

    opener = urllib.request.build_opener(_NoRedirectHandler)
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DEMViewer/1.0)"}
    for _ in range(max_hops):
        if not _is_allowed_gmaps_url(current):
            raise ValueError("Redirect target left allowed Google domains")
        loc: Optional[str] = None
        for method in ("HEAD", "GET"):
            req = urllib.request.Request(current, headers=headers, method=method)
            try:
                with opener.open(req, timeout=timeout_s) as resp:
                    if 300 <= resp.status < 400 and resp.headers.get("Location"):
                        loc = resp.headers["Location"]
                    else:
                        return resp.geturl() or current
                    break
            except urllib.error.HTTPError as err:
                if 300 <= err.code < 400 and err.headers.get("Location"):
                    loc = err.headers["Location"]
                    break
                if method == "HEAD" and err.code in (400, 403, 405, 501):
                    continue
                raise
        if not loc:
            return current
        next_url = urljoin(current, loc)
        if not _is_allowed_gmaps_url(next_url):
            raise ValueError("Redirect target left allowed Google domains")
        current = next_url
    return current


def _check_basic_auth(auth_header: Optional[str], expected: tuple[str, str]) -> bool:
    if not auth_header or not auth_header.startswith("Basic "):
        return False
    try:
        decoded = base64.b64decode(auth_header[6:].strip()).decode("utf-8")
    except Exception:
        return False
    if ":" not in decoded:
        return False
    u, p = decoded.split(":", 1)
    return hmac.compare_digest(u, expected[0]) and hmac.compare_digest(p, expected[1])


def make_manager_handler(
    manager: SceneManager,
    readonly: bool = False,
    auth: Optional[tuple[str, str]] = None,
    write_auth: Optional[tuple[str, str]] = None,
):
    class ViewerHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            return

        def _send(self, code: int, content_type: str, body: bytes, extra_headers: Optional[Dict[str, str]] = None) -> None:
            use_gzip = (
                len(body) > 1024
                and "gzip" in (self.headers.get("Accept-Encoding") or "")
                and (
                    content_type.startswith("application/json")
                    or content_type.startswith("application/javascript")
                    or content_type.startswith("text/")
                    or content_type == "application/octet-stream"
                )
            )
            if use_gzip:
                body = gzip.compress(body, compresslevel=5)
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                has_custom_cc = bool(extra_headers and any(k.lower() == "cache-control" for k in extra_headers))
                if not has_custom_cc:
                    self.send_header("Cache-Control", "no-store")
                if use_gzip:
                    self.send_header("Content-Encoding", "gzip")
                if extra_headers:
                    for k, v in extra_headers.items():
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return

        def _send_json(self, code: int, payload: Any, extra_headers: Optional[Dict[str, str]] = None) -> None:
            self._send(code, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"), extra_headers=extra_headers)

        def _require_auth(self, cred: Optional[tuple[str, str]], realm: str) -> bool:
            if cred is None or _check_basic_auth(self.headers.get("Authorization"), cred):
                return True
            self._send(
                HTTPStatus.UNAUTHORIZED, "application/json; charset=utf-8",
                b'{"error":"Authentication required"}',
                extra_headers={"WWW-Authenticate": f'Basic realm="{realm}"'},
            )
            return False

        def _require_write(self) -> bool:
            if readonly:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "Viewer is running in read-only mode"})
                return False
            return self._require_auth(write_auth, "DEM Viewer Admin") if write_auth is not None else True

        def _read_json_body(self) -> Optional[Dict[str, Any]]:
            try:
                n = int(self.headers.get("Content-Length", "0"))
                return {} if (n <= 0 or n > 1_000_000) else json.loads(self.rfile.read(n).decode("utf-8"))
            except Exception:
                return None

        def do_GET(self) -> None:
            if not self._require_auth(auth, "DEM Viewer"):
                return
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                return self._send(HTTPStatus.OK, "text/html; charset=utf-8", (STATIC_DIR / "index.html").read_bytes())
            if path == "/app.js":
                return self._send(HTTPStatus.OK, "application/javascript; charset=utf-8", (STATIC_DIR / "app.js").read_bytes())
            if path == "/manager.js":
                return self._send(HTTPStatus.OK, "application/javascript; charset=utf-8", (STATIC_DIR / "manager.js").read_bytes())
            if path == "/gpu_viewer.js":
                gpu_js_path = STATIC_DIR / "gpu_viewer.js"
                if gpu_js_path.exists():
                    return self._send(HTTPStatus.OK, "application/javascript; charset=utf-8", gpu_js_path.read_bytes())
                return self._send(HTTPStatus.NOT_FOUND, "text/plain", b"gpu_viewer.js not found")
            if path == "/tile_manager.js":
                tm_js_path = STATIC_DIR / "tile_manager.js"
                if tm_js_path.exists():
                    return self._send(HTTPStatus.OK, "application/javascript; charset=utf-8", tm_js_path.read_bytes())
                return self._send(HTTPStatus.NOT_FOUND, "text/plain", b"tile_manager.js not found")
            if path.startswith("/api/tile/ortho/"):
                parts = path.split("/")
                if len(parts) == 7 and parts[6].endswith(".jpg"):
                    try:
                        tz = int(parts[4])
                        tx = int(parts[5])
                        ty = int(parts[6][:-4])
                    except ValueError:
                        return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid tile coordinates"})
                    n_tiles = 1 << tz if 1 <= tz <= 18 else 0
                    if n_tiles <= 0 or not (0 <= tx < n_tiles and 0 <= ty < n_tiles):
                        return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Tile out of range"})
                    qs = parse_qs(parsed.query)
                    src_param = str(qs.get("src", ["esri"])[0]).strip().lower()
                    if src_param not in ("auto", "esri", "nlsc", "gsi"):
                        return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid tile source"})
                    raw = manager.ortho_source.fetch_tile_jpeg_bytes(tz, tx, ty, provider=src_param)
                    if raw is None:
                        return self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Tile not found")
                    return self._send(
                        HTTPStatus.OK,
                        "image/jpeg",
                        raw,
                        extra_headers={"Cache-Control": "public, max-age=604800, immutable"},
                    )
                return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid ortho tile path"})
            if path == "/api/scenes":
                return self._send_json(HTTPStatus.OK, {"scenes": manager.list_scenes()})
            if path == "/api/render/status":
                return self._send_json(HTTPStatus.OK, manager.get_render_status())
            if path == "/api/water":
                qs = parse_qs(parsed.query)
                try:
                    lat_q, lon_q = float(qs["lat"][0]), float(qs["lon"][0])
                    elev_q = float(qs["elev"][0]) if "elev" in qs else None
                except Exception:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid lat/lon"})
                return self._send_json(HTTPStatus.OK, {"water": manager.water_lookup.lookup(lat_q, lon_q, elev_q)})
            if path == "/api/resolve_url":
                qs = parse_qs(parsed.query)
                raw_url = str(qs.get("url", [""])[0]).strip()
                if not raw_url or len(raw_url) > 2048:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Missing or invalid url"})
                try:
                    resolved = _resolve_google_maps_url(raw_url)
                except ValueError as exc:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(HTTPStatus.BAD_GATEWAY, {"error": f"Failed to resolve URL: {exc}"})
                return self._send_json(HTTPStatus.OK, {"resolved_url": resolved})

            active = manager.get_active()
            if path == "/api/info":
                range_info = (
                    manager.get_dem_range_info()
                    if hasattr(manager, "get_dem_range_info")
                    else {"default_range_m": 75_000.0, "gpu_radius_m": 75_000.0}
                )
                base = {
                    "water_names_enabled": manager.water_lookup.is_loaded,
                    "readonly": readonly, "write_auth_required": write_auth is not None,
                    **range_info,
                }
                if active is None:
                    return self._send_json(HTTPStatus.OK, {
                        "has_scene": False, "active_scene_id": None, "version": 0,
                        "width": 0, "height": 0, "metadata": {}, "visible_points_count": 0,
                        "query_mode": "remote", **base,
                    })
                h, w = active.scene.hit.shape
                return self._send_json(HTTPStatus.OK, {
                    "has_scene": True, "active_scene_id": active.scene_id, "version": active.version,
                    "width": w, "height": h, "metadata": active.scene.metadata,
                    "visible_points_count": len(active.visible_points),
                    "query_mode": active.query_mode, **base,
                })

            no_cache = {"Cache-Control": "no-cache, no-store, must-revalidate"}
            if path == "/api/gpu/metadata":
                try:
                    pkg = manager.get_gpu_terrain()
                    if pkg is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU terrain not available"})
                    from dem_renderer.points import extract_gpu_terrain_points
                    meta = pkg.metadata_dict()
                    if hasattr(manager, "get_vt_config"):
                        meta["virtual_texture"] = manager.get_vt_config()
                    ref_k = float(active.scene.metadata.get("render", {}).get("refraction_k", 0.13)) if active else 0.13
                    meta["points"] = extract_gpu_terrain_points(
                        manager.raw_points,
                        lat0=pkg.lat0, lon0=pkg.lon0,
                        x0=pkg.x0, y0=pkg.y0, x1=pkg.x1, y1=pkg.y1,
                        refraction_k=ref_k,
                    )
                    return self._send_json(HTTPStatus.OK, meta, extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU terrain error: {exc}"})
            if path == "/api/gpu/height.bin":
                try:
                    pkg = manager.get_gpu_terrain()
                    if pkg is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU terrain not available"})
                    return self._send(HTTPStatus.OK, "application/octet-stream", pkg.height_bytes(), extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU height error: {exc}"})
            if path == "/api/gpu/texture.jpg":
                try:
                    pkg = manager.get_gpu_terrain()
                    if pkg is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU terrain not available"})
                    return self._send(HTTPStatus.OK, "image/jpeg", pkg.texture_jpeg_bytes(), extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU texture error: {exc}"})
            if path == "/api/gpu/near_height.bin":
                try:
                    pkg = manager.get_gpu_terrain()
                    data = pkg.near_height_bytes() if pkg is not None else None
                    if data is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU near height not available"})
                    return self._send(HTTPStatus.OK, "application/octet-stream", data, extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU near height error: {exc}"})
            if path == "/api/gpu/near_texture.jpg":
                try:
                    pkg = manager.get_gpu_terrain()
                    data = pkg.near_texture_jpeg_bytes() if pkg is not None else None
                    if data is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU near texture not available"})
                    return self._send(HTTPStatus.OK, "image/jpeg", data, extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU near texture error: {exc}"})
            if path == "/api/gpu/fg_texture.jpg":
                try:
                    pkg = manager.get_gpu_terrain()
                    data = pkg.fg_texture_jpeg_bytes() if pkg is not None else None
                    if data is None:
                        return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU foreground texture not available"})
                    return self._send(HTTPStatus.OK, "image/jpeg", data, extra_headers=no_cache)
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"GPU foreground texture error: {exc}"})
            if path.startswith("/api/gpu/patch/"):
                parts = path.split("/")
                if len(parts) == 6:
                    patch_id, asset_name = parts[4], parts[5]
                    if asset_name in ("fg_texture.jpg", "near_texture.jpg", "near_height.bin"):
                        data = manager.get_gpu_patch_asset(patch_id, asset_name)
                        if data is None:
                            return self._send_json(HTTPStatus.NOT_FOUND, {"error": "GPU patch asset not found"})
                        ctype = "application/octet-stream" if asset_name.endswith(".bin") else "image/jpeg"
                        return self._send(HTTPStatus.OK, ctype, data, extra_headers=no_cache)
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Invalid GPU patch path"})

            if active is None:
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": "No scene loaded"})
            if path == "/api/points":
                return self._send_json(HTTPStatus.OK, {"points": active.visible_points})
            if path == "/api/image.png":
                qs = parse_qs(parsed.query)
                mw = None
                if "max_width" in qs:
                    try:
                        mw = int(qs["max_width"][0])
                    except Exception:
                        mw = None
                return self._send(HTTPStatus.OK, "image/png", active.get_png_bytes(mw))
            if path == "/api/data.bin":
                if active.bin_bytes:
                    return self._send(HTTPStatus.OK, "application/octet-stream", active.bin_bytes)
                return self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Remote query mode active")
            if path in ("/api/nearest", "/api/pixel"):
                qs = parse_qs(parsed.query)
                try:
                    px, py = int(qs["x"][0]), int(qs["y"][0])
                except Exception:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "invalid x/y"})
                if path == "/api/nearest":
                    rec = active.find_nearest(px, py, manager.water_lookup)
                    return self._send_json(HTTPStatus.OK, rec if rec is not None else {"hit": False})
                h, w = active.scene.hit.shape
                if not (0 <= px < w and 0 <= py < h):
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "out of bounds"})
                is_hit = bool(active.scene.hit[py, px])
                return self._send_json(HTTPStatus.OK, {
                    "x": px, "y": py, "hit": is_hit,
                    "lat": None if not is_hit else float(active.scene.lat[py, px]),
                    "lon": None if not is_hit else float(active.scene.lon[py, px]),
                    "elev": None if not is_hit else float(active.scene.elev[py, px]),
                    "distance": None if not is_hit else float(active.scene.distance[py, px]),
                    "az_deg": float(active.scene.az_deg[py, px]),
                    "el_deg": float(active.scene.el_deg[py, px]),
                })
            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not Found")

        def do_POST(self) -> None:
            if not self._require_auth(auth, "DEM Viewer"):
                return
            path = urlparse(self.path).path
            body = self._read_json_body()
            if body is None:
                return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})

            if path == "/api/gpu/stream_patch":
                try:
                    center_e = float(body.get("center_e", 0.0))
                    center_n = float(body.get("center_n", 0.0))
                    fg_center_e = float(body["fg_center_e"]) if body.get("fg_center_e") is not None else None
                    fg_center_n = float(body["fg_center_n"]) if body.get("fg_center_n") is not None else None
                    near_center_e = float(body["near_center_e"]) if body.get("near_center_e") is not None else None
                    near_center_n = float(body["near_center_n"]) if body.get("near_center_n") is not None else None
                    update_fg = bool(body.get("update_fg", True))
                    update_near = bool(body.get("update_near", False))
                    skip_near_ortho = bool(body.get("skip_near_ortho", False))
                    origin_lat = float(body["origin_lat"]) if body.get("origin_lat") is not None else None
                    origin_lon = float(body["origin_lon"]) if body.get("origin_lon") is not None else None
                    res = manager.stream_gpu_patch(
                        center_e=center_e,
                        center_n=center_n,
                        update_fg=update_fg,
                        update_near=update_near,
                        origin_lat=origin_lat,
                        origin_lon=origin_lon,
                        fg_center_e=fg_center_e,
                        fg_center_n=fg_center_n,
                        near_center_e=near_center_e,
                        near_center_n=near_center_n,
                        skip_near_ortho=skip_near_ortho,
                    )
                    if not res.get("ok"):
                        return self._send_json(HTTPStatus.NOT_FOUND, res)
                    return self._send_json(HTTPStatus.OK, res, extra_headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Stream patch error: {exc}"})

            if path == "/api/gpu/recenter":
                lat = float(body.get("lat", 23.5))
                lon = float(body.get("lon", 121.0))
                alt = float(body.get("alt", 1000.0))
                alt_mode = str(body.get("alt_mode", "msl"))
                radius_m = float(body["radius_m"]) if body.get("radius_m") is not None else None
                haze_density = float(body["haze_density"]) if body.get("haze_density") is not None else None
                skip_detail_ortho = bool(body.get("skip_detail_ortho", False))
                background = bool(body.get("background", False))
                try:
                    pkg = manager.recenter_gpu_terrain(
                        lat=lat,
                        lon=lon,
                        alt_m=alt,
                        alt_mode=alt_mode,
                        radius_m=radius_m,
                        haze_density=haze_density,
                        skip_detail_ortho=skip_detail_ortho,
                        save_cache=not background,
                    )
                    if pkg is None:
                        if background:
                            return self._send_json(HTTPStatus.OK, {"stale": True}, extra_headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
                        return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Failed to recenter GPU terrain"})
                    active = manager.get_active()
                    from dem_renderer.points import extract_gpu_terrain_points
                    meta = pkg.metadata_dict()
                    if hasattr(manager, "get_vt_config"):
                        meta["virtual_texture"] = manager.get_vt_config()
                    ref_k = float(active.scene.metadata.get("render", {}).get("refraction_k", 0.13)) if active else 0.13
                    meta["points"] = extract_gpu_terrain_points(
                        manager.raw_points,
                        lat0=pkg.lat0, lon0=pkg.lon0,
                        x0=pkg.x0, y0=pkg.y0, x1=pkg.x1, y1=pkg.y1,
                        refraction_k=ref_k,
                    )
                    return self._send_json(HTTPStatus.OK, meta, extra_headers={"Cache-Control": "no-cache, no-store, must-revalidate"})
                except Exception as exc:
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"Recenter error: {exc}"})

            if path == "/api/scenes/select":
                sid = str(body.get("id", ""))
                try:
                    loaded = manager.load_scene_by_id(sid)
                    return self._send_json(HTTPStatus.OK, {"ok": True, "active_scene_id": loaded.scene_id, "version": loaded.version})
                except FileNotFoundError as exc:
                    return self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/scenes/delete":
                if not self._require_write():
                    return
                sid = str(body.get("id", ""))
                try:
                    new_active = manager.delete_scene(sid)
                    return self._send_json(HTTPStatus.OK, {"ok": True, "active_scene_id": new_active})
                except FileNotFoundError as exc:
                    return self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/render":
                if not self._require_write():
                    return
                try:
                    snap = manager.start_render(body)
                    return self._send_json(HTTPStatus.ACCEPTED, snap)
                except RuntimeError as exc:
                    if str(exc) == "BUSY":
                        return self._send_json(HTTPStatus.CONFLICT, {"error": "已有渲染任務進行中，請稍候或先取消"})
                    return self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
                except Exception as exc:
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

            if path == "/api/render/cancel":
                if not self._require_write():
                    return
                return self._send_json(HTTPStatus.OK, manager.cancel_render())

            self._send(HTTPStatus.NOT_FOUND, "text/plain", b"Not Found")

    return ViewerHandler


def make_handler(
    scene: SceneBundle,
    png_bytes: bytes,
    bin_bytes: Optional[bytes],
    visible_points: Optional[List[Dict[str, Any]]] = None,
    water_lookup: Optional[WaterNameLookup] = None,
):
    from dem_renderer.scene_manager import LoadedScene, _build_terrain_boundary

    bx, by = _build_terrain_boundary(scene.hit)
    loaded = LoadedScene(
        scene_id="in_memory", npz_path=Path("in_memory.demview.npz"),
        scene=scene, png_bytes=png_bytes, bin_bytes=bin_bytes,
        visible_points=visible_points or [], bx=bx, by=by, version=1,
    )

    class _StaticMgr:
        def __init__(self) -> None:
            self.water_lookup = water_lookup or WaterNameLookup()
        def get_active(self):
            return loaded
        def list_scenes(self):
            return []
        def get_gpu_terrain(self, scene_id=None):
            return None
        def get_render_status(self):
            return {"state": "idle", "target_id": "", "elapsed_s": 0.0, "error": "", "logs": []}

    return make_manager_handler(_StaticMgr(), readonly=True)  # type: ignore[arg-type]


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that suppresses noisy tracebacks on client disconnects."""

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
            return
        super().handle_error(request, client_address)


def serve_viewer(
    target: Optional[str | Path] = None,
    host: str = "0.0.0.0",
    port: int = 8765,
    points_paths: Optional[Sequence[Path]] = None,
    readonly: bool = False,
    auth: Optional[tuple[str, str]] = None,
    write_auth: Optional[tuple[str, str]] = None,
    dem_config: Optional[Path] = None,
) -> None:
    initial_file: Optional[Path] = None
    if target is None:
        out_dir = DEFAULT_OUTPUT_DIR
    else:
        tp = Path(target)
        if tp.is_dir():
            out_dir = tp
        else:
            initial_file = tp
            out_dir = tp.parent if tp.parent.exists() else DEFAULT_OUTPUT_DIR

    manager = SceneManager(
        output_dir=out_dir, project_root=PROJECT_ROOT,
        points_paths=points_paths, initial_scene_file=initial_file,
        dem_config=dem_config,
    )
    server = _QuietThreadingHTTPServer(
        (host, port),
        make_manager_handler(manager, readonly=readonly, auth=auth, write_auth=write_auth),
    )
    active = manager.get_active()
    scenes = manager.list_scenes()
    print(f"[DEM Viewer] Output directory: {out_dir.resolve()} ({len(scenes)} scene(s) found)")
    if active:
        h, w = active.scene.hit.shape
        print(f"[DEM Viewer] Active scene: {active.scene_id} ({w}x{h}, mode={active.query_mode})")
        print(f"[DEM Viewer] Triangulation points: {len(manager.raw_points)} loaded, {len(active.visible_points)} visible")
    else:
        print("[DEM Viewer] No scenes yet — use '+ 新增繪製' in the browser to create one.")
    print(f"[DEM Viewer] Water name lookup: {'enabled' if manager.water_lookup.is_loaded else 'sea-level fallback'}")
    auth_desc = "readonly" if readonly else ("full-auth" if auth else ("write-auth" if write_auth else "open"))
    print(f"[DEM Viewer] Access mode: {auth_desc}")
    if host == "0.0.0.0":
        print(f"[DEM Viewer] Listening on http://0.0.0.0:{port}/ (LAN: http://{_detect_lan_ip()}:{port}/)")
    else:
        print(f"[DEM Viewer] Listening on http://{host}:{port}/")
    print("[DEM Viewer] Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DEM Viewer] Stopped.")
    finally:
        manager.close()
        server.server_close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Interactive Web Viewer & Scene Manager for DEM landscapes.")
    p.add_argument("target", nargs="?", default=None, help="Optional .demview.npz file or output directory (default: output/)")
    p.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8765, help="HTTP port (default: 8765)")
    p.add_argument("--points", type=str, nargs="*", default=None, help="Optional triangulation point files/dirs")
    p.add_argument("--no-points", action="store_true", help="Disable triangulation point overlay/snapping")
    p.add_argument("--readonly", action="store_true", help="Disable rendering and deleting scenes from Web UI")
    p.add_argument("--auth", type=str, default=os.environ.get("DEM_VIEWER_AUTH"), help="Require Basic Auth (user:pass) for all access")
    p.add_argument("--write-auth", type=str, default=os.environ.get("DEM_VIEWER_WRITE_AUTH"), help="Require Basic Auth (user:pass) for render/delete only")
    p.add_argument("--config", type=str, default=None, help="Path to DEM sources & default range YAML config (default: config/dem_sources.yaml)")
    args = p.parse_args(argv)

    pts_paths: Optional[Sequence[Path]] = [] if args.no_points else ([Path(x) for x in args.points] if args.points else None)
    serve_viewer(
        target=args.target, host=args.host, port=args.port, points_paths=pts_paths,
        readonly=args.readonly, auth=_parse_auth_pair(args.auth), write_auth=_parse_auth_pair(args.write_auth),
        dem_config=Path(args.config) if args.config else None,
    )


if __name__ == "__main__":
    main()
