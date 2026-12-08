"""Scene directory manager: fast listing, memory-safe hot-switching, deletion, and subprocess rendering."""

from __future__ import annotations

import gc
import io
import json
import re
import struct
import subprocess
import sys
import threading
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from dem_renderer.dem.registry import DEMRegistry
from dem_renderer.io_format import SceneBundle, load_scene
from dem_renderer.points import load_points_from_paths, project_visible_points
from dem_renderer.water import WaterNameLookup

# Always prefer lightweight remote /api/nearest mode (1-2ms) so remote/mobile clients
# never have to download 36-52 MB of uncompressed /api/data.bin before viewing a scene.
BINARY_MODE_MAX_PIXELS = 0
MAX_RENDER_WIDTH = 16384
MAX_RENDER_HEIGHT = 8192
MAX_RENDER_PIXELS = 67_108_864
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_\-\u4e00-\u9fff]+$")


def _build_terrain_boundary(hit: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    g = hit == 1
    if not np.any(g):
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    h, w = g.shape
    interior = np.zeros_like(g)
    if h >= 3 and w >= 3:
        interior[1:-1, 1:-1] = (
            g[1:-1, 1:-1] & g[:-2, 1:-1] & g[2:, 1:-1] & g[1:-1, :-2] & g[1:-1, 2:]
        )
    by, bx = np.nonzero(g & (~interior))
    return bx.astype(np.int32), by.astype(np.int32)


def pack_binary_buffers(scene: SceneBundle) -> bytes:
    h, w = scene.hit.shape
    header = struct.pack("<4sII", b"DEMV", w, h)
    return b"".join([
        header,
        np.ascontiguousarray(scene.hit, dtype="<u1").tobytes(),
        np.ascontiguousarray(scene.lat, dtype="<f4").tobytes(),
        np.ascontiguousarray(scene.lon, dtype="<f4").tobytes(),
        np.ascontiguousarray(scene.elev, dtype="<f4").tobytes(),
        np.ascontiguousarray(scene.distance, dtype="<f4").tobytes(),
        np.ascontiguousarray(scene.az_deg, dtype="<f4").tobytes(),
        np.ascontiguousarray(scene.el_deg, dtype="<f4").tobytes(),
    ])


def read_npz_metadata_fast(npz_path: Path) -> Dict[str, Any]:
    """Read only metadata.npy inside a .demview.npz without decompressing large arrays."""
    try:
        with zipfile.ZipFile(npz_path, "r") as zf:
            with zf.open("metadata.npy") as f:
                arr = np.lib.format.read_array(f, allow_pickle=False)
                raw = arr.item()
                return json.loads(raw if isinstance(raw, str) else raw.decode("utf-8"))
    except Exception:
        return {}


def scene_id_from_path(p: Path) -> str:
    name = p.name
    if name.endswith(".demview.npz"):
        return name[: -len(".demview.npz")]
    return p.stem


def validate_scene_id(scene_id: str) -> str:
    sid = str(scene_id).strip()
    if not sid or len(sid) > 80 or not SAFE_ID_RE.match(sid):
        raise ValueError(
            "Invalid scene name: use letters, digits, Chinese characters, '_' or '-' only."
        )
    return sid


@dataclass
class LoadedScene:
    scene_id: str
    npz_path: Path
    scene: SceneBundle
    png_bytes: bytes
    bin_bytes: Optional[bytes]
    visible_points: List[Dict[str, Any]]
    bx: np.ndarray
    by: np.ndarray
    version: int
    _scaled_png_cache: Dict[int, bytes] = field(default_factory=dict)

    def get_png_bytes(self, max_width: Optional[int] = None) -> bytes:
        h, w = self.scene.hit.shape
        if not max_width or max_width >= w or max_width < 256:
            return self.png_bytes
        cached = self._scaled_png_cache.get(max_width)
        if cached is not None:
            return cached
        new_h = max(1, int(round(h * (max_width / w))))
        im = Image.fromarray(self.scene.rgb, mode="RGB").resize(
            (max_width, new_h), Image.Resampling.LANCZOS
        )
        buf = io.BytesIO()
        im.save(buf, format="PNG", compress_level=4)
        out = buf.getvalue()
        self._scaled_png_cache[max_width] = out
        return out

    @property
    def query_mode(self) -> str:
        return "binary" if self.bin_bytes else "remote"

    def find_nearest(
        self, ix: int, iy: int, water_lookup: Optional[WaterNameLookup] = None
    ) -> Optional[Dict[str, Any]]:
        h, w = self.scene.hit.shape
        if 0 <= ix < w and 0 <= iy < h and self.scene.hit[iy, ix] == 1:
            tx, ty, direct = ix, iy, True
        elif len(self.bx) > 0:
            dx = self.bx - ix
            dy = self.by - iy
            best = int(np.argmin(dx * dx + dy * dy))
            tx, ty, direct = int(self.bx[best]), int(self.by[best]), False
        else:
            return None
        lat = float(self.scene.lat[ty, tx])
        lon = float(self.scene.lon[ty, tx])
        elev = float(self.scene.elev[ty, tx])
        return {
            "x": tx, "y": ty, "direct": direct, "hit": True,
            "lat": lat, "lon": lon, "elev": elev,
            "distance": float(self.scene.distance[ty, tx]),
            "az_deg": float(self.scene.az_deg[ty, tx]),
            "el_deg": float(self.scene.el_deg[ty, tx]),
            "water": water_lookup.lookup(lat, lon, elev) if water_lookup else None,
        }


@dataclass
class RenderJobState:
    state: str = "idle"  # idle | running | succeeded | failed | cancelled
    target_id: str = ""
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: str = ""
    logs: List[str] = field(default_factory=list)
    proc: Optional[subprocess.Popen] = None

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        elapsed = 0.0
        if self.started_at is not None:
            end = self.finished_at if self.finished_at is not None else now
            elapsed = max(0.0, end - self.started_at)
        return {
            "state": self.state,
            "target_id": self.target_id,
            "elapsed_s": round(elapsed, 1),
            "error": self.error,
            "logs": list(self.logs[-60:]),
        }


class SceneManager:
    """Manages output directory scenes, active loaded scene, and single-worker render jobs."""

    def __init__(
        self,
        output_dir: Path,
        project_root: Path,
        points_paths: Optional[Sequence[Path]] = None,
        initial_scene_file: Optional[Path] = None,
        dem_config: Optional[Path] = None,
        shading_config: Optional[Path] = None,
    ) -> None:
        self.output_dir = output_dir.resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.project_root = project_root.resolve()
        self.dem_config = (dem_config or (self.project_root / "config" / "dem_sources.yaml")).resolve()
        self.shading_config = (shading_config or (self.project_root / "config" / "shading.yaml")).resolve()

        self._lock = threading.RLock()
        self._version = 0
        self._active: Optional[LoadedScene] = None
        self._job = RenderJobState()
        self._job_lock = threading.Lock()

        default_pts = self.project_root / "data" / "triangulation"
        if points_paths is not None:
            self.raw_points = load_points_from_paths(points_paths)
        elif default_pts.exists():
            self.raw_points = load_points_from_paths([default_pts])
        else:
            self.raw_points = []
        self.water_lookup = WaterNameLookup.default()
        from dem_renderer.imagery import OrthophotoSource
        self.ortho_source = OrthophotoSource.default()
        self._registry: Optional[DEMRegistry] = None
        self._registry_mtime: Optional[float] = None
        self._gpu_cache: Dict[str, Any] = {}
        self._gpu_patches: Dict[str, Dict[str, bytes]] = {}
        self._gpu_patch_order: List[str] = []
        self._gpu_patch_seq = 0
        self._gpu_recenter_seq = 0

        if initial_scene_file and initial_scene_file.exists():
            self._load_npz_path(initial_scene_file.resolve())
        else:
            scenes = self.list_scenes()
            if scenes:
                self.load_scene_by_id(scenes[0]["id"])

    def close(self) -> None:
        self.cancel_render()
        self.water_lookup.close()

    def get_active(self) -> Optional[LoadedScene]:
        with self._lock:
            return self._active

    @property
    def registry(self) -> DEMRegistry:
        with self._lock:
            cur_mtime = self.dem_config.stat().st_mtime if self.dem_config.exists() else None
            if self._registry is None:
                self._registry = DEMRegistry.from_yaml(self.dem_config)
                self._registry_mtime = cur_mtime
            elif cur_mtime is not None and cur_mtime != self._registry_mtime:
                self._registry = DEMRegistry.from_yaml(self.dem_config)
                self._registry_mtime = cur_mtime
                self._gpu_cache.clear()
            return self._registry

    def get_dem_range_info(self) -> Dict[str, float]:
        reg = self.registry
        return {
            "default_range_m": float(reg.default_range_m),
            "gpu_radius_m": float(reg.gpu_terrain.radius_m),
        }

    def get_vt_config(self) -> Dict[str, Any]:
        return self.registry.gpu_terrain.vt_config_dict()

    def get_gpu_terrain(self, scene_id: Optional[str] = None) -> Optional[Any]:
        with self._lock:
            reg = self.registry
            act = self._active
            if act is None and scene_id is None:
                return self._gpu_cache.get("_standalone")
            target_id = scene_id or (act.scene_id if act else "_standalone")
            if not target_id:
                return None
            if target_id in self._gpu_cache:
                return self._gpu_cache[target_id]

            min_cache_mtime: Optional[float] = None
            if act and act.scene_id == target_id:
                meta = act.scene.metadata
                if act.npz_path.exists():
                    min_cache_mtime = act.npz_path.stat().st_mtime
            else:
                p = self._resolve_scene_path(target_id)
                if not p.exists():
                    return self._gpu_cache.get("_standalone")
                meta = read_npz_metadata_fast(p)
                min_cache_mtime = p.stat().st_mtime

            from dem_renderer.gpu_terrain import build_gpu_terrain
            pkg = build_gpu_terrain(
                scene_id=target_id,
                meta=meta,
                registry=reg,
                cache_dir=self.output_dir,
                min_cache_mtime=min_cache_mtime,
            )
            self._gpu_cache[target_id] = pkg
            return pkg

    def recenter_gpu_terrain(
        self,
        lat: float,
        lon: float,
        alt_m: float = 1000.0,
        alt_mode: str = "msl",
        radius_m: Optional[float] = None,
        haze_density: Optional[float] = None,
        scene_id: Optional[str] = None,
        skip_detail_ortho: bool = False,
        save_cache: bool = True,
    ) -> Optional[Any]:
        """Dynamically re-center GPU terrain around arbitrary camera coordinates & render settings."""
        with self._lock:
            self._gpu_recenter_seq += 1
            my_seq = self._gpu_recenter_seq
            reg = self.registry
            act = self._active
            target_id = scene_id or (act.scene_id if act else "_standalone")
            if act and act.scene_id == target_id:
                base_meta = dict(act.scene.metadata)
            elif target_id != "_standalone":
                p = self._resolve_scene_path(target_id)
                base_meta = read_npz_metadata_fast(p) if p.exists() else {}
            else:
                base_meta = {}

        cam = dict(base_meta.get("camera", {}))
        cam["lat"] = float(lat)
        cam["lon"] = float(lon)
        cam["altitude_msl_m"] = float(alt_m)
        base_meta["camera"] = cam

        render = dict(base_meta.get("render", {}))
        if haze_density is not None:
            render["haze_density"] = max(0.0, float(haze_density))
        base_meta["render"] = render

        eff_radius: Optional[float] = None
        if radius_m is not None:
            eff_radius = max(15_000.0, min(200_000.0, float(radius_m)))

        r_tag = f"_r{int(round(eff_radius))}" if eff_radius is not None else ""
        recenter_id = f"{target_id}_lat{lat:.4f}_lon{lon:.4f}{r_tag}"
        from dem_renderer.gpu_terrain import build_gpu_terrain
        build_kwargs: Dict[str, Any] = {
            "scene_id": recenter_id,
            "meta": base_meta,
            "registry": reg,
            "cache_dir": self.output_dir if save_cache else None,
            "radius_m": eff_radius,
        }
        if skip_detail_ortho:
            build_kwargs["skip_detail_ortho"] = True
        if not save_cache:
            build_kwargs["save_cache"] = False

        # Build outside self._lock so concurrent tile/status/asset requests remain non-blocking
        pkg = build_gpu_terrain(**build_kwargs)
        if haze_density is not None:
            pkg.shading_meta["haze_density"] = max(0.0, float(haze_density))

        if str(alt_mode).lower() == "agl":
            if pkg.near_height_f32 is not None and pkg.near_height_f32.size > 0:
                nh, nw = pkg.near_height_f32.shape
                ground = float(pkg.near_height_f32[nh // 2, nw // 2])
            else:
                fh, fw = pkg.height_f32.shape
                ground = float(pkg.height_f32[fh // 2, fw // 2])
            resolved_msl = ground + float(alt_m)
            pkg.alt0 = resolved_msl
            pkg.cam_z_enu = resolved_msl
            pkg.camera_meta["altitude_msl_m"] = resolved_msl

        with self._lock:
            if my_seq != self._gpu_recenter_seq:
                return None
            self._gpu_cache[target_id] = pkg
            self._gpu_cache["_standalone"] = pkg
            self._gpu_cache[recenter_id] = pkg
            return pkg

    def stream_gpu_patch(
        self,
        center_e: float,
        center_n: float,
        update_fg: bool = True,
        update_near: bool = False,
        origin_lat: Optional[float] = None,
        origin_lon: Optional[float] = None,
        scene_id: Optional[str] = None,
        fg_center_e: Optional[float] = None,
        fg_center_n: Optional[float] = None,
        near_center_e: Optional[float] = None,
        near_center_n: Optional[float] = None,
        skip_near_ortho: bool = False,
    ) -> Dict[str, Any]:
        """Build sliding foreground/near clipmap patches around (center_e, center_n) in current ENU."""
        with self._lock:
            pkg = self.get_gpu_terrain(scene_id=scene_id)
            if pkg is None:
                return {"ok": False, "error": "GPU terrain not available"}
            if origin_lat is not None and origin_lon is not None:
                if abs(pkg.lat0 - float(origin_lat)) > 1e-4 or abs(pkg.lon0 - float(origin_lon)) > 1e-4:
                    return {"ok": True, "stale": True}
            reg = self.registry
            expected_lat0 = pkg.lat0
            expected_lon0 = pkg.lon0
            act = self._active
            target_id = scene_id or (act.scene_id if act else "_standalone")

        from dem_renderer.gpu_terrain import (
            _encode_north_up_jpeg,
            build_gpu_fg_patch,
            build_gpu_near_patch,
        )

        payload: Dict[str, bytes] = {}
        fg_bounds_res = None
        fg_tex_res = None
        near_bounds_res = None
        near_h_res = None
        near_tex_res = None

        if update_fg:
            fg_e = float(fg_center_e if fg_center_e is not None else center_e)
            fg_n = float(fg_center_n if fg_center_n is not None else center_n)
            fg_bounds_res, fg_tex_res = build_gpu_fg_patch(
                pkg=pkg,
                center_e=fg_e,
                center_n=fg_n,
                registry=reg,
                ortho_source=self.ortho_source,
            )
            if fg_bounds_res is not None and fg_tex_res is not None:
                payload["fg_texture.jpg"] = _encode_north_up_jpeg(fg_tex_res, quality=92)

        if update_near:
            near_e = float(near_center_e if near_center_e is not None else center_e)
            near_n = float(near_center_n if near_center_n is not None else center_n)
            near_bounds_res, near_h_res, near_tex_res = build_gpu_near_patch(
                pkg=pkg,
                center_e=near_e,
                center_n=near_n,
                registry=reg,
                ortho_source=self.ortho_source,
                include_ortho=not skip_near_ortho,
            )
            payload["near_height.bin"] = np.ascontiguousarray(near_h_res, dtype=np.float32).tobytes()
            if near_tex_res is not None:
                payload["near_texture.jpg"] = _encode_north_up_jpeg(near_tex_res, quality=90)

        with self._lock:
            cur_pkg = self._gpu_cache.get(target_id) if target_id else pkg
            if cur_pkg is None or abs(cur_pkg.lat0 - expected_lat0) > 1e-4 or abs(cur_pkg.lon0 - expected_lon0) > 1e-4:
                return {"ok": True, "stale": True}

            self._gpu_patch_seq += 1
            patch_id = f"p{self._gpu_patch_seq}_{int(time.time() * 1000)}"
            self._gpu_patches[patch_id] = payload
            self._gpu_patch_order.append(patch_id)
            while len(self._gpu_patch_order) > 4:
                old_id = self._gpu_patch_order.pop(0)
                self._gpu_patches.pop(old_id, None)

            resp: Dict[str, Any] = {
                "ok": True,
                "stale": False,
                "patch_id": patch_id,
                "origin": {"lat": float(cur_pkg.lat0), "lon": float(cur_pkg.lon0)},
            }
            if fg_bounds_res is not None and fg_tex_res is not None:
                cur_pkg.fg_bounds = fg_bounds_res
                cur_pkg.fg_texture_rgb = fg_tex_res
                cur_pkg._bytes_cache["fg_tex_92"] = payload["fg_texture.jpg"]
                resp["fg_bounds"] = {
                    "x0": float(fg_bounds_res[0]),
                    "y0": float(fg_bounds_res[1]),
                    "x1": float(fg_bounds_res[2]),
                    "y1": float(fg_bounds_res[3]),
                    "tex_nx": int(fg_tex_res.shape[1]),
                    "tex_ny": int(fg_tex_res.shape[0]),
                }
            if near_bounds_res is not None and near_h_res is not None:
                cur_pkg.near_bounds = near_bounds_res
                cur_pkg.near_height_f32 = near_h_res
                cur_pkg._bytes_cache["near_height"] = payload["near_height.bin"]
                nb: Dict[str, Any] = {
                    "x0": float(near_bounds_res[0]),
                    "y0": float(near_bounds_res[1]),
                    "x1": float(near_bounds_res[2]),
                    "y1": float(near_bounds_res[3]),
                    "nx": int(near_h_res.shape[1]),
                    "ny": int(near_h_res.shape[0]),
                }
                if near_tex_res is not None:
                    cur_pkg.near_texture_rgb = near_tex_res
                    cur_pkg._bytes_cache["near_tex_90"] = payload["near_texture.jpg"]
                    nb["tex_nx"] = int(near_tex_res.shape[1])
                    nb["tex_ny"] = int(near_tex_res.shape[0])
                resp["near_bounds"] = nb
            return resp

    def get_gpu_patch_asset(self, patch_id: str, asset_name: str) -> Optional[bytes]:
        with self._lock:
            entry = self._gpu_patches.get(patch_id)
            if not entry:
                return None
            return entry.get(asset_name)

    def _resolve_scene_path(self, scene_id: str) -> Path:
        sid = validate_scene_id(scene_id)
        p = (self.output_dir / f"{sid}.demview.npz").resolve()
        if p.parent != self.output_dir:
            raise ValueError("Path traversal rejected")
        return p

    def list_scenes(self) -> List[Dict[str, Any]]:
        active_id = self._active.scene_id if self._active else None
        items: List[Dict[str, Any]] = []
        for fp in self.output_dir.glob("*.demview.npz"):
            if not fp.is_file():
                continue
            st = fp.stat()
            meta = read_npz_metadata_fast(fp)
            cam = meta.get("camera", {})
            ren = meta.get("render", {})
            sid = scene_id_from_path(fp)
            items.append({
                "id": sid, "filename": fp.name,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M"),
                "mtime_ts": st.st_mtime,
                "width": cam.get("width"), "height": cam.get("height"),
                "projection": cam.get("projection", ""),
                "lat": cam.get("lat"), "lon": cam.get("lon"),
                "altitude_msl_m": cam.get("altitude_msl_m"),
                "azimuth_deg": cam.get("azimuth_deg"), "elevation_deg": cam.get("elevation_deg"),
                "hfov_deg": cam.get("hfov_deg"), "vfov_deg": cam.get("vfov_deg"),
                "color_mode": ren.get("color_mode", "hypsometric"),
                "haze_density": ren.get("haze_density"),
                "active": sid == active_id,
            })
        items.sort(key=lambda x: x["mtime_ts"], reverse=True)
        return items

    def _load_npz_path(self, npz_path: Path) -> LoadedScene:
        with self._lock:
            self._active = None
            gc.collect()
            scene = load_scene(npz_path)
            h, w = scene.hit.shape
            sid = scene_id_from_path(npz_path)
            sibling_png = npz_path.with_name(f"{sid}.png")
            if sibling_png.exists() and sibling_png.stat().st_mtime >= npz_path.stat().st_mtime - 5.0:
                png_bytes = sibling_png.read_bytes()
            else:
                buf = io.BytesIO()
                Image.fromarray(scene.rgb, mode="RGB").save(buf, format="PNG", compress_level=4)
                png_bytes = buf.getvalue()
            bin_bytes = pack_binary_buffers(scene) if (w * h <= BINARY_MODE_MAX_PIXELS) else None
            vis_pts = project_visible_points(scene, self.raw_points) if self.raw_points else []
            bx, by = _build_terrain_boundary(scene.hit)
            self._version += 1
            loaded = LoadedScene(
                scene_id=sid, npz_path=npz_path, scene=scene,
                png_bytes=png_bytes, bin_bytes=bin_bytes,
                visible_points=vis_pts, bx=bx, by=by, version=self._version,
            )
            self._active = loaded
            return loaded

    def load_scene_by_id(self, scene_id: str) -> LoadedScene:
        p = self._resolve_scene_path(scene_id)
        if not p.exists():
            raise FileNotFoundError(f"Scene not found: {scene_id}")
        return self._load_npz_path(p)

    def delete_scene(self, scene_id: str) -> Optional[str]:
        p = self._resolve_scene_path(scene_id)
        if not p.exists():
            raise FileNotFoundError(f"Scene not found: {scene_id}")
        with self._lock:
            was_active = self._active is not None and self._active.scene_id == scene_id
            if was_active:
                self._active = None
                gc.collect()
            self._gpu_cache.pop(scene_id, None)
            (self.output_dir / f"{scene_id}.gpu_cache.npz").unlink(missing_ok=True)
            p.unlink(missing_ok=True)
            p.with_name(f"{scene_id}.png").unlink(missing_ok=True)
            if was_active:
                remaining = self.list_scenes()
                if remaining:
                    self.load_scene_by_id(remaining[0]["id"])
                    return remaining[0]["id"]
            return self._active.scene_id if self._active else None

    def get_render_status(self) -> Dict[str, Any]:
        with self._job_lock:
            return self._job.snapshot()

    def cancel_render(self) -> Dict[str, Any]:
        with self._job_lock:
            proc = self._job.proc
            if self._job.state == "running" and proc is not None and proc.poll() is None:
                self._job.state = "cancelled"
                self._job.error = "已由使用者取消"
                self._job.finished_at = time.time()
                try:
                    proc.terminate()
                except Exception:
                    pass
            return self._job.snapshot()

    def _build_render_cmd(self, params: Dict[str, Any]) -> Tuple[str, int, int, str, List[str]]:
        sid = validate_scene_id(params.get("name", ""))
        lat, lon, alt = float(params["lat"]), float(params["lon"]), float(params["alt"])
        alt_mode = str(params.get("alt_mode", "msl"))
        az, el = float(params["azimuth"]), float(params.get("elevation", 0.0))
        hfov, vfov = float(params.get("hfov", 60.0)), float(params.get("vfov", 35.0))
        w, h = int(params.get("width", 1280)), int(params.get("height", 720))
        proj = str(params.get("projection", "pinhole"))
        raw_max_d = params.get("max_dist")
        max_d = float(raw_max_d) if (raw_max_d is not None and str(raw_max_d).strip() != "") else self.registry.default_range_m
        near_d = float(params.get("near_dist", 24000.0))
        near_r, far_r = float(params.get("near_res", 20.0)), float(params.get("far_res", 60.0))

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError("經緯度超出範圍")
        if alt_mode not in ("msl", "agl") or proj not in ("pinhole", "equirectangular"):
            raise ValueError("無效的 altitude_mode 或 projection")
        if not (64 <= w <= MAX_RENDER_WIDTH and 64 <= h <= MAX_RENDER_HEIGHT) or w * h > MAX_RENDER_PIXELS:
            raise ValueError(f"解析度上限為 {MAX_RENDER_WIDTH}x{MAX_RENDER_HEIGHT} ({MAX_RENDER_PIXELS:,} px)")
        if not (500.0 <= max_d <= 250_000.0):
            raise ValueError("最大視距須介於 500m 至 250,000m")
        if proj == "pinhole" and not (1.0 <= hfov < 175.0 and 1.0 <= vfov < 175.0):
            raise ValueError("Pinhole 視角須小於 175°")
        if proj == "equirectangular" and not (1.0 <= hfov <= 360.0 and 1.0 <= vfov <= 180.0):
            raise ValueError("Equirectangular 視角須為 H<=360°, V<=180°")

        cmd = [
            sys.executable, "-m", "dem_renderer.cli",
            "--lat", str(lat), "--lon", str(lon), "--alt", str(alt), "--alt-mode", alt_mode,
            "--azimuth", str(az), "--elevation", str(el), "--hfov", str(hfov), "--vfov", str(vfov),
            "--width", str(w), "--height", str(h), "--projection", proj,
            "--max-dist", str(max_d), "--near-dist", str(near_d),
            "--near-res", str(near_r), "--far-res", str(far_r),
            "--config", str(self.dem_config), "-o", str(self.output_dir / sid),
        ]
        if self.shading_config.exists():
            cmd.extend(["--shading-config", str(self.shading_config)])
        for k, flag in (
            ("haze_density", "--haze-density"),
            ("light_az", "--light-az"),
            ("light_el", "--light-el"),
            ("color_mode", "--color-mode"),
            ("imagery_quality", "--imagery-quality"),
            ("ortho_res", "--ortho-res"),
        ):
            v = params.get(k)
            if v is not None and str(v).strip() != "":
                cmd.extend([flag, str(max(0.0, float(v)) if k == "haze_density" else v)])
        if params.get("water_enabled") is False:
            cmd.append("--no-water")
        return sid, w, h, proj, cmd

    def start_render(self, params: Dict[str, Any]) -> Dict[str, Any]:
        sid, w, h, proj, cmd = self._build_render_cmd(params)
        with self._job_lock:
            if self._job.state == "running":
                raise RuntimeError("BUSY")
            proc = subprocess.Popen(
                cmd, cwd=str(self.project_root),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            self._job = RenderJobState(
                state="running", target_id=sid, started_at=time.time(),
                logs=[f"[Render] Starting '{sid}' ({w}x{h} {proj})..."], proc=proc,
            )
            snap = self._job.snapshot()

        def _monitor() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    t = line.rstrip()
                    if t:
                        with self._job_lock:
                            self._job.logs.append(t)
                            if len(self._job.logs) > 200:
                                self._job.logs = self._job.logs[-120:]
                rc = proc.wait()
            except Exception as exc:
                rc = -1
                with self._job_lock:
                    self._job.logs.append(f"[Error] {exc}")
            with self._job_lock:
                if self._job.state == "cancelled":
                    self._job.proc = None
                    return
                if rc != 0:
                    self._job.state, self._job.error = "failed", f"渲染失敗 (exit code {rc})"
                    self._job.finished_at, self._job.proc = time.time(), None
                    return
                self._job.logs.append("[Viewer] Loading rendered scene...")
            try:
                with self._lock:
                    self._gpu_cache.pop(sid, None)
                    (self.output_dir / f"{sid}.gpu_cache.npz").unlink(missing_ok=True)
                self.load_scene_by_id(sid)
                with self._job_lock:
                    self._job.state, self._job.finished_at, self._job.proc = "succeeded", time.time(), None
                    self._job.logs.append(f"[Done] Loaded '{sid}'")
            except Exception as exc:
                with self._job_lock:
                    self._job.state, self._job.error = "failed", f"載入成品失敗: {exc}"
                    self._job.finished_at, self._job.proc = time.time(), None

        threading.Thread(target=_monitor, daemon=True).start()
        return snap
