"""Tests for the interactive Web Viewer HTTP server and binary buffer endpoints."""

from __future__ import annotations

import json
import struct
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from dem_renderer.io_format import SceneBundle, save_scene
from dem_renderer.viewer_server import _pack_binary_buffers, make_handler


def test_viewer_http_endpoints(tmp_path):
    h, w = 16, 24
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :, 2] = 200
    hit = np.zeros((h, w), dtype=np.uint8)
    hit[8:, :] = 1
    lat = np.where(hit == 1, 23.47, np.nan).astype(np.float32)
    lon = np.where(hit == 1, 120.957, np.nan).astype(np.float32)
    elev = np.where(hit == 1, 3952.0, np.nan).astype(np.float32)
    dist = np.where(hit == 1, 2100.0, np.nan).astype(np.float32)
    az = np.full((h, w), 185.0, dtype=np.float32)
    el = np.full((h, w), -1.5, dtype=np.float32)

    bundle = SceneBundle(
        rgb=rgb, hit=hit, lat=lat, lon=lon, elev=elev, distance=dist,
        az_deg=az, el_deg=el,
        metadata={"camera": {"lat": 23.4875, "lon": 120.9594, "altitude_msl_m": 3860.0,
                             "azimuth_deg": 185.0, "elevation_deg": 0.0, "hfov_deg": 60.0,
                             "vfov_deg": 40.0, "projection": "pinhole"},
                  "render": {"sources_used": ["synthetic"]}},
    )
    png_p, _ = save_scene(bundle, tmp_path / "view_test")
    png_bytes = png_p.read_bytes()
    bin_bytes = _pack_binary_buffers(bundle)

    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(bundle, png_bytes, bin_bytes))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "DEM Terrain Ray Tracer Viewer" in html

        js = urllib.request.urlopen(f"{base}/app.js").read().decode("utf-8")
        assert "parseBinary" in js

        info = json.loads(urllib.request.urlopen(f"{base}/api/info").read())
        assert info["width"] == w and info["height"] == h

        px_sky = json.loads(urllib.request.urlopen(f"{base}/api/pixel?x=5&y=2").read())
        assert px_sky["hit"] is False and px_sky["lat"] is None

        px_gnd = json.loads(urllib.request.urlopen(f"{base}/api/pixel?x=5&y=12").read())
        assert px_gnd["hit"] is True
        assert abs(px_gnd["elev"] - 3952.0) < 1e-2

        raw = urllib.request.urlopen(f"{base}/api/data.bin").read()
        magic, bw, bh = struct.unpack("<4sII", raw[:12])
        assert magic == b"DEMV" and bw == w and bh == h

        pts_json = json.loads(urllib.request.urlopen(f"{base}/api/points").read())
        assert "points" in pts_json and isinstance(pts_json["points"], list)

        # Sky pixel (5, 2) must snap to nearest terrain boundary pixel (5, 8)
        nearest_sky = json.loads(urllib.request.urlopen(f"{base}/api/nearest?x=5&y=2").read())
        assert nearest_sky["hit"] is True and nearest_sky["direct"] is False
        assert nearest_sky["x"] == 5 and nearest_sky["y"] == 8

        # Ground pixel (5, 12) returns direct hit (5, 12)
        nearest_gnd = json.loads(urllib.request.urlopen(f"{base}/api/nearest?x=5&y=12").read())
        assert nearest_gnd["hit"] is True and nearest_gnd["direct"] is True
        assert nearest_gnd["x"] == 5 and nearest_gnd["y"] == 12
    finally:
        server.shutdown()
        server.server_close()


def test_triangulation_projection_and_occlusion():
    """Verify real Taiwan triangulation points project onto rendered Yushan peak and reject occluded ones."""
    from pathlib import Path
    from dem_renderer.io_format import load_scene
    from dem_renderer.points import load_points_from_paths, project_visible_points

    root = Path(__file__).resolve().parents[1]
    npz = root / "output" / "yushan_1080p.demview.npz"
    tri = root / "data" / "triangulation" / "taiwan_triangulation.json"
    if not (npz.exists() and tri.exists()):
        return

    scene = load_scene(npz)
    pts = load_points_from_paths([tri])
    assert len(pts) >= 2400

    vis = project_visible_points(scene, pts)
    g1_yushan = [p for p in vis if p["grade"] == 1 and "玉山" in p["name"]]
    assert len(g1_yushan) >= 1
    ys = g1_yushan[0]
    assert abs(ys["px"] - 996) <= 5
    assert abs(ys["py"] - 475) <= 5
    assert ys["match_err_m"] < 20.0
    # Taipei Qixingshan (~200km North, behind camera) must NOT appear
    assert not any("七星山" in p["name"] for p in vis)


def test_water_name_lookup_and_api():
    """Verify WaterNameLookup identifies Taiwan rivers, lakes, and ocean names accurately."""
    from pathlib import Path
    from dem_renderer.water import WaterNameLookup

    id_tif = Path(__file__).resolve().parents[1] / "data" / "water" / "taiwan_water_ids_20m.tif"
    if not id_tif.exists():
        return

    wl = WaterNameLookup.default()
    try:
        assert wl.is_loaded
        keelung = wl.lookup(25.076, 121.548, 5.0)
        assert keelung is not None and keelung["name"] == "基隆河" and keelung["kind"] == "river"

        sml = wl.lookup(23.860, 120.916, 746.0)
        assert sml is not None and "日月潭" in sml["name"] and sml["kind"] == "lake"

        strait = wl.lookup(25.22, 121.38, 0.0)
        assert strait is not None and strait["name"] == "台灣海峽" and strait["kind"] == "ocean"

        pacific = wl.lookup(23.95, 121.75, 0.0)
        assert pacific is not None and pacific["name"] == "太平洋" and pacific["kind"] == "ocean"

        # Taipei 101 is on land -> None
        assert wl.lookup(25.034, 121.564, 9.0) is None
    finally:
        wl.close()


def test_scene_manager_switch_delete_and_auth(tmp_path):
    """Verify SceneManager listing, hot-switching, safe deletion, and Basic Auth protection."""
    import base64
    import urllib.error
    from pathlib import Path
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import make_manager_handler

    def make_dummy(name: str, w: int, h: int):
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        hit = np.ones((h, w), dtype=np.uint8)
        arr = np.full((h, w), 100.0, dtype=np.float32)
        b = SceneBundle(
            rgb=rgb, hit=hit, lat=np.full((h, w), 23.5, dtype=np.float32),
            lon=np.full((h, w), 121.0, dtype=np.float32), elev=arr, distance=arr,
            az_deg=arr, el_deg=np.zeros((h, w), dtype=np.float32),
            metadata={"camera": {"lat": 23.5, "lon": 121.0, "altitude_msl_m": 1000.0,
                                 "azimuth_deg": 0.0, "elevation_deg": 0.0, "hfov_deg": 60.0,
                                 "vfov_deg": 40.0, "width": w, "height": h, "projection": "pinhole"},
                      "render": {"sources_used": ["synthetic"]}},
        )
        save_scene(b, tmp_path / name)

    make_dummy("scene_a", 20, 12)
    make_dummy("scene_b", 32, 18)

    mgr = SceneManager(output_dir=tmp_path, project_root=Path(__file__).resolve().parents[1], points_paths=[])
    srv = ThreadingHTTPServer(
        ("127.0.0.1", 0),
        make_manager_handler(mgr, readonly=False, auth=None, write_auth=("admin", "secret")),
    )
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        scenes = json.loads(urllib.request.urlopen(f"{base}/api/scenes").read())["scenes"]
        assert {s["id"] for s in scenes} == {"scene_a", "scene_b"}

        # Switch scene (read operation -> succeeds without write-auth)
        req = urllib.request.Request(
            f"{base}/api/scenes/select", data=json.dumps({"id": "scene_a"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        res = json.loads(urllib.request.urlopen(req).read())
        assert res["active_scene_id"] == "scene_a"
        info = json.loads(urllib.request.urlopen(f"{base}/api/info").read())
        assert info["active_scene_id"] == "scene_a" and info["width"] == 20

        # Delete without credentials -> 401 Unauthorized
        del_req = urllib.request.Request(
            f"{base}/api/scenes/delete", data=json.dumps({"id": "scene_a"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        try:
            urllib.request.urlopen(del_req)
            assert False, "Expected 401"
        except urllib.error.HTTPError as e:
            assert e.code == 401

        # Path traversal rejected even with valid credentials -> 400
        tok = base64.b64encode(b"admin:secret").decode()
        bad_req = urllib.request.Request(
            f"{base}/api/scenes/delete", data=json.dumps({"id": "../etc/passwd"}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Basic {tok}"}, method="POST",
        )
        try:
            urllib.request.urlopen(bad_req)
            assert False, "Expected 400"
        except urllib.error.HTTPError as e:
            assert e.code == 400

        # Delete with valid write-auth -> 200 and auto-switches to scene_b
        ok_del = urllib.request.Request(
            f"{base}/api/scenes/delete", data=json.dumps({"id": "scene_a"}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Basic {tok}"}, method="POST",
        )
        res_del = json.loads(urllib.request.urlopen(ok_del).read())
        assert res_del["active_scene_id"] == "scene_b"
        assert not (tmp_path / "scene_a.demview.npz").exists()
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()



def test_gpu_terrain_endpoints_and_package(tmp_path):
    """Verify GPU terrain generation, binary packaging, and HTTP endpoints."""
    from pathlib import Path
    from dem_renderer.gpu_terrain import GPUTerrainPackage, build_gpu_terrain
    from dem_renderer.viewer_server import make_manager_handler
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.io_format import SceneBundle, save_scene

    # 1. Test GPUTerrainPackage serialization methods and orientation
    h_arr = np.linspace(100.0, 3000.0, 100, dtype=np.float32).reshape(10, 10)
    t_arr = np.zeros((10, 10, 3), dtype=np.uint8)
    t_arr[0, :, 0] = 255   # iy = 0 (South): Red
    t_arr[-1, :, 1] = 255  # iy = 9 (North): Green
    pkg = GPUTerrainPackage(
        scene_id="test_gpu", lat0=23.5, lon0=121.0, alt0=1000.0, cam_z_enu=1000.0,
        x0=-5000.0, y0=-5000.0, x1=5000.0, y1=5000.0, z_min=100.0, z_max=3000.0,
        nx=10, ny=10, dx=1000.0, dy=1000.0, height_f32=h_arr, texture_rgb=t_arr,
        r_eff=6371000.0, camera_meta={"lat": 23.5, "lon": 121.0}, shading_meta={"haze_distance_m": 50000.0},
        near_bounds=(-2000.0, -2000.0, 2000.0, 2000.0),
        near_height_f32=h_arr,
        near_texture_rgb=t_arr,
        fg_bounds=(-800.0, -800.0, 800.0, 800.0),
        fg_texture_rgb=t_arr,
    )
    h_bytes = pkg.height_bytes()
    assert len(h_bytes) == 10 * 10 * 4
    jpeg_bytes = pkg.texture_jpeg_bytes()
    assert jpeg_bytes[:3] == b"\xff\xd8\xff"
    # Verify North-up JPEG orientation: Scanline 0 is North (Green-dominant), scanline -1 is South (Red-dominant)
    import io
    from PIL import Image
    dec_im = np.array(Image.open(io.BytesIO(jpeg_bytes)))
    assert dec_im[0, 5, 1] > dec_im[0, 5, 0]    # Top of JPEG is North
    assert dec_im[-1, 5, 0] > dec_im[-1, 5, 1]  # Bottom of JPEG is South
    meta = pkg.metadata_dict()
    assert meta["bounds"]["nx"] == 10 and meta["bounds"]["ny"] == 10

    # 2. Test HTTP endpoints
    out_dir = tmp_path / "scenes"
    out_dir.mkdir()
    bundle = SceneBundle(
        rgb=np.zeros((10, 10, 3), dtype=np.uint8),
        hit=np.ones((10, 10), dtype=np.uint8),
        lat=np.full((10, 10), 23.5, dtype=np.float32),
        lon=np.full((10, 10), 121.0, dtype=np.float32),
        elev=np.full((10, 10), 1000.0, dtype=np.float32),
        distance=np.full((10, 10), 1000.0, dtype=np.float32),
        az_deg=np.zeros((10, 10), dtype=np.float32),
        el_deg=np.zeros((10, 10), dtype=np.float32),
        metadata={"camera": {"lat": 23.5, "lon": 121.0, "altitude_msl_m": 1000.0,
                             "azimuth_deg": 180.0, "elevation_deg": 0.0, "hfov_deg": 60.0,
                             "vfov_deg": 35.0, "projection": "pinhole"},
                  "render": {"sources_used": ["test"], "haze_distance_m": 80000.0, "haze_density": 0.5}},
    )
    save_scene(bundle, out_dir / "gpu_scene")

    root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=out_dir, project_root=root)
    # Inject pre-built pkg into cache to avoid online DEM download during unit test
    mgr._gpu_cache["gpu_scene"] = pkg

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        # Test gpu_viewer.js static serving
        js = urllib.request.urlopen(f"{base}/gpu_viewer.js").read().decode("utf-8")
        assert "class GPUViewer" in js
        assert "WebGL 2.0" in js

        # Test metadata endpoint
        gpu_meta = json.loads(urllib.request.urlopen(f"{base}/api/gpu/metadata").read())
        assert gpu_meta["scene_id"] == "test_gpu"
        assert gpu_meta["bounds"]["nx"] == 10

        # Test height.bin binary endpoint
        h_resp = urllib.request.urlopen(f"{base}/api/gpu/height.bin").read()
        assert len(h_resp) == 10 * 10 * 4

        # Test texture.jpg endpoint
        tex_resp = urllib.request.urlopen(f"{base}/api/gpu/texture.jpg").read()
        assert tex_resp[:3] == b"\xff\xd8\xff"

        # Test multi-LOD near & foreground endpoints
        assert gpu_meta["near_bounds"]["nx"] == 10
        assert gpu_meta["fg_bounds"]["tex_nx"] == 10
        nh_resp = urllib.request.urlopen(f"{base}/api/gpu/near_height.bin").read()
        assert len(nh_resp) == 10 * 10 * 4
        ntex_resp = urllib.request.urlopen(f"{base}/api/gpu/near_texture.jpg").read()
        assert ntex_resp[:3] == b"\xff\xd8\xff"
        fgtex_resp = urllib.request.urlopen(f"{base}/api/gpu/fg_texture.jpg").read()
        assert fgtex_resp[:3] == b"\xff\xd8\xff"

        # Test recenter endpoint with mocked build_gpu_terrain (including agl, radius_m, haze_density)
        from unittest.mock import patch
        with patch("dem_renderer.gpu_terrain.build_gpu_terrain", return_value=pkg) as mock_build:
            recenter_req = urllib.request.Request(
                f"{base}/api/gpu/recenter",
                data=json.dumps({
                    "lat": 24.1, "lon": 121.3, "alt": 50.0,
                    "alt_mode": "agl", "radius_m": 60000.0, "haze_density": 0.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            recenter_res = json.loads(urllib.request.urlopen(recenter_req).read())
            assert recenter_res["scene_id"] == "test_gpu"
            assert recenter_res["bounds"]["nx"] == 10
            assert recenter_res["radius_m"] == pytest.approx(5000.0)
            assert recenter_res["shading"]["haze_density"] == pytest.approx(0.0)
            # AGL resolved against pkg.near_height_f32 center + 50.0m
            assert recenter_res["cam_z_enu"] == pytest.approx(float(h_arr[5, 5]) + 50.0)
            assert mock_build.call_args.kwargs["radius_m"] == pytest.approx(60000.0)

        # Verify /api/info exposes default_range_m and gpu_radius_m from config
        info_resp = json.loads(urllib.request.urlopen(f"{base}/api/info").read())
        assert info_resp["default_range_m"] == pytest.approx(75000.0)
        assert info_resp["gpu_radius_m"] == pytest.approx(75000.0)
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()


def test_dem_range_config_and_cache_invalidation(tmp_path):
    """Verify default 75km DEM range, YAML config overrides, hot-reload, and GPU cache invalidation."""
    from pathlib import Path
    from dem_renderer.dem.registry import DEFAULT_DEM_RANGE_M, DEMRegistry
    from dem_renderer.gpu_terrain import _load_cached_gpu_terrain, GPU_CACHE_VERSION
    from dem_renderer.pipeline import RenderOptions
    from dem_renderer.scene_manager import SceneManager

    # 1. Code defaults and project config/dem_sources.yaml default to 75km
    assert DEFAULT_DEM_RANGE_M == pytest.approx(75_000.0)
    assert RenderOptions().max_distance_m == pytest.approx(75_000.0)
    proj_root = Path(__file__).resolve().parents[1]
    proj_reg = DEMRegistry.from_yaml(proj_root / "config" / "dem_sources.yaml")
    assert proj_reg.default_range_m == pytest.approx(75_000.0)
    assert proj_reg.gpu_terrain.radius_m == pytest.approx(75_000.0)

    # 2. Custom YAML: default_range_m propagates to gpu_terrain.radius_m when radius_m omitted
    cfg = tmp_path / "custom_dem.yaml"
    cfg.write_text(
        """
cache_dir: "cache"
default_range_m: 92000.0
gpu_terrain:
  near_radius_m: 15000.0
sources: []
""",
        encoding="utf-8",
    )
    reg1 = DEMRegistry.from_yaml(cfg, base_dir=tmp_path)
    assert reg1.default_range_m == pytest.approx(92_000.0)
    assert reg1.gpu_terrain.radius_m == pytest.approx(92_000.0)
    assert reg1.gpu_terrain.near_radius_m == pytest.approx(15_000.0)

    # 3. Custom YAML: explicit gpu_terrain.radius_m overrides default_range_m for GPU mode
    cfg.write_text(
        """
cache_dir: "cache"
default_range_m: 92000.0
gpu_terrain:
  radius_m: 60000.0
sources: []
""",
        encoding="utf-8",
    )
    reg2 = DEMRegistry.from_yaml(cfg, base_dir=tmp_path)
    assert reg2.default_range_m == pytest.approx(92_000.0)
    assert reg2.gpu_terrain.radius_m == pytest.approx(60_000.0)

    # 4. SceneManager uses config default_range_m in render cmd & auto-reloads on config change
    mgr = SceneManager(output_dir=tmp_path / "out", project_root=proj_root, dem_config=cfg, points_paths=[])
    try:
        assert mgr.get_dem_range_info() == {"default_range_m": 92000.0, "gpu_radius_m": 60000.0}
        _, _, _, _, cmd = mgr._build_render_cmd({
            "name": "cfg_test", "lat": 23.5, "lon": 121.0, "alt": 1000, "azimuth": 180,
        })
        idx = cmd.index("--max-dist")
        assert float(cmd[idx + 1]) == pytest.approx(92_000.0)

        # Modify config file mtime/content -> SceneManager reloads automatically
        import os, time
        cfg.write_text("cache_dir: cache\ndefault_range_m: 55000.0\nsources: []\n", encoding="utf-8")
        st = cfg.stat()
        os.utime(cfg, (st.st_atime + 2.0, st.st_mtime + 2.0))
        assert mgr.get_dem_range_info() == {"default_range_m": 55000.0, "gpu_radius_m": 55000.0}
    finally:
        mgr.close()

    # 5. GPU disk cache invalidates automatically when expected radius changes (e.g., 45km -> 75km)
    cache_path = tmp_path / "old_45k.gpu_cache.npz"
    np.savez_compressed(
        cache_path,
        version=np.array([GPU_CACHE_VERSION], dtype=np.int32),
        height=np.zeros((4, 4), dtype=np.float32),
        texture=np.zeros((4, 4, 3), dtype=np.uint8),
        bounds=np.array([-45000.0, -45000.0, 45000.0, 45000.0, 0.0, 1000.0, 4, 4, 40.0, 40.0, 6371000.0]),
    )
    assert _load_cached_gpu_terrain("old_45k", cache_path, {}, expected_radius_m=45000.0) is not None
    assert _load_cached_gpu_terrain("old_45k", cache_path, {}, expected_radius_m=75000.0) is None


def test_extract_gpu_terrain_points():
    """Verify triangulation point extraction into local ENU bounds for GPU mode."""
    from dem_renderer.points import extract_gpu_terrain_points

    pts = [
        {"name": "玉山主峰", "grade": 1, "grade_label": "一等三角點", "lat": 23.4700, "lon": 120.9573, "elev": 3952.0},
        {"name": "玉山北峰", "grade": 3, "grade_label": "三等三角點", "lat": 23.4875, "lon": 120.9594, "elev": 3858.0},
        {"name": "七星山", "grade": 1, "grade_label": "一等三角點", "lat": 25.1707, "lon": 121.5535, "elev": 1120.0},
    ]
    res = extract_gpu_terrain_points(
        pts, lat0=23.4875, lon0=120.9594,
        x0=-75000.0, y0=-75000.0, x1=75000.0, y1=75000.0,
    )
    names = [p["name"] for p in res]
    assert names == ["玉山主峰", "玉山北峰"]  # Sorted by grade, and Qixingshan (~196km away) excluded
    assert abs(res[1]["e"]) < 10.0 and abs(res[1]["n"]) < 10.0
    assert res[0]["n"] < -1500.0  # Yushan main peak is ~1.9km South of North peak
    assert res[0]["elev"] == pytest.approx(3952.0)


def test_gpu_texture_dimension_strictly_within_4096(tmp_path):
    """Verify 75km GPU grid & texture dimensions never exceed WebGL2 4096 limit (no 4097 bug)."""
    from dem_renderer.geo.enu import LocalENU
    from dem_renderer.geo.grid_builder import _build_single_layer
    from dem_renderer.gpu_terrain import GPU_CACHE_VERSION, _load_cached_gpu_terrain

    class _DummyReg:
        def sample_merged(self, dst_shape, dst_transform, dst_crs, bbox_wgs84, target_res_m):
            return np.zeros(dst_shape, dtype=np.float32), np.ones(dst_shape, dtype=bool), ["dummy"]

    class _DummyOrtho:
        def sample_to_grid(self, dst_shape, dst_transform, dst_crs, bbox_wgs84, target_res_m):
            return np.zeros((dst_shape[0], dst_shape[1], 3), dtype=np.uint8)

    enu = LocalENU(23.5, 121.0)
    r = 75240.0  # 75km snapped to 360m
    g = _build_single_layer(
        enu=enu, registry=_DummyReg(), e_min=-r, n_min=-r, e_max=r, n_max=r,
        res_m=40.0, max_cells_per_axis=4096,
        ortho_source=_DummyOrtho(), tex_res_m=22.5, max_tex_cells_per_axis=4096,
    )
    assert g.nx <= 4096 and g.ny <= 4096
    assert g.dx == pytest.approx(40.0)
    assert g.rgb_texture is not None
    assert g.rgb_texture.shape[0] <= 4096 and g.rgb_texture.shape[1] <= 4096
    assert g.x0 + (g.nx - 1) * g.dx >= r - 1.0

    # At ±120 km (e.g. Xueshan -> Yushan 105 km), 4096 cap keeps < 60 m/cell resolution
    r120 = 120240.0
    g120 = _build_single_layer(
        enu=enu, registry=_DummyReg(), e_min=-r120, n_min=-r120, e_max=r120, n_max=r120,
        res_m=40.0, max_cells_per_axis=4096,
    )
    assert g120.nx == 4096 and g120.ny == 4096
    assert g120.dx < 60.0

    # Stale 4097x4097 texture or height cache must be rejected automatically
    bad_cache = tmp_path / "oversized.gpu_cache.npz"
    np.savez(
        bad_cache,
        version=np.array([GPU_CACHE_VERSION], dtype=np.int32),
        height=np.zeros((4, 4), dtype=np.float32),
        texture=np.zeros((4097, 4, 3), dtype=np.uint8),
        bounds=np.array([-75240.0, -75240.0, 75240.0, 75240.0, 0.0, 1000.0, 4, 4, 40.0, 40.0, 6371000.0]),
    )
    assert _load_cached_gpu_terrain("oversized", bad_cache, {}, expected_radius_m=75240.0) is None

    bad_h_cache = tmp_path / "oversized_h.gpu_cache.npz"
    np.savez(
        bad_h_cache,
        version=np.array([GPU_CACHE_VERSION], dtype=np.int32),
        height=np.zeros((4097, 4), dtype=np.float32),
        texture=np.zeros((4, 4, 3), dtype=np.uint8),
        bounds=np.array([-75240.0, -75240.0, 75240.0, 75240.0, 0.0, 1000.0, 4097, 4, 40.0, 40.0, 6371000.0]),
    )
    assert _load_cached_gpu_terrain("oversized_h", bad_h_cache, {}, expected_radius_m=75240.0) is None


def test_gpu_dynamic_patch_streaming(tmp_path):
    """Verify sliding foreground/near patch builders and /api/gpu/stream_patch + /api/gpu/patch endpoints."""
    import json
    from pathlib import Path
    import threading
    import urllib.request
    from unittest.mock import patch
    from dem_renderer.gpu_terrain import (
        GPUTerrainPackage,
        build_gpu_fg_patch,
        build_gpu_near_patch,
    )
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import make_manager_handler

    class _DummyReg:
        def sample_merged(self, dst_shape, dst_transform, dst_crs, bbox_wgs84, target_res_m):
            return np.full(dst_shape, 1500.0, dtype=np.float32), np.ones(dst_shape, dtype=bool), ["dummy"]

    class _DummyOrtho:
        def sample_to_grid(self, dst_shape, dst_transform, dst_crs, bbox_wgs84, target_res_m):
            return np.full((dst_shape[0], dst_shape[1], 3), 120, dtype=np.uint8)

    pkg = GPUTerrainPackage(
        scene_id="stream_test",
        lat0=23.5, lon0=121.0, alt0=1000.0, cam_z_enu=1000.0,
        x0=-30000.0, y0=-30000.0, x1=30000.0, y1=30000.0,
        z_min=0.0, z_max=3000.0, nx=10, ny=10, dx=6000.0, dy=6000.0,
        height_f32=np.full((10, 10), 1000.0, dtype=np.float32),
        texture_rgb=np.full((10, 10, 3), 100, dtype=np.uint8),
        r_eff=6371000.0,
        camera_meta={"azimuth_deg": 180.0, "elevation_deg": 0.0, "hfov_deg": 65.0, "altitude_msl_m": 1500.0},
        shading_meta={"haze_distance_m": 100000.0, "haze_density": 0.5, "haze_max_opacity": 0.85,
                      "haze_color": [0.7, 0.8, 0.9], "sky_horizon": [0.7, 0.8, 0.9],
                      "sky_zenith": [0.2, 0.4, 0.7], "sky_below": [0.6, 0.7, 0.8]},
        near_bounds=(-12000.0, -12000.0, 12000.0, 12000.0),
        near_height_f32=np.full((8, 8), 1100.0, dtype=np.float32),
        near_texture_rgb=np.full((8, 8, 3), 140, dtype=np.uint8),
        fg_bounds=(-3000.0, -3000.0, 3000.0, 3000.0),
        fg_texture_rgb=np.full((8, 8, 3), 180, dtype=np.uint8),
    )

    # 1. Direct patch builders clamp inside far bounds and stay within 4096
    fg_b, fg_tex = build_gpu_fg_patch(
        pkg, center_e=50000.0, center_n=-4000.0, ortho_source=_DummyOrtho(),
        fg_radius_m=3000.0, fg_tex_res_m=200.0,
    )
    assert fg_b is not None and fg_tex is not None
    assert fg_b[2] <= pkg.x1 + 1.0 and fg_b[0] >= pkg.x0 - 1.0
    assert fg_tex.shape[0] <= 4096 and fg_tex.shape[1] <= 4096

    near_b, near_h, near_tex = build_gpu_near_patch(
        pkg, center_e=6000.0, center_n=-6000.0, registry=_DummyReg(), ortho_source=_DummyOrtho(),
        near_radius_m=12000.0, near_res_m=2000.0, near_tex_res_m=1000.0,
    )
    assert near_b[0] >= pkg.x0 - 1.0 and near_b[2] <= pkg.x1 + 1.0
    assert near_h.dtype == np.float32 and near_tex is not None

    # 2. HTTP endpoints: POST /api/gpu/stream_patch + GET /api/gpu/patch/<id>/<asset>
    out_dir = tmp_path / "scenes"
    out_dir.mkdir()
    bundle = SceneBundle(
        rgb=np.zeros((10, 10, 3), dtype=np.uint8),
        hit=np.ones((10, 10), dtype=np.uint8),
        lat=np.full((10, 10), 23.5, dtype=np.float32),
        lon=np.full((10, 10), 121.0, dtype=np.float32),
        elev=np.full((10, 10), 1000.0, dtype=np.float32),
        distance=np.full((10, 10), 1000.0, dtype=np.float32),
        az_deg=np.zeros((10, 10), dtype=np.float32),
        el_deg=np.zeros((10, 10), dtype=np.float32),
        metadata={"camera": {"lat": 23.5, "lon": 121.0, "altitude_msl_m": 1000.0,
                             "azimuth_deg": 180.0, "elevation_deg": 0.0, "hfov_deg": 60.0,
                             "vfov_deg": 35.0, "projection": "pinhole"},
                  "render": {"sources_used": ["test"], "haze_distance_m": 80000.0, "haze_density": 0.5}},
    )
    save_scene(bundle, out_dir / "stream_test")
    root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=out_dir, project_root=root, points_paths=[])
    mgr._gpu_cache["stream_test"] = pkg
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"

        with patch("dem_renderer.gpu_terrain.build_gpu_fg_patch", return_value=(fg_b, fg_tex)) as mock_fg, \
             patch("dem_renderer.gpu_terrain.build_gpu_near_patch", return_value=(near_b, near_h, near_tex)) as mock_near:
            req = urllib.request.Request(
                f"{base}/api/gpu/stream_patch",
                data=json.dumps({
                    "center_e": 6000.0,
                    "center_n": -6000.0,
                    "fg_center_e": 7500.0,
                    "fg_center_n": -4500.0,
                    "near_center_e": 9000.0,
                    "near_center_n": -3000.0,
                    "update_fg": True,
                    "update_near": True,
                    "origin_lat": 23.5,
                    "origin_lon": 121.0,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read())
            assert res["ok"] is True and res["stale"] is False
            assert mock_fg.call_args.kwargs["center_e"] == pytest.approx(7500.0)
            assert mock_fg.call_args.kwargs["center_n"] == pytest.approx(-4500.0)
            assert mock_near.call_args.kwargs["center_e"] == pytest.approx(9000.0)
            assert mock_near.call_args.kwargs["center_n"] == pytest.approx(-3000.0)
            pid = res["patch_id"]
            assert res["fg_bounds"]["x1"] == pytest.approx(fg_b[2])
            assert res["near_bounds"]["nx"] == near_h.shape[1]

            fg_jpg = urllib.request.urlopen(f"{base}/api/gpu/patch/{pid}/fg_texture.jpg").read()
            assert fg_jpg[:3] == b"\xff\xd8\xff"
            near_jpg = urllib.request.urlopen(f"{base}/api/gpu/patch/{pid}/near_texture.jpg").read()
            assert near_jpg[:3] == b"\xff\xd8\xff"
            near_bin = urllib.request.urlopen(f"{base}/api/gpu/patch/{pid}/near_height.bin").read()
            assert len(near_bin) == near_h.size * 4

            # Stale origin check returns stale=True safely
            stale_req = urllib.request.Request(
                f"{base}/api/gpu/stream_patch",
                data=json.dumps({
                    "center_e": 1000.0, "center_n": 1000.0,
                    "update_fg": True, "update_near": False,
                    "origin_lat": 24.9, "origin_lon": 121.9,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            stale_res = json.loads(urllib.request.urlopen(stale_req).read())
            assert stale_res["ok"] is True and stale_res["stale"] is True
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()


def test_gpu_standalone_recenter_without_active_scene(tmp_path):
    """Verify GPU 3D mode can start standalone via /api/gpu/recenter when no CPU scene exists."""
    from pathlib import Path
    from unittest.mock import patch
    from dem_renderer.gpu_terrain import GPUTerrainPackage
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import make_manager_handler

    out_dir = tmp_path / "empty_scenes"
    out_dir.mkdir()
    h_arr = np.full((10, 10), 800.0, dtype=np.float32)
    t_arr = np.full((10, 10, 3), 120, dtype=np.uint8)
    pkg = GPUTerrainPackage(
        scene_id="_standalone_lat25.0338_lon121.5645_r50000",
        lat0=25.0338, lon0=121.5645, alt0=850.0, cam_z_enu=850.0,
        x0=-50000.0, y0=-50000.0, x1=50000.0, y1=50000.0, z_min=0.0, z_max=1500.0,
        nx=10, ny=10, dx=10000.0, dy=10000.0, height_f32=h_arr, texture_rgb=t_arr,
        r_eff=6371000.0,
        camera_meta={"lat": 25.0338, "lon": 121.5645, "altitude_msl_m": 850.0},
        shading_meta={"haze_distance_m": 110000.0, "haze_density": 0.5},
        near_bounds=(-4000.0, -4000.0, 4000.0, 4000.0),
        near_height_f32=h_arr,
        near_texture_rgb=t_arr,
    )

    root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=out_dir, project_root=root, points_paths=[])
    assert mgr.get_active() is None

    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        with patch("dem_renderer.gpu_terrain.build_gpu_terrain", return_value=pkg) as mock_build:
            req = urllib.request.Request(
                f"{base}/api/gpu/recenter",
                data=json.dumps({
                    "lat": 25.0338,
                    "lon": 121.5645,
                    "alt": 50.0,
                    "alt_mode": "agl",
                    "radius_m": 50000.0,
                    "haze_density": 0.25,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read())
            assert res["cam_z_enu"] == pytest.approx(850.0)
            assert res["shading"]["haze_density"] == pytest.approx(0.25)
            assert mock_build.call_args.kwargs["radius_m"] == pytest.approx(50000.0)

        # Subsequent GET /api/gpu/* requests must succeed even with no active CPU scene
        meta = json.loads(urllib.request.urlopen(f"{base}/api/gpu/metadata").read())
        assert meta["shading"]["haze_density"] == pytest.approx(0.25)
        h_bin = urllib.request.urlopen(f"{base}/api/gpu/height.bin").read()
        assert len(h_bin) == 10 * 10 * 4
        tex_jpg = urllib.request.urlopen(f"{base}/api/gpu/texture.jpg").read()
        assert tex_jpg[:3] == b"\xff\xd8\xff"
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()


def test_viewer_static_dom_and_unified_camera():
    """Verify static frontend DOM IDs match JS references and unified camera UI is intact."""
    import re
    from pathlib import Path

    static_dir = Path(__file__).resolve().parents[1] / "src" / "dem_renderer" / "viewer_static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    mgr_js = (static_dir / "manager.js").read_text(encoding="utf-8")
    gpu_js = (static_dir / "gpu_viewer.js").read_text(encoding="utf-8")

    html_ids = set(re.findall(r'id="([^"]+)"', html))
    for name, src in [("app.js", app_js), ("manager.js", mgr_js)]:
        refs = set(re.findall(r'getElementById\("([^"]+)"\)', src))
        missing = sorted(refs - html_ids)
        assert not missing, f"{name} references missing DOM IDs: {missing}"

    assert "window.cameraStore" in app_js
    assert "setViewMode" in app_js
    assert "computeOutputFrame" in gpu_js
    assert "drawSafeFrame" in gpu_js
    assert "renderCamSummary" in html_ids
    assert "btnFillGpuAndRender" not in html_ids
    assert "btnApplyFormToGpu" not in html_ids



def test_japan_gsi_triangulation_parser_and_dem_decode():
    """Verify GSI cp GeoJSON parsing, grade classification, and GSI DEM PNG decoding."""
    import importlib.util
    import io
    import json
    from pathlib import Path
    from PIL import Image

    tool_path = Path(__file__).resolve().parents[1] / "tools" / "download_jp_triangulation.py"
    spec = importlib.util.spec_from_file_location("download_jp_triangulation", tool_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)

    # Encode 3776.24 m -> val = 377624 = (5 << 16) | (195 << 8) | 24
    val = 377624
    rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    rgb[:, :, 0] = (val >> 16) & 0xFF
    rgb[:, :, 1] = (val >> 8) & 0xFF
    rgb[:, :, 2] = val & 0xFF
    # Mark one pixel as GSI nodata (128, 0, 0)
    rgb[0, 0] = [128, 0, 0]
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
    dem = mod.decode_gsi_dem_png(buf.getvalue())
    assert dem is not None
    assert np.isnan(dem[0, 0])
    assert dem[128, 128] == pytest.approx(3776.24, abs=0.02)

    sample_geo = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [138.72736536, 35.360628]},
                "properties": {
                    "基準点種別": "二等三角点",
                    "点名": "富士山",
                    "基準点コード": "TR25338053803",
                    "点番号": "",
                    "成果状態": "正常",
                },
            },
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [138.7273035, 35.36077131]},
                "properties": {
                    "基準点種別": "電子基準点",
                    "点名": "富士山",
                    "基準点コード": "EL05338053801",
                    "点番号": "021100",
                    "成果状態": "正常",
                },
            },
        ],
    }
    tx, ty = mod.lonlat_to_tile_xy(138.72736536, 35.360628, 12)
    pts = mod.parse_gsi_cp_geojson(
        json.dumps(sample_geo).encode("utf-8"),
        include_grades={1, 2, 3},
        dem_arr=dem,
        tile_xyz=(tx, ty, 12),
    )
    assert len(pts) == 1
    assert pts[0]["name"] == "富士山"
    assert pts[0]["grade"] == 2
    assert pts[0]["status_code"] == "V"
    assert pts[0]["elev"] == pytest.approx(3776.2, abs=0.1)


def test_gpu_cache_rejects_stale_origin_and_older_mtime(tmp_path):
    """Ensure _load_cached_gpu_terrain rejects caches from wrong coordinates or older than scene."""
    from dem_renderer.geo.enu import LocalENU
    from dem_renderer.gpu_terrain import GPU_CACHE_VERSION, _load_cached_gpu_terrain

    cache_path = tmp_path / "kamikochi.gpu_cache.npz"
    # Simulate legacy v2 cache created at lat=0, lon=0 (equator ocean) without 'origin' key
    equator_r_eff = LocalENU(0.0, 0.0).r_eff
    np.savez_compressed(
        cache_path,
        version=np.array([GPU_CACHE_VERSION], dtype=np.int32),
        height=np.zeros((16, 16), dtype=np.float32),
        texture=np.zeros((16, 16, 3), dtype=np.uint8),
        bounds=np.array([-75240.0, -75240.0, 75240.0, 75240.0, -392.0, 0.0, 16, 16, 100.0, 100.0, equator_r_eff]),
    )
    meta_jp = {
        "camera": {"lat": 36.24357, "lon": 137.62946, "altitude_msl_m": 2368.0},
        "render": {"refraction_k": 0.13},
    }
    # Must reject because cached r_eff (lat=0) does not match lat=36.24357
    assert _load_cached_gpu_terrain("kamikochi", cache_path, meta_jp, expected_radius_m=75240.0) is None

    # Cache with explicit matching origin passes when mtime is fresh, fails when min_mtime is newer
    jp_r_eff = LocalENU(36.24357, 137.62946).r_eff
    np.savez_compressed(
        cache_path,
        version=np.array([GPU_CACHE_VERSION], dtype=np.int32),
        origin=np.array([36.24357, 137.62946], dtype=np.float64),
        height=np.full((16, 16), 2500.0, dtype=np.float32),
        texture=np.zeros((16, 16, 3), dtype=np.uint8),
        bounds=np.array([-75240.0, -75240.0, 75240.0, 75240.0, 1500.0, 3180.0, 16, 16, 100.0, 100.0, jp_r_eff]),
    )
    mtime = cache_path.stat().st_mtime
    assert _load_cached_gpu_terrain("kamikochi", cache_path, meta_jp, expected_radius_m=75240.0, min_mtime=mtime - 5.0) is not None
    assert _load_cached_gpu_terrain("kamikochi", cache_path, meta_jp, expected_radius_m=75240.0, min_mtime=mtime + 5.0) is None
    # Different origin (e.g., Mt. Fuji) must also be rejected
    meta_fuji = {"camera": {"lat": 35.5225, "lon": 138.7580, "altitude_msl_m": 900.0}, "render": {"refraction_k": 0.13}}
    assert _load_cached_gpu_terrain("kamikochi", cache_path, meta_fuji, expected_radius_m=75240.0) is None


def test_virtual_texture_ortho_tile_endpoint_and_regional_routing(tmp_path):
    """Verify /api/tile/ortho/{z}/{x}/{y}.jpg, /tile_manager.js, and TW/JP/Global routing."""
    import io
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from PIL import Image

    from dem_renderer.imagery import (
        ESRI_IMAGERY_URL,
        GSI_SEAMLESSPHOTO_URL,
        NLSC_PHOTO2_URL,
        OrthophotoSource,
        lonlat_to_tile,
    )
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import make_manager_handler

    src = OrthophotoSource(name="nlsc_photo2", cache_dir=tmp_path / "nlsc_photo2")
    # auto: Taiwan -> NLSC PHOTO2; Japan & Europe -> Esri directly
    tx_tw, ty_tw = lonlat_to_tile(121.564, 25.034, 14)
    _, p_tw, _ = src._resolve_tile_source(14, tx_tw, ty_tw, provider="auto")
    assert p_tw == NLSC_PHOTO2_URL
    tx_jp, ty_jp = lonlat_to_tile(138.727, 35.360, 14)
    c_jp_esri, p_jp_auto, _ = src._resolve_tile_source(14, tx_jp, ty_jp, provider="auto")
    assert p_jp_auto == ESRI_IMAGERY_URL
    # explicit provider="esri" -> Esri everywhere (including Taiwan & Japan)
    _, p_tw_esri, _ = src._resolve_tile_source(14, tx_tw, ty_tw, provider="esri")
    assert p_tw_esri == ESRI_IMAGERY_URL
    # explicit provider="gsi" -> Japan GSI seamlessphoto with Esri fallback
    c_jp_gsi, p_jp_gsi, fb_jp_gsi = src._resolve_tile_source(14, tx_jp, ty_jp, provider="gsi")
    assert p_jp_gsi == GSI_SEAMLESSPHOTO_URL
    assert fb_jp_gsi == ESRI_IMAGERY_URL

    # Pre-seed distinct Esri vs GSI cached JPEG tiles and verify ?src= routing + Cache-Control header
    buf_esri = io.BytesIO()
    Image.new("RGB", (256, 256), (20, 90, 40)).save(buf_esri, format="JPEG", quality=85)
    c_jp_esri.parent.mkdir(parents=True, exist_ok=True)
    c_jp_esri.write_bytes(buf_esri.getvalue())

    buf_gsi = io.BytesIO()
    Image.new("RGB", (256, 256), (200, 210, 220)).save(buf_gsi, format="JPEG", quality=85)
    c_jp_gsi.parent.mkdir(parents=True, exist_ok=True)
    c_jp_gsi.write_bytes(buf_gsi.getvalue())

    proj_root = Path(__file__).resolve().parents[1]
    gpu_js = (proj_root / "src" / "dem_renderer" / "viewer_static" / "gpu_viewer.js").read_text(encoding="utf-8")
    assert 'this.tileSource = "esri"' in gpu_js
    assert 'id="gpuTileSrcSel"' in gpu_js

    mgr = SceneManager(output_dir=tmp_path / "out", project_root=proj_root, points_paths=[])
    mgr.ortho_source = src
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/tile_manager.js") as r:
            assert r.status == 200
            js_text = r.read().decode("utf-8")
            assert "class OrthoVirtualTexture" in js_text
        # Default (no ?src) and ?src=esri serve Esri tile
        with urllib.request.urlopen(f"{base}/api/tile/ortho/14/{tx_jp}/{ty_jp}.jpg") as r:
            assert r.status == 200
            assert r.headers.get("Content-Type") == "image/jpeg"
            assert "immutable" in (r.headers.get("Cache-Control") or "")
            data_esri = r.read()
            assert data_esri == buf_esri.getvalue()
        # ?src=gsi serves GSI tile
        with urllib.request.urlopen(f"{base}/api/tile/ortho/14/{tx_jp}/{ty_jp}.jpg?src=gsi") as r:
            assert r.status == 200
            assert r.read() == buf_gsi.getvalue()
    finally:
        server.shutdown()
        server.server_close()
        mgr.close()


def test_virtual_texture_config_from_yaml(tmp_path):
    """Ensure vt_* settings in dem_sources.yaml are parsed, clamped, and exposed via SceneManager.get_vt_config()."""
    from pathlib import Path
    from dem_renderer.dem.registry import DEMRegistry
    from dem_renderer.scene_manager import SceneManager

    cfg = tmp_path / "dem_sources.yaml"
    cfg.write_text(
        "\n".join([
            'cache_dir: "cache"',
            "default_range_m: 75000.0",
            "gpu_terrain:",
            "  vt_max_layers: 1536",
            "  vt_max_zoom: 16",
            "  vt_zoom_bias: 0.5",
            "  vt_max_concurrent: 12",
            '  vt_default_source: "auto"',
            "sources: []",
        ]),
        encoding="utf-8",
    )
    reg = DEMRegistry.from_yaml(cfg, base_dir=tmp_path)
    assert reg.gpu_terrain.vt_max_layers == 1536
    assert reg.gpu_terrain.vt_max_zoom == 16
    assert reg.gpu_terrain.vt_zoom_bias == 0.5
    assert reg.gpu_terrain.vt_max_concurrent == 12
    assert reg.gpu_terrain.vt_default_source == "auto"

    proj_root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=tmp_path / "out", project_root=proj_root, points_paths=[], dem_config=cfg)
    try:
        vt = mgr.get_vt_config()
        assert vt == {
            "max_layers": 1536,
            "max_zoom": 16,
            "zoom_bias": 0.5,
            "max_concurrent": 12,
            "default_source": "auto",
        }
    finally:
        mgr.close()


def test_gpu_background_auto_recenter_options_and_stale_guard(tmp_path):
    """Verify background auto-recenter skips detail ortho/disk cache and honors superseding recenter."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from unittest.mock import patch

    from dem_renderer.gpu_terrain import GPUTerrainPackage
    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import make_manager_handler

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    h_arr = np.full((8, 8), 500.0, dtype=np.float32)
    t_arr = np.full((8, 8, 3), 120, dtype=np.uint8)

    def _make_pkg(sid: str, lat0: float, lon0: float) -> GPUTerrainPackage:
        return GPUTerrainPackage(
            scene_id=sid, lat0=lat0, lon0=lon0, alt0=1000.0, cam_z_enu=1000.0,
            x0=-75000.0, y0=-75000.0, x1=75000.0, y1=75000.0,
            z_min=0.0, z_max=1000.0, nx=8, ny=8, dx=20000.0, dy=20000.0,
            height_f32=h_arr, texture_rgb=t_arr, r_eff=7315000.0,
            camera_meta={"lat": lat0, "lon": lon0, "altitude_msl_m": 1000.0},
            shading_meta={"haze_density": 0.5},
            near_bounds=(-12000.0, -12000.0, 12000.0, 12000.0),
            near_height_f32=h_arr,
        )

    pkg_bg = _make_pkg("bg_pkg", 37.2, 138.5)
    pkg_manual = _make_pkg("manual_pkg", 37.5, 138.8)

    root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=out_dir, project_root=root, points_paths=[])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        # 1. Background auto-recenter forwards skip_detail_ortho=True & save_cache=False & cache_dir=None
        with patch("dem_renderer.gpu_terrain.build_gpu_terrain", return_value=pkg_bg) as mock_build:
            req = urllib.request.Request(
                f"{base}/api/gpu/recenter",
                data=json.dumps({
                    "lat": 37.2,
                    "lon": 138.5,
                    "alt": 1200.0,
                    "radius_m": 75000.0,
                    "skip_detail_ortho": True,
                    "background": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read())
            assert res["scene_id"] == "bg_pkg"
            kw = mock_build.call_args.kwargs
            assert kw["skip_detail_ortho"] is True
            assert kw["save_cache"] is False
            assert kw["cache_dir"] is None

        # 2. If a newer recenter runs while a background recenter is in flight, background returns stale=True
        def _superseded_build(**kwargs):
            with mgr._lock:
                mgr._gpu_recenter_seq += 1
                mgr._gpu_cache["_standalone"] = pkg_manual
            return pkg_bg

        with patch("dem_renderer.gpu_terrain.build_gpu_terrain", side_effect=_superseded_build):
            req = urllib.request.Request(
                f"{base}/api/gpu/recenter",
                data=json.dumps({
                    "lat": 37.3,
                    "lon": 138.6,
                    "alt": 1200.0,
                    "skip_detail_ortho": True,
                    "background": True,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            res = json.loads(urllib.request.urlopen(req).read())
            assert res == {"stale": True}
            assert mgr._gpu_cache["_standalone"].scene_id == "manual_pkg"
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()



def test_google_maps_url_parser_and_resolve_endpoint(tmp_path):
    """Verify Google Maps/Earth URL parser (JS) and SSRF-safe /api/resolve_url endpoint."""
    import json
    import shutil
    import subprocess
    import threading
    import urllib.error
    import urllib.parse
    import urllib.request
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from unittest.mock import patch

    from dem_renderer.scene_manager import SceneManager
    from dem_renderer.viewer_server import _is_allowed_gmaps_url, make_manager_handler

    # 1. Domain allowlist / SSRF guard
    assert _is_allowed_gmaps_url("https://maps.app.goo.gl/abc123") is True
    assert _is_allowed_gmaps_url("https://www.google.com/maps/@23.29,121.03,265a,35y,334.29h,77.18t/data=!3m1!1e3") is True
    assert _is_allowed_gmaps_url("https://earth.google.com/web/@23.47,120.95,3952a,4500d,35y,180h,70t,0r") is True
    assert _is_allowed_gmaps_url("http://127.0.0.1:8000/secret") is False
    assert _is_allowed_gmaps_url("https://evil.com/@23.29,121.03,265a") is False
    assert _is_allowed_gmaps_url("file:///etc/passwd") is False
    assert _is_allowed_gmaps_url("https://user:pass@maps.google.com/maps") is False

    # 2. HTTP /api/resolve_url endpoint
    root = Path(__file__).resolve().parents[1]
    mgr = SceneManager(output_dir=tmp_path / "out", project_root=root, points_paths=[])
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_manager_handler(mgr))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        # Non-Google URL rejected with 400
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(f"{base}/api/resolve_url?url={urllib.parse.quote('http://127.0.0.1:8080/x')}")
        assert exc_info.value.code == 400

        # Allowlisted short URL resolved via _resolve_google_maps_url
        sample_full = "https://www.google.com/maps/@23.2908128,121.0344785,265a,35y,334.29h,77.18t/data=!3m1!1e3"
        with patch("dem_renderer.viewer_server._resolve_google_maps_url", return_value=sample_full):
            resp = urllib.request.urlopen(f"{base}/api/resolve_url?url={urllib.parse.quote('https://maps.app.goo.gl/test123')}")
            data = json.loads(resp.read())
            assert data["resolved_url"] == sample_full
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()

    # 3. Verify frontend parseGoogleMapsCameraUrl & buildGoogleMaps3DUrl via Node
    if shutil.which("node"):
        app_js = (root / "src" / "dem_renderer" / "viewer_static" / "app.js").read_text(encoding="utf-8")
        start = app_js.index("function derivePinholeVfov(")
        end = app_js.index("const cameraStore = (() => {")
        snippet = app_js[start:end].replace("window.", "globalThis.")
        script = snippet + """
const assert = (cond, msg) => { if (!cond) throw new Error("ASSERT FAILED: " + msg); };
const near = (a, b, tol, msg) => assert(Math.abs(a - b) <= tol, `${msg}: ${a} vs ${b}`);

// Google Maps 3D Globe URL (Jiaming Lake / Sancha Mountain)
const g3d = parseGoogleMapsCameraUrl(
  "https://www.google.com/maps/@23.2908128,121.0344785,265a,35y,334.29h,77.18t/data=!3m1!1e3?entry=ttu",
  16 / 9
);
assert(g3d && g3d.kind === "Google Maps 3D", "kind 3D");
near(g3d.patch.lat, 23.2908128, 1e-6, "lat");
near(g3d.patch.lon, 121.0344785, 1e-6, "lon");
assert(g3d.patch.alt === 265 && g3d.patch.altMode === "agl", "alt agl");
near(g3d.patch.az, 334.3, 0.1, "az");
near(g3d.patch.el, -12.8, 0.1, "el");
near(g3d.patch.hfov, 58.5, 0.2, "hfov 16:9 from 35y");
near(derivePinholeVfov(g3d.patch.hfov, 1920, 1080), 35.0, 0.2, "round-trip vfov");

// Google Maps Street View (3a + !1e1 -> 2m AGL)
const sv = parseGoogleMapsCameraUrl(
  "https://www.google.com/maps/@23.4700,120.9573,3a,75y,180h,95t/data=!3m6!1e1",
  16 / 9
);
assert(sv && sv.kind === "Google Maps 街景", "kind SV");
assert(sv.patch.alt === 2 && sv.patch.altMode === "agl", "sv alt");
near(sv.patch.el, 5.0, 0.1, "sv el +5");

// Google Earth Web 3D (target + slant distance back-projection to camera MSL)
const ge = parseGoogleMapsCameraUrl(
  "https://earth.google.com/web/@23.4700,120.9573,3952a,1000d,35y,0h,60t,0r",
  16 / 9
);
assert(ge && ge.kind === "Google Earth 3D", "kind GE");
assert(ge.patch.altMode === "msl", "ge msl");
// Looking North (h=0) with tilt=60: camera is south by 1000*sin(60)=866m and higher by 1000*cos(60)=500m
assert(ge.patch.lat < 23.4700, "ge cam south of target");
near(ge.patch.alt, 4452, 2, "ge cam alt msl");
near(ge.patch.el, -30.0, 0.1, "ge el");

// 2D zoom & plain coords
const g2d = parseGoogleMapsCameraUrl("https://www.google.com/maps/@24.3834,121.2317,15z", 16 / 9);
assert(g2d && g2d.patch.altMode === "agl" && g2d.patch.az === undefined, "2d keeps az");
const rawC = parseGoogleMapsCameraUrl("24.3834, 121.2317", 16 / 9);
assert(rawC && Math.abs(rawC.patch.lat - 24.3834) < 1e-6, "plain coords");

// Reverse export -> 3D URL round-trip
const exported = buildGoogleMaps3DUrl({ lat: 23.290813, lon: 121.034479, alt: 265, altMode: "agl", az: 334.3, el: -12.8, vfov: 35.0 });
const reparsed = parseGoogleMapsCameraUrl(exported, 16 / 9);
assert(reparsed && reparsed.kind === "Google Maps 3D", "roundtrip kind");
near(reparsed.patch.az, 334.3, 0.1, "roundtrip az");
near(reparsed.patch.el, -12.8, 0.1, "roundtrip el");
console.log("GMAPS_JS_OK");
"""
        proc = subprocess.run(["node", "-e", script], capture_output=True, text=True, check=True)
        assert "GMAPS_JS_OK" in proc.stdout







