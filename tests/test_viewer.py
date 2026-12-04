"""Tests for the interactive Web Viewer HTTP server and binary buffer endpoints."""

from __future__ import annotations

import json
import struct
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np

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

        # Test recenter endpoint with mocked build_gpu_terrain
        from unittest.mock import patch
        with patch("dem_renderer.gpu_terrain.build_gpu_terrain", return_value=pkg):
            recenter_req = urllib.request.Request(
                f"{base}/api/gpu/recenter",
                data=json.dumps({"lat": 24.1, "lon": 121.3, "alt": 2500.0}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            recenter_res = json.loads(urllib.request.urlopen(recenter_req).read())
            assert recenter_res["scene_id"] == "test_gpu"
            assert recenter_res["bounds"]["nx"] == 10
    finally:
        mgr.close()
        srv.shutdown()
        srv.server_close()



