"""Unit and integration tests for ENU geometry, camera projections, C++ ray tracer, and I/O."""

from __future__ import annotations

import numpy as np
import pytest
from pyproj import Transformer

from dem_renderer.camera import CameraSpec, enu_dir_to_az_el_deg, generate_ray_directions
from dem_renderer.geo.enu import LocalENU
from dem_renderer.geo.grid_builder import ENUHeightGrid
from dem_renderer.io_format import load_scene, save_scene
from dem_renderer.pipeline import RenderOptions, render_from_grids
from dem_renderer.viewer_server import _pack_binary_buffers


def test_enu_geodetic_roundtrip():
    enu = LocalENU(lat0_deg=23.47, lon0_deg=120.957, refraction_k=0.0)
    pts_lat = np.array([23.47, 23.80, 22.90, 24.50])
    pts_lon = np.array([120.957, 121.30, 120.40, 121.60])
    pts_h = np.array([3952.0, 1200.0, 50.0, 2500.0])

    e, n, u = enu.geodetic_to_enu(pts_lat, pts_lon, pts_h)
    lat2, lon2, h2 = enu.enu_to_geodetic(e, n, u)

    np.testing.assert_allclose(lat2, pts_lat, atol=1e-9)
    np.testing.assert_allclose(lon2, pts_lon, atol=1e-9)
    np.testing.assert_allclose(h2, pts_h, atol=1e-3)


def test_ortho_proj4_matches_enu_horizontal():
    enu = LocalENU(lat0_deg=25.033, lon0_deg=121.565, refraction_k=0.0)
    tr = Transformer.from_crs("EPSG:4326", enu.ortho_proj4(), always_xy=True)

    # Check a point ~80 km away
    lat, lon = 25.55, 122.10
    e_proj, n_proj = tr.transform(lon, lat)
    e_enu, n_enu, _ = enu.geodetic_to_enu(lat, lon, 0.0)
    assert abs(e_proj - e_enu) < 1.0
    assert abs(n_proj - n_enu) < 1.0


@pytest.mark.parametrize("projection", ["pinhole", "equirectangular"])
def test_camera_center_ray_alignment(projection):
    cam = CameraSpec(
        lat=24.0, lon=121.0, altitude_m=1000.0,
        azimuth_deg=135.0, elevation_deg=-10.0,
        hfov_deg=60.0, vfov_deg=40.0,
        width=61, height=41, projection=projection,
    )
    dirs = generate_ray_directions(cam)
    assert dirs.shape == (41, 61, 3)
    # Unit length everywhere
    norms = np.linalg.norm(dirs, axis=2)
    np.testing.assert_allclose(norms, 1.0, atol=1e-12)

    # Center pixel matches camera azimuth and elevation exactly
    c = dirs[20, 30]
    az, el = enu_dir_to_az_el_deg(c[0], c[1], c[2])
    assert abs(az - 135.0) < 1e-6
    assert abs(el - (-10.0)) < 1e-6


def test_raytracer_flat_plane_and_gaussian_peak(tmp_path):
    """Verify exact ray-terrain intersection on a synthetic analytical DEM."""
    lat0, lon0 = 23.5, 121.0
    enu = LocalENU(lat0_deg=lat0, lon0_deg=lon0, refraction_k=0.0)

    # Build a synthetic grid: East [-4000, 4000], North [-1000, 12000], 20m spacing
    dx = 20.0
    xs = np.arange(-4000.0, 4001.0, dx, dtype=np.float64)
    ys = np.arange(-1000.0, 12001.0, dx, dtype=np.float64)
    xx, yy = np.meshgrid(xs, ys)

    # Base plane at 100m + a prominent Gaussian peak at (E=0, N=6000) of height 1500m
    z_raw = (100.0 + 1400.0 * np.exp(-((xx - 0.0) ** 2 + (yy - 6000.0) ** 2) / (2.0 * 600.0**2))).astype(np.float32)
    drop = enu.curvature_drop(xx, yy).astype(np.float32)
    z_curved = (z_raw - drop).astype(np.float32)

    grid = ENUHeightGrid(
        x0=float(xs[0]), y0=float(ys[0]), dx=dx, dy=dx,
        z_raw=z_raw, z_curved=z_curved,
        valid=np.ones_like(z_raw, dtype=bool),
        sources_used=["synthetic"],
    )

    # Camera at (0, 0, alt=1500m) looking straight North (az=0, el=0)
    # Center ray is horizontal at z=1500m, slightly grazing/hitting peak (peak top curved z is 1500 - 6000^2/(2R) ≈ 1497.2m)
    # So look slightly down (-2 deg) so center pixel hits the front face of the Gaussian peak!
    cam = CameraSpec(
        lat=lat0, lon=lon0, altitude_m=1500.0,
        azimuth_deg=0.0, elevation_deg=-2.0,
        hfov_deg=60.0, vfov_deg=40.0,
        width=161, height=121, projection="pinhole",
    )
    bundle = render_from_grids(cam=cam, enu=enu, grids=[grid], opts=RenderOptions(max_distance_m=15_000.0, refraction_k=0.0))

    # Top row looks well above horizon (+18 deg) -> must be SKY
    assert np.all(bundle.hit[0, :] == 0)
    # Bottom row looks sharply down (-22 deg) -> must hit TERRAIN
    assert np.all(bundle.hit[-1, :] == 1)

    # Check center pixel hits the front slope of the mountain (N < 6000m, E ≈ 0, elev > 1000m)
    cy, cx = 60, 80
    assert bundle.hit[cy, cx] == 1
    hit_lat = float(bundle.lat[cy, cx])
    hit_lon = float(bundle.lon[cy, cx])
    hit_elev = float(bundle.elev[cy, cx])
    assert hit_lat > lat0 + 0.03  # North of camera (>3.3 km)
    assert abs(hit_lon - lon0) < 1e-3  # Dead center North
    assert 900.0 < hit_elev <= 1505.0

    # Verify save/load and viewer binary buffer packing
    png_p, npz_p = save_scene(bundle, tmp_path / "syn")
    assert png_p.exists() and npz_p.exists()
    loaded = load_scene(npz_p)
    np.testing.assert_array_equal(loaded.hit, bundle.hit)
    np.testing.assert_allclose(loaded.elev[loaded.hit == 1], bundle.elev[bundle.hit == 1])
    packed = _pack_binary_buffers(loaded)
    assert packed[:4] == b"DEMV"
    assert len(packed) == 12 + 161 * 121 * (1 + 6 * 4)


def test_south_up_raster_normalizes_to_north_up(tmp_path):
    """Ensure MOI .grd-style south-up rasters (transform.e > 0) normalize to north-up GeoTIFF."""
    import importlib.util
    from pathlib import Path

    import rasterio
    from rasterio.transform import Affine

    spec = importlib.util.spec_from_file_location(
        "download_tw_dem", Path(__file__).resolve().parents[1] / "tools" / "download_tw_dem.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    src_tif = tmp_path / "south_up.tif"
    dst_tif = tmp_path / "north_up.tif"
    # South row (row 0) has value 10, North row (row 9) has value 100
    arr = np.repeat(np.linspace(10.0, 100.0, 10, dtype=np.float32)[:, None], 8, axis=1)
    south_tf = Affine(20.0, 0.0, 200000.0, 0.0, 20.0, 2600000.0)
    with rasterio.open(
        src_tif, "w", driver="GTiff", height=10, width=8, count=1, dtype="float32",
        crs="EPSG:3826", transform=south_tf, nodata=-9999.0,
    ) as ds:
        ds.write(arr, 1)

    mod.convert_raster_to_tiled_geotiff(src_tif, dst_tif, default_crs="EPSG:3826")
    with rasterio.open(dst_tif) as ds:
        assert ds.transform.e < 0
        assert ds.bounds.bottom < ds.bounds.top
        assert ds.bounds.bottom == pytest.approx(2600000.0)
        assert ds.bounds.top == pytest.approx(2600200.0)
        out = ds.read(1)
        # Row 0 is now North (100.0), Row 9 is South (10.0)
        assert out[0, 0] == pytest.approx(100.0)
        assert out[-1, 0] == pytest.approx(10.0)


def test_elevation_gradient_stops():
    """Verify hypsometric albedo matches 0m green -> 2500m dark green -> 4000m white."""
    from dem_renderer.shading import _hypsometric_albedo

    cols = _hypsometric_albedo(np.array([0.0, 2500.0, 4000.0], dtype=np.float32))
    # 0m: green (G clearly highest)
    assert cols[0, 1] > cols[0, 0] and cols[0, 1] > cols[0, 2]
    # 2500m: dark forest green (darker than 0m, G still dominant)
    assert cols[1, 1] < cols[0, 1] and cols[1, 1] > cols[1, 0] and cols[1, 1] > cols[1, 2]
    # 4000m: white (all channels near 1.0)
    assert np.all(cols[2] > 0.95)


def test_shading_config_from_yaml(tmp_path):
    """Verify loading multi-stop (elevation, #RGB/#RRGGBB) color ramp from YAML."""
    from pathlib import Path
    from dem_renderer.shading import ShadingConfig, _hypsometric_albedo

    # 1. Default project config/shading.yaml loads cleanly (without hardcoding user-tuned stops)
    proj_cfg = Path(__file__).resolve().parents[1] / "config" / "shading.yaml"
    cfg_default = ShadingConfig.from_yaml(proj_cfg)
    assert len(cfg_default.elevation_stops) >= 2
    default_elevs = [e for e, _ in cfg_default.elevation_stops]
    assert default_elevs == sorted(default_elevs)

    # 2. Custom YAML with unsorted stops & both #RGB and #RRGGBB formats
    custom = tmp_path / "custom_shading.yaml"
    custom.write_text(
        """
light:
  azimuth_deg: 270
  elevation_deg: 30
haze:
  distance_m: 0
sky:
  zenith: "#00f"
elevation_colors:
  - [4000, "#fff"]
  - [0, "#00ff00"]
  - [1000, "#ff0000"]
""",
        encoding="utf-8",
    )
    cfg = ShadingConfig.from_yaml(custom)
    assert cfg.light_azimuth_deg == pytest.approx(270.0)
    assert cfg.haze_distance_m == pytest.approx(0.0)
    assert cfg.sky_zenith == pytest.approx((0.0, 0.0, 1.0))
    # Auto-sorted by elevation ascending
    assert [e for e, _ in cfg.elevation_stops] == [0.0, 1000.0, 4000.0]

    cols = _hypsometric_albedo(np.array([0.0, 500.0, 1000.0, 4000.0], dtype=np.float32), cfg.elevation_stops)
    np.testing.assert_allclose(cols[0], [0.0, 1.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(cols[1], [0.5, 0.5, 0.0], atol=1e-5)
    np.testing.assert_allclose(cols[2], [1.0, 0.0, 0.0], atol=1e-5)
    np.testing.assert_allclose(cols[3], [1.0, 1.0, 1.0], atol=1e-5)


def test_water_shading_and_mask():
    """Verify ocean/river/lake water classes render in blue and real Taiwan mask classifies key points."""
    from pathlib import Path
    from dem_renderer.shading import ShadingConfig, shade_scene
    from dem_renderer.water import WATER_LAKE, WATER_OCEAN, WATER_RIVER, WaterMask

    hit = np.ones((1, 4), dtype=np.uint8)
    elev = np.array([[500.0, 0.0, 10.0, 746.0]], dtype=np.float32)
    dist = np.zeros((1, 4), dtype=np.float32)
    normal = np.zeros((1, 4, 3), dtype=np.float32)
    normal[:, :, 2] = 1.0
    dirs = np.zeros((1, 4, 3), dtype=np.float64)
    dirs[:, :, 1] = 1.0
    wcls = np.array([[0, WATER_OCEAN, WATER_RIVER, WATER_LAKE]], dtype=np.uint8)

    rgb = shade_scene(hit, elev, dist, normal, dirs, cfg=ShadingConfig(haze_distance_m=0.0), water_class=wcls)
    # Land pixel (0) is green-dominant; water pixels (1,2,3) are blue-dominant
    assert rgb[0, 0, 1] > rgb[0, 0, 2]
    for idx in (1, 2, 3):
        assert rgb[0, idx, 2] > rgb[0, idx, 0] and rgb[0, idx, 2] > rgb[0, idx, 1]

    water_tif = Path(__file__).resolve().parents[1] / "data" / "water" / "taiwan_water_20m.tif"
    if water_tif.exists():
        wm = WaterMask.from_paths([water_tif])
        lats = np.array([25.22, 25.076, 23.860, 23.470, 25.034])
        lons = np.array([121.38, 121.548, 120.916, 120.957, 121.564])
        el = np.array([0.0, 5.0, 746.0, 3952.0, 9.0])
        nz = np.ones_like(el)
        out = wm.sample_ground_hits(lats, lons, el, nz)
        assert out[0] == WATER_OCEAN   # 淡水河口外海
        assert out[1] == WATER_RIVER   # 基隆河大直橋
        assert out[2] == WATER_LAKE    # 日月潭
        assert out[3] == 0             # 玉山主峰 (陸地)
        assert out[4] == 0             # 台北101 (陸地)


def test_haze_density_monotonicity(tmp_path):
    """Verify haze_density=0 disables haze and higher density blends monotonically toward haze_color."""
    from dem_renderer.shading import ShadingConfig, shade_scene

    hit = np.ones((1, 1), dtype=np.uint8)
    elev = np.array([[500.0]], dtype=np.float32)
    dist = np.array([[40_000.0]], dtype=np.float32)
    normal = np.array([[[0.0, 0.0, 1.0]]], dtype=np.float32)
    dirs = np.array([[[0.0, 1.0, 0.0]]], dtype=np.float64)

    base_kw = dict(haze_distance_m=50_000.0, haze_color=(1.0, 1.0, 1.0), haze_max_opacity=0.9)
    rgb_0 = shade_scene(hit, elev, dist, normal, dirs, cfg=ShadingConfig(haze_density=0.0, **base_kw))
    rgb_low = shade_scene(hit, elev, dist, normal, dirs, cfg=ShadingConfig(haze_density=0.5, **base_kw))
    rgb_high = shade_scene(hit, elev, dist, normal, dirs, cfg=ShadingConfig(haze_density=2.5, **base_kw))

    # Brightness increases monotonically toward white haze as density increases
    assert float(rgb_0.mean()) < float(rgb_low.mean()) < float(rgb_high.mean())

    # YAML parsing check
    cfg_file = tmp_path / "haze.yaml"
    cfg_file.write_text("haze:\n  distance_m: 80000\n  density: 1.8\n  max_opacity: 0.92\n", encoding="utf-8")
    cfg = ShadingConfig.from_yaml(cfg_file)
    assert cfg.haze_distance_m == pytest.approx(80000.0)
    assert cfg.haze_density == pytest.approx(1.8)
    assert cfg.haze_max_opacity == pytest.approx(0.92)


def test_orthophoto_texture_sampling():
    """Verify bilinear texture sampling on ENUHeightGrid and orthophoto shading mode."""
    from dem_renderer.geo.grid_builder import ENUHeightGrid
    from dem_renderer.imagery import OrthophotoSource
    from dem_renderer.dem.base import BBoxWGS84
    from dem_renderer.shading import ShadingConfig, shade_scene

    # Test zoom selection
    src = OrthophotoSource.default()
    bbox = BBoxWGS84(120.9, 23.4, 121.0, 23.5)
    z, x0, y0, x1, y1 = src._choose_zoom(bbox, target_res_m=20.0)
    assert 12 <= z <= 15
    assert x1 >= x0 and y1 >= y0

    # Test ENU grid bilinear texture sampling on 2x2 grid
    tex = np.zeros((2, 2, 3), dtype=np.uint8)
    tex[0, 0] = [255, 0, 0]     # Red at (x0, y0)
    tex[0, 1] = [0, 255, 0]     # Green at (x1, y0)
    tex[1, 0] = [0, 0, 255]     # Blue at (x0, y1)
    tex[1, 1] = [255, 255, 255] # White at (x1, y1)

    grid = ENUHeightGrid(
        x0=0.0, y0=0.0, dx=10.0, dy=10.0,
        z_raw=np.zeros((2, 2), dtype=np.float32),
        z_curved=np.zeros((2, 2), dtype=np.float32),
        valid=np.ones((2, 2), dtype=bool),
        sources_used=["test"],
        rgb_texture=tex,
    )

    es = np.array([0.0, 10.0, 5.0])
    ns = np.array([0.0, 0.0, 5.0])
    sampled = grid.sample_texture_batch(es, ns)
    assert sampled.shape == (3, 3)
    np.testing.assert_allclose(sampled[0], [1.0, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(sampled[1], [0.0, 1.0, 0.0], atol=1e-3)
    # Center (5, 5) is mid-blend of all 4 corners
    assert 0.3 < sampled[2, 0] < 0.7

    # Test shade_scene with orthophoto mode
    hit = np.ones((1, 2), dtype=np.uint8)
    elev = np.array([[100.0, 200.0]], dtype=np.float32)
    dist = np.array([[1000.0, 1000.0]], dtype=np.float32)
    norm = np.zeros((1, 2, 3), dtype=np.float32)
    norm[:, :, 2] = 1.0
    dirs = np.zeros((1, 2, 3), dtype=np.float64)
    dirs[:, :, 1] = 1.0
    tex_in = np.array([[1.0, 0.5, 0.25], [0.2, 0.8, 0.9]], dtype=np.float32)

    cfg = ShadingConfig(color_mode="orthophoto", ortho_blend=1.0, haze_distance_m=0.0, ortho_hillshade=False)
    rgb = shade_scene(hit, elev, dist, norm, dirs, cfg=cfg, texture_rgb=tex_in)
    assert rgb.shape == (1, 2, 3)
    # Pure texture without hillshade: pixel 0 matches tex_in[0] exactly
    assert np.allclose(rgb[0, 0], np.clip(tex_in[0] * 255.0, 0, 255).astype(np.uint8), atol=1)
    assert np.allclose(rgb[0, 1], np.clip(tex_in[1] * 255.0, 0, 255).astype(np.uint8), atol=1)

    # Test rivers and lakes keep texture while ocean gets water_ocean
    hit_4 = np.ones((1, 4), dtype=np.uint8)
    elev_4 = np.full((1, 4), 100.0, dtype=np.float32)
    dist_4 = np.full((1, 4), 1000.0, dtype=np.float32)
    norm_4 = np.zeros((1, 4, 3), dtype=np.float32)
    norm_4[:, :, 2] = 1.0
    dirs_4 = np.zeros((1, 4, 3), dtype=np.float64)
    dirs_4[:, :, 1] = 1.0
    tex_4 = np.array([
        [0.9, 0.1, 0.1],  # ocean pixel
        [0.1, 0.9, 0.1],  # river pixel (greenish in texture)
        [0.8, 0.8, 0.1],  # lake pixel (yellowish in texture)
        [0.5, 0.5, 0.5],  # land pixel
    ], dtype=np.float32)
    from dem_renderer.water import WATER_OCEAN, WATER_RIVER, WATER_LAKE
    w_class = np.array([[WATER_OCEAN, WATER_RIVER, WATER_LAKE, 0]], dtype=np.uint8)

    rgb_water = shade_scene(hit_4, elev_4, dist_4, norm_4, dirs_4, cfg=cfg, texture_rgb=tex_4, water_class=w_class)
    # Ocean pixel (0) is overridden by ocean color (blue-dominant)
    assert rgb_water[0, 0, 2] > rgb_water[0, 0, 0]
    # River pixel (1) keeps green texture albedo, NOT overridden
    assert np.allclose(rgb_water[0, 1], np.clip(tex_4[1] * 255.0, 0, 255).astype(np.uint8), atol=1)
    # Lake pixel (2) keeps yellow texture albedo, NOT overridden
    assert np.allclose(rgb_water[0, 2], np.clip(tex_4[2] * 255.0, 0, 255).astype(np.uint8), atol=1)

    # Test that when ortho_hillshade=True, hillshading modifies brightness
    cfg_hs = ShadingConfig(color_mode="orthophoto", ortho_blend=1.0, haze_distance_m=0.0, ortho_hillshade=True)
    rgb_hs = shade_scene(hit, elev, dist, norm, dirs, cfg=cfg_hs, texture_rgb=tex_in)
    # Hillshade with ambient=0.35, diffuse=0.70 at normal dot light will darken or alter the texture
    assert not np.array_equal(rgb, rgb_hs)






