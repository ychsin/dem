"""WGS84 <-> ECEF <-> Local ENU transforms and Earth curvature helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = 2.0 * WGS84_F - WGS84_F * WGS84_F
WGS84_EP2 = (WGS84_A * WGS84_A - WGS84_B * WGS84_B) / (WGS84_B * WGS84_B)


def local_earth_radius(lat_deg: float) -> float:
    """Gaussian mean radius of curvature of WGS84 ellipsoid at latitude (meters)."""
    phi = np.radians(lat_deg)
    s = np.sin(phi)
    d = 1.0 - WGS84_E2 * s * s
    n = WGS84_A / np.sqrt(d)
    m = WGS84_A * (1.0 - WGS84_E2) / (d * np.sqrt(d))
    return float(np.sqrt(m * n))


def geodetic_to_ecef(
    lat_deg: np.ndarray | float,
    lon_deg: np.ndarray | float,
    h_m: np.ndarray | float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lat = np.radians(lat_deg)
    lon = np.radians(lon_deg)
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
    return (n + h_m) * cl * co, (n + h_m) * cl * so, (n * (1.0 - WGS84_E2) + h_m) * sl


def ecef_to_geodetic(
    x: np.ndarray, y: np.ndarray, z: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    lon = np.arctan2(y, x)
    p = np.hypot(x, y)
    th = np.arctan2(z * WGS84_A, p * WGS84_B)
    lat = np.arctan2(
        z + WGS84_EP2 * WGS84_B * np.sin(th) ** 3,
        p - WGS84_E2 * WGS84_A * np.cos(th) ** 3,
    )
    for _ in range(2):
        sl, cl = np.sin(lat), np.cos(lat)
        n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
        h = np.where(np.abs(cl) > 1e-10, p / cl - n, np.abs(z) / np.abs(sl) - n * (1.0 - WGS84_E2))
        lat = np.arctan2(z, p * (1.0 - WGS84_E2 * n / (n + h)))
    sl, cl = np.sin(lat), np.cos(lat)
    n = WGS84_A / np.sqrt(1.0 - WGS84_E2 * sl * sl)
    h = np.where(np.abs(cl) > 1e-10, p / cl - n, np.abs(z) / np.abs(sl) - n * (1.0 - WGS84_E2))
    return np.degrees(lat), np.degrees(lon), h


@dataclass
class LocalENU:
    """Local East-North-Up tangent plane centered at (lat0, lon0, h0=0)."""

    lat0_deg: float
    lon0_deg: float
    refraction_k: float = 0.13

    def __post_init__(self) -> None:
        lat_r = float(np.radians(self.lat0_deg))
        lon_r = float(np.radians(self.lon0_deg))
        self.sin_lat, self.cos_lat = float(np.sin(lat_r)), float(np.cos(lat_r))
        self.sin_lon, self.cos_lon = float(np.sin(lon_r)), float(np.cos(lon_r))
        x0, y0, z0 = geodetic_to_ecef(self.lat0_deg, self.lon0_deg, 0.0)
        self.x0, self.y0, self.z0 = float(x0), float(y0), float(z0)
        self.earth_radius = local_earth_radius(self.lat0_deg)

    @property
    def r_eff(self) -> float:
        return self.earth_radius / max(0.001, (1.0 - self.refraction_k))

    def ortho_proj4(self) -> str:
        return (
            f"+proj=ortho +lat_0={self.lat0_deg:.10f} "
            f"+lon_0={self.lon0_deg:.10f} +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"
        )

    def curvature_drop(self, e: np.ndarray | float, n: np.ndarray | float) -> np.ndarray | float:
        return (1.0 - self.refraction_k) * (e * e + n * n) / (2.0 * self.earth_radius)

    def geodetic_to_enu(
        self, lat_deg: np.ndarray | float, lon_deg: np.ndarray | float, h_m: np.ndarray | float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        x, y, z = geodetic_to_ecef(lat_deg, lon_deg, h_m)
        dx, dy, dz = x - self.x0, y - self.y0, z - self.z0
        e = -self.sin_lon * dx + self.cos_lon * dy
        n = -self.sin_lat * self.cos_lon * dx - self.sin_lat * self.sin_lon * dy + self.cos_lat * dz
        u = self.cos_lat * self.cos_lon * dx + self.cos_lat * self.sin_lon * dy + self.sin_lat * dz
        return e, n, u

    def enu_to_geodetic(
        self, e: np.ndarray, n: np.ndarray, u: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e = np.asarray(e, dtype=np.float64)
        n = np.asarray(n, dtype=np.float64)
        u = np.asarray(u, dtype=np.float64)
        dx = -self.sin_lon * e - self.sin_lat * self.cos_lon * n + self.cos_lat * self.cos_lon * u
        dy = self.cos_lon * e - self.sin_lat * self.sin_lon * n + self.cos_lat * self.sin_lon * u
        dz = self.cos_lat * n + self.sin_lat * u
        return ecef_to_geodetic(self.x0 + dx, self.y0 + dy, self.z0 + dz)

    def curved_hit_to_geodetic(
        self, e: np.ndarray, n: np.ndarray, z_curved: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        true_elev = z_curved + self.curvature_drop(e, n)
        u_true = true_elev - (e * e + n * n) / (2.0 * self.earth_radius)
        lat, lon, _ = self.enu_to_geodetic(e, n, u_true)
        return lat, lon, true_elev


def frustum_enu_bounds(
    azimuth_deg: float, hfov_span_deg: float, max_distance_m: float, margin_m: float = 500.0
) -> Tuple[float, float, float, float]:
    """Tight ENU bounding box (e_min, n_min, e_max, n_max) covering horizontal frustum sector."""
    if hfov_span_deg >= 359.0:
        r = max_distance_m + margin_m
        return (-r, -r, r, r)
    half = np.radians(hfov_span_deg * 0.5)
    az0 = np.radians(azimuth_deg)
    n_samples = max(16, int(np.ceil(hfov_span_deg / 2.0)) + 1)
    angles = np.linspace(az0 - half, az0 + half, n_samples)
    es = np.concatenate(([0.0], max_distance_m * np.sin(angles)))
    ns = np.concatenate(([0.0], max_distance_m * np.cos(angles)))
    return (
        float(es.min() - margin_m),
        float(ns.min() - margin_m),
        float(es.max() + margin_m),
        float(ns.max() + margin_m),
    )
