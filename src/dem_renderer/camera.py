"""Camera projection models: Pinhole (rectilinear) and Equirectangular (spherical)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

ProjectionType = Literal["pinhole", "equirectangular"]


@dataclass(frozen=True)
class CameraSpec:
    """Camera position and viewing parameters."""

    lat: float
    lon: float
    altitude_m: float
    azimuth_deg: float
    elevation_deg: float
    hfov_deg: float
    vfov_deg: float
    width: int
    height: int
    projection: ProjectionType = "pinhole"
    altitude_mode: Literal["msl", "agl"] = "msl"

    def validate(self) -> None:
        if not (-90.0 <= self.lat <= 90.0):
            raise ValueError(f"lat must be in [-90, 90], got {self.lat}")
        if not (-180.0 <= self.lon <= 180.0):
            raise ValueError(f"lon must be in [-180, 180], got {self.lon}")
        if not (-90.0 <= self.elevation_deg <= 90.0):
            raise ValueError(f"elevation_deg must be in [-90, 90], got {self.elevation_deg}")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"width/height must be positive, got {self.width}x{self.height}")
        if self.projection == "pinhole":
            if not (0.0 < self.hfov_deg < 175.0) or not (0.0 < self.vfov_deg < 175.0):
                raise ValueError("Pinhole hfov_deg/vfov_deg must be in (0, 175)")
        elif self.projection == "equirectangular":
            if not (0.0 < self.hfov_deg <= 360.0) or not (0.0 < self.vfov_deg <= 180.0):
                raise ValueError("Equirectangular hfov<=360 and vfov<=180 required")
        else:
            raise ValueError(f"Unknown projection: {self.projection}")


def az_el_to_enu_dir(
    az_rad: np.ndarray | float, el_rad: np.ndarray | float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert azimuth (0=N, 90=E) and elevation (rad) to unit ENU direction (de, dn, du)."""
    cos_el = np.cos(el_rad)
    return cos_el * np.sin(az_rad), cos_el * np.cos(az_rad), np.sin(el_rad)


def enu_dir_to_az_el_deg(
    de: np.ndarray, dn: np.ndarray, du: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert unit ENU direction to (azimuth_deg [0, 360), elevation_deg [-90, 90])."""
    az = np.degrees(np.arctan2(de, dn)) % 360.0
    el = np.degrees(np.arcsin(np.clip(du, -1.0, 1.0)))
    return az, el


def generate_ray_directions_rows(cam: CameraSpec, y_start: int, y_end: int) -> np.ndarray:
    """Generate unit ENU ray directions for pixel rows [y_start, y_end): shape (rows, W, 3), float64."""
    cam.validate()
    w, h = cam.width, cam.height
    rows = y_end - y_start
    u = (2.0 * (np.arange(w, dtype=np.float64) + 0.5) / w) - 1.0
    v = 1.0 - (2.0 * (np.arange(y_start, y_end, dtype=np.float64) + 0.5) / h)
    uu, vv = np.meshgrid(u, v)

    az0 = np.radians(cam.azimuth_deg)
    el0 = np.radians(cam.elevation_deg)

    if cam.projection == "pinhole":
        fx, fy, fz = az_el_to_enu_dir(az0, el0)
        rx, ry, rz = np.cos(az0), -np.sin(az0), 0.0
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

        su = uu * np.tan(np.radians(cam.hfov_deg) * 0.5)
        sv = vv * np.tan(np.radians(cam.vfov_deg) * 0.5)

        dx = fx + su * rx + sv * ux
        dy = fy + su * ry + sv * uy
        dz = fz + su * rz + sv * uz

        inv_norm = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        dirs = np.empty((rows, w, 3), dtype=np.float64)
        dirs[:, :, 0] = dx * inv_norm
        dirs[:, :, 1] = dy * inv_norm
        dirs[:, :, 2] = dz * inv_norm
        return dirs

    az = az0 + uu * np.radians(cam.hfov_deg) * 0.5
    el = np.clip(
        el0 + vv * np.radians(cam.vfov_deg) * 0.5,
        -np.radians(89.999),
        np.radians(89.999),
    )
    dx, dy, dz = az_el_to_enu_dir(az, el)
    dirs = np.empty((rows, w, 3), dtype=np.float64)
    dirs[:, :, 0] = dx
    dirs[:, :, 1] = dy
    dirs[:, :, 2] = dz
    return dirs


def generate_ray_directions(cam: CameraSpec) -> np.ndarray:
    """Generate unit ENU ray directions for every pixel: shape (H, W, 3), float64."""
    return generate_ray_directions_rows(cam, 0, cam.height)


def horizontal_fov_span_deg(cam: CameraSpec) -> float:
    """Compute effective horizontal azimuth span (deg) covered by the camera frustum."""
    if cam.projection == "equirectangular":
        return float(min(360.0, cam.hfov_deg))
    if abs(cam.elevation_deg) + cam.vfov_deg * 0.5 >= 82.0:
        return 360.0
    az0 = np.radians(cam.azimuth_deg)
    el0 = np.radians(cam.elevation_deg)
    fx, fy, fz = az_el_to_enu_dir(az0, el0)
    rx, ry, rz = np.cos(az0), -np.sin(az0), 0.0
    ux = ry * fz - rz * fy
    uy = rz * fx - rx * fz
    half_w = np.tan(np.radians(cam.hfov_deg) * 0.5)
    half_h = np.tan(np.radians(cam.vfov_deg) * 0.5)

    max_delta = 0.0
    for su in (-half_w, half_w):
        for sv in (-half_h, half_h):
            dx = fx + su * rx + sv * ux
            dy = fy + su * ry + sv * uy
            az_corner = np.arctan2(dx, dy)
            diff = abs((az_corner - az0 + np.pi) % (2.0 * np.pi) - np.pi)
            if diff > max_delta:
                max_delta = diff
    return float(min(360.0, np.degrees(2.0 * max_delta)))
