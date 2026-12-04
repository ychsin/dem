"""Abstract base interface for DEM data sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Tuple

import numpy as np
from rasterio.crs import CRS
from rasterio.transform import Affine


@dataclass(frozen=True)
class BBoxWGS84:
    """Geographic bounding box in WGS84 degrees."""

    min_lon: float
    min_lat: float
    max_lon: float
    max_lat: float

    def intersects(self, other: "BBoxWGS84") -> bool:
        return not (
            self.max_lon < other.min_lon
            or self.min_lon > other.max_lon
            or self.max_lat < other.min_lat
            or self.min_lat > other.max_lat
        )

    def expanded(self, deg: float) -> "BBoxWGS84":
        return BBoxWGS84(
            max(-180.0, self.min_lon - deg),
            max(-85.0511, self.min_lat - deg),
            min(180.0, self.max_lon + deg),
            min(85.0511, self.max_lat + deg),
        )


class DEMSource(ABC):
    """Base interface implemented by all local and remote DEM sources."""

    def __init__(self, name: str, priority: int = 10, enabled: bool = True) -> None:
        self.name = name
        self.priority = priority
        self.enabled = enabled

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if this source currently has readable data."""

    @abstractmethod
    def sample_to_grid(
        self,
        dst_shape: Tuple[int, int],
        dst_transform: Affine,
        dst_crs: CRS,
        bbox_wgs84: BBoxWGS84,
        target_res_m: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Sample elevation onto target grid (ny, nx).

        Returns:
            elev: float32 array of shape dst_shape (NaN where nodata)
            valid: bool array of shape dst_shape
        """
