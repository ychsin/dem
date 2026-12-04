"""Save and load rendered landscape images and per-pixel geodetic hit data (.demview.npz)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image


@dataclass
class SceneBundle:
    """Complete rendered scene with RGB image and per-pixel geodetic coordinates."""

    rgb: np.ndarray        # (H, W, 3) uint8
    hit: np.ndarray        # (H, W) uint8 (1=terrain, 0=sky)
    lat: np.ndarray        # (H, W) float32 (NaN for sky)
    lon: np.ndarray        # (H, W) float32 (NaN for sky)
    elev: np.ndarray       # (H, W) float32 meters MSL (NaN for sky)
    distance: np.ndarray   # (H, W) float32 slant distance meters (NaN for sky)
    az_deg: np.ndarray     # (H, W) float32 ray azimuth deg [0, 360)
    el_deg: np.ndarray     # (H, W) float32 ray elevation deg [-90, 90]
    metadata: Dict[str, Any]


def save_scene(bundle: SceneBundle, output_prefix: str | Path) -> tuple[Path, Path]:
    """Save both `<prefix>.png` and `<prefix>.demview.npz`."""
    prefix = Path(output_prefix)
    # Strip known extensions if user passed e.g. out.png or out.demview.npz
    name = prefix.name
    if name.endswith(".demview.npz"):
        prefix = prefix.with_name(name[: -len(".demview.npz")])
    elif prefix.suffix.lower() in {".png", ".jpg", ".jpeg", ".npz"}:
        prefix = prefix.with_suffix("")

    prefix.parent.mkdir(parents=True, exist_ok=True)
    png_path = prefix.with_suffix(".png")
    npz_path = prefix.with_name(prefix.name + ".demview.npz")

    Image.fromarray(bundle.rgb, mode="RGB").save(png_path, compress_level=4)

    meta_json = json.dumps(bundle.metadata, ensure_ascii=False)
    np.savez_compressed(
        npz_path,
        rgb=bundle.rgb.astype(np.uint8),
        hit=bundle.hit.astype(np.uint8),
        lat=bundle.lat.astype(np.float32),
        lon=bundle.lon.astype(np.float32),
        elev=bundle.elev.astype(np.float32),
        distance=bundle.distance.astype(np.float32),
        az_deg=bundle.az_deg.astype(np.float32),
        el_deg=bundle.el_deg.astype(np.float32),
        metadata=np.array(meta_json),
    )
    return png_path, npz_path


def load_scene(npz_path: str | Path) -> SceneBundle:
    """Load a `.demview.npz` scene bundle."""
    p = Path(npz_path)
    with np.load(p, allow_pickle=False) as d:
        meta_raw = d["metadata"].item()
        meta = json.loads(meta_raw) if isinstance(meta_raw, str) else json.loads(meta_raw.decode("utf-8"))
        return SceneBundle(
            rgb=d["rgb"],
            hit=d["hit"],
            lat=d["lat"],
            lon=d["lon"],
            elev=d["elev"],
            distance=d["distance"],
            az_deg=d["az_deg"],
            el_deg=d["el_deg"],
            metadata=meta,
        )
