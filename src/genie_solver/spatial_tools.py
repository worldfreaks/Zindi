"""Geospatial, WGS84 geodesic, GTFS, raster, and LiDAR helpers."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from typing import Any

import laspy
import numpy as np
import pandas as pd
import pyproj
import rasterio
from PIL import Image

WGS84_GEOD = pyproj.Geod(ellps="WGS84")


def wgs84_distance_m(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> Any:
    """Compute exact WGS84 ellipsoidal distance(s) in metres using pyproj.Geod."""
    _, _, dist = WGS84_GEOD.inv(lon1, lat1, lon2, lat2)
    return dist


def gtfs_time_to_seconds(val: str) -> int:
    """Parse GTFS HH:MM:SS (including >= 24:00:00) into seconds since service-day start."""
    parts = val.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid GTFS time: {val!r}")
    h, m, s = int(parts[0]), int(parts[1]), int(parts[2])
    return h * 3600 + m * 60 + s


def seconds_to_gtfs_time(total_seconds: int) -> str:
    """Format integer seconds back to HH:MM:SS."""
    h, rem = divmod(int(total_seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def load_gtfs_table(path_or_zip: str | Path, table_name: str) -> pd.DataFrame:
    """Load a GTFS .txt table (from file path, dir, or .zip) keeping IDs as strings."""
    p = Path(path_or_zip)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as zf:
            with zf.open(table_name) as f:
                raw = f.read().decode("utf-8-sig", errors="replace").lstrip("\ufeff")
            return pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)
    target = p / table_name if p.is_dir() else p
    raw = target.read_text(encoding="utf-8-sig", errors="replace").lstrip("\ufeff")
    return pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)


def wgs84_raster_row_areas_m2(dataset: rasterio.DatasetReader) -> np.ndarray:
    """Return exact WGS84 geodesic area (m^2) per row for an EPSG:4326 geographic raster."""
    h = dataset.height
    t = dataset.transform
    if dataset.crs and not dataset.crs.is_geographic:
        # Projected CRS in metres: cell area is constant
        return np.full(h, abs(t.a * t.e - t.b * t.d), dtype=np.float64)

    xs = np.array([t.c, t.c + t.a], dtype=np.float64)
    areas = np.empty(h, dtype=np.float64)
    for r in range(h):
        y0 = t.f + r * t.e
        y1 = t.f + (r + 1) * t.e
        lons = [xs[0], xs[1], xs[1], xs[0]]
        lats = [y0, y0, y1, y1]
        area, _ = WGS84_GEOD.polygon_area_perimeter(lons, lats)
        areas[r] = abs(area)
    return areas


def inspect_raster_summary(path: Path) -> str:
    """Return concise GeoTIFF metadata (CRS, shape, resolution, nodata, bounds)."""
    with rasterio.open(path) as ds:
        return (
            f"GeoTIFF ({ds.width}x{ds.height}, bands={ds.count}, dtype={ds.dtypes[0]}, "
            f"crs={ds.crs}, res=({ds.res[0]:.6g}, {ds.res[1]:.6g}), "
            f"nodata={ds.nodata}, bounds={tuple(round(v, 5) for v in ds.bounds)})"
        )


def inspect_laz_summary(path: Path) -> str:
    """Return concise LAS/LAZ point cloud header summary without scanning all points."""
    with laspy.open(path) as reader:
        hdr = reader.header
        dims = list(hdr.point_format.dimension_names)
        return (
            f"LAZ ({hdr.point_count:,} points, format={hdr.point_format.id}, "
            f"mins={tuple(round(v, 3) for v in hdr.mins)}, "
            f"maxs={tuple(round(v, 3) for v in hdr.maxs)}, dims={dims})"
        )


def inspect_geojson_summary(path: Path) -> str:
    """Return concise GeoJSON summary (CRS, feature count, property previews)."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    feats = data.get("features", [])
    crs = data.get("crs")
    samples = [f.get("properties", {}) for f in feats[:5]]
    return f"GeoJSON ({len(feats)} features, crs={crs}): sample_props={samples}"


def inspect_image_summary(path: Path) -> str:
    """Return image dimensions and color mode."""
    with Image.open(path) as im:
        return f"Image ({im.format}, size={im.size[0]}x{im.size[1]}, mode={im.mode})"
