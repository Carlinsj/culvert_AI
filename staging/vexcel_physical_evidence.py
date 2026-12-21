"""Inventory-free road-oriented terrain measurements; experimental only."""

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates


OFFSETS = np.arange(-24.0, 25.0, 1.0)
FEATURES = ("cross_road", "alignment", "valley", "barrier", "breach_proxy", "ditch")


def measure_grid(z):
    """Rows follow road; columns are normal to road, both at 1 m spacing.

    Breach proxy is a local profile obstruction, not a routed-flow simulation.
    Missing grids receive neutral physical scores, never imputed strong evidence.
    """
    z = np.asarray(z, float)
    if z.shape != (49, 49):
        raise ValueError("Expected a 49 by 49 metric grid")
    result = {"valid_fraction": float(np.isfinite(z).mean())}
    if not np.isfinite(z).all():
        return {
            **result,
            "reliable": False,
            **{f: np.nan for f in FEATURES},
            "relief_m": np.nan,
            "barrier_height_m": np.nan,
        }
    relief = float(np.percentile(z, 95) - np.percentile(z, 5))
    scale = max(relief, 0.1)  # numerical stabilizer, not an admission threshold
    center = np.abs(OFFSETS) <= 10
    depths, minima = [], []
    for normal in (-16, -8, 8, 16):
        profile = z[:, int(normal + 24)]
        values = profile[center]
        minima.append(float(OFFSETS[center][np.argmin(values)]))
        depths.append(
            max(
                0.0,
                min(profile[OFFSETS <= -18].mean(), profile[OFFSETS >= 18].mean()) - values.min(),
            )
        )
    alignment = max(0.0, 1.0 - (abs(minima[0] - minima[2]) + abs(minima[1] - minima[3])) / 40.0)
    cross = min(depths) / (scale + min(depths)) * alignment
    valley_depth = max(
        0.0, min(z[OFFSETS <= -18, 24].mean(), z[OFFSETS >= 18, 24].mean()) - z[24, 24]
    )
    side_line = np.linspace(z[24, 16], z[24, 32], 17)
    obstruction = max(0.0, float(np.max(z[24, 16:33] - side_line)))
    barrier = obstruction / (scale + obstruction)
    # Persistent shoulder depressions along the road suggest a parallel ditch.
    ditch_depths = []
    for t in (-16, 0, 16):
        p = z[t + 24]
        ditch_depths.append(max(0.0, (p[24] + p[0]) / 2 - p[16], (p[24] + p[48]) / 2 - p[32]))
    ditch = min(ditch_depths) / (scale + min(ditch_depths))
    return {
        **result,
        "reliable": True,
        "cross_road": cross,
        "alignment": alignment,
        "valley": valley_depth / (scale + valley_depth),
        "barrier": barrier,
        "breach_proxy": barrier * cross,
        "ditch": ditch,
        "relief_m": relief,
        "barrier_height_m": obstruction,
    }


def sample_grid(dataset, point, road):
    if dataset.crs.to_epsg() != 32618:
        raise ValueError("Terrain must use EPSG:32618 metric coordinates")
    chain = road.project(point)
    a, b = road.interpolate(max(0.0, chain - 5)), road.interpolate(min(road.length, chain + 5))
    tangent = np.array([b.x - a.x, b.y - a.y])
    norm = np.linalg.norm(tangent)
    if norm == 0:
        return np.full((49, 49), np.nan)
    tangent /= norm
    normal = np.array([-tangent[1], tangent[0]])
    tt, nn = np.meshgrid(OFFSETS, OFFSETS, indexing="ij")
    xs = point.x + tt * tangent[0] + nn * normal[0]
    ys = point.y + tt * tangent[1] + nn * normal[1]
    cols, rows = (~dataset.transform) * (xs, ys)
    cols, rows = cols - 0.5, rows - 0.5
    c0, r0 = int(np.floor(cols.min())) - 1, int(np.floor(rows.min())) - 1
    c1, r1 = int(np.ceil(cols.max())) + 2, int(np.ceil(rows.max())) + 2
    data = (
        dataset.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), boundless=True, masked=True)
        .astype(float)
        .filled(np.nan)
    )
    return map_coordinates(data, [rows - r0, cols - c0], order=1, mode="constant", cval=np.nan)


def features(path, point, road):
    with rasterio.open(path) as dataset:
        return measure_grid(sample_grid(dataset, point, road))


def score(frame):
    """Fixed equal-weight physical score and 80:20 RF-percentile blend."""
    result = frame.copy()
    result["drainage_score"] = result.cross_road * (1 - result.ditch)
    result["barrier_score"] = result.breach_proxy
    result["valley_score"] = result.valley
    result["physical_score"] = result[["drainage_score", "barrier_score", "valley_score"]].mean(
        axis=1
    )
    result["rf_percentile"] = result.existing_rf_score.rank(method="average", pct=True)
    for name in ("drainage_score", "barrier_score", "valley_score", "physical_score"):
        result[name] = result[name].where(result.reliable, np.nan)
    physical_rank = result.physical_score.rank(method="average", pct=True).fillna(0.5)
    result["blend_score"] = 0.8 * result.rf_percentile + 0.2 * physical_rank
    return result
