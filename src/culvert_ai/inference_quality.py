"""Operational input checks; no model fitting or candidate placement."""

from pathlib import Path
import numpy as np
import rasterio
from rasterio.features import geometry_mask, geometry_window
from shapely.geometry import mapping, box


class TerrainCoverageError(ValueError):
    pass


def terrain_coverage(roads, hydro):
    """Require valid terrain for the complete requested road and 100 m context.

    Reject partial coverage explicitly rather than silently calling the uncovered
    portion a negative/no-candidate road. Reads bounded windows per road part.
    """
    if roads.empty or roads.crs is None:
        raise TerrainCoverageError("Missing road geometry or CRS")
    if not roads.geom_type.isin(["LineString", "MultiLineString"]).all() or roads.is_empty.any():
        raise TerrainCoverageError("Nonempty road lines are required")
    results = []
    for filename in ["dem_projected.tif", "upstream_area_m2.tif", "flow_direction.tif"]:
        path = Path(hydro) / filename
        try:
            with rasterio.open(path) as src:
                if src.crs is None:
                    raise TerrainCoverageError(f"Missing terrain CRS: {filename}")
                shapes = roads.to_crs(src.crs)
                if not src.crs.is_projected or src.crs.linear_units != "metre":
                    raise TerrainCoverageError("Terrain must use projected metre coordinates")
                valid_count = total = 0
                for geom in shapes.geometry:
                    context = geom.buffer(100)
                    if not box(*src.bounds).covers(context):
                        raise TerrainCoverageError(
                            f"Partial terrain coverage in {filename}; complete road plus 100 m context required"
                        )
                    window = geometry_window(src, [mapping(context)])
                    data = src.read(1, window=window, masked=True)
                    inside = geometry_mask(
                        [mapping(context)],
                        out_shape=data.shape,
                        transform=src.window_transform(window),
                        invert=True,
                    )
                    valid = (~np.ma.getmaskarray(data)) & np.isfinite(data.data)
                    total += int(inside.sum())
                    valid_count += int((valid & inside).sum())
                if total == 0 or valid_count != total:
                    raise TerrainCoverageError(
                        f"Missing terrain cells in {filename}: {valid_count}/{total} valid context pixels; no candidate claim made"
                    )
                results.append(
                    dict(
                        source=filename,
                        valid_pixels=valid_count,
                        total_pixels=total,
                        valid_fraction=1.0,
                    )
                )
        except (OSError, rasterio.errors.RasterioError) as exc:
            raise TerrainCoverageError(f"Terrain data unavailable: {filename}: {exc}") from exc
    return {"status": "complete", "context_buffer_m": 100, "rasters": results}
