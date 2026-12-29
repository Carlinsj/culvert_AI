"""Run frozen v7 with an empty-table schema compatibility adapter.

The historical runner omits baseline RF scoring and cannot handle zero mapped
drainage events under pandas 3. Apply the frozen RF and explicitly type the
empty-event metadata. No generator source, threshold, geometry or admission
changes. Isolated function namespaces avoid mutating other staging requests.
"""

from types import FunctionType, SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd


def terrain_crossing_hypotheses(measured, roads):
    """Run identical frozen rules with a valid empty GeoDataFrame schema."""
    from staging.v7_physical_sites import terrain_crossing_hypotheses as frozen

    def frame(*args, **kwargs):
        # Only the empty constructor has columns= and no data. Nonempty outputs
        # are passed through exactly. No candidate thresholds or selection change.
        if not args and "columns" in kwargs:
            kwargs["columns"] = list(dict.fromkeys(kwargs["columns"]))
        return gpd.GeoDataFrame(*args, **kwargs)

    namespace = dict(frozen.__globals__)
    namespace["gpd"] = SimpleNamespace(GeoDataFrame=frame)
    compatible = FunctionType(
        frozen.__code__, namespace, frozen.__name__, frozen.__defaults__, frozen.__closure__
    )
    return compatible(measured, roads)


def physical_measurements_with_empty(points, roads, streams, hydro):
    from staging.hydrology_sites import physical_measurements

    if points.empty:
        return points.copy()
    return physical_measurements(points, roads, streams, hydro)


def frozen_scores_with_empty(frame):
    from scripts.evaluate_v7_physical_crossings import frozen_scores

    return np.empty(0, dtype=float) if frame.empty else frozen_scores(frame)


def scored_baseline(segments, output):
    result = sealed_with_empty_schema(segments, output)
    result["existing_rf_score"] = frozen_scores_with_empty(result)
    return result


def generate(segments, output):
    from scripts.validate_independent_v7_routes import generate as frozen_generate

    namespace = dict(frozen_generate.__globals__)
    namespace["sealed_candidates"] = scored_baseline
    namespace["frozen_scores"] = frozen_scores_with_empty
    namespace["terrain_crossing_hypotheses"] = terrain_crossing_hypotheses
    namespace["physical_measurements"] = physical_measurements_with_empty
    compatible_generate = FunctionType(
        frozen_generate.__code__,
        namespace,
        frozen_generate.__name__,
        frozen_generate.__defaults__,
        frozen_generate.__closure__,
    )
    return compatible_generate(segments, output)


def sealed_with_empty_schema(segments, report):
    """Same frozen baseline operations; explicitly typed empty event metadata.

    Kept separate because pandas 3 maps an empty string Series to float64 and
    rejects the subsequent string assignment. Nonempty paths call the original.
    """
    from scripts import train_surveyed_route_models as original

    streams = gpd.read_file(original.ROOT / "data/raw/streams.gpkg").to_crs(32618)
    networks = {
        k: gpd.read_parquet(original.HYDRO / f"drainage_{k}.parquet").to_crs(32618)
        for k in original.THRESHOLDS
    }
    events, rejected = original.detect_events(segments, streams, networks)
    if len(events):
        return original.sealed_candidates(segments, report)
    route_map = segments.set_index("segment_id").route.to_dict()
    events["segment_id"] = events.road_id.astype(str)
    events["route"] = events.segment_id.map(route_map)
    events.to_parquet(report / "physical_crossing_events.parquet", index=False)
    rejected.to_csv(report / "rejected_crossing_contacts.csv", index=False)
    probes = original.search_candidates(segments, interval_m=10.0)
    probes["road_part_index"] = probes.route_part_index
    probes["road_chainage_m"] = probes.route_sample_distance_m
    probes["segment_id"] = probes.road_id.astype(str)
    probes["route"] = probes.segment_id.map(route_map)
    probes.to_parquet(report / "internal_terrain_measurement_probes.parquet", index=False)
    roads = gpd.read_file(original.ROOT / "data/raw/roads.gpkg").to_crs(32618)
    roads["route_id"] = roads.id.astype(str)
    roads = gpd.GeoDataFrame(
        pd.concat([roads, segments], ignore_index=True, sort=False), geometry="geometry", crs=32618
    )
    points = gpd.GeoDataFrame(
        pd.concat([events, probes], ignore_index=True, sort=False), geometry="geometry", crs=32618
    )
    measured = original.physical_measurements(points, roads, streams, original.HYDRO)
    measured["segment_id"] = measured.road_id.astype(str)
    measured["route"] = measured.segment_id.map(route_map)
    terrain = original.group_extrema(original.multiscale_extrema(measured)).set_index(
        "candidate_id"
    )
    if terrain.empty:
        result = measured.iloc[:0].copy()
        for column in ["physical_site_id", "support_sources", "candidate_source"]:
            result[column] = pd.Series(dtype=object)
        result["member_count"] = pd.Series(dtype=int)
        result.to_parquet(report / "sealed_physical_crossing_features.parquet", index=False)
        return result.reset_index(drop=True)
    # With zero events, the frozen event/terrain duplicate suppression loop has
    # no possible exclusions. Use exactly the frozen terrain representatives.
    result = measured.loc[measured.candidate_id.isin(terrain.index)].copy()
    for column in ["physical_site_id", "member_count"]:
        result[column] = result.candidate_id.map(terrain[column])
    result["support_sources"] = result.candidate_id.map(terrain.physical_evidence_sources).astype(
        object
    )
    result["candidate_source"] = "multiscale_terrain_extremum"
    result.to_parquet(report / "sealed_physical_crossing_features.parquet", index=False)
    return result.reset_index(drop=True)
