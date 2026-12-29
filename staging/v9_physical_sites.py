"""Label-free v7-anchored consolidation for the v9 comparison experiment."""

from __future__ import annotations

import json

import geopandas as gpd
import numpy as np
import pandas as pd

from staging.hydrology_sites import identifier, metric
from staging.v7_physical_sites import (
    DEFAULT_D8_AREA_M2,
    EXACT_CROSSING_DUPLICATE_M,
    TERRAIN_GROUP_DISTANCE_M,
    conservative_consolidation,
)


VERSION = "physical-crossings-v9-development"


def _is_terrain(row: pd.Series) -> bool:
    return "terrain" in str(row.get("candidate_source", "")).casefold()


def _is_d8(row: pd.Series) -> bool:
    return str(row.get("candidate_source", "")) == "multiscale_conditioned_d8_crossing"


def _compatible(candidate: pd.Series, anchor: pd.Series) -> bool:
    """Return whether two label-free records describe the same physical crossing."""

    if (
        str(candidate.get("road_id")) != str(anchor.get("road_id"))
        or int(candidate.get("road_part_index", -1)) != int(anchor.get("road_part_index", -1))
    ):
        return False
    distance = float(candidate.geometry.distance(anchor.geometry))
    candidate_chainage = pd.to_numeric(candidate.get("road_chainage_m"), errors="coerce")
    anchor_chainage = pd.to_numeric(anchor.get("road_chainage_m"), errors="coerce")
    chainage = (
        abs(float(candidate_chainage) - float(anchor_chainage))
        if np.isfinite(candidate_chainage) and np.isfinite(anchor_chainage)
        else distance
    )
    if _is_terrain(candidate) or _is_terrain(anchor):
        return distance <= TERRAIN_GROUP_DISTANCE_M and chainage <= TERRAIN_GROUP_DISTANCE_M
    if distance <= EXACT_CROSSING_DUPLICATE_M and chainage <= EXACT_CROSSING_DUPLICATE_M:
        return True
    if _is_d8(candidate) != _is_d8(anchor):
        d8 = candidate if _is_d8(candidate) else anchor
        area = pd.to_numeric(d8.get("upstream_area_at_link_m2"), errors="coerce")
        return (
            np.isfinite(area)
            and float(area) >= 10 * DEFAULT_D8_AREA_M2
            and distance <= TERRAIN_GROUP_DISTANCE_M
            and chainage <= TERRAIN_GROUP_DISTANCE_M
        )
    candidate_identity = str(candidate.get("drainage_path_identity", ""))
    anchor_identity = str(anchor.get("drainage_path_identity", ""))
    return bool(candidate_identity and candidate_identity == anchor_identity and distance <= 2.0)


def combine_v7_v8(
    v7_sites: gpd.GeoDataFrame,
    v7_raw_candidate_ids: set[str],
    v8_raw: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Attach compatible v8 evidence to immutable v7 anchors and retain new sites.

    The method receives no inventory or label data.  Existing v7 coordinates and
    identities remain the anchor population; a v8 record either corroborates one
    anchor under physical geometry rules or enters a separately consolidated v8
    residual population.
    """

    anchors = metric(v7_sites).copy().reset_index(drop=True)
    incoming = metric(v8_raw).copy()
    incoming = incoming.loc[
        ~incoming.candidate_id.astype(str).isin({str(value) for value in v7_raw_candidate_ids})
    ].copy()
    incoming = incoming.sort_values("candidate_id", kind="stable").reset_index(drop=True)

    attached: dict[int, list[int]] = {index: [] for index in range(len(anchors))}
    residual: list[int] = []
    for candidate_index, candidate in incoming.iterrows():
        compatible = [
            anchor_index
            for anchor_index, anchor in anchors.iterrows()
            if _compatible(candidate, anchor)
        ]
        if not compatible:
            residual.append(candidate_index)
            continue
        chosen = min(
            compatible,
            key=lambda index: (
                float(candidate.geometry.distance(anchors.iloc[index].geometry)),
                str(anchors.iloc[index].physical_site_id),
            ),
        )
        attached[chosen].append(candidate_index)

    records = []
    for anchor_index, anchor in anchors.iterrows():
        row = anchor.copy()
        members = incoming.iloc[attached[anchor_index]] if attached[anchor_index] else incoming.iloc[:0]
        added_ids = sorted(members.candidate_id.astype(str))
        added_evidence = sorted(set(members.physical_evidence.dropna().astype(str)))
        row["generator_sources"] = "v7,v8" if added_ids else "v7"
        row["v7_physical_site_id"] = str(anchor.physical_site_id)
        row["v8_attached_candidate_ids"] = json.dumps(added_ids)
        row["v8_attached_physical_evidence"] = json.dumps(added_evidence)
        row["v8_attached_count"] = len(added_ids)
        row["v9_selection_policy"] = VERSION
        records.append(row)

    residual_frame = incoming.iloc[residual].copy()
    if len(residual_frame):
        residual_sites = conservative_consolidation(residual_frame)
        for _, site in residual_sites.iterrows():
            row = site.copy()
            row["physical_site_id"] = "v9site_" + identifier(
                *json.loads(row.member_candidate_ids)
            )
            row["generator_sources"] = "v8"
            row["v7_physical_site_id"] = ""
            row["v8_attached_candidate_ids"] = row.member_candidate_ids
            row["v8_attached_physical_evidence"] = row.member_physical_evidence
            row["v8_attached_count"] = int(row.member_count)
            row["v9_selection_policy"] = VERSION
            records.append(row)

    result = gpd.GeoDataFrame(records, geometry="geometry", crs=anchors.crs)
    if not result.physical_site_id.is_unique:
        raise ValueError("v9 physical-site identifiers must be unique")
    return result.reset_index(drop=True)


def rank_v7_preserving(
    combined: gpd.GeoDataFrame,
    ranked_v7: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Keep the frozen v7 queue intact, then append genuinely v8-only sites."""

    ranks = ranked_v7.set_index("physical_site_id").global_rank.to_dict()
    result = combined.copy()
    result["v7_anchor_rank"] = result.v7_physical_site_id.map(ranks)
    result["_v8_only"] = result.v7_anchor_rank.isna()
    result["_score"] = pd.to_numeric(result.existing_rf_score, errors="coerce").fillna(-np.inf)
    result = result.sort_values(
        ["_v8_only", "v7_anchor_rank", "_score", "candidate_id"],
        ascending=[True, True, False, True],
        kind="stable",
    ).reset_index(drop=True)
    result["global_rank"] = np.arange(1, len(result) + 1)
    result["ranking_model"] = "unchanged frozen RF with v7-prefix preservation"
    result["score_interpretation"] = "ranking signal, not probability"
    return result.drop(columns=["_v8_only", "_score"])
