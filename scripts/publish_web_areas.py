"""Rebuild the field map's saved results with the same service as live analysis.

Run with scripts/python.sh scripts/publish_web_areas.py on a machine with GIS data.
Only public prediction fields and simplified road geometry leave this process.
"""

import json
from pathlib import Path

from shapely.geometry import mapping, shape

from culvert_ai.product_service import analyze_nearby_payload

DATA = Path(__file__).resolve().parents[1] / "web" / "data"
LIMIT = 250
FIELDS = (
    "road_name",
    "global_rank",
    "route_local_rank",
    "candidate_id",
    "physical_site_id",
    "flow_c_score",
    "route_z_score",
    "distance_to_nearest_stream_m",
    "route_low_point_score",
    "local_road_stream_separation_m",
    "dem_culvert_terrain_score",
)


def publish(area, result):
    analysis = result["analysis"]
    model = result["model"]
    assert model["ready"] and analysis["radius_m"] == area["radius_m"]
    assert analysis["center"] == {k: area[k] for k in ("latitude", "longitude")}
    entries = []
    for site in sorted(result["sites"]["features"], key=lambda f: f["properties"]["global_rank"])[
        :LIMIT
    ]:
        props = site["properties"]
        row = {k: props.get(k) for k in FIELDS}
        row["longitude"], row["latitude"] = site["geometry"]["coordinates"]
        # The inference service restarts the site counter for every request.
        for key in ("physical_site_id", "candidate_id"):
            row[key] = f"{area['id']}_{model['bundle_hash_short']}_{row[key]}"
        entries.append(row)
    roads = [
        mapping(shape(f["geometry"]).simplify(0.00006))
        for f in analysis["roads"]["features"]
        if f.get("geometry")
    ]
    payload = {
        "id": area["id"],
        "model": model["display_name"],
        "version": model["bundle_hash_short"],
        "center": analysis["center"],
        "radius_m": analysis["radius_m"],
        "total": result["site_count"],
        "sites": entries,
        "roads": {"type": "GeometryCollection", "geometries": roads},
    }
    target = DATA / "areas" / (area["id"] + ".json")
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    print(area["name"], len(entries), "of", result["site_count"])


if __name__ == "__main__":
    for item in json.loads((DATA / "supported-areas.json").read_text())["areas"]:
        publish(item, analyze_nearby_payload(item))
