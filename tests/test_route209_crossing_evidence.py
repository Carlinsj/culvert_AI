import pandas as pd
from shapely.geometry import LineString, Point

from scripts.route209_crossing_evidence import connected_reach, inspection_orders


def test_bilateral_continuity_requires_connected_reach_on_opposite_sides():
    link = LineString([(0, 5), (0, -5)])
    point = Point(0, 0)
    assert connected_reach(link, {}, {}, point, (1, 0))[-1] is False
    result = connected_reach(link, {(0, 5): (0, 15)}, {(0, -5): (0, -15)}, point, (1, 0))
    assert result == ((0, 15), (0, -15), 15, -15, True)
    same_side = LineString([(0, 5), (0, 15)])
    assert connected_reach(same_side, {}, {}, point, (1, 0))[-1] is False


def test_topology_grouping_preserves_order_and_verified_positive():
    # Same drain on different road segments and missing identities never group.
    rows = pd.DataFrame([
        ("a", "road-a|drain", "unverified", "plausible_requires_inspection"),
        ("b", "road-a|drain", "unverified", "plausible_requires_inspection"),
        ("c", "road-b|drain", "unverified", "plausible_requires_inspection"),
        ("d", None, "unverified", "weak_or_unresolved"),
        ("e", None, "unverified", "weak_or_unresolved"),
        ("f", "road-a|drain", "verified_culvert", "verified_culvert"),
        ("g", None, "confirmed_non_culvert", "confirmed_non_culvert"),
    ], columns=["candidate_id", "topology_identity", "verification", "tier"])
    visits, supported = inspection_orders(rows)
    assert visits.candidate_id.tolist() == ["a", "c", "d", "e", "f"]
    assert supported.candidate_id.tolist() == ["a", "c", "f"]
    assert len(rows) == 7
