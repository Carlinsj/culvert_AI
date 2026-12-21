import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point

from scripts.diagnose_route209_ml import audit_images, model_scores


def test_context_pair_requires_exact_site_and_both_independently_validated(monkeypatch):
    sites = gpd.GeoDataFrame(
        {"candidate_id": ["a", "b", "c"], "physical_site_id": ["pa", "pb", None]},
        geometry=[Point(0, 0), Point(100, 100), Point(200, 200)], crs=32618,
    )
    state = []

    def fake_read(path, point, side, expected_hash):
        state.append((path, point.x, side))
        if path == "b100":
            raise ValueError("Patch center differs from candidate")
        return np.full((4, 96, 96), 0.5), {"height": side*4, "resolution_m": .25, "valid_fraction": 1}

    monkeypatch.setattr("scripts.diagnose_route209_ml.read_patch", fake_read)
    manifest = pd.DataFrame(dict(
        candidate_id=cid, physical_site_id=site, context_side_m=side, path=f"{cid}{side}",
        usable=True, source_urls="https://gisdata.ny.gov/example", acquisition_years="[2025]", sha256="0"*64,
    ) for cid, site, side in [
        ("a", "wrong", 30), ("a", "pa", 100), ("b", "pb", 30), ("b", "pb", 100),
        ("c", np.nan, 30), ("c", np.nan, 100),
    ])
    audit, descriptors, embeddings = audit_images(sites, [manifest])
    assert state == [("a100", 0, 100), ("b30", 100, 30), ("b100", 100, 100), ("c30", 200, 30), ("c100", 200, 100)]
    assert audit.imagery_pair.tolist() == [False, False, True]
    assert descriptors.index.tolist() == ["c"] and embeddings.shape[1] == 0
    assert audit.status_30m.iloc[0] == "different physical site identity"
    assert "center" in audit.status_100m.iloc[1]


def test_image_model_scoring_does_not_fit_preprocessing_on_other_test_sites():
    rng = np.random.default_rng(209)
    index = [f"candidate_{i}" for i in range(52)]
    terrain = pd.DataFrame(rng.normal(size=(52, 3)), index=index)
    images = pd.DataFrame(rng.normal(size=(52, 16)), index=index)
    labels = pd.Series(np.tile([0, 1], 25), index=index[:50])
    before = model_scores(terrain, labels, index[-2:], images)[0]
    images.loc[index[-1]] *= 1e8
    after = model_scores(terrain, labels, index[-2:], images)[0]
    assert before == after
