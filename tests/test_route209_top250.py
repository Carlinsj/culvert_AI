import geopandas as gpd
from shapely.geometry import Point

from scripts.rerank_route209 import rankers, soft_order


def candidates():
    return gpd.GeoDataFrame(
        {"candidate_id":["a","b","c","d"],"score_frozen_rf":[.9,.89,.88,.8],
         "drainage_path_identity":["alpha","alpha","beta","charlie"]},
        geometry=[Point(500000+i,4600000) for i in (0,1,2,100)],crs=32618)


def test_soft_diversity_delays_overlapping_path_but_preserves_distinct_crossing():
    result=soft_order(candidates(),"score_frozen_rf")
    assert result.candidate_id.tolist()[:2]==["a","c"]
    assert set(result.candidate_id)=={"a","b","c","d"}


def test_rgb_missing_is_neutral_and_priority_tier_never_swaps_later_stops():
    frame=gpd.GeoDataFrame(
        {"candidate_id":[str(i) for i in range(252)],"score_frozen_rf":list(range(252)),
         "image_rgb_score":[None]*252},
        geometry=[Point(500000+i*30,4600000) for i in range(252)],crs=32618)
    result=rankers(frame,frame.candidate_id,frame.candidate_id)
    assert result["tier_physical"].candidate_id.tolist()==result["tier_rgb"].candidate_id.tolist()
    assert set(result["tier_rgb"].head(250).candidate_id)==set(frame.head(250).candidate_id)
    assert result["tier_rgb"].tail(2).candidate_id.tolist()==["250","251"]
