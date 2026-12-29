"""Fixed ranking ablations on existing Route 209 candidates; no inventory in scoring."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

from scripts.precision_route209 import (
    INITIAL, PRIOR, OUT as PRECISION, TRUTH, build_dataset, compatible_features,
    prepare, measurements, spatial_order, match_one_to_one, sha,
)

OUT = ROOT / "reports/experiments/route209_top250_ranking"
BUDGETS = (50, 100, 200, 250, 500, "all")


def pct(frame, column, reverse=False):
    signal = measurements(frame, column)
    return ((-signal if reverse else signal).rank(pct=True)).fillna(.5)


def soft_order(frame, column, penalty=.12, radius=20):
    """Defer overlapping stops without blocking or merging any crossing.

    Distinct positively identified drainage paths are exempt. With missing
    identity, distance is only an inspection-effort proxy.
    """
    f = frame.sort_values("candidate_id").reset_index(drop=True)
    xy = np.c_[f.geometry.x, f.geometry.y]
    tree = cKDTree(xy)
    scores = f[column].to_numpy(float)
    remaining = scores.copy()
    ids = f.get("drainage_path_identity", pd.Series("", index=f.index)).fillna("").astype(str).to_numpy()
    order = []
    for _ in remaining:
        i = int(remaining.argmax())
        order.append(i)
        remaining[i] = -np.inf
        neighbors = np.array(tree.query_ball_point(xy[i], radius), dtype=int)
        distinct = (ids[i] != "") & (ids[neighbors] != "") & (ids[i] != ids[neighbors])
        neighbors = neighbors[~distinct]
        proximity = 1 - np.linalg.norm(xy[neighbors] - xy[i], axis=1) / radius
        remaining[neighbors] = np.minimum(remaining[neighbors], scores[neighbors] - penalty * proximity)
    return f.iloc[order].reset_index(drop=True)


EXPLANATIONS = {
    "tier_rgb": "Reordered within the existing top 250 using frozen RF percentile, measured drainage and terrain, and validated RGB evidence when available. Membership at 250 and all later stops are unchanged.",
    "tier_physical": "Reordered within the existing top 250 using frozen RF percentile and measured drainage and terrain.",
    "tier_consensus": "Reordered within the existing top 250 using agreement between the two saved inspection queues.",
}


def rankers(frame, saved_ids, prior_ids):
    f = frame.copy()
    f["saved_rank"] = f.candidate_id.map({c: i+1 for i,c in enumerate(saved_ids)})
    f["previous750_rank"] = f.candidate_id.map({c: i+1 for i,c in enumerate(prior_ids)})
    # Rank consensus avoids comparing models' numerical scales. No predictions
    # are treated as calibrated probabilities.
    f["queue_consensus"] = (.6 / (60+f.saved_rank.fillna(len(f)+1))
                            + .4 / (60+f.previous750_rank.fillna(len(prior_ids)+1)))
    rf = pct(f,"score_frozen_rf")
    # Hydrology and road geometry use measured proxies, not fabricated inlet/
    # outlet elevations. Missing features are neutral, not negative evidence.
    profile = (pct(f,"route_elevation_dip_60m") + pct(f,"valley_depth_9x9_m")
               + pct(f,"slope_degrees",True)) / 3
    channel = (pct(f,"flow_accumulation_cells") + pct(f,"upstream_area_m2")
               + pct(f,"crossing_angle_perpendicularity")
               + pct(f,"distance_to_nearest_mapped_crossing_m",True)) / 4
    f["profile_rank_signal"] = profile
    f["channel_rank_signal"] = channel
    f["physical_rank_score"] = .75*rf + .15*channel + .10*profile
    f["physical_rank_score"] -= .08 * measurements(f,"hydrology_edge_risk").fillna(0).clip(0,1)
    f["image_rank_score"] = f.physical_rank_score + .08*(pct(f,"image_rgb_score")-.5)
    f["rf_rank_score"] = rf
    f["saved_priority_score"] = pct(f,"saved_rank",True)
    f["consensus_soft_score"] = pct(f,"queue_consensus")
    order = lambda col: f.sort_values([col,"candidate_id"],ascending=[False,True]).reset_index(drop=True)
    result = {
        "saved_order": f.sort_values("saved_rank",kind="stable").reset_index(drop=True),
        "rf_raw": order("rf_rank_score"),
        "physical_raw": order("physical_rank_score"),
        "physical_soft": soft_order(f,"physical_rank_score"),
        "physical_hard20": spatial_order(f,"physical_rank_score",20),
        "saved_soft": soft_order(f,"saved_priority_score"),
        "consensus": order("queue_consensus"),
        "consensus_soft": soft_order(f,"consensus_soft_score"),
        "physical_rgb": soft_order(f,"image_rank_score"),
    }
    # A separate intervention reorders the existing priority tier while
    # keeping the daily 250-stop dispatch list and all later stops intact.
    for name,col in [("tier_physical","physical_rank_score"),("tier_consensus","queue_consensus"),
                     ("tier_rf","rf_rank_score"),("tier_rgb","image_rank_score")]:
        saved=result["saved_order"]
        head=saved.head(250)
        head=head.sort_values([col,"candidate_id"],ascending=[False,True])
        result[name]=gpd.GeoDataFrame(pd.concat([head,saved.iloc[250:]],ignore_index=True),crs=f.crs)
    for model in ("group_rf","group_hgb"):
        if "score_"+model in f:
            result[model] = order("score_"+model)
    return result


def evaluate(queue, truth, route, name):
    rows, pairs = [], []
    xy = np.c_[truth.geometry.x,truth.geometry.y]
    for budget in BUDGETS:
        current = (queue if budget=="all" else queue.head(budget)).reset_index(drop=True)
        negatives = current.get("label",pd.Series(np.nan,index=current.index)).eq(0)
        positives = current.get("label",pd.Series(np.nan,index=current.index)).eq(1)
        coords = np.c_[current.geometry.x,current.geometry.y]
        count = len(cKDTree(coords).query_pairs(20))
        for tol in (10,20,50):
            m = match_one_to_one(current,xy,tol)
            rows.append(dict(route=route,variant=name,budget=budget,tolerance_m=tol,recommendations=len(current),
                             matches=len(m),inventory=len(truth),recall=len(m)/len(truth),nearby_pairs_20m=count,
                             road_segments=current.segment_id.nunique(),linked_negatives=int(negatives.sum()),
                             unverified=len(current)-int((negatives|positives).sum())))
            if tol==20:
                pairs += [dict(route=route,variant=name,budget=budget,inventory_id=str(truth.iloc[r.real_row].inventory_id),
                               candidate_id=current.iloc[r.site_row].candidate_id,rank=r.site_row+1,
                               distance_m=r.distance_m) for r in m.itertuples()]
    return rows,pairs


def run():
    OUT.mkdir(exist_ok=True,parents=True)
    locked = [PRECISION/"predictions.geojson", PRECISION/"selected_features.parquet", PRECISION/"union_features.parquet",
              PRIOR/"predictions.geojson", PRIOR/"selected_features.parquet", PRIOR/"group_rf.parquet",PRIOR/"group_hgb.parquet",
              INITIAL/"experimental.geojson", INITIAL/"selected_features.parquet", INITIAL/"diagnostic_inventory.parquet",
              ROOT/"web/data/route209/baseline.geojson", ROOT/"models/flow_c_frozen_v1.joblib"]
    hashes = {str(p.relative_to(ROOT)):sha(p) for p in locked}
    combined = gpd.read_parquet(PRIOR/"selected_features.parquet")
    precision = gpd.read_parquet(PRECISION/"selected_features.parquet")
    union = gpd.read_parquet(PRECISION/"union_features.parquet")
    for field in ("supported_crossing","weak_isolated_anchor"):
        combined[field]=combined.candidate_id.map(union.set_index("candidate_id")[field])
    previous = gpd.read_parquet(INITIAL/"selected_features.parquet")
    for model in ("group_rf","group_hgb"):
        cached = gpd.read_parquet(PRIOR/(model+".parquet")).set_index("candidate_id")
        precision["score_"+model] = precision.candidate_id.map(cached["score_"+model])
    # Append only candidates already classified as physically supported by the
    # preceding experiment. No shifting or re-generation.
    added = union.loc[union.supported_crossing & ~union.candidate_id.isin(precision.candidate_id)].copy()
    extended = gpd.GeoDataFrame(pd.concat([precision,added],ignore_index=True),crs=precision.crs)
    variants = {"combined":combined,"precision_first":precision}
    variants.update(rankers(precision,precision.candidate_id,previous.candidate_id))
    variants["supported_union_soft"] = rankers(extended,precision.candidate_id,previous.candidate_id)["physical_soft"]
    variants["supported_union_consensus"] = rankers(extended,precision.candidate_id,previous.candidate_id)["consensus_soft"]
    (OUT/"sealed_orders.json").write_text(json.dumps({k:v.candidate_id.tolist() for k,v in variants.items()}))

    dev, fitted = compatible_features(build_dataset())
    with threadpool_limits(limits=2):
        dev["score_frozen_rf"] = fitted["model"].predict_proba(dev[fitted["feature_columns"]].fillna(fitted["medians"]))[:,1]
    images = pd.read_csv(ROOT/"reports/experiments/aerial_culvert_classifier_v10/candidate_rankings.csv").set_index("candidate_id")
    dev["image_rgb_score"] = dev.candidate_id.map(images.oof_fusion_both_rgb)
    surveyed = gpd.read_parquet(TRUTH)
    rows,pairs = [],[]
    for route, local in dev.groupby("route"):
        local = prepare(local)
        reference = spatial_order(local,"score_drainage",20)
        historical = local.sort_values(["existing_rf_score","candidate_id"],ascending=[False,True])
        actual = surveyed.loc[surveyed.route.eq(route)].copy().reset_index(drop=True)
        actual["inventory_id"] = actual.index.astype(str)
        for name,queue in rankers(local,reference.candidate_id,historical.candidate_id).items():
            a,b=evaluate(queue,actual,route,name); rows+=a; pairs+=b
    # Reuse the actual geographically held-route scores from prior CPU
    # experiments rather than refitting an all-route model for validation.
    cached_dev=pd.read_csv(PRIOR/"development_route_retrieval.csv")
    cached_dev.loc[cached_dev.variant.isin(["group_rf","group_hgb"])].to_csv(OUT/"cached_grouped_model_retrieval.csv",index=False)
    folds=pd.read_csv(PRIOR/"route_held_out_label_metrics.csv")
    folds.to_csv(OUT/"cached_grouped_model_folds.csv",index=False)

    truth = gpd.read_parquet(INITIAL/"diagnostic_inventory.parquet")
    for name,queue in variants.items():
        a,b=evaluate(queue.drop(columns=["label"],errors="ignore"),truth,"US209",name);rows+=a;pairs+=b
    metrics = pd.DataFrame(rows)
    matches = pd.DataFrame(pairs)
    metrics.to_csv(OUT/"ranking_metrics.csv",index=False)
    matches.to_csv(OUT/"matching_evidence.csv",index=False)
    us = metrics.loc[metrics.route.eq("US209")&metrics.tolerance_m.eq(20)]
    early = us.pivot(index="variant",columns="budget",values="matches")
    overlap = us.loc[us.budget.eq(250)].set_index("variant").nearby_pairs_20m
    baseline = early.loc["precision_first"]
    prior_truth = set(matches.loc[matches.route.eq("US209")&matches.variant.eq("precision_first")&matches.budget.eq("all"),"inventory_id"])
    eligible=[]
    checks=[]
    for name in variants:
        dev_name={"supported_union_soft":"physical_soft","supported_union_consensus":"consensus_soft"}.get(name,name)
        group=metrics.loc[metrics.route.ne("US209")&metrics.tolerance_m.eq(20)&metrics.budget.eq(50)]
        ref=group.loc[group.variant.eq("saved_order")].set_index("route")
        check=group.loc[group.variant.eq(dev_name)].set_index("route")
        gate=len(check)==len(ref) and (check.matches>=ref.matches).all() and (check.linked_negatives<=ref.linked_negatives).all()
        keep=set(matches.loc[matches.route.eq("US209")&matches.variant.eq(name)&matches.budget.eq("all"),"inventory_id"])
        no_loss=prior_truth<=keep
        better_early=all(early.loc[name,b]>=baseline[b] for b in [50,100,200,250,500])
        improvement=any(early.loc[name,b]>baseline[b] for b in [50,100,200,250,500,"all"])
        worse_overlap=overlap[name]>overlap["precision_first"]
        checks.append(dict(variant=name,development_gate=gate,prior_matches_retained=no_loss,
                           no_budget_regressions=better_early,improvement=improvement,more_top250_overlaps=worse_overlap))
        if gate and no_loss and better_early and improvement and not worse_overlap:
            eligible.append(name)
    pd.DataFrame(checks).to_csv(OUT/"promotion_checks.csv",index=False)
    chosen=max(eligible,key=lambda n:tuple(early.loc[n,k] for k in [250,200,100,50,"all"])) if eligible else "precision_first"
    # Export best experimental ordering for inspection even if not promoted.
    challenger=max((n for n in variants if n not in ["combined","precision_first","saved_order"]),
                   key=lambda n:(early.loc[n,250],sum(early.loc[n,b] for b in (50,100,200)),early.loc[n,200]))
    exported=chosen if eligible else challenger
    q=variants[exported].reset_index(drop=True)
    q.to_parquet(OUT/"selected_features.parquet",index=False)
    prec_rank={cid:i+1 for i,cid in enumerate(precision.candidate_id)}
    candidate_rows=[]
    for name,queue in variants.items():
        if name in ("combined","precision_first","saved_order"):continue
        for rank,r in enumerate(queue.itertuples(),1):
            old=prec_rank.get(r.candidate_id)
            candidate_rows.append(dict(variant=name,candidate_id=r.candidate_id,previous_rank=old,new_rank=rank,
                                       rank_change=None if old is None else old-rank,
                                       flow=getattr(r,"flow_accumulation_cells",None),upstream_area=getattr(r,"upstream_area_m2",None),
                                       slope=getattr(r,"slope_degrees",None),road_dip=getattr(r,"route_elevation_dip_60m",None),
                                       crossing_angle_signal=getattr(r,"crossing_angle_perpendicularity",None),
                                       image_score=getattr(r,"image_rgb_score",None),rf_score=r.score_frozen_rf,
                                       channel_rank_signal=getattr(r,"channel_rank_signal",None),
                                       profile_rank_signal=getattr(r,"profile_rank_signal",None),
                                       quality=r.quality,reason=EXPLANATIONS.get(name,name.replace("_"," "))))
    pd.DataFrame(candidate_rows).to_csv(OUT/"candidate_movements.csv",index=False)
    comparison = us.loc[us.variant.isin(["combined","precision_first",exported])]
    comparison.to_csv(OUT/"side_by_side.csv",index=False)
    segment_rows=[]
    for name,queue in variants.items():
        for budget in BUDGETS:
            current=queue if budget=="all" else queue.head(budget)
            for segment, subset in current.groupby("segment_id"):
                segment_rows.append(dict(variant=name,budget=budget,segment=segment,recommendations=len(subset),
                    share=len(subset)/len(current),supported=int(subset.supported_crossing.sum()),
                    weak=int(subset.weak_isolated_anchor.sum())))
    pd.DataFrame(segment_rows).to_csv(OUT/"segment_workload.csv",index=False)
    top250_ids=set(matches.loc[matches.route.eq("US209")&matches.variant.eq("precision_first")&matches.budget.eq(250),"inventory_id"])
    diagnostics=[]
    rank_maps={n:{cid:i+1 for i,cid in enumerate(variants[n].candidate_id)} for n in
               ("precision_first","physical_raw","physical_soft","physical_hard20",exported)}
    for target in truth.itertuples():
        if str(target.inventory_id) in top250_ids:continue
        candidates=union.loc[union.geometry.distance(target.geometry).le(20)]
        if candidates.empty:
            diagnostics.append(dict(inventory_id=target.inventory_id,reason="no saved union candidate within 20 m"))
        for r in candidates.itertuples():
            ranks={n:m.get(r.candidate_id) for n,m in rank_maps.items()}
            baseline_rank=ranks["precision_first"]
            diagnostics.append(dict(inventory_id=target.inventory_id,candidate_id=r.candidate_id,
                distance_m=r.geometry.distance(target.geometry),segment=r.segment_id,quality=r.quality,
                reason="outside saved queue" if baseline_rank is None else "ranked below 250" if baseline_rank>250 else "competing one-to-one assignment",
                supported_crossing=r.supported_crossing,rf_score=r.score_frozen_rf,
                flow=r.flow_accumulation_cells,road_profile_missing=pd.isna(r.route_elevation_dip_60m),
                road_dip=r.route_elevation_dip_60m,valley=r.valley_depth_9x9_m,
                slope=r.slope_degrees,road_offset_m=r.distance_to_nearest_road_m,
                mapped_crossing_distance_m=r.distance_to_nearest_mapped_crossing_m,
                perpendicularity=r.crossing_angle_perpendicularity,edge_risk=r.hydrology_edge_risk,
                image_score=r.image_rgb_score,**ranks))
    pd.DataFrame(diagnostics).to_csv(OUT/"top250_diagnostics.csv",index=False)
    previous_json=json.loads((PRECISION/"predictions.geojson").read_text())
    props={r["properties"]["candidate_id"]:r["properties"] for r in previous_json["features"]}
    geo=q.to_crs(4326)
    geodata=[]
    from scripts.build_route209 import public_id
    for i,r in enumerate(geo.itertuples(),1):
        score_key={"rf_raw":"rf_rank_score","group_rf":"score_group_rf","group_hgb":"score_group_hgb",
                   "consensus":"queue_consensus","consensus_soft":"consensus_soft_score",
                   "supported_union_consensus":"consensus_soft_score","physical_rgb":"image_rank_score",
                   "tier_consensus":"queue_consensus","tier_rgb":"image_rank_score","tier_rf":"rf_rank_score",
                   "saved_soft":"saved_priority_score"}.get(exported,"physical_rank_score")
        p=dict(props.get(r.candidate_id,{}))
        prior_rank=prec_rank.get(r.candidate_id)
        rgb = getattr(r,"image_rgb_score",np.nan)
        explanation=("Existing priority and membership retained." if exported.startswith("tier_") and i>250
                     else EXPLANATIONS.get(exported,exported.replace("_"," ")+"."))
        if exported=="tier_rgb" and i<=250:
            explanation += " Validated RGB score available." if pd.notna(rgb) else " No usable RGB score; image contribution is neutral."
        p.update(site_id=public_id(r.candidate_id),candidate_id=r.candidate_id,rank_top250=i,
                 score_top250=float(getattr(r,score_key,r.score_frozen_rf)),
                 source=r.provenance,quality=r.quality,previous_rank=prior_rank,
                 ranking_explanation=explanation,imagery_usable=bool(pd.notna(rgb)),
                 terrain={**p.get("terrain",{}), "channel_rank_signal":float(r.channel_rank_signal),
                          "profile_rank_signal":float(r.profile_rank_signal),
                          "validated_rgb_ranking_score":float(rgb) if pd.notna(rgb) else None})
        geodata.append(dict(type="Feature",geometry={"type":"Point","coordinates":[r.geometry.x,r.geometry.y]},properties=p))
    pd.DataFrame([dict(**g["properties"],longitude=g["geometry"]["coordinates"][0],
                       latitude=g["geometry"]["coordinates"][1]) for g in geodata]).drop(columns=["terrain"],errors="ignore").to_csv(OUT/"predictions.csv",index=False)
    new_row=us.loc[us.variant.eq(exported)].set_index("budget")
    metadata={**previous_json["metadata"],"experiment":"priority-"+exported,"candidate_count":len(q),
              "promotion_eligible":bool(eligible),"top200":int(new_row.loc[200,"matches"]),
              "top250":int(new_row.loc[250,"matches"]),"full_matches":int(new_row.loc["all","matches"])}
    (OUT/"predictions.geojson").write_text(json.dumps(dict(type="FeatureCollection",metadata=metadata,features=geodata),allow_nan=False))
    assert all(sha(ROOT/path)==digest for path,digest in hashes.items())
    summary=dict(selected=chosen,exported=exported,promoted=bool(eligible),new_supported_candidates=len(added),
                 protected_hashes=hashes,independent_validation=False)
    (OUT/"run.json").write_text(json.dumps(summary,indent=2))
    print(early.to_string(),"\n",summary)


if __name__=="__main__":
    run()
