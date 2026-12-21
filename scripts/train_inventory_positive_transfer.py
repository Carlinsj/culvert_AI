"""Evaluate inventory pretraining on sealed candidates using geographic holdouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from culvert_ai.aerial_classifier import read_patch, terrain_features
from culvert_ai.imagery import digest
from culvert_ai.v11.common import atomic_json
from culvert_ai.v11.inventory_transfer import train_inventory, encode
from scripts.extract_inventory_positive_patches import terrain
from scripts.prepare_inventory_positive_corpus import OUT, DATA, EXP
from scripts.train_aerial_classifier_v10 import CORRIDORS, TRUTH, build_dataset
from scripts.validate_inventory_heldout_roads import match_one_to_one

BUDGETS = (50,100,200,250,"all")
AUDIT = EXP/"route209_ml_bottleneck"
PRIORITY = EXP/"route209_top250_ranking/selected_features.parquet"
R209_ROADS = ROOT/"data/route209/roads.parquet"
TRUTH209 = EXP/"route209_accuracy_improvement/diagnostic_inventory.parquet"
FROZEN209 = EXP/"route209_accuracy_improvement/original_v7.parquet"


def inputs():
    directory = OUT/"candidate_generation"
    seal = json.loads((directory/"candidate_seal.json").read_text())
    path = directory/"ranked_v7_sites.parquet"
    if not seal["sealed_before_inventory_load"] or digest(path)!=seal["ranked_queue_sha256"]:
        raise ValueError("Candidate seal invalid")
    sealed = gpd.read_parquet(path).to_crs(32618)
    verified = build_dataset().set_index("candidate_id")
    # Only exact existing label provenance is reused. Nearby inventory is a lead.
    aligned = verified.reindex(sealed.candidate_id)
    exact = np.array([a is not None and a.distance(b)<.05
                      for a,b in zip(aligned.geometry,sealed.geometry)])
    same_segment = aligned.segment_id.reset_index(drop=True).eq(sealed.segment_id.reset_index(drop=True)).to_numpy()
    eligible = exact & same_segment & aligned.label_eligible.fillna(False).to_numpy(bool)
    sealed["label"] = np.where(eligible,aligned.label.to_numpy(),np.nan)
    sealed["label_provenance"] = np.where(eligible,aligned.label_provenance.to_numpy(),"unverified")
    if not sealed.route.isin(["NY28","NY214"]).all() or not sealed.physical_site_id.is_unique:
        raise ValueError("Unexpected development candidates")
    if sealed.label.nunique()!=2:
        raise ValueError("No matching, verified candidate labels")
    priority = gpd.read_parquet(PRIORITY).to_crs(32618)
    return sealed,priority


def candidate_patches(sites, audit_file, roads):
    manifest = pd.read_csv(audit_file).set_index("candidate_id")
    items = sites.loc[sites.candidate_id.isin(manifest.index[manifest.imagery_pair])].copy()
    items["road_id"] = items.segment_id.astype(str)
    road_data = roads.copy()
    road_data["id"] = road_data.segment_id.astype(str)
    windows = terrain(items,road_data,gpd.read_file(ROOT/"data/raw/streams.gpkg").to_crs(32618))
    ids, pictures = [], []
    for site in items.itertuples():
        if site.candidate_id not in windows:
            continue
        row = manifest.loc[site.candidate_id]
        pair = [read_patch(row[f"patch_{side}m"],site.geometry,side,row[f"sha256_{side}m"])[0][:3]
                for side in (30,100)]
        ids.append(site.candidate_id)
        pictures.append(np.rint(np.asarray(pair)*255).astype(np.uint8))
    return ids,np.asarray(pictures),np.asarray([windows[k] for k in ids])


def training_matrix(sites):
    return terrain_features(sites).drop(columns="existing_rf_score").set_axis(sites.candidate_id)


def fit_head(x,y):
    return make_pipeline(SimpleImputer(strategy="median",keep_empty_features=True),StandardScaler(),
                         LogisticRegression(C=.05,class_weight="balanced",max_iter=500,random_state=209)).fit(x,y)


def fusion_head(features,labels,representation):
    z = representation.reindex(features.index)
    available = z.notna().all(axis=1)
    # Modality dropout provides a learned terrain-only path for uncovered sites.
    zero = pd.DataFrame(0.,index=z.index,columns=z.columns)
    present = features.join(z.fillna(0)).assign(has_image=available.astype(int))
    absent = features.join(zero).assign(has_image=0)
    return fit_head(pd.concat([present,absent.loc[available]],ignore_index=True),
                    np.r_[labels,labels[available.to_numpy()]])


def predict_fusion(head,features,rep):
    z = rep.reindex(features.index)
    return head.predict_proba(features.join(z.fillna(0)).assign(has_image=z.notna().all(axis=1).astype(int)))[:,1]


def order(sites,column):
    return sites.sort_values([column,"candidate_id"],ascending=[False,True],kind="stable")


def retrieval(sites,truth,route,name):
    xy = np.c_[truth.geometry.x,truth.geometry.y]
    for k in BUDGETS:
        rows = sites if k=="all" else sites.head(k)
        matches = match_one_to_one(rows,xy,20)
        yield dict(route=route,variant=name,budget=k,recommendations=len(rows),inventory=len(truth),
                   matches=len(matches),recall=len(matches)/len(truth))


def lead_audit(dev,inventory):
    result = []
    for route_name, rows in dev.groupby("route"):
        subset = inventory.loc[inventory.route.eq(route_name)&inventory.coordinate_valid]
        tree = cKDTree(np.c_[subset.geometry.x,subset.geometry.y])
        for row in rows.itertuples():
            near = tree.query_ball_point(row.geometry.coords[0],20)
            for idx in near:
                item = subset.iloc[idx]
                result.append(dict(candidate_id=row.candidate_id,route=route_name,inventory_asset=item.asset_id,
                    distance_m=row.geometry.distance(item.geometry),identity_unresolved=bool(item.identity_unresolved),
                    workbook_row=int(item.row_number),already_verified_candidate_label=bool(pd.notna(row.label)),
                    admissible_as_new_label=False))
    pd.DataFrame(result).to_csv(OUT/"inventory_match_leads.csv",index=False)


def run(epochs):
    corpus_manifest = DATA/"corpus.json"
    summary = json.loads(corpus_manifest.read_text())
    if any(digest(DATA/k)!=expected for k,expected in summary["files"].items()):
        raise ValueError("Patch corpus checksum mismatch")
    corpus_sha = digest(corpus_manifest)
    dev,priority = inputs()
    dev_roads = gpd.read_parquet(CORRIDORS).to_crs(32618)
    route209_roads = gpd.read_parquet(R209_ROADS).to_crs(32618)
    holdout_geom = route209_roads.geometry.union_all()
    inv = gpd.read_parquet(DATA/"inventory_positive_corpus.parquet").to_crs(32618)
    inv = inv.loc[inv.representation_eligible & inv.geometry.distance(holdout_geom).gt(1000)]
    inv_images, inv_terrain = [np.load(DATA/f"{n}.npy",allow_pickle=False) for n in ("images","terrain")]
    lead_audit(dev,gpd.read_parquet(OUT/"inventory_sites.parquet"))
    feature_dev = training_matrix(dev)
    feature_209 = training_matrix(priority)
    dev_patches = candidate_patches(dev,AUDIT/"development_imagery_audit.csv",dev_roads)
    q_patches = candidate_patches(priority,AUDIT/"route209_imagery_audit.csv",route209_roads)
    dev_truth = gpd.read_parquet(TRUTH).to_crs(32618)
    metric,quality,folds = [],[],{}
    dev_predictions = []
    x = feature_dev
    for route in sorted(dev.route.unique()):
        held = dev.route.eq(route)
        held_geometry = dev_roads.loc[dev_roads.route.eq(route)].geometry.union_all()
        train = dev.loc[~held & dev.label.notna() & dev.geometry.distance(held_geometry).gt(1000)
                        & dev.geometry.distance(holdout_geom).gt(1000)]
        evaluation = dev.loc[held].copy()
        fit_assets = inv.loc[inv.route.ne(route)&inv.geometry.distance(held_geometry).gt(1000)]
        if train.label.nunique()!=2:
            raise ValueError("No verified positives and negatives after geographical exclusion")
        indexes = fit_assets.tensor_row.to_numpy(int)
        encoder,loss = train_inventory(inv_images[indexes],inv_terrain[indexes],fit_assets.asset_id.tolist(),
                                       OUT/f"checkpoints/{route}.pt",corpus_sha,epochs)
        rep = pd.DataFrame(encode(encoder,*dev_patches[1:]),index=dev_patches[0]).add_prefix("embedding_")
        phys = fit_head(x.loc[train.candidate_id],train.label.to_numpy())
        fusion = fusion_head(x.loc[train.candidate_id],train.label.to_numpy(),rep)
        evaluation["physical"] = phys.predict_proba(x.loc[evaluation.candidate_id])[:,1]
        evaluation["inventory_transfer"] = predict_fusion(fusion,x.loc[evaluation.candidate_id],rep)
        truth = dev_truth.loc[dev_truth.route.eq(route)]
        for name,col in (("V7","existing_rf_score"),("physical","physical"),("inventory_transfer","inventory_transfer")):
            metric.extend(retrieval(order(evaluation,col),truth,route,name))
            checked=evaluation.loc[evaluation.label.notna()]
            y=checked.label.astype(int)
            quality.append(dict(route=route,variant=name,evaluated=len(checked),positive=int(y.sum()),
                                ap=average_precision_score(y,checked[col]),auc=roc_auc_score(y,checked[col])))
        dev_predictions.append(evaluation[["candidate_id","route","label","existing_rf_score","physical","inventory_transfer","geometry"]])
        folds[route] = dict(training_candidates=len(train),training_positives=int(train.label.eq(1).sum()),
                            positive_assets=len(fit_assets),loss=loss,buffer_m=1000,held_candidates=len(evaluation),
                            fit_asset_ids=fit_assets.asset_id.tolist(), fit_candidate_ids=train.candidate_id.tolist())
    # Lock the promotion assessment from previously exposed development folds.
    # Route 209 truth remains unopened until after all inference has been saved.
    audited = pd.DataFrame(quality)
    assert len(audited)==6
    p=audited.pivot(index="route",columns="variant",values="ap")
    # Retain fallbacks if adding imagery reduces either held-road AP.
    supported = bool((p.inventory_transfer>=p.physical).all() and (p.inventory_transfer>p.physical).any()
                     and (p.inventory_transfer>=p.V7).all())
    atomic_json(OUT/"development_decision.json",dict(eligible_for_local_promotion=supported,
                gate="transfer AP must be at least as high as V7 and terrain on each held road and improve on terrain on at least one",
                independence="previously exposed NY28 and NY214 development corridors",
                route209_used_for_selection=False,folds=folds))
    audited.to_csv(OUT/"development_metrics.csv",index=False)
    pd.concat(dev_predictions,ignore_index=True).to_parquet(OUT/"road_holdout_predictions.parquet",index=False)

    train = dev.loc[dev.label.notna() & dev.geometry.distance(holdout_geom).gt(1000)]
    ix=inv.tensor_row.to_numpy(int)
    encoder,loss=train_inventory(inv_images[ix],inv_terrain[ix],inv.asset_id.tolist(),
                                 OUT/"checkpoints/non_route209.pt",corpus_sha,epochs)
    rep = pd.DataFrame(encode(encoder,*dev_patches[1:]),index=dev_patches[0]).add_prefix("embedding_")
    qrep = pd.DataFrame(encode(encoder,*q_patches[1:]),index=q_patches[0]).add_prefix("embedding_")
    fusion=fusion_head(x.loc[train.candidate_id],train.label.to_numpy(),rep)
    physical=fit_head(x.loc[train.candidate_id],train.label.to_numpy())
    priority["inventory_transfer"]=predict_fusion(fusion,feature_209,qrep)
    priority["physical"]=physical.predict_proba(feature_209)[:,1]
    priority["imagery_and_terrain_available"]=priority.candidate_id.isin(qrep.index)
    priority.to_parquet(OUT/"route209_experimental_predictions.parquet",index=False)
    import joblib
    joblib.dump({"estimator":fusion,"encoder_path":"checkpoints/non_route209.pt",
                 "terrain_columns":feature_209.columns.tolist(),"embedding_columns":qrep.columns.tolist(),
                 "schema":"inventory_transfer_v1","staging_eligible":supported,"final_fit_loss":loss},
                OUT/"experimental_ranker.joblib")
    actual = gpd.read_parquet(TRUTH209).to_crs(32618)
    original = gpd.read_parquet(FROZEN209).to_crs(32618).sort_values("original_rank")
    for name,frame in (("V7",original),("Priority",priority),("physical",order(priority,"physical")),
                       ("inventory_transfer",order(priority,"inventory_transfer"))):
        metric.extend(retrieval(frame,actual,"US209_retrospective",name))
    table=pd.DataFrame(metric)
    table.to_csv(OUT/"recall_at_budget.csv",index=False)
    print(audited.round(4).to_string(index=False),flush=True)
    print(table.loc[table.route.eq("US209_retrospective")].to_string(index=False),flush=True)
    print(f"Development promotion gate: {supported}. Route 209 imagery+terrain inference: {len(qrep)}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=8)
    args=parser.parse_args()
    if args.epochs<2:
        parser.error("Use at least two pretraining epochs")
    run(args.epochs)
