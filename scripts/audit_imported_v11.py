"""Audit imported V11 without fitting any model; preserve evaluation scope."""
from pathlib import Path
import sys,json
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import geopandas as gpd
import pandas as pd
from culvert_ai.v11.common import signature,sha,atomic_json
from culvert_ai.v11.inference import predict as predict11
from culvert_ai.aerial_classifier import predict as predict10
from culvert_ai.aerial_retraining import predict as predict101
from scripts import train_aerial_classifier_v10 as base
from scripts.predict_aerial_classifier_v10 import export_predictions
from scripts.smoke_aerial_classifier_v10 import smoke
O=R/'reports/experiments/v11_import_audit';O.mkdir(exist_ok=True)
D=Path(json.loads((R/'staging/v11_active.json').read_text())['directory'])
report=json.loads((D/'training_report.json').read_text());meta=json.loads((R/'data/v11/prepared/dataset.json').read_text())
assert signature(meta)==report['dataset_signature']
assert all(sha(R/'data/v11/prepared'/name)==h for name,h in meta['files'].items())
atomic_json(O/'DATASET_VERIFICATION.json',dict(signature_matches=True,files_verified=True,positives=meta['verified_positives'],negatives=meta['verified_negatives'],unlabeled=meta['unlabeled'],unlabeled_used_in_supervised_loss=False))
sites=base.build_dataset();manifest=pd.read_csv(base.CACHE/'patch_manifest.csv');scores={'v7':'existing_rf_score'}
for name,predict,path in [('v10_full_fit',predict10,base.OUTPUT/'checkpoint.joblib'),('v10_1_full_fit',predict101,R/'reports/experiments/aerial_culvert_retraining_v10_1/checkpoint.joblib'),('v11_full_fit',predict11,D/'weights.pt')]:
 result=predict(sites,manifest,path);export_predictions(result,O/name)
 sites[name]=sites.candidate_id.map(result.set_index('candidate_id').combined_score);scores[name]=name
base.BUDGETS=(25,40,50,60,75,86,90,100,110,119,125,142)
truth=gpd.read_parquet(base.TRUTH).to_crs(32618);segments=gpd.read_parquet(base.CORRIDORS)
metrics,matches=base.retrieval(sites,scores,truth,segments)
metrics['scope']='Full-fit retrospective comparison; not held-out or independent performance'
metrics.to_csv(O/'equal_budget_full_fit.csv',index=False);matches.to_csv(O/'matches_full_fit.csv',index=False)
folds=[]
for name,values in report['fold_metrics'].items():folds.append(dict(model=name,**{k:v for k,v in values.items() if k not in ['candidate_ids','scores']}))
pd.DataFrame(folds).to_csv(O/'cross_route_classification.csv',index=False)
missing=manifest.iloc[:0]
fallback=predict11(sites.head(3),missing,D/'weights.pt')
assert fallback.ranking_fallback.all() and fallback.combined_score.isna().all()
assert fallback.original_v7_rank.equals(fallback.experimental_rank)
export_predictions(fallback,O/'missing_imagery')
for name,file in [('evergreen','new_road_2_input.parquet'),('oliverea','new_road_3_input.parquet'),('hinkley','new_road_input.parquet')]:
 p=O/'new_roads'/name
 if not p.exists():smoke(R/'reports/experiments/aerial_v10_generalization_audit'/file,p,D/'weights.pt')
 csv=pd.read_csv(p/'predictions.csv');geo=json.loads((p/'predictions.geojson').read_text());assert len(csv)==len(geo['features'])
 print(name,len(csv),flush=True)
protected=json.loads((R/'reports/experiments/v11_ood_preparation/PROTECTED_BEFORE.json').read_text())
assert all(sha(Path(p))==h for p,h in protected.items())
atomic_json(O/'INTEGRITY.json',dict(protected_files=len(protected),all_unchanged=True,imported_weights_sha256=sha(D/'weights.pt'),fallback_passed=True))
print(metrics.loc[metrics.route.eq('ALL')&metrics.budget.eq(125)&metrics.tolerance_m.eq(20),['model','matched','verified_false_positives']].to_string(index=False))
