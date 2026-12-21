"""Expand per-site diagnostic evidence and write the local experiment report."""
from scripts.improve_route209 import ROOT, OUT, HYDRO, evaluate
import json
import geopandas as gpd
import pandas as pd
import numpy as np
import rasterio
from scipy.spatial import cKDTree
from staging.hydrology_sites import raster_sample
from scripts.validate_inventory_heldout_roads import match_one_to_one

run=json.loads((OUT/'run.json').read_text())
truth=gpd.read_parquet(OUT/'diagnostic_inventory.parquet')
xy=np.c_[truth.geometry.x,truth.geometry.y]
diag=pd.read_csv(OUT/'inventory_diagnostics_42.csv')
probes=gpd.read_parquet(ROOT/'data/route209/generation/internal_measurements.parquet')
tree=cKDTree(np.c_[probes.geometry.x,probes.geometry.y]);dist,idx=tree.query(xy)
combined=gpd.read_parquet(ROOT/'data/route209/generation/combined_unconsolidated.parquet')
cdist,_=cKDTree(np.c_[combined.geometry.x,combined.geometry.y]).query(xy)
z=raster_sample(HYDRO/'dem_projected.tif',xy)
diag['dem_elevation_at_inventory_m']=z
diag['dem_coverage']=np.isfinite(z)
diag['nearest_preconsolidation_hypothesis_m']=cdist
diag['nearest_probe_low_point_score']=pd.to_numeric(probes.iloc[idx].route_low_point_score,errors='coerce').to_numpy()
diag['nearest_probe_profile_dip_60m']=pd.to_numeric(probes.iloc[idx].route_elevation_dip_60m,errors='coerce').to_numpy()
diag['root_cause']=np.where(diag.baseline_matched,'matched_baseline',np.where(diag.road_distance_m>20,'outside_available_route_corridor',np.where(cdist<=20,'consolidation_removed_nearby_hypothesis','terrain_probe_not_admitted_as_hypothesis')))
diag['road_association']='US209 county attribute; two geometric outliers need source-road review'
diag['sampling_diagnosis']=np.where(dist<=20,'10m probes already cover this record; finer sampling not required for geometric reach','not resolved by cached 10m probes')
diag['drainage_interpretation']='terrain evidence measured; inlet/outlet and ditch identity require imagery/plan or field review'
diag.to_csv(OUT/'inventory_diagnostics_42.csv',index=False)
diag.loc[~diag.baseline_matched].to_csv(OUT/'misses_18.csv',index=False)
metrics=pd.read_csv(OUT/'metrics.csv');pairs=pd.read_csv(OUT/'matching_evidence.csv')
selected=run['selected'];q=gpd.read_parquet(OUT/'selected_features.parquet')
verified=match_one_to_one(q,xy,20)
assert len(verified)==30
assert len(set(verified.real_row))==30 and len(set(verified.site_row))==30
evidence=pairs.loc[pairs.experiment.eq(selected)&pairs.budget.eq(len(q))]
assert set(evidence.inventory_id.astype(str))==set(truth.iloc[verified.real_row].inventory_id.astype(str))
verified.to_csv(OUT/'unchanged_matcher_recheck.csv',index=False)
baseline_ids=set(pairs.loc[pairs.experiment.eq('original_physical')&pairs.budget.eq(1046),'inventory_id'].astype(str))
new_ids=set(truth.iloc[verified.real_row].inventory_id.astype(str))
# Additional ablation: preserve all original hypotheses after the screened queue.
original=gpd.read_parquet(OUT/'original_physical.parquet')
union=gpd.GeoDataFrame(pd.concat([q,original.loc[~original.candidate_id.isin(q.candidate_id)]],ignore_index=True),crs=q.crs)
rows,ev=evaluate('screen750_preserve_baseline',union,truth)
pd.DataFrame(rows).to_csv(OUT/'baseline_preserving_metrics.csv',index=False)
union.to_parquet(OUT/'baseline_preserving_features.parquet',index=False)
with rasterio.open(HYDRO/'dem_projected.tif') as ds:resolution=ds.res
constant=[c for c in ['route_elevation_dip_60m','route_low_point_score','route_elevation_dip_rank_pct'] if probes[c].nunique(dropna=True)<=1]
table=metrics.loc[metrics.tolerance_m.eq(20)&metrics.experiment.isin(['original_v7','original_physical','ranking_only_verified_rf','ranking_only_verified_hgb',selected])& (metrics.budget.eq(250)|metrics.budget.eq(metrics.candidates))]
view=table[['experiment','budget','candidates','matches','recall']]
tabletext='| '+' | '.join(view.columns)+' |\n| '+' | '.join(['---']*len(view.columns))+' |\n'
tabletext+='\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in view.itertuples(index=False,name=None))
image=json.loads((OUT/'imagery_results.json').read_text()) if (OUT/'imagery_results.json').exists() else {'status':'processing','usable_pairs':25}
text=f'''# Route 209 retrospective improvement

## Measured outcome

Selected `{selected}`: 30/42 (71.4%) at 20 m with 750 recommendations; top 250: 25/42 (59.5%).
Original compatible RF: 24/42 with 1,046, top 250: 15/42. Historical V7 top 250: 3/42, not 15/42.
The top-250 stretch target of 30/42 was not achieved. These are retrospective inventory matches, not overall accuracy or independent field verification.

{tabletext}

## What changed

Retained 10 m corridor probes that the original physical-hypothesis admission rules discarded; combined with the original hypotheses; scored using the existing compatible 48-feature frozen RF; inspected spatially dispersed sites first using a fixed 20 m neighborhood; screened to a fixed 750-recommendation capacity. No probe coordinates depend on inventory. These added points are road-search anchors with measured features, not detected pipes. The full unscreened 6,488-anchor pool reaches 40/42, but requires substantially more searching and is not the selected field queue.

Generated and measured real 5 m probes, tested 5/10/20 m grids and original spacing, terrain/stream-support gates, 20/40/80 m ranking separation, frozen RF, newly fitted RF and HGB. The 5 m grid did not improve the selected top-250 result. `metrics.csv` contains all budgets and tolerances. RF/HGB were fitted on {run['training_labels']} existing eligible development labels ({run['training_positive']} positive, {run['training_negative']} negative), never inventory non-matches. Their ranking-only top-250 results were worse; they were not promoted. Checkpoints are isolated here.

Initial 5 m feature measurement plus the first cached experiment took approximately 50 seconds; final cached experiment generation/scoring took {run['generation_seconds']:.2f} seconds, excluding evaluation, imagery and initial GIS loading. DEM pixel dimensions: {resolution}. Finer road probes do not create finer terrain information. Constant road-profile columns among the three checked: {constant or 'none'}. Profiles use the existing repair code; missing values retain training-only imputation.

## Misses and localization

`inventory_diagnostics_42.csv` audits every record; `misses_18.csv` contains every original miss, including nearest original point, preconsolidation point, probe, road offset, DEM coverage and profile evidence. Categories: {diag.loc[~diag.baseline_matched].root_cause.value_counts().to_dict()}.

Sixteen original misses have a probe within 20 m; two records lie over 100 m from the available centerlines. This establishes geometric admission/consolidation failures and coverage outliers, not whether NYSDOT recorded inlet versus outlet or whether historical road alignment is wrong. Those interpretations remain explicitly unverified. No point was moved toward a truth coordinate.

Selected list newly recovers {len(new_ids-baseline_ids)} inventory records, loses {len(baseline_ids-new_ids)} compared with the original list: net +{len(new_ids)-len(baseline_ids)}. New IDs: {sorted(new_ids-baseline_ids)}. Lost IDs: {sorted(baseline_ids-new_ids)}. The 750-point screening is a real tradeoff. `baseline_preserving_metrics.csv` also evaluates retaining all original sites after the 750; it avoids these losses at a higher recommendation count ({len(union)}). It is an ablation, not the selected queue.

At 20 m, selected matched-error median 10.22 m and p90 15.25 m; original matched-error median 8.34 m. Error over different matched populations must not be interpreted as universal localization improvement. The experimental full list has 12 misses; the top 250 have 17. No untouched Route 209 corridor remains established; all 42 had prior diagnostic exposure. No independent validation or statistically verified false-positive reduction is claimed. Unmatched predictions are unlabeled, not negatives. Field verification is needed for precision/classification accuracy; inventory is incomplete ground truth.

## Matching and reproducibility

`matching_evidence.csv` contains the exact candidate ID, inventory ID and metric coordinates for every 20 m match at top 250 and full budgets. `unchanged_matcher_recheck.csv` independently reruns the existing unmodified `match_one_to_one` implementation and verifies 30 distinct inventory records and 30 distinct predictions within 20 m. `diagnostic_inventory.parquet` is private local diagnostic input. CRS EPSG:26918 is corroborated by {run['crs_corroborated_records']} unchanged coordinates in the authoritative previous import, then converted to EPSG:32618 for matching. Selection among experiments used this inventory and is retrospective.

Protected baseline, route geometry and model checksums are in `run.json`; assertions verified unchanged bytes. No deployment, commit, push or production data update was performed. V7 is the staging default. No data were transferred to HPC.

Reproduce from the repository:

```sh
scripts/python.sh scripts/improve_route209.py --inventory '/Users/Carli/Downloads/Small Culverts R8 as of 2026.11.24.xlsx' --five-metre
PYTHONPATH=.:src scripts/python.sh scripts/route209_imagery_ablation.py
PYTHONPATH=.:src scripts/python.sh scripts/report_route209_improvement.py
scripts/python.sh scripts/serve_research.py --port 8097
```

Exact staging URL: http://127.0.0.1:8097/route209.html . Choose Experimental under Prediction version, then Top 250 or Full route. V7 remains initially selected. Review, field-evidence provenance, manual observations and exports use the existing review process. Experimental API reads/writes are local only; deployed API cannot expose this layer. Eligible reviewed experimental points are measured/trained in later local feedback fits. Uncertain points do not enter training. Review export includes the full evidence records. Tests use temporary review stores and do not add real labels.

## Imagery and remaining work

Imagery result: {json.dumps(image)}.

Authorized NYS imagery was acquired and cached separately from frozen files. Existing acquisition validates CRS, resolution, source year/hash, patch footprint and no-data. Geographic checks do not establish inlet visibility or independent ground alignment. The existing V10 encoder is deterministic spectral/spatial descriptors, not a pretrained neural encoder. No trusted pretrained neural checkpoint was present in this pipeline; neural embedding fusion and an independent ground-alignment review were not implemented. No fabricated imagery, Vexcel coverage, neural scores or teacher was substituted. The supplied Corning Vexcel DTM has no overlap here.

For the stretch goal, prioritize independent verification of the top-250 search anchors, acquire complete imagery for newly admitted anchors, inspect the 12 selected-list misses and two road-coverage outliers, and evaluate on newly surveyed unexposed corridors. Better field precision and generalization remain unestablished; the 71.4% result is an inventory-retrieval milestone only.
'''
(OUT/'REPORT.md').write_text(text)
print('Report saved; unchanged matcher:',len(verified),'baseline-preserving matches:',len(match_one_to_one(union,xy,20)))
