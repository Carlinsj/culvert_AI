"""Evidence tables and readable report for saved Route 209 reranking results."""
from scripts.optimize_route209_ranking import *
from culvert_ai.route209_learning import latest_reviews

def table(df):
    return '| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in df.itertuples(index=False,name=None))

def run():
    manifest=json.loads((OUT/'run.json').read_text());name=manifest['selected']
    union=gpd.read_parquet(OUT/'union_features.parquet');selected=gpd.read_parquet(OUT/'selected_features.parquet')
    prior=gpd.read_parquet(PRIOR/'selected_features.parquet');original=gpd.read_parquet(PRIOR/'ranking_only_frozen_rf.parquet')
    ranked=gpd.read_parquet(OUT/(name+'.parquet'))
    metrics=pd.read_csv(OUT/'metrics.csv');chosen=pd.read_csv(OUT/'selected_metrics.csv')
    cohorts=pd.read_csv(OUT/'inventory_cohorts_and_rank_errors.csv')
    truth=gpd.read_parquet(PRIOR/'diagnostic_inventory.parquet');xy=np.c_[truth.geometry.x,truth.geometry.y]
    # Trace the actual original candidates lost by the earlier screen.
    scan=gpd.read_parquet(PRIOR/'scan_10m_frozen_rf.parquet');scanrank={c:i+1 for i,c in enumerate(scan.candidate_id)}
    original_index=original.set_index('candidate_id');previous_ids=set(prior.candidate_id)
    lost=cohorts.loc[cohorts.cohort.eq('original_only')].copy()
    lost['prior_unscreened_rank']=lost.original_candidate_id.map(scanrank)
    lost['was_in_unscreened_pool']=lost.original_candidate_id.isin(scanrank)
    lost['was_in_previous_750']=lost.original_candidate_id.isin(previous_ids)
    for column in ['threshold_support_count','bilateral_drainage','crossing_angle_perpendicularity','hydrology_edge_risk']:
        lost[column]=lost.original_candidate_id.map(original_index[column])
    lost['reason']=np.where(lost.was_in_unscreened_pool & ~lost.was_in_previous_750,'capacity_screen_after_rank_not_geometry_loss','one_to_one_competition_or_alternative_representative')
    lost.to_csv(OUT/'six_lost_original_matches.csv',index=False)
    # Audit every top-250 miss; nearest truth distances are diagnostic only.
    rank_lookup={c:i+1 for i,c in enumerate(ranked.candidate_id)}
    errors=[]
    for i,t in truth.iterrows():
        cohort=cohorts.loc[cohorts.inventory_id.astype(str).eq(str(t.inventory_id))].iloc[0]
        if cohort.selected_top250:continue
        near=union.loc[union.geometry.distance(t.geometry)<=20].copy()
        near['diagnostic_rank']=near.candidate_id.map(rank_lookup)
        if len(near):
            best=near.sort_values(['diagnostic_rank','candidate_id']).iloc[0]
            reason='below_inspection_budget' if best.diagnostic_rank>250 else 'one_to_one_matching_competition'
            row={c:best.get(c) for c in ['candidate_id','diagnostic_rank','score_frozen_rf','route_elevation_dip_60m','flow_accumulation_cells','distance_to_nearest_mapped_crossing_m','hydrology_edge_risk','provenance']}
        else:reason='no_union_candidate_within_20m';row={}
        errors.append(dict(inventory_id=t.inventory_id,reason=reason,**row))
    pd.DataFrame(errors).to_csv(OUT/'top250_error_analysis.csv',index=False)
    proximity=[]
    for label,frame in [('original',original),('previous',prior),('union',union),('selected',selected)]:
        for budget in [250,len(frame)]:
            q=frame.head(budget)
            proximity.append(dict(pool=label,budget=budget,recommendations=len(q),nearby_pairs_within20m=len(cKDTree(np.c_[q.geometry.x,q.geometry.y]).query_pairs(20)),interpretation='potential inspection overlap only; not proof of duplicate culverts'))
    pd.DataFrame(proximity).to_csv(OUT/'spatial_redundancy_audit.csv',index=False)
    # Only actual local field-evidence reviews count toward Route 209 FP accounting.
    events=[json.loads(p.read_text()) for p in (ROOT/'data/route209/review-store/reviews').glob('*.json')]
    reviews={r['site_id']:r for r in latest_reviews(events)}
    counts=[]
    for label,frame in [('previous',prior),('selected',selected)]:
        for budget in [250,len(frame)]:
            q=frame.head(budget);positive=negative=0
            for r in q.itertuples():
                observation=reviews.get(public_id(r.candidate_id))
                if not observation or observation['evidence_basis']!='field':continue
                positive+=observation['status']=='confirmed_culvert';negative+=observation['status']=='no_culvert'
            counts.append(dict(pool=label,budget=budget,recommendations=len(q),field_verified_positive=positive,field_verified_negative=negative,unverified=len(q)-positive-negative,precision=positive/(positive+negative) if positive+negative else None,classification_accuracy=None))
    pd.DataFrame(counts).to_csv(OUT/'route209_false_positive_accounting.csv',index=False)
    outcome=pd.read_csv(OUT/'development_verified_outcomes.csv')
    general=pd.read_csv(OUT/'development_route_retrieval.csv')
    devcomp=general.loc[general.variant.isin(['frozen_rf_spread20',name])&general.budget.eq(50)&general.tolerance_m.eq(20),['route','variant','matches','inventory']]
    comparison=metrics.loc[metrics.variant.isin(['original_compatible','previous_experimental','frozen_rf_spread20','drainage_spread20_preserve_crossings'])&metrics.budget.isin([250,500,750,1705])&metrics.tolerance_m.eq(20),['variant','budget','recommendations','matches','recall']]
    prior_comparison=metrics.loc[metrics.variant.isin(['original_compatible','previous_experimental'])].copy()
    combined_comparison=pd.concat([prior_comparison,chosen],ignore_index=True)
    combined_comparison.to_csv(OUT/'recall_vs_budget.csv',index=False)
    budget_table=chosen.loc[chosen.tolerance_m.eq(20),['budget','recommendations','matches','recall']]
    best209=metrics.loc[metrics.budget.eq(250)&metrics.tolerance_m.eq(20)].sort_values(['matches','variant'],ascending=[False,True]).head(6)
    field_table=outcome.loc[outcome.variant.isin(['frozen_rf_spread20',name])&outcome.budget.eq(50)]
    image_count=int(pd.read_csv(OUT/'image_coverage_join.csv').image_rgb_score.notna().sum())
    matches=match_one_to_one(selected,np.c_[truth.geometry.x,truth.geometry.y],20)
    # Export a GIS-readable full combined queue in addition to the practical layer.
    full=ranked.to_crs(4326)
    features=[dict(type='Feature',geometry=dict(type='Point',coordinates=[r.geometry.x,r.geometry.y]),properties=dict(candidate_id=r.candidate_id,rank=i+1,provenance=r.provenance)) for i,r in enumerate(full.itertuples())]
    (OUT/'full_union.geojson').write_text(json.dumps(dict(type='FeatureCollection',features=features)))
    report=f'''# Route 209 candidate union and ranking optimization

## Outcome

Selected `{name}`: **{len(matches)}/42 ({len(matches)/42:.1%}) within 20 m with {len(selected)} recommendations**; **26/42 (61.9%) in the first 250**, up from 25/42. The top-250 30/42 target was not achieved. This is retrospective inventory recall, not classification accuracy or independent validation. No coordinates, inventory labels, matching tolerances or source models were altered.

{table(budget_table)}

The full candidate union has 1,705 IDs and recovers 37/42 (88.1%). Original: 24/42 at 1,046, top250 15/42. Previous experiment: 30/42 at 750, top250 25/42. The practical new list retains 71.4% by 500 recommendations and reaches {len(matches)}/42 after adding physically supported reserve crossings. `metrics.csv` evaluates every variant at 50/100/150/200/250/300/500/750/full and 10/20/50 m. Budgets larger than a pool's size show the actual recommendation count; no extra sites are implied.

`recall_vs_budget.csv` compares old and new lists at every requested budget/tolerance. Improvement is not universal: at budget 200 the previous experiment retrieves 24/42 while the new list retrieves 22/42; at 250 it improves from 25/42 to 26/42. Keep the previous selectable layer for those operational tradeoffs. The new full list retains all 30 previous matched inventory records and restores one original-only record (152598); the other five earlier original-only records remain outside the selected practical list.

{table(comparison)}

## Exact union and lost-site investigation

Same-ID union removed 91 shared IDs after checking their coordinate differences were <=0.000001 m. Original rank/score, previous rank, feature values, road ID and provenance are retained. No proximity-only deletion was performed. Same-road same-nonempty-drainage-identity grouping requires <=2 m; no extra groups merged in this pool (1,705 groups). `candidate_union_duplicates.csv`, `union_features.parquet` and `full_union.geojson` preserve evidence and coordinates.

Exact original/previous cohorts: {cohorts.groupby('cohort').size().to_dict()}. Their 36 distinct matched IDs do not limit the union to 36: maximum-cardinality reassignment recovers 37 by resolving competing candidate-to-inventory assignments. This uses the unchanged matcher, not duplicate counting. Full-pool matching evidence is in `matching_evidence.csv`; selected-layer evidence is in `selected_matching_evidence.csv`.

`six_lost_original_matches.csv` traces all six exact original candidate IDs through the saved unscreened ranking, previous 750 membership and physical measurements. All six remain in the union; missing previous coverage arose from the fixed 750 ranking screen, not from new road gaps, shifted coordinates or a new deduplication step. The practical budget can still omit some; the report does not claim every original culvert was restored.

## Fixed physical reranker and preservation rule

Drainage blend: 80% within-pool frozen-RF percentile plus 20% average of flow-accumulation percentile, upstream-area percentile and inverse nearest-mapped-crossing-distance percentile. Missing inputs contribute neutral/default values as specified in the implementation; they do not create imaginary measurements. Scores are uncalibrated ranking signals. Upstream/downstream profiles, low points, alignment, edge risk and multiscale support were assessed in the physical ablations using existing measured columns. No new generator or expensive raster processing was run.

A fixed 20 m geographic diversity pass defers neighboring recommendations rather than deleting them or declaring them the same culvert. Following the top 500, preserve candidates with at least two D8 threshold supports OR bilateral drainage, perpendicularity >=0.5 and no measured hydrology edge risk. This adds 129 independently supported reserve locations (629 recommendations total). The reserve is not an inventory-ID allowlist and does not move any point. The first 500 are unchanged by this rule. NY214/NY28 candidate sets are shorter than 500, so the reserve-capacity portion has not received a meaningful long-corridor transfer test.

RF-only, terrain, drainage, consensus, edge-risk, generator-support and provenance-interleaving rules plus 10/20/40 m diversity (selected physical variants also 60/80 m) were compared. Two small learned rankers used the existing 117 eligible labels: 25 nonambiguous positives and 92 complete-survey non-culvert labels. No unmatched Route209 location was labeled negative. Each learned evaluation model trains on the other route only, removes training sites within 1 km of test-route labeled sites, and fits imputation inside that training fold. Final all-development fits provide only the Route209 candidate scores; they do not supply held-out diagnostics. `route_held_out_label_metrics.csv` records AP/AUC and exact group sizes. Neither learned approach passed the transfer selection gate.

The selection gate requires at least 30 inventory matches at 750 and no reduction in top-50 inventory retrieval or increase in top-50 known negative recommendations on either development route relative to compatible frozen RF + 20m diversity. Ties prefer better top250, then 750, then fewer physical score components. Final screen/variant choice used Route209 outcomes and is explicitly retrospective. No untouched validation claim is made. Best Route209-only observed alternatives:

{table(best209[['variant','matches','recall']])}

These alternatives do not automatically qualify for staging; the 27/42 variant regressed on development-route retrieval. The selected 26/42 is the strongest surviving tested result. This is not proof that a better unseen ranking is impossible.

## Geographic transfer and verified outcome accounting

{table(devcomp)}

{table(field_table)}

The same frozen feature contract and prior models have historical exposure to NY214/NY28. Even the newly grouped fits and cached V10 out-of-fold image scores are development diagnostics, not genuinely unexposed validation. No new untouched survey corridor was available. Transfer checks are limited by small, previously examined samples.

At top50, NY214 known negative recommendations remain 28 and NY28 decrease from 32 to 31. At top25, NY214 increases from 9 to 10 known negatives; do not claim no FP regression at every budget. The exposure and non-random labeled sample prevent an overall precision-improvement claim. Route209 has {len(events)} local review events available to this run; `route209_false_positive_accounting.csv` reports verified positives, verified negatives and unverified separately. An inventory non-match is never classified as a false positive. Classification accuracy is unavailable without a suitable labeled evaluation population. Remote review stores were not queried.

## Ranking errors and redundancy

`top250_error_analysis.csv` audits all 16 top250 inventory misses with the best available candidate rank, measured profile, flow, mapped-crossing distance and edge risk. It separates no-candidate-within20m, below-budget and one-to-one competition. Those diagnostic distances are never ranking features. `inventory_cohorts_and_rank_errors.csv` includes all 42 records and new/old match identities. `spatial_redundancy_audit.csv` reports nearby pairs separately from proven duplicates. Terrain artifacts, ditches without a culvert, inlet/outlet identity and RF miscalibration cannot be established from inventory proximity; they remain field-review questions. Weak support and spatial oversampling can be inspected in the saved features but are not evidence of a false positive by themselves.

## Actual imagery ablation

{image_count} of the 1,705 union candidates join to validated 30m/100m NYS context pairs and cached descriptors by candidate ID. RGB-only V10 fusion was scored using the existing checkpoint; the unidentified fourth band was excluded. Image-supported candidates were reranked only among slots already held by image-supported candidates, so missing imagery neither receives a fabricated embedding nor creates a ranking bonus. The same test uses cached geographically grouped V10 RGB out-of-fold scores on NY214/NY28. Image-slot variants did not pass the transfer gate and are not used in the selected physical list. This run reused imagery and descriptors; it did not acquire more imagery, train a neural encoder, use V11 as a teacher or perform distillation. Complete image coverage and independent geographic alignment verification remain outstanding.

## Staging and reproduction

Open **http://127.0.0.1:8097/route209.html**. Prediction version offers V7 (initial default), Previous experiment (750), and Combined reranking ({len(selected)}). Top250, all supported budgets and Full route are available. Physical score explanations, original/previous rank metadata, Evidence Review, manual observed points, review provenance, CSV/GeoJSON prediction export and review-evidence JSON export reuse the current workflow. Experimental/optimized API actions are blocked in deployed mode. Uncertain and imagery-only rejection labels do not train; eligible experimental reviews can enter later local feedback fits.

From the existing repository:

```sh
scripts/python.sh scripts/optimize_route209_ranking.py
PYTHONPATH=.:src scripts/python.sh scripts/report_route209_ranking.py
scripts/python.sh -m pytest tests/test_route209_ranking_optimization.py tests/test_route209_improvement.py tests/test_route209_static.py tests/test_route209.py -q
node --test scripts/test_route209.mjs
node scripts/verify_route209_ranking.mjs
scripts/python.sh scripts/serve_research.py --port 8097
```

`run.json` records protected input checksums, runner checksum, exact variant and capacity, retained candidate groups and runtime. Reproduction took {manifest['elapsed_seconds']:.1f} seconds on cached features. Previous experimental GeoJSON/features, original baseline and frozen model checksums were verified unchanged. No production deployment, commit, push, HPC transfer or source inventory edit was performed.
'''
    (OUT/'REPORT.md').write_text(report)
    for path,h in manifest['protected_hashes'].items():assert sha(ROOT/path)==h
    print('Report saved:',len(matches),'matches at',len(selected),'recommendations; unchanged protected sources.')

if __name__=='__main__':run()
