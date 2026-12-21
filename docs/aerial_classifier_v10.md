# Experimental aerial classifier V10

The implementation is CPU-compatible, trained and local to staging. Frozen v7 and production remain unchanged. Start with `reports/experiments/aerial_culvert_classifier_v10/REPORT.md`; scores are uncalibrated and NY214/NY28 are previously exposed development routes.

## Reproduce training

From the repository root, with the existing project environment and imagery cache:

```sh
.venv/bin/python scripts/train_aerial_classifier_v10.py --output reports/experiments/v10_reproduction_new
```

Choose a new output path. Existing checkpoints are protected against overwrite. The command reads the registered experiment plan, verifies the frozen checkpoint and the 284 cached patches, trains eleven fixed variants with route-held-out scaling/PCA, and saves full-data and fold checkpoints, metrics, manifests and hashes. It does not download imagery or modify the frozen RF. Do not use full-fit predictions on the training roads as validation.

Post-fit supplemental diagnostics for the canonical run:

```sh
.venv/bin/python scripts/report_aerial_classifier_v10.py
```

## Predict from road geometry, without an inventory

Provide a GeoParquet/GeoJSON/GPKG with an explicit CRS, nonempty LineString/MultiLineString geometries, unique `segment_id`, and descriptive `route`. Geometry must be within the existing DEM coverage. The names are metadata, not model inputs. Exact route endpoints should be supplied for future blind validation; clipping an arbitrary search region does not establish complete survey coverage.

```sh
.venv/bin/python scripts/predict_aerial_classifier_v10.py --segments /absolute/path/road_sections.geojson --output reports/experiments/new_road_v10
```

This runs the unchanged v7 physical rules through a compatibility adapter, scores them with the frozen RF, reuses original imagery read-only, extracts required 30/100 m contexts to a separate runtime cache, and applies the full-data V10 checkpoint. It accepts no inventory parameter. Its CSV, GeoJSON and Parquet contain both rankings, evidence, image status and provenance; `inference_seal.json` hashes the input candidates, model and predictions. Keep this seal before loading a withheld inventory for subsequent evaluation.

If supported imagery is absent, `--allow-download` enables bounded acquisition through the existing public NYS downloader. It defaults off. This option was not used for training or the existing-cache smoke tests. New source products must satisfy the loader's band, scale and spatial contracts; otherwise predictions retain the full original v7 order. Generalization beyond the available DEM and road coverage is not automatically supported by the CLI.

Replay saved physical candidates with the existing imagery, without generating anything:

```sh
.venv/bin/python scripts/predict_aerial_classifier_v10.py --candidates reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet --patch-manifest data/imagery/nys_v7_20261103/full/patch_manifest.csv --output reports/experiments/v10_replay_new
```

## Local staging

```sh
.venv/bin/python scripts/serve_feature_staging.py --port 8097
```

Open `http://127.0.0.1:8097/`. Aerial ranking defaults to Frozen v7. The saved development demonstration uses held-route scores; the New region or road option runs generation and the saved full-data model. Optionally specify an exact local road name. Requests are serialized, limited to a 100–2,000 m radius and at most 12 road km, and may take several minutes for terrain processing. CSV/GeoJSON exports include all returned sites; the inspection budget controls the map/table view. If any context is missing or unusable, the whole queue keeps v7 ordering. Site popups show scores, evidence, acquisition year and both image contexts. Actual vs Predicted also offers V10 as an explicitly experimental comparison.

The demo does not require inventory access to return candidates. Retrospective labels remain in the research artifacts and Actual vs Predicted evaluation, not in the inference API or feature matrix. No export removes candidates by known ground truth.

## Tests

```sh
.venv/bin/python -m pytest -q tests/test_aerial_classifier_v10.py tests/test_comparison_service.py tests/test_imagery.py
node --test scripts/test_aerial_web.mjs scripts/test_feature_web.mjs
```

Imagery stays under ignored `data/imagery`. No county-scale rasters are loaded into model tensors; each context is read/resampled independently. The terrain generator's internal probes are measurements, not an added dense recommendation queue. Smoke-test road outputs never enter the 142-site learning experiment.

Inventory-read-guard smoke test (new output directory, no inventory argument):

```sh
.venv/bin/python scripts/smoke_aerial_classifier_v10.py --segments /absolute/path/road_sections.geojson --output reports/experiments/v10_guard_new
.venv/bin/python scripts/verify_aerial_classifier_v10.py
```

The guard rejects known inventory/label filenames and logs all table/vector reads during generation and inference. It is a diagnostic check, not a general filesystem security boundary.

## Operational reliability update (13 November 2026)

See `reports/experiments/v10_operational_reliability/REPORT.md`. Frozen V7 remains the default; no trained model was changed. The operational adapter accepts empty terrain-profile output. Road inference checks DEM/flow coverage (including nodata) before generation and distinguishes `data_failure` from `no_candidates` in `run_status.json`. Empty results export valid CSV/GeoJSON.

Validated cached patches are tried before original tiles, including alternate cache entries. Invalid patches can be repaired to new files from available source imagery. Missing imagery preserves the entire V7 ordering and leaves unavailable scores null. Public imagery acquisition remains opt-in and geographically bounded. Exports and staging popups include uncalibrated-confidence and data-quality warnings. Use fresh output directories; inspect run status, terrain coverage and acquisition failures before interpreting predictions. Passing execution tests is not independent-road accuracy validation.
