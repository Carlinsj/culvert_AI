# V10.1 experimental retraining

V7 remains default. V10.1 was trained on 117 verified development labels and does not improve consistently on V10: 24/31 versus 26/31 at 125 sites, 78 versus 77 verified negative recommendations. NY28 declines to 9/16 at that pooled budget. Do not promote it.

The model is implemented separately in `src/culvert_ai/aerial_retraining.py`; trained artifacts and the full reproducible report are under `reports/experiments/aerial_culvert_retraining_v10_1/`. Existing V10 artifacts and its inference module remain preserved. The shared operational runner dispatches by checkpoint version.

Start local staging with `.venv/bin/python scripts/serve_feature_staging.py --port 8098`. In Aerial ranking, select **V10.1 — Retrained Aerial + Terrain**, then analyze the chosen road/region. V7 is the default and can be compared at the same inspection budget. Switching between experimental models requires a new analysis. Development scores are route-held-out diagnostics; new-road scores use the separate all-label fit. Neither is independent-road accuracy evidence.

For inference, use the existing `scripts/predict_aerial_classifier_v10.py` CLI with `--checkpoint reports/experiments/aerial_culvert_retraining_v10_1/checkpoint.joblib`. Supply exact road lines and a fresh output directory. Cached patches, optional bounded downloads, whole-queue V7 fallback, terrain coverage checks and empty outputs follow the existing operational safeguards. No inventory is needed. New-road exports for Evergreen, Oliverea and Hinkley are available in the report directory.

Training refuses to overwrite a checkpoint. To reproduce in a new directory:

```sh
.venv/bin/python scripts/train_aerial_retraining_v10_1.py --output reports/experiments/v10_1_reproduction
```

This copies the sealed plan/protection manifest, verifies existing inputs, executes the five fixed configurations and saves fold and final models separately. Do not treat repeated runs on these two exposed roads as independent validation. Fourth-band semantics remain unverified and V10.1 deliberately uses RGB only; no infrared-derived features or semantic inlet/outlet detections are claimed.
