# Route 209 prediction and review milestone

The deployable application now has a **Route 209** tab at `/route209.html`.
The local research workspace links to the same page and the same review API.

## Delivered prediction scope

- 62.877 km of available current Route 209 centerlines in Ulster County, NY;
  four road geometries. Old Route 209 is excluded. This is not all US 209.
- 1,046 physical hypotheses from mapped drainage crossings, conditioned
  multiscale D8 crossings and supported road-profile/terrain extrema.
- Default ordering uses the existing compatible `hydrology-sites-v2` RF and
  its full 48-feature contract, including road-density normalization. Six sites
  lack three road-profile measurements and use the model's training medians.
- Historical V7 ordering remains a separate comparison. Its old RF feature
  representation is not substituted for the compatible default.
- The initial run has **0/1,046 usable aerial context pairs**. The existing
  imagery cache does not cover this corridor; fresh acquisition was blocked by
  this execution session's network restrictions. No image-derived scores are
  fabricated. V10 retains historical V7 ordering while imagery is incomplete.
- The supplied Vexcel archive contains Corning-area elevation tiles, no RGB
  imagery, and no overlap with Route 209. It contributes no route measurements.
- No inventory or another team's locations seeded these predictions. No
  Route 209 recall, precision or accuracy claim has been established.

The full baseline is `web/data/route209/baseline.geojson`. Its metadata records
model/data hashes, coverage, creation time, feature missingness and version.
Previous snapshots are retained in `web/data/route209/baselines/` when refreshed.
Review actions never overwrite baseline coordinates, ranks or scores.
`web/data/route209/predictions.csv` contains all 1,046 sites in default rank
order, coordinates, model version, comparison ranks and physical measurements.

## Open locally

Restart the existing research server after Python changes:

```sh
npm run dev
```

Then open `http://127.0.0.1:8096/route209.html`. Or preview the actual deployable
web directory with `npm run dev:deployable` and use the printed address plus
`/route209.html`. This session could not restart a listener because its sandbox
denied socket binding; the previously running server must be restarted to load
the new route handler. Browser interaction has not yet been verified on that
restarted server.

Choose a model, budget and review status. The budget is applied before the status
filter. Manually added points are shown separately and are not counted as
original model predictions. Click a site for feature measurements, imagery when
available, model ranks and the review form. Use **Add missed point** to click the
map or enter coordinates. New points must be within 50 m of the covered highway;
duplicates within 3 m are rejected. Prediction reviews keep their exact original
location; use a new point to record a different observed location.

Confirm, reject or mark uncertain. Supply reviewer, evidence basis and notes.
Each decision has a server timestamp and immutable event ID. Editing a review
replaces that site's effective label while retaining earlier events. Confirmed
presence is eligible for training; absence requires field evidence. Uncertain
reviews and imagery-only rejections are excluded from supervised loss.

## Deployable storage and training

Vercel serves the static route package and `api/route209.js`. The API requires:

| Setting | Purpose |
| --- | --- |
| `BLOB_READ_WRITE_TOKEN` | Read/write the project's **private** Blob store |
| `CULVERT_FEEDBACK_WRITE_TOKEN` | Reviewer access; entered in the tab for this visit |
| `CULVERT_ROUTE209_POLLING_WORKER=1` | Declare that the persistent polling worker below is configured |
| `CULVERT_ROUTE209_RETRAIN_WEBHOOK_URL` | Optional notification to an existing external worker |
| `CULVERT_ROUTE209_RETRAIN_WEBHOOK_SECRET` | Optional webhook authentication secret |

Never put these credentials in frontend files. The deployed API refuses review
writes when durable storage is unavailable. Reviews are immutable private blobs,
so simultaneous reviewers do not overwrite a shared GeoJSON document. Review
reads are authenticated; public state contains prediction/model information,
not reviewer names, notes or photo references.

GIS feature extraction and model fitting run on a persistent Mac/Linux worker,
not inside a 30-second Vercel function. On the machine with this checkout's GIS
rasters, development training data, model checkpoints, and prepared Route 209
files, install the project environment (including `.[route209]`) and configure
the same private Blob token. Start:

```sh
npm run worker:route209
```

The worker polls every 30 seconds, downloads latest reviews, fits a new model,
saves the checkpoint and manifest locally, then publishes small versioned
scores and status to Blob. Run one persistent worker for this campaign. Its
`CULVERT_ROUTE209_WORKER_DIR` must be durable; the default is
`data/route209/cloud-worker`. Keep it running under your chosen process manager.
`--once` runs one cycle for diagnostics. A webhook is optional because polling
recovers reviews saved during worker downtime.

On local research/dev servers, review events persist under
`data/route209/review-store`. Saving an eligible review starts the same Python
trainer in a background process. A file lock prevents concurrent fitting; the
worker drains subsequent review revisions. `CULVERT_ROUTE209_LOCAL_DIR` can
point to a separate local test store.

**This change does not configure cloud secrets, start a remote worker, or deploy
the application.** No production deployment or cloud round trip has been tested.
The static build and API are prepared for the repository's existing Vercel flow.

## What retraining does

`scripts/retrain_route209.py` combines 117 eligible existing development labels
with current verified Route 209 reviews. It measures physical features at added
coordinates, preserves those coordinates, and excludes unreviewed predictions
from the loss. It uses 51 physical inputs (the compatible 48 plus flow
accumulation, upstream area and crossing perpendicularity). Two-context RGB
descriptors are included when route imagery is available; the unidentified
fourth band is excluded from new feedback models. Missingness is reported;
imagery is not replaced with invented image evidence.

Training-only imputation/scaling and a regularized classifier fit inside each
held-route diagnostic fold. Whole routes are held out with a 1 km spatial purge.
Folds without both classes report insufficient coverage. These are development
diagnostics, not an untouched Route 209 validation study. The final all-label fit
rescores every baseline site and added point into an explicitly experimental
**Feedback-trained model** version. Its scores on reviewed points are training
results, not accuracy evidence. New reviews or a changed baseline invalidate
stale feedback scores until an updated model completes.

The baseline remains selectable, and any retraining failure leaves it intact.
There is no automatic claim that a newly trained model beats the baseline.

## Imagery completion

From a network-enabled terminal on this project machine:

```sh
npm run build:route209 -- --allow-download --refresh
```

This reuses the same sealed physical candidate population, attempts bounded
official NYS source acquisition, validates 30 m and 100 m contexts, computes
V10 scores where valid, and keeps the previous baseline snapshot. The download
policy caps individual originals at 128 MiB and the cache at 2 GiB; failed
sources remain explicit gaps. Review the imagery alignment and source dates
before treating the image-assisted ordering as usable. This command cannot
create Vexcel coverage that does not exist in the supplied archive.

Cached NYS previews and the optional NYS aerial map are visual review aids.
Turning on the basemap does not mean those rendered pixels entered model
inference. Only validated cached context pairs count toward aerial feature
coverage.

## Team comparison

Export the full sealed baseline before reviewing. Share the exact road geometry
(`web/data/route209/roads.geojson`), selected model, inspection budget and version.
Import the team's point GeoJSON or CSV with latitude/longitude. Matching uses
maximum-cardinality one-to-one assignment within 20 m. Multiple predictions
near one team point do not inflate agreement. Agreement is not correctness;
independent field checks are required to calculate accuracy. Imported team
points remain in the browser and are never automatically used as labels.

## Verification

```sh
npm run build
npm run test:route209
npm run test:security
npm run test:product-ui
scripts/python.sh -m pytest tests/test_aerial_classifier_v10.py tests/test_v10_operational_reliability.py -q
```

The Route 209 tests cover persistent concurrent saves, authenticated deployment
writes, rejection of volatile deployed storage, review revisions, training-label
eligibility, manual-point bounds/deduplication, exact prediction coordinates,
budget/filter semantics, CSV round trips, one-to-one comparison and actual
baseline geometry. Integration training uses isolated simulated reviews, never
real campaign labels. Live browser testing, external imagery acquisition and
the deployed Blob/worker loop remain completion checks outside this session.
