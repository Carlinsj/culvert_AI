# Culvert AI V11 — browser-based NYU GPU workflow

## What is ready, and what is not

This is a new portable V11 implementation, not a trained A100 model. V7 remains the default. V7, RF, V10, V10.1, original inventories and original imagery are preserved. Only a tiny **synthetic** dataset is trained on the Mac to test execution, optimizer/scheduler/RNG resumption, packaging and CPU inference. Synthetic weights cannot be activated in staging.

The Region 8 readiness audit still supports **zero additional verified labels**. The prepared dataset contains 165 sites: 25 candidate-compatible verified positives, 92 verified negatives, and 48 unlabeled examples. Three disputed negatives are excluded. The unchanged 142-site development population is supplemented by 26 independently regenerated physical candidates on fixed Evergreen, Oliverea and Hinkley road geometries. The 22 uncertain original sites and 26 new sites are unlabeled, never negative. All 3,028 Region 8 records are reconciled after generation in the local association-review CSV. Duplicate coordinate buckets remain unresolved identities, not additional physical culverts. No inventory location seeds candidate generation. The expansion is limited to existing road/DEM/imagery coverage in Ulster, not a uniform Region 8 survey.

The GPU experiment is deliberately limited by those facts. It compares AdamW and SGD (momentum 0.9) using a shared compact RGB CNN (under 10,000 parameters), two image contexts, and 12 terrain features. It is trained from scratch, not a downloaded pretrained model. Four-band patches are validated locally; only RGB is used because the fourth band's identity remains unverified. No NDVI, moisture measurement or detected pipe/inlet claim is made. Forty maximum epochs, cosine scheduling, strong regularization, early stopping and configurable batch size/lr are in `configs/v11/ood.json`. The two routes are alternately held out with a 1 km spatial purge. Normalization fits only the training fold. Choosing optimizer and stopping epochs on these already exposed roads is a development comparison, not independent validation. The historical RF is reported as an exposed baseline, never fed into the neural model.

Positive-unlabeled training is **not viable under the current evidence**: inventory selection is biased and the class prior is unknown. The 48 unlabeled sites are retained for future methods, excluded from supervised loss. The checker refuses `pu.enabled=true` rather than silently assigning negatives or fabricating a prior. More diverse verified labels require NYSDOT identity, route and complete-survey resolution.

## Before transferring data

No remote account was accessed and no data was uploaded. Existing files do not establish permission to transfer NYSDOT-derived labels to NYU. Confirm with the project PI/data owner that your NYU storage and intended training use are authorized, and check the applicable NYS imagery terms. Vexcel/licensed imagery is not included. After confirmation, set `V11_DATA_APPROVED=1` in your HPC terminal. This is an attestation by you, not an automatic permission finding.

Only prepared arrays and a small provenance manifest need separate transfer. Original JP2/GeoTIFF tiles, DEM rasters, the source inventory workbook and the Vexcel archive stay on the Mac. The compact RGB contexts are already spatially validated and resampled to 96×96 per 30 m / 100 m context. Geographic extent and imagery lineage remain in local preparation reports. This reduction trades fine structure detail for a small, reproducible experiment; it cannot recover features below the effective context sampling scale.

`dist/v11/REQUIRED_DATA.json` records exact byte counts and SHA-256 hashes after building. `DATA_TRANSFER.csv` lists every required relative path, original local path, size, reconstruction status and checksum. `GLOBUS_TRANSFER.tsv` is a source/destination pair list; select your authorized endpoints yourself. NYU recommends Globus for large transfers and OOD only for small transfers: https://services.rt.nyu.edu/docs/hpc/storage/data_transfers/. This prepared dataset is roughly 9.2 MB uncompressed, not the original many-gigabyte imagery cache. Do not upload that cache through OOD.

## 1. Mac: make and verify the two separate archives

CPU preprocessing has already been executed. To regenerate it in the future choose a fresh `V11_DATA_DIR` and `V11_PREPARATION_REPORT`; do not overwrite reviewed outputs. Its entry point is `scripts/hpc/prepare_v11_data.py` and it requires the existing Mac GIS environment/data.

```sh
bash scripts/hpc/build_ood_bundle.sh
bash scripts/hpc/verify_ood_bundle.sh ~/culvert_v11_code.zip
```

Outputs:

- `~/culvert_v11_code.zip`: repository-relative code/config/tests, no enclosing folder.
- `~/culvert_v11_code.data_manifest.json`: accompanying transfer requirements.
- `dist/v11/culvert_v11_data.zip`: separately packaged prepared arrays.
- `dist/v11/DATA_TRANSFER.csv`, `GLOBUS_TRANSFER.tsv`, `REQUIRED_DATA.json`.

Code packaging is allowlisted; it excludes virtual environments, node_modules, Git internals, checkpoints, original rasters, archives and credential files. The Mac virtual environment is never copied. The ZIP includes the actual existing pyproject.toml but HPC setup does **not** install its full GIS stack: GPU training uses only the pinned lightweight requirements and PYTHONPATH.

## 2. Open OnDemand: upload and prepare before requesting the A100

Use your existing NYU OOD service. NYU operates multiple environments; this package does not assume a hostname, Slurm partition, module or CUDA installation. In the OOD file manager, create a project directory on storage accessible from your sessions. Upload and extract the code ZIP into that directory. Separately upload/extract the data ZIP into the same directory after permission is confirmed. The final layout must include `src/`, `scripts/`, `configs/` and `data/v11/prepared/`.

If the file manager has no extraction action, open its terminal in that directory and use Python's standard ZIP support:

```sh
python3 -m zipfile -e culvert_v11_code.zip .
python3 -m zipfile -e culvert_v11_data.zip .
```

Then:

```sh
bash scripts/hpc/prepare_ood_env.sh
bash scripts/hpc/check_v11_inputs.sh
```

Setup inspects Linux, Python and available driver information; it never guesses or loads a module. Python 3.11 is recommended. If the CPU/login environment cannot expose GPU driver information, obtain the supported driver/runtime from your NYU session configuration/help desk and rerun setup with one explicit build:

```sh
V11_CUDA_BUILD=cu118 bash scripts/hpc/prepare_ood_env.sh  # driver >=520
# or cu126 with driver >=560
```

Use `V11_BASE_PYTHON=/path/to/python3.11` if needed. If Internet/package-index access is restricted, ask NYU for an approved equivalent environment or wheelhouse; training itself is fully offline. The pinned PyTorch 2.7.1 builds are documented at https://pytorch.org/get-started/previous-versions/. Setup creates `.venv-v11/` on Linux and records the resolved package lock. It performs no GPU training. Set a custom `V11_PYTHON` if using a different approved environment.

Configure persistent paths once in each terminal/session (or your project-specific shell setup):

```sh
export V11_PROJECT_ROOT="$PWD"
export V11_DATA_DIR="$V11_PROJECT_ROOT/data/v11/prepared"
export V11_CHECKPOINT_DIR="$V11_PROJECT_ROOT/runs/v11/checkpoints"
export V11_MODEL_OUTPUT="$V11_PROJECT_ROOT/runs/v11/output"
export V11_CONFIG="$V11_PROJECT_ROOT/configs/v11/ood.json"
# Only after PI/data-owner authorization:
export V11_DATA_APPROVED=1
```

Project-relative defaults work without the first five exports when the project folder is persistent shared storage. Do not use node-local /tmp. The checker verifies required files, all data hashes, shapes, labels, route splits, writable outputs and at least 100 MiB free for compact checkpoints. It cannot prove your NYU filesystem retention policy; confirm that the chosen project/checkpoint path survives session expiry. `V11_IMAGERY_CACHE` is used only during local CPU preparation; no original imagery path is needed on HPC.

## 3. Allocated A100 session: one training command

Request your A100 session through the OOD application you already use. Open a terminal, go to the extracted project, restore any custom environment variables, then run:

```sh
bash scripts/hpc/train_v11_ood.sh
```

CUDA availability is mandatory; the script will not silently train the real dataset on the Mac or a login CPU. It logs the detected GPU and CUDA runtime. BF16 is enabled only when supported, otherwise FP32 is used. No installations, downloads, expensive GIS work or scheduler submission occur.

Default wall-clock budget is 1,200 seconds with a 90-second reserve. Start the command promptly after your allocation begins. **If time has already elapsed, set the remaining seconds**, not the original allocation duration:

```sh
V11_TIME_BUDGET_SECONDS=900 bash scripts/hpc/train_v11_ood.sh
```

Every completed epoch atomically saves model, optimizer, cosine scheduler, Python/NumPy/Torch/CUDA RNG states, scaler, history, best weights and stopping counters. A mid-epoch time guard/SIGTERM discards the incomplete epoch and preserves the last committed checkpoint. The initial epoch-zero checkpoint also exists. Rerun the identical command in the next allocation: it skips completed folds and resumes the incomplete one. A lock prevents concurrent writers. A corrupt/incompatible checkpoint causes an error; it never silently restarts. Changed data/config/code needs a **new checkpoint and output directory**. Do not increase epoch count or change LR in place while claiming the same resumed run.

Two optimizers × two held-route folds run first; then the fixed worst-route-AP rule selects an optimizer and median best epoch count for a separate all-label final fit. The resulting report separates fold validation from final-fit weights. No deployment or automatic promotion occurs. Runtime under a real A100 allocation is not yet measured; a 20-minute session is supported through checkpointing, not promised as enough for completion.

## 4. Package completed results on HPC

```sh
bash scripts/hpc/package_v11_results.sh
```

Creates `~/culvert_v11_results.zip`. It refuses incomplete/missing or hash-mismatched outputs. Contains only weights, architecture, feature order, preprocessing, scaler, metadata, environment, training/validation report and hashes. No source imagery, data arrays, optimizer states or huge caches. If training paused, rerun training until it reports complete before packaging. Keep original checkpoints on persistent storage if you want to audit/resume.

## 5. Download and import on the Mac

Download the result ZIP through OOD Files into Downloads. Ensure the local project environment has torch 2.7.1 (`configs/v11/requirements-macos.txt`; installed here for the CPU smoke tests).

```sh
bash scripts/hpc/import_v11_results.sh ~/Downloads/culvert_v11_results.zip
```

Import checks ZIP paths/size, exact member list, hashes, version, feature schema, finite scaler/weights and strict architecture loading with `weights_only=True`. It creates `models/experiments/v11_imports/<archive-hash>/` and a local staging pointer. Existing models are never overwritten. Importing the same directory twice fails safely. No archive code is executed. Synthetic test packages are rejected for activation.

Start/restart the local staging server and choose **V11 — Region 8 Image + Terrain**. Until a real checkpoint is imported, the option gives an explicit not-imported message; no dummy scores are supplied. V7 stays default. New-road inference uses only roads, GIS/DEM and validated imagery, runs V11 on CPU, retains whole-queue V7 order if any image context is unusable, and supports valid empty results and CSV/GeoJSON. The V11 development-map view is an all-label-fit demonstration and explicitly says so, not a held-out accuracy view.

Regression outputs for Evergreen (8), Oliverea (15) and Hinkley (3) use synthetic smoke weights strictly to test plumbing; they do not establish model performance. Run genuine-checkpoint road regressions after import using the existing `smoke_aerial_classifier_v10.py --checkpoint <import>/weights.pt --segments <saved-road-file> --output <fresh-folder>` interface.

## Local checks and limitations

```sh
.venv/bin/python -m pytest -q tests/test_v11_ood.py tests/test_v11_inference.py
.venv/bin/python -m culvert_ai.v11.smoke --directory /tmp/v11_new_synthetic_smoke
```

The portable OOD CPU suite (`tests/test_v11_ood.py`) needs no GIS packages. Local inference tests use the existing imagery/data and synthetic fixture. No A100 session, NYU driver compatibility, remote filesystem policy or transfer permission has been verified from this Mac. These remain explicit prerequisites, not claimed successes. The package is operationally prepared; the real GPU experiment is pending.
