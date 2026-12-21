"""V10 image/terrain ranking. Inference has no inventory or label dependency.

The deterministic image encoder is NOT pretrained. Only the regularized heads
and training-fold PCA are learned. RGB and the unidentified fourth spectral
band have explicit, separate representations. Scores are not calibrated odds.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import ColorInterp, Resampling
from scipy.fft import dctn
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from culvert_ai.imagery import digest

VERSION = "aerial-terrain-v10.1-experimental"
SEED = 20261112
PRIMARY = "fusion_both_four"
SIZE = 96
TERRAIN = (
    "flow_accumulation_cells",
    "crossing_angle_perpendicularity",
    "valley_depth_9x9_m",
    "valley_depth_15x15_m",
    "negative_tpi_9x9_m",
    "route_elevation_dip_60m",
    "slope_degrees",
    "terrain_roughness_9x9_m",
    "distance_to_dem_road_drainage_crossing_0p1km2_m",
    "nearest_crossing_upstream_area_0p1km2_m2",
    "hydrology_edge_risk",
    "distance_to_nearest_stream_m",
)
LOG_FEATURES = {
    "flow_accumulation_cells",
    "distance_to_nearest_stream_m",
    "distance_to_dem_road_drainage_crossing_0p1km2_m",
    "nearest_crossing_upstream_area_0p1km2_m2",
}


def read_patch(path, point=None, side=None, expected_hash=None):
    """Bounded resampling of the WHOLE physical context, never a center crop."""
    path = Path(path)
    if expected_hash and digest(path) != expected_hash:
        raise ValueError("Patch checksum mismatch")
    with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2), rasterio.open(path) as src:
        if src.crs is None or src.crs.to_epsg() != 32618:
            raise ValueError("Expected metric EPSG:32618 context")
        if src.count != 4 or ColorInterp.alpha in src.colorinterp:
            raise ValueError("Requires four spectral bands, not RGB plus alpha")
        if tuple(src.colorinterp[:3]) != (ColorInterp.red, ColorInterp.green, ColorInterp.blue):
            raise ValueError("Unverified RGB channel ordering")
        if any(d != "uint8" for d in src.dtypes):
            raise ValueError("Uncalibrated pixel scale: expected uint8 digital numbers")
        center = src.transform * (src.width / 2, src.height / 2)
        if point is not None and np.linalg.norm(np.array(center) - [point.x, point.y]) > 0.05:
            raise ValueError("Patch center differs from candidate")
        if side and abs((src.bounds.right - src.bounds.left) - side) > 2 * src.res[0]:
            raise ValueError("Patch context has wrong geographic size")
        valid = src.dataset_mask(out_shape=(SIZE, SIZE), resampling=Resampling.nearest) > 0
        if valid.mean() < 0.99:
            raise ValueError("Patch has insufficient valid coverage")
        # Zero is a valid dark pixel. Use the dataset mask, never pixel==0.
        image = (
            src.read(out_shape=(4, SIZE, SIZE), resampling=Resampling.average).astype(np.float32)
            / 255
        )
        for channel in image:
            channel[~valid] = np.median(channel[valid])
        if np.std(image[:3]) < 1e-4:
            raise ValueError("Constant image")
        meta = dict(
            crs=str(src.crs),
            nodata=src.nodata,
            resolution_m=src.res[0],
            valid_fraction=float(valid.mean()),
            center=list(center),
            width=src.width,
            height=src.height,
            band_order=[c.name for c in src.colorinterp],
            dtype=src.dtypes[0],
            scale="digital number / 255; not reflectance",
        )
    return image, meta


def channel_descriptor(channel):
    """Spatial means/contrast, low-frequency texture and normalized edge directions."""
    values, names = [], []
    for cells in (1, 2, 4):
        for y in range(cells):
            for x in range(cells):
                patch = channel[
                    y * SIZE // cells : (y + 1) * SIZE // cells,
                    x * SIZE // cells : (x + 1) * SIZE // cells,
                ]
                values.extend([float(patch.mean()), float(patch.std())])
                names.extend([f"grid{cells}_{y}_{x}_mean", f"grid{cells}_{y}_{x}_std"])
    coeff = dctn(channel, norm="ortho")[:4, :4].ravel() / SIZE
    values.extend(coeff)
    names.extend(f"dct{i}" for i in range(16))
    dy, dx = np.gradient(channel)
    mag = np.hypot(dx, dy)
    orientation = np.arctan2(dy, dx) % np.pi
    for y in range(2):
        for x in range(2):
            a = orientation[y * 48 : (y + 1) * 48, x * 48 : (x + 1) * 48]
            m = mag[y * 48 : (y + 1) * 48, x * 48 : (x + 1) * 48]
            hist = np.histogram(a, bins=8, range=(0, np.pi), weights=m)[0]
            hist = hist / (np.linalg.norm(hist) + 1e-6)
            values.extend(hist)
            names.extend(f"edge_{y}_{x}_{i}" for i in range(8))
    return np.array(values), names


def image_descriptor(image, context):
    result = {}
    for channel, name in enumerate(("red", "green", "blue", "band4")):
        values, names = channel_descriptor(image[channel])
        result.update({f"im{context}_{name}_{n}": float(v) for n, v in zip(names, values)})
    return result


def terrain_features(sites):
    missing = set(TERRAIN + ("existing_rf_score",)) - set(sites)
    if missing:
        raise ValueError(f"Candidate features unavailable: {sorted(missing)}")
    result = (
        sites[list(TERRAIN) + ["existing_rf_score"]].apply(pd.to_numeric, errors="coerce").copy()
    )
    for column in LOG_FEATURES:
        result[column] = np.log1p(result[column].clip(lower=0))
    return result.replace([np.inf, -np.inf], np.nan)


def extract_features(sites, manifest, verify_hash=True):
    """Join by site AND candidate; label columns in manifests are never consulted."""
    if sites.crs is None or sites.crs.to_epsg() != 32618:
        raise ValueError("Candidates must be EPSG:32618")
    if not sites.physical_site_id.is_unique or not sites.candidate_id.is_unique:
        raise ValueError("Duplicate physical site or candidate identity")
    if manifest.duplicated(["physical_site_id", "context_side_m"]).any():
        raise ValueError("Duplicate image context rows")
    lookup = {(str(r.physical_site_id), int(r.context_side_m)): r for r in manifest.itertuples()}
    rows = []
    audit = []
    for site in sites.itertuples():
        encoded = {}
        status = {
            "candidate_id": site.candidate_id,
            "physical_site_id": site.physical_site_id,
            "imagery_usable": True,
            "failure_reason": "",
        }
        errors = []
        for context in (30, 100):
            try:
                item = lookup[(str(site.physical_site_id), context)]
                if str(item.candidate_id) != str(site.candidate_id) or not bool(item.usable):
                    raise ValueError("Candidate association or coverage failed")
                image, meta = read_patch(
                    item.path, site.geometry, context, item.sha256 if verify_hash else None
                )
                encoded.update(image_descriptor(image, context))
                status[f"patch_{context}m"] = str(item.path)
                status[f"image_year_{context}m"] = str(
                    getattr(item, "acquisition_years", "unknown")
                )
                status[f"metadata_{context}m"] = json.dumps(meta)
            except (KeyError, OSError, ValueError, rasterio.errors.RasterioError) as exc:
                errors.append(f"{context}m: {exc}")
        status["imagery_usable"] = not errors
        status["failure_reason"] = "; ".join(errors)
        rows.append(encoded)
        audit.append(status)
    # Explicit schema remains defined even when every image is missing.
    columns = list(image_descriptor(np.zeros((4, SIZE, SIZE)), 30)) + list(
        image_descriptor(np.zeros((4, SIZE, SIZE)), 100)
    )
    images = pd.DataFrame(rows).reindex(columns=columns)
    return pd.concat(
        [images, terrain_features(sites).reset_index(drop=True)], axis=1
    ), pd.DataFrame(audit)


def model_columns(features, variant):
    image = []
    terrain = []
    if variant.startswith(("image_", "fusion_")):
        contexts = (30,) if "_30_" in variant else ((100,) if "_100_" in variant else (30, 100))
        image = [
            c
            for c in features
            if any(c.startswith(f"im{s}_") for s in contexts)
            and ("_four" in variant or "_band4_" not in c)
        ]
    if variant.startswith(("terrain", "fusion")):
        terrain = list(TERRAIN)
        if not variant.endswith("no_rf"):
            terrain.append("existing_rf_score")
    if not image and not terrain:
        raise ValueError("Unknown model variant")
    return image, terrain


def make_model(features, variant):
    image, terrain = model_columns(features, variant)
    transforms = []
    if image:
        transforms.append(
            (
                "image",
                Pipeline(
                    [
                        ("scale", StandardScaler()),
                        ("pca", PCA(n_components=8, svd_solver="full", random_state=SEED)),
                    ]
                ),
                image,
            )
        )
    if terrain:
        transforms.append(
            (
                "terrain",
                Pipeline(
                    [
                        (
                            "impute",
                            SimpleImputer(
                                strategy="median", keep_empty_features=True, add_indicator=False
                            ),
                        ),
                        ("scale", StandardScaler()),
                    ]
                ),
                terrain,
            )
        )
    return Pipeline(
        [
            ("features", ColumnTransformer(transforms, remainder="drop")),
            (
                "classifier",
                LogisticRegression(
                    C=0.1,
                    class_weight="balanced",
                    max_iter=2000,
                    tol=1e-7,
                    random_state=SEED,
                    solver="lbfgs",
                ),
            ),
        ]
    )


def route_splits(sites, eligible, purge_m=1000):
    xy = np.c_[sites.geometry.x, sites.geometry.y]
    for route in sorted(sites.route.unique()):
        held = np.flatnonzero(sites.route.eq(route))
        separation = cKDTree(xy[held]).query(xy)[0]
        training = np.flatnonzero(
            eligible & sites.route.ne(route).to_numpy() & (separation > purge_m)
        )
        if not len(training):
            raise ValueError("No training sites after spatial overlap purge")
        yield route, training, held, separation


def rank_scores(sites, scores):
    result = sites.copy()
    result["experimental_score"] = scores
    return result.sort_values(
        ["experimental_score", "candidate_id"], ascending=[False, True], kind="stable"
    )


def predict(sites, manifest, checkpoint):
    """Predict all input sites, never filter by inventory. Whole-request v7 fallback."""
    bundle = joblib.load(checkpoint)
    if bundle["version"] != VERSION:
        raise ValueError("Unsupported model version")
    sites = sites.sort_values(
        ["existing_rf_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    features, audit = extract_features(sites, manifest)
    ready = audit.imagery_usable.to_numpy(bool)
    out = sites.copy()
    out["original_v7_rank"] = np.arange(1, len(out) + 1)
    for column in audit.columns:
        if column not in {"candidate_id", "physical_site_id"}:
            out[column] = audit[column].to_numpy()
    for label, variant in [
        ("image_score", "image_both_four"),
        ("terrain_score", "terrain"),
        ("combined_score", PRIMARY),
    ]:
        score = np.full(len(out), np.nan)
        mask = np.ones(len(out), dtype=bool) if variant == "terrain" else ready
        if mask.any():
            score[mask] = bundle["models"][variant].predict_proba(features.loc[mask])[:, 1]
        out[label] = score
    # Partial fallback scores would mix incompatible scales. Preserve the entire
    # original order if ANY candidate is unscorable, while showing valid scores.
    out["ranking_fallback"] = not ready.all()
    ordered = (
        out
        if not ready.all()
        else out.sort_values(["combined_score", "candidate_id"], ascending=[False, True])
    )
    out["experimental_rank"] = out.index.map(
        {index: rank + 1 for rank, index in enumerate(ordered.index)}
    )
    out["global_rank"] = out.experimental_rank
    out["ranking_model"] = VERSION
    out["score_interpretation"] = "Experimental relative score; not a calibrated probability"
    out["score_scope"] = "full-data fit; training-route scores are resubstitution, not validation"
    return out.sort_values("experimental_rank").reset_index(drop=True)
