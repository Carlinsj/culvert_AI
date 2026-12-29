"""Fixed model comparison; Route 209 inventory is opened only after prediction."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import geopandas as gpd
import numpy as np
import pandas as pd
from PIL import Image
import rasterio
from rasterio.errors import RasterioError
from rasterio.shutil import copy as raster_copy
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from culvert_ai.aerial_classifier import image_descriptor, read_patch, route_splits, terrain_features
from culvert_ai.imagery import digest
from scripts.build_route209 import compatible_features, public_id
from scripts.evaluate_v7_physical_crossings import FROZEN, frozen_scores
from scripts.predict_aerial_classifier_v10 import acquire_contexts
from scripts.rerank_route209 import INITIAL, OUT as PRIORITY, PRECISION, evaluate
from scripts.train_aerial_classifier_v10 import (
    CACHE, CORRIDORS, LABELS, QUARANTINE, TRUTH as DEV_TRUTH, V7, build_dataset,
)
from staging.region8_review_service import _events as region8_events, summary as region8_summary

OUT = ROOT / "reports/experiments/route209_ml_bottleneck"
RTE_MANIFEST = INITIAL / "imagery/patch_manifest.csv"
BASE_MANIFEST = ROOT / "data/route209/imagery/patch_manifest.csv"
IMAGE_CACHE = ROOT / "data/route209/ml_bottleneck_contexts"
SEED = 209
SIDES = (30, 100)
EXTRA = (
    "local_profile_dip_20m", "local_road_stream_separation_m",
    "upstream_area_at_link_m2", "bilateral_drainage", "candidate_edge_risk",
)
AUDIT_FEATURES = (
    "flow_accumulation_cells", "route_elevation_dip_60m", "road_profile_available",
    "slope_degrees", "valley_depth_9x9_m", "crossing_angle_perpendicularity",
    "distance_to_dem_road_drainage_crossing_0p1km2_m", "distance_to_nearest_stream_m",
    "upstream_area_at_link_m2", "bilateral_drainage", "local_profile_dip_20m",
    "hydrology_edge_risk", "drainage_path_identity", "supported_crossing",
    "weak_isolated_anchor", "v7", "hgb_physical", "hgb_rgb", "score_frozen_rf",
)


def csv(frame, output):
    frame.to_csv(output, index=False, float_format="%.9g")


def optional_encoder(checkpoint, expected_sha):
    """Run a locally supplied torchvision ImageNet ResNet-18; never fetch weights."""
    if checkpoint is None:
        return None
    if not expected_sha or digest(checkpoint) != expected_sha.lower():
        raise ValueError("Trusted checkpoint SHA-256 required and must match")
    import torch
    from torchvision.models import resnet18
    from torch.nn import functional as F

    torch.set_num_threads(2)
    network = resnet18(weights=None)
    network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    network.fc = torch.nn.Identity()
    network.eval()

    @torch.inference_mode()
    def encode(rgb):
        pixels = F.interpolate(
            torch.from_numpy(rgb.copy()), size=(224, 224), mode="bilinear",
            align_corners=False, antialias=True,
        )
        means = torch.tensor([.485, .456, .406])[None, :, None, None]
        scales = torch.tensor([.229, .224, .225])[None, :, None, None]
        return network((pixels - means) / scales).numpy()

    return encode


def audit_images(sites, manifests, encoder=None):
    """Require an exact candidate/site key and independently recheck each cached patch."""
    lookup = {}
    for manifest in manifests:
        if manifest.duplicated(["candidate_id", "context_side_m"]).any():
            raise ValueError("Ambiguous image manifest keys")
        for item in manifest.itertuples():
            lookup.setdefault((item.candidate_id, int(item.context_side_m)), []).append(item)
    audits, desc, images, ids = [], [], [], []
    for site in sites.itertuples():
        row = {"candidate_id": site.candidate_id, "physical_site_id": site.physical_site_id}
        values, pair = {}, []
        for side in SIDES:
            failures = []
            for item in lookup.get((site.candidate_id, side), []):
                # Search anchors have no drainage-site ID. They still have a
                # unique candidate key and must pass the same raster-center check.
                a, b = item.physical_site_id, site.physical_site_id
                same_site = (pd.isna(a) and pd.isna(b)) or (pd.notna(a) and pd.notna(b) and a == b)
                if not same_site:
                    failures.append("different physical site identity")
                    continue
                if not (item.usable is True or str(item.usable).lower() == "true"):
                    failures.append("cache rejected: " + str(getattr(item, "failure_reason", getattr(item, "status", "unusable"))))
                    continue
                try:
                    if not isinstance(item.sha256, str) or len(item.sha256) != 64:
                        raise ValueError("Expected patch checksum")
                    if not isinstance(item.source_urls, str) or "gisdata.ny.gov/" not in item.source_urls:
                        raise ValueError("Unverified NYS orthophoto provenance")
                    image, meta = read_patch(item.path, site.geometry, side, item.sha256)
                    if abs(meta["height"] * meta["resolution_m"] - side) > 2 * meta["resolution_m"]:
                        raise ValueError("Patch context has wrong height")
                except (ValueError, OSError, RasterioError) as exc:
                    failures.append(str(exc))
                    continue
                row.update({
                    f"patch_{side}m": item.path, f"sha256_{side}m": item.sha256,
                    f"year_{side}m": item.acquisition_years,
                    f"source_{side}m": item.source_urls,
                    f"resolution_{side}m": meta["resolution_m"],
                    f"valid_fraction_{side}m": meta["valid_fraction"],
                })
                values.update({k: v for k, v in image_descriptor(image, side).items() if "_band4_" not in k})
                pair.append(image[:3])
                break
            row[f"status_{side}m"] = "usable" if f"patch_{side}m" in row else (
                "; ".join(dict.fromkeys(failures)) or "no exact candidate manifest"
            )
        row["imagery_pair"] = len(pair) == 2
        audits.append(row)
        if row["imagery_pair"]:
            ids.append(site.candidate_id)
            desc.append(values)
            if encoder is not None:
                images.extend(pair)
    rgb = pd.DataFrame(desc, index=pd.Index(ids, name="candidate_id"))
    embeddings = pd.DataFrame(index=rgb.index)
    if encoder is not None and images:
        array = np.concatenate([encoder(np.stack(images[i:i+16])) for i in range(0, len(images), 16)])
        embeddings = pd.DataFrame(array.reshape(len(ids), -1), index=rgb.index).add_prefix("embedding_")
    return pd.DataFrame(audits), rgb, embeddings


def physical(frame):
    # Missing geometry is kept missing. Explicitly unavailable road profiles
    # must not look like measured zero dips. No locators or label-derived features.
    frame = frame.copy()
    frame.loc[~frame.road_profile_available.fillna(False), "route_elevation_dip_60m"] = np.nan
    x = terrain_features(frame).drop(columns=["existing_rf_score", "negative_tpi_9x9_m"])
    for name in EXTRA:
        x[name] = pd.to_numeric(frame[name], errors="coerce")
    return x.replace([np.inf, -np.inf], np.nan).set_axis(frame.candidate_id)


def model_scores(x, labels, test, images=None):
    """A fixed CPU baseline. Learn image transforms on training IDs only."""
    if labels.nunique() != 2:
        raise ValueError("Training partition needs eligible examples of both classes")
    a, b = x.loc[labels.index].to_numpy(), x.loc[test].to_numpy()
    with threadpool_limits(limits=2):
        if images is not None:
            transform = make_pipeline(StandardScaler(), PCA(
                n_components=min(8, len(labels)-1, images.shape[1]), random_state=SEED,
            ))
            a = np.column_stack([a, transform.fit_transform(images.loc[labels.index])])
            b = np.column_stack([b, transform.transform(images.loc[test])])
        model = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=7, min_samples_leaf=8, l2_regularization=5,
            early_stopping=False, random_state=SEED,
        ).fit(a, labels)
        return model.predict_proba(b)[:, 1]


def ordered(frame, score):
    return frame.dropna(subset=[score]).sort_values([score, "candidate_id"], ascending=[False, True])


def develop(dev, x, rgb, embeddings):
    eligible = dev.label_eligible.to_numpy(bool)
    folds, assignments, predictions = [], [], []
    for route, train_idx, held_idx, separation in route_splits(dev, eligible, purge_m=1000):
        held_sites = dev.iloc[held_idx]
        train = dev.iloc[train_idx]
        train = train.loc[~train.physical_site_id.isin(held_sites.physical_site_id)]
        train_labels = train.set_index("candidate_id").label.astype(int)
        assert train.route.ne(route).all() and train.label_eligible.all()
        assert (separation[train.index] > 1000).all()
        assignments.extend(
            {"held_route": route, "candidate_id": row.candidate_id, "label": row.label,
             "segment_id": row.segment_id, "partition": role, "separation_m": separation[row.Index]}
            for role, rows in (("train", train), ("held", held_sites)) for row in rows.itertuples()
        )
        for cohort, sites, labels, variants in (
            ("all_candidates", held_sites, train_labels, {"hgb_physical": None}),
            ("paired_imagery", held_sites.loc[held_sites.candidate_id.isin(rgb.index)],
             train_labels.loc[train_labels.index.intersection(rgb.index)],
             {"hgb_physical": None, "hgb_rgb": rgb, **({"hgb_pretrained": embeddings} if embeddings.shape[1] else {})}),
        ):
            scores = {"v7": sites.v7.to_numpy()}
            for name, image in variants.items():
                scores[name] = model_scores(x, labels, sites.candidate_id, image)
            for name, predicted in scores.items():
                checked = sites.label_eligible.to_numpy(bool)
                y, p = sites.label.to_numpy()[checked].astype(int), predicted[checked]
                folds.append(dict(
                    held_route=route, cohort=cohort, model=name, train_n=len(labels) if name != "v7" else 0,
                    train_positive=int(labels.sum()) if name != "v7" else 0, scored_n=len(sites),
                    label_n=len(y), positive=int(y.sum()), ap=average_precision_score(y, p),
                    auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                    prevalence=y.mean(), score_mean=p.mean(),
                ))
                predictions.append(sites.assign(cohort=cohort, model=name, score=predicted))
    return pd.DataFrame(folds), pd.DataFrame(assignments), predictions


def make_queue(union, excluded):
    """Select review questions by evidence only; proximity avoids repeat visits."""
    f = union.loc[~union.candidate_id.isin(excluded) & ~union.candidate_id.map(public_id).isin(excluded)
                  & union.field_label.isna()].copy()
    f["model_rank_gap"] = (f.v7.rank(pct=True) - f.hgb_physical.rank(pct=True)).abs()
    f["models_max_rank_pct"] = pd.concat([f.v7.rank(pct=True), f.hgb_physical.rank(pct=True)], axis=1).max(axis=1)
    selectable = f.models_max_rank_pct.ge(.70)
    tree = cKDTree(np.c_[f.geometry.x, f.geometry.y])
    f["neighbors_20m"] = tree.query_ball_point(tree.data, 20, return_length=True)-1
    questions = (
        ("hard_negative_hypothesis", f.loc[selectable & f.weak_isolated_anchor], "models_max_rank_pct",
         "Does a pipe or box pass under the road? Check both sides and document any ditch, bridge or driveway drain instead."),
        ("model_disagreement", f.loc[selectable], "model_rank_gap",
         "Trace whether this channel crosses the road or follows the shoulder. Can both ends or a structure ID be verified?"),
        ("crossing_ambiguity", f.loc[selectable & f.neighbors_20m.gt(0)], "neighbors_20m",
         "Do nearby proposals represent one shared crossing or separate structures? Record each visible inlet and outlet."),
    )
    result, selected = [], []
    for name, pool, order, question in questions:
        # Include paired imagery where possible without excluding field-only anchors.
        ranked = ordered(pool, order)
        options = (ranked.loc[ranked.imagery_pair], ranked)
        count = 0
        for idx, source in enumerate(options):
            cap = (4 if name == "model_disagreement" else 2) if idx == 0 else 6
            for row in source.itertuples():
                if count >= cap:
                    break
                if any(row.geometry.distance(point) <= 20 or row.physical_group == group for point, group in selected):
                    continue
                selected.append((row.geometry, row.physical_group))
                result.append({
                    "category": name, "review_status": "unverified", "question": question,
                    "site_id": public_id(row.candidate_id),
                    **{key: getattr(row, key) for key in (
                        "candidate_id", "physical_group", "segment_id", "provenance", "priority_rank",
                        "v7", "hgb_physical", "hgb_rgb", "model_rank_gap", "neighbors_20m",
                        "flow_accumulation_cells", "distance_to_dem_road_drainage_crossing_0p1km2_m",
                        "slope_degrees", "route_elevation_dip_60m", "bilateral_drainage",
                        "drainage_path_identity", "imagery_pair", "patch_30m", "patch_100m",
                        "status_30m", "status_100m",
                    )},
                })
                count += 1
    q = pd.DataFrame(result)
    gps = union.set_index("candidate_id").loc[q.candidate_id].geometry.to_crs(4326)
    q["longitude"], q["latitude"] = gps.x.to_numpy(), gps.y.to_numpy()
    q.insert(0, "review_priority", np.arange(1, len(q)+1))
    return q


def cohort_stats(groups):
    rows = []
    for group, frame in groups.items():
        for col in AUDIT_FEATURES:
            s = frame.get(col, pd.Series(np.nan, index=frame.index))
            v = pd.to_numeric(s, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
            numeric = col != "drainage_path_identity"
            rows.append(dict(cohort=group, field=col, n=len(s),
                             observed=int((v.notna() if numeric else s.fillna("").ne("")).sum()),
                             zeros=int(v.eq(0).sum()) if numeric else None,
                             distinct=int(v.nunique() if numeric else s.nunique()),
                             p25=v.quantile(.25) if numeric and v.notna().any() else None,
                             median=v.median() if numeric and v.notna().any() else None,
                             p75=v.quantile(.75) if numeric and v.notna().any() else None))
    return pd.DataFrame(rows)


def preview_queue(queue, out):
    for side in SIDES:
        paths = []
        for row in queue.itertuples():
            patch = getattr(row, f"patch_{side}m")
            name = ""
            if isinstance(patch, str) and patch:
                name = f"review_imagery/{row.review_priority:02d}_{side}m.jpg"
                (out / name).parent.mkdir(exist_ok=True)
                image, _ = read_patch(patch, side=side)
                Image.fromarray(np.round(image[:3].transpose(1, 2, 0)*255).astype("uint8")).resize(
                    (288, 288), Image.Resampling.LANCZOS
                ).save(out / name, quality=90)
            paths.append(name)
        queue[f"preview_{side}m"] = paths


def recover_nys(union):
    """Decode each original JP2 once, then use the existing lossless-window pipeline."""
    originals = sorted((RTE_MANIFEST.parent / "sources").glob("*/source.json"))
    if not originals:
        raise ValueError("No cached NYS source receipts for Route 209")
    with tempfile.TemporaryDirectory(prefix="route209_seed_") as temp:
        staged = Path(temp)

        def tile(receipt):
            source = json.loads(receipt.read_text())
            original = Path(source["raster"]["path"])
            if digest(original) != source["raster"]["sha256"]:
                raise ValueError(f"Source checkpoint changed: {source['source_id']}")
            dest = staged / "sources" / source["source_id"] / "tiled.tif"
            dest.parent.mkdir(parents=True)
            with rasterio.Env(GDAL_CACHEMAX=32 * 1024**2, GDAL_NUM_THREADS="1", OPJ_NUM_THREADS="1"):
                raster_copy(original, dest, driver="GTiff", tiled=True, blockxsize=256,
                            blockysize=256, compress="none")
                with rasterio.open(original) as a, rasterio.open(dest) as b:
                    if (a.crs, a.transform, a.shape, a.count, a.dtypes) != (b.crs, b.transform, b.shape, b.count, b.dtypes):
                        raise ValueError(f"Lossless copy changed raster geometry: {source['source_id']}")
            # Temporary lossless decode of exact original pixels. Keep source
            # hash (used in patch signatures), URL and acquisition metadata.
            source["raster"]["path"] = str(dest)
            (dest.parent / "source.json").write_text(json.dumps(source))

        with ThreadPoolExecutor(max_workers=3) as workers:
            list(workers.map(tile, originals))
        (staged / "patch_manifest.csv").write_bytes(RTE_MANIFEST.read_bytes())
        manifest = acquire_contexts(union, None, staged, False)
        IMAGE_CACHE.mkdir(parents=True, exist_ok=True)
        patches = staged / "patches"
        if patches.exists():
            shutil.copytree(patches, IMAGE_CACHE / "patches", dirs_exist_ok=True)
            def permanent(value):
                p = Path(value)
                if (p.parent.name, p.parent.parent.name) == ("patches", staged.name):
                    return str(IMAGE_CACHE / "patches" / p.name)
                return value

            manifest["path"] = manifest.path.map(permanent)
            for sidecar in (IMAGE_CACHE / "patches").glob("*.json"):
                value = json.loads(sidecar.read_text())
                value["path"] = str(sidecar.with_suffix(".tif"))
                sidecar.write_text(json.dumps(value))
        csv(manifest, IMAGE_CACHE / "patch_manifest.csv")


def run(out, encoder=None, encoder_sha=None, recover_contexts=False):
    out.mkdir(parents=True, exist_ok=True)
    inp = {
        "priority": PRIORITY / "selected_features.parquet", "union": PRECISION / "union_features.parquet",
        "original": INITIAL / "original_v7.parquet", "development_images": CACHE / "patch_manifest.csv",
        "original_compatible_rf": INITIAL / "original_physical.parquet",
        "route209_images": RTE_MANIFEST, "initial_route209_images": BASE_MANIFEST, "v7": FROZEN,
        "v7_training_records": FROZEN.with_suffix(FROZEN.suffix + ".training_records.csv"),
        "development_candidates": V7, "development_corridors": CORRIDORS,
        "development_labels": LABELS, "development_quarantine": QUARANTINE,
        "development_image_candidate_manifest": CACHE / "candidate_manifest.csv",
    }
    hashed = {str(path.relative_to(ROOT)): digest(path) for path in inp.values()}
    priority, union, original = [gpd.read_parquet(inp[n]).to_crs(32618) for n in ("priority", "union", "original")]
    dev, _ = compatible_features(build_dataset())
    dev = dev.reset_index(drop=True)
    assert all(f.candidate_id.is_unique for f in (priority, union, original, dev))
    assert set(dev.route) == {"NY214", "NY28"} and not set(union.candidate_id).intersection(dev.candidate_id)
    if recover_contexts and not (IMAGE_CACHE / "patch_manifest.csv").exists():
        recover_nys(union)
    dev_a, dev_rgb, dev_emb = audit_images(dev, [pd.read_csv(inp["development_images"])], encoder)
    rte_manifests = [pd.read_csv(RTE_MANIFEST)]
    if (IMAGE_CACHE / "patch_manifest.csv").exists():
        inp["recovered_route209_images"] = IMAGE_CACHE / "patch_manifest.csv"
        hashed[str(inp["recovered_route209_images"].relative_to(ROOT))] = digest(inp["recovered_route209_images"])
        rte_manifests.append(pd.read_csv(inp["recovered_route209_images"]))
    r_a, r_rgb, r_emb = audit_images(union, rte_manifests + [pd.read_csv(BASE_MANIFEST)], encoder)
    for name, audit, rgb, emb in (("development", dev_a, dev_rgb, dev_emb), ("route209", r_a, r_rgb, r_emb)):
        csv(audit, out / f"{name}_imagery_audit.csv")
        if len(rgb):
            rgb.to_parquet(out / f"{name}_rgb_descriptors.parquet")
        if emb.shape[1]:
            emb.to_parquet(out / f"{name}_resnet18_embeddings.parquet")

    dev["v7"], union["v7"] = frozen_scores(dev), frozen_scores(union)
    v7_training = pd.read_csv(inp["v7_training_records"]).dropna(subset=["x_m", "y_m"])
    v7_tree = cKDTree(v7_training[["x_m", "y_m"]])
    exposure_rows = []
    for name, f in [*dev.loc[dev.label_eligible].groupby("route"), ("US209 union", union)]:
        distances = v7_tree.query(np.c_[f.geometry.x, f.geometry.y])[0]
        exposure_rows.append(dict(population=name, candidates=len(f), within20m_of_frozen_v7_training=int((distances <= 20).sum()),
                                  within50m_of_frozen_v7_training=int((distances <= 50).sum())))
    csv(pd.DataFrame(exposure_rows), out / "v7_training_proximity.csv")
    x, z = physical(dev), physical(union)
    folds, assignments, preds = develop(dev, x, dev_rgb, dev_emb)
    csv(folds, out / "development_classification.csv")
    csv(assignments, out / "geographic_split_assignments.csv")
    csv(pd.concat(preds)[["route", "segment_id", "candidate_id", "cohort", "model", "score", "label", "label_provenance"]],
        out / "development_oof_scores.csv")

    eligible = dev.loc[dev.label_eligible].set_index("candidate_id").label.astype(int)
    image_labels = eligible.loc[eligible.index.intersection(dev_rgb.index)]
    all_x = pd.concat([x, z], verify_integrity=True)
    union["hgb_physical"] = model_scores(all_x, eligible, union.candidate_id)
    union = union.merge(r_a.drop(columns="physical_site_id"), on="candidate_id", validate="1:1")
    union["hgb_rgb"] = union.candidate_id.map(pd.Series(
        model_scores(all_x, image_labels, r_rgb.index, pd.concat([dev_rgb, r_rgb], verify_integrity=True)),
        index=r_rgb.index,
    )) if len(r_rgb) else np.nan
    if r_emb.shape[1]:
        union["hgb_pretrained"] = union.candidate_id.map(pd.Series(
            model_scores(all_x, image_labels, r_emb.index, pd.concat([dev_emb, r_emb], verify_integrity=True)),
            index=r_emb.index,
        ))
    union["priority_rank"] = union.candidate_id.map(dict(zip(priority.candidate_id, range(1, len(priority)+1))))
    union["v7_rank"] = union.v7.rank(ascending=False, method="min").astype(int)
    union["hgb_physical_rank"] = union.hgb_physical.rank(ascending=False, method="min").astype(int)
    gps = union.geometry.to_crs(4326)
    union["longitude"], union["latitude"] = gps.x, gps.y
    region = region8_summary()
    reviewed = {event["candidate_id"] for event in region8_events()}
    store = ROOT / "data/route209/review-store/reviews"
    local_reviews = [json.loads(p.read_text()) for p in store.rglob("*.json")] if store.exists() else []
    for event in local_reviews:
        reviewed.update(str(event[k]) for k in ("candidate_id", "site_id") if event.get(k))
    queue = make_queue(union, reviewed)
    preview_queue(queue, out)
    csv(queue, out / "review_queue.csv")
    cols = ["candidate_id", "provenance", "physical_group", "segment_id", "physical_site_id",
            "longitude", "latitude", "priority_rank", "v7_rank", "hgb_physical_rank",
            "imagery_pair", "decision", "quality", "prior750_rank", "field_label"]
    cols += [c for c in (*AUDIT_FEATURES, "hgb_pretrained") if c in union]
    csv(union[cols], out / "candidate_scores.csv")

    # Evaluation is downstream of every fit, score and human-review selection.
    rte_truth_path = INITIAL / "diagnostic_inventory.parquet"
    truth = gpd.read_parquet(rte_truth_path).to_crs(32618)
    dev_truth = gpd.read_parquet(DEV_TRUTH).to_crs(32618).rename(columns={"actual_id": "inventory_id"})
    compatible_saved = gpd.read_parquet(inp["original_compatible_rf"]).to_crs(32618)
    variants = {"priority_saved": priority, "v7_original_saved": original.sort_values(["original_rank", "candidate_id"]),
                "compatible_rf_original_saved": compatible_saved.sort_values(["original_rank", "candidate_id"]),
                "v7_union": ordered(union, "v7"), "hgb_physical_union": ordered(union, "hgb_physical")}
    inside = union.loc[union.priority_rank.notna()]
    paired = union.loc[union.imagery_pair]
    for label, subset, scores in (
        ("priority_pool", inside, ("v7", "hgb_physical")),
        ("paired_only", paired, ("v7", "hgb_physical", "hgb_rgb", "hgb_pretrained")),
    ):
        variants.update({f"{s}_{label}": ordered(subset, s) for s in scores if s in subset and len(subset)})
    result, evidence = [], []
    for name, sites in variants.items():
        rows, pairs = evaluate(sites, truth, "US209", name)
        result.extend(rows)
        evidence.extend(pairs)
    for f in preds:
        route, variant = f.route.iloc[0], f.model.iloc[0] + "_" + f.cohort.iloc[0]
        rows, pairs = evaluate(ordered(f, "score"), dev_truth.loc[dev_truth.route.eq(route)], route, variant)
        result.extend(rows)
        evidence.extend(pairs)
    metrics, matches = pd.DataFrame(result), pd.DataFrame(evidence)
    csv(metrics, out / "budget_metrics.csv")
    csv(matches, out / "inventory_match_evidence.csv")
    rte = matches.loc[matches.route.eq("US209")]
    def records(variant, budget):
        return rte.loc[rte.variant.eq(variant) & rte.budget.eq(budget)].copy()
    top, full, coverage = records("priority_saved", 250), records("priority_saved", "all"), records("v7_union", "all")
    below = full.loc[~full.inventory_id.isin(top.inventory_id)]
    outside = coverage.loc[~coverage.inventory_id.isin(full.inventory_id)]
    assert (len(top), len(full), len(coverage)) == (26, 31, 37), "Frozen retrospective baselines changed"
    assigned = set(top.candidate_id) | set(full.candidate_id) | set(coverage.candidate_id)
    # A competing alternative is not a confirmed non-culvert, even if it lost assignment.
    unknown = ordered(inside.loc[inside.priority_rank.le(250) & ~inside.candidate_id.isin(assigned)
                                 & inside.field_label.isna() & ~inside.candidate_id.isin(reviewed)
                                 & ~inside.candidate_id.map(public_id).isin(reviewed)], "v7").head(50)
    nearest = cKDTree(np.c_[truth.geometry.x, truth.geometry.y]).query(np.c_[union.geometry.x, union.geometry.y])[0]
    union["nearest_inventory_m_diagnostic"] = nearest
    frames, counts, individuals = {}, [], []
    for name, chosen in (("priority_top250_match", top), ("priority_below250_match", below),
                         ("union_only_inventory_match", outside), ("top250_high_v7_unconfirmed", unknown)):
        c = union.merge(chosen[["candidate_id", "inventory_id", "distance_m"]] if "inventory_id" in chosen
                        else chosen[["candidate_id"]], on="candidate_id", validate="1:1")
        frames[name] = c
        counts.append(dict(cohort=name, n=len(c), image_pairs=int(c.imagery_pair.sum()),
                           anchors=int(c.provenance.str.contains("anchor").sum()), supported=int(c.supported_crossing.sum()),
                           weak=int(c.weak_isolated_anchor.sum()), within_20m_of_inventory=int(c.nearest_inventory_m_diagnostic.le(20).sum())))
        individuals.append(c.reindex(columns=cols + ["inventory_id", "distance_m", "nearest_inventory_m_diagnostic"]).assign(cohort=name))
    frames.update({"development_eligible": dev.loc[dev.label_eligible], "union": union, "all_top250": inside.loc[inside.priority_rank.le(250)]})
    csv(cohort_stats(frames), out / "feature_distributions.csv")
    csv(pd.DataFrame(counts), out / "diagnostic_cohort_counts.csv")
    csv(pd.concat(individuals, ignore_index=True), out / "diagnostic_candidates.csv")
    with_patches = r_a.set_index("candidate_id")
    shape = []
    for name, queue_view in (("union", union), ("priority_all", inside), ("priority_250", inside.loc[inside.priority_rank.le(250)])):
        close = cKDTree(np.c_[queue_view.geometry.x, queue_view.geometry.y]).query_pairs(20)
        groups = queue_view.physical_group.to_numpy()
        patches = with_patches.loc[queue_view.candidate_id]
        shape.append(dict(pool=name, candidates=len(queue_view), physical_groups=queue_view.physical_group.nunique(),
                          nearby_pairs_20m=len(close),
                          same_group_pairs_20m=sum(groups[i]==groups[j] for i,j in close),
                          usable_30m=int(patches.status_30m.eq("usable").sum()),
                          usable_100m=int(patches.status_100m.eq("usable").sum()),
                          usable_pairs=int(patches.imagery_pair.sum())))
    csv(pd.DataFrame(shape), out / "candidate_pool_summary.csv")
    assert all(digest(ROOT / path) == checksum for path, checksum in hashed.items())
    meta = dict(inputs=hashed, evaluation_inventory_sha256={str(p.relative_to(ROOT)): digest(p) for p in (rte_truth_path, DEV_TRUTH)},
                split="leave one route out; purge <= 1km of any held proposal and identical physical site IDs",
                development_labels=int(len(eligible)), positives=int(eligible.sum()),
                union_candidates=len(union), union_image_pairs=len(paired), priority_image_pairs=int(inside.imagery_pair.sum()),
                region8_review_counts={k: region[k] for k in ("review_events", "sites_reviewed", "newly_verified_after_human_review")},
                local_route209_review_events=len(local_reviews), pretrained_resnet18_sha256=encoder_sha,
                torch_fusion_trained=False, independent_test=False)
    (out / "run_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--resnet18-checkpoint", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--recover-contexts", action="store_true", help="Cut missing patches from cached NYS originals")
    args = parser.parse_args()
    if bool(args.resnet18_checkpoint) != bool(args.sha256):
        parser.error("--resnet18-checkpoint and --sha256 must be supplied together")
    run(args.out, optional_encoder(args.resnet18_checkpoint, args.sha256), args.sha256, args.recover_contexts)
