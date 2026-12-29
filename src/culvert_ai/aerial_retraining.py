"""Separate V10.1 models: fixed RGB encoder, compact heads, no inventory at inference."""

from __future__ import annotations
import joblib
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from culvert_ai.aerial_classifier import (
    TERRAIN,
    extract_features as legacy_features,
    read_patch,
    image_descriptor,
)

VERSION = "aerial-retrained-v10_1-20261114"
CONFIGS = ("image", "terrain", "fusion", "fusion_hard", "fusion_rf")
SEED = 20261114


def robust_descriptor(image, context):
    """Patch-local contrast normalization and rotation averaging, no fitted image statistics.

    Reuses V10's fixed descriptor encoder; no claim of detected pipes or channels.
    Band 4 is deliberately excluded until tile-specific spectral identity is proven.
    """
    normalized = image.copy()
    for c in range(3):
        low, high = np.quantile(image[c], [0.05, 0.95])
        normalized[c] = np.clip((image[c] - low) / max(high - low, 0.05), 0, 1)
    views = [image_descriptor(np.rot90(normalized, k, axes=(1, 2)), context) for k in range(4)]
    result = {
        name: float(np.mean([v[name] for v in views])) for name in views[0] if "_band4_" not in name
    }
    gray = normalized[:3].mean(axis=0)
    dy, dx = np.gradient(gray)
    magnitude = np.hypot(dx, dy)
    # Rotation invariant structure/continuity proxies, not semantic detections.
    tensor = np.array([[np.mean(dx * dx), np.mean(dx * dy)], [np.mean(dx * dy), np.mean(dy * dy)]])
    eig = np.linalg.eigvalsh(tensor)
    result[f"im{context}_proxy_edge_coherence"] = float((eig[1] - eig[0]) / (eig.sum() + 1e-6))
    result[f"im{context}_proxy_edge_strength"] = float(magnitude.mean())
    result[f"im{context}_proxy_opposite_context_difference"] = float(
        min(
            abs(gray[:48].mean() - gray[48:].mean()), abs(gray[:, :48].mean() - gray[:, 48:].mean())
        )
    )
    result[f"im{context}_proxy_green_excess"] = float(np.mean(2 * image[1] - image[0] - image[2]))
    result[f"im{context}_quality_contrast"] = float(np.std(image[:3]))
    result[f"im{context}_quality_dark_fraction"] = float(np.mean(image[:3].mean(axis=0) < 0.15))
    return result


def extract_features(sites, manifest):
    base, audit = legacy_features(sites, manifest)
    names = list(robust_descriptor(np.zeros((4, 96, 96)), 30)) + list(
        robust_descriptor(np.zeros((4, 96, 96)), 100)
    )
    images = pd.DataFrame(np.nan, index=range(len(sites)), columns=names)
    for i, row in audit.iterrows():
        if not row.imagery_usable:
            continue
        for side in (30, 100):
            image, _ = read_patch(row[f"patch_{side}m"], sites.iloc[i].geometry, side)
            for c, v in robust_descriptor(image, side).items():
                images.loc[i, c] = v
    return pd.concat([images, base[list(TERRAIN) + ["existing_rf_score"]]], axis=1), audit


def make_model(features, variant):
    blocks = []
    if variant != "terrain":
        blocks.append(
            (
                "image",
                Pipeline(
                    [("scale", StandardScaler()), ("pca", PCA(n_components=4, svd_solver="full"))]
                ),
                [c for c in features if c.startswith("im")],
            )
        )
    if variant != "image":
        columns = list(TERRAIN) + (["existing_rf_score"] if variant == "fusion_rf" else [])
        blocks.append(
            (
                "terrain",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                    ]
                ),
                columns,
            )
        )
    return Pipeline(
        [
            ("features", ColumnTransformer(blocks, remainder="drop")),
            (
                "classifier",
                LogisticRegression(
                    C=0.03, class_weight="balanced", max_iter=3000, tol=1e-7, random_state=SEED
                ),
            ),
        ]
    )


def blend_scores(rf, learned):
    # Fixed conservative rank blending; queue-relative, not a probability.
    return (
        0.75 * pd.Series(np.asarray(rf)).rank(pct=True).to_numpy()
        + 0.25 * pd.Series(np.asarray(learned)).rank(pct=True).to_numpy()
    )


def calibrated(model, probabilities):
    return model.predict_proba(logit(np.clip(probabilities, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]


def predict(sites, manifest, checkpoint):
    bundle = joblib.load(checkpoint)
    if bundle["version"] != VERSION:
        raise ValueError("Unsupported V10.1 checkpoint")
    sites = sites.sort_values(
        ["existing_rf_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    features, audit = extract_features(sites, manifest)
    out = sites.copy()
    ready = audit.imagery_usable.to_numpy(bool)
    out["original_v7_rank"] = np.arange(1, len(out) + 1)
    for c in audit:
        if c not in ("candidate_id", "physical_site_id"):
            out[c] = audit[c].to_numpy()
    primary = bundle["primary"]
    for name, variant in [
        ("image_score", "image"),
        ("terrain_score", "terrain"),
        ("combined_score", primary),
    ]:
        values = np.full(len(out), np.nan)
        mask = np.ones(len(out), bool) if variant == "terrain" else ready
        if mask.any():
            values[mask] = bundle["models"][variant].predict_proba(features.loc[mask])[:, 1]
        out[name] = values
    out["ranking_fallback"] = not ready.all()
    order = (
        out
        if not ready.all()
        else out.sort_values(["combined_score", "candidate_id"], ascending=[False, True])
    )
    out["experimental_rank"] = out.index.map({idx: i + 1 for i, idx in enumerate(order.index)})
    out["global_rank"] = out.experimental_rank
    out["ranking_model"] = VERSION
    out["score_interpretation"] = "Uncalibrated experimental ranking; V7 remains preferred"
    out["score_scope"] = (
        "V10.1 all-label fit; development-route scores are resubstitution, not validation"
    )
    return out.sort_values("experimental_rank").reset_index(drop=True)
