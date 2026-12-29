"""Versioned, review-driven Route 209 models; frozen comparisons stay immutable."""

from __future__ import annotations

import hashlib
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score


def latest_reviews(events):
    latest = {}
    for event in sorted(events, key=lambda r: (r["saved_at"], r["event_id"])):
        latest[event["site_id"]] = event
    return sorted(latest.values(), key=lambda r: r["site_id"])


def review_fingerprint(reviews):
    return hashlib.sha256(
        json.dumps(sorted(r["event_id"] for r in reviews), separators=(",", ":")).encode()
    ).hexdigest()


def eligible(review):
    # Recompute eligibility; don't trust a client-supplied training flag.
    return review["status"] == "confirmed_culvert" or (
        review["status"] == "no_culvert" and review["evidence_basis"] == "field"
    )


def feature_matrix(sites, descriptors, physical_columns):
    physical = (
        sites.reindex(columns=physical_columns)
        .apply(pd.to_numeric, errors="coerce")
        .reset_index(drop=True)
    )
    # RGB only: the unverified fourth band is not given a spectral interpretation.
    image_columns = [c for c in descriptors if c.startswith("im") and "_band4_" not in c]
    images = descriptors[image_columns].reset_index(drop=True)
    return pd.concat([physical, images], axis=1).replace([np.inf, -np.inf], np.nan)


def make_model(physical, image, use_images=True):
    transforms = [
        (
            "physical",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                    ("scale", StandardScaler()),
                ]
            ),
            physical,
        )
    ]
    if use_images and image:
        transforms.append(
            (
                "rgb",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                        ("scale", StandardScaler()),
                        ("pca", PCA(n_components=8, svd_solver="full", random_state=209)),
                    ]
                ),
                image,
            )
        )
    return Pipeline(
        [
            ("features", ColumnTransformer(transforms)),
            (
                "ranker",
                LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000, random_state=209),
            ),
        ]
    )


def held_route_metrics(features, labels, routes, xy, physical, image, use_images):
    results = []
    for route in sorted(set(routes)):
        held = np.flatnonzero(routes == route)
        train = np.flatnonzero(routes != route)
        if len(train):
            distance = cKDTree(xy[held]).query(xy[train])[0]
            train = train[distance > 1000]
        row = {
            "held_route": str(route),
            "train_count": len(train),
            "held_count": len(held),
            "purge_m": 1000,
        }
        if len(train) < 10 or len(np.unique(labels[train])) < 2 or len(np.unique(labels[held])) < 2:
            results.append({**row, "status": "insufficient_class_coverage"})
            continue
        model = make_model(physical, image, use_images)
        model.fit(features.iloc[train], labels[train])
        scores = model.predict_proba(features.iloc[held])[:, 1]
        results.append(
            {
                **row,
                "status": "complete",
                "average_precision": float(average_precision_score(labels[held], scores)),
                "roc_auc": float(roc_auc_score(labels[held], scores)),
            }
        )
    return results
