"""CPU inference for imported V11 weights. Never loads an inventory or fits a model."""

import json
from pathlib import Path
import numpy as np
import torch
from .common import sha
from .model import Ranker, scale_features, image_input
from . import VERSION


def load_bundle(directory):
    directory = Path(directory)
    hashes = json.loads((directory / "ARTIFACT_HASHES.json").read_text())
    for name, h in hashes.items():
        if Path(name).name != name or sha(directory / name) != h:
            raise ValueError("Invalid imported artifact checksum")
    meta = json.loads((directory / "metadata.json").read_text())
    arch = json.loads((directory / "architecture.json").read_text())
    schema = json.loads((directory / "feature_schema.json").read_text())
    preprocessing = json.loads((directory / "image_preprocessing.json").read_text())
    scaler = json.loads((directory / "scaler.json").read_text())
    from .common import TERRAIN_SCHEMA as TERRAIN

    if (
        meta["version"] != VERSION
        or arch["name"] != "compact_two_context_v1"
        or schema["terrain"] != list(TERRAIN)
        or arch["terrain_dim"] != len(TERRAIN)
    ):
        raise ValueError("Incompatible V11 architecture or feature order")
    if (
        preprocessing["shape"] != [2, 3, 96, 96]
        or preprocessing["model_normalization"] != "(x/255 - .5)/.25"
    ):
        raise ValueError("Incompatible image preprocessing")
    for field in ("mean", "scale", "median"):
        if len(scaler[field]) != len(TERRAIN) or not np.isfinite(scaler[field]).all():
            raise ValueError("Invalid feature scaler")
    if np.min(scaler["scale"]) <= 0:
        raise ValueError("Invalid feature scale")
    net = Ranker(len(TERRAIN))
    weights = torch.load(directory / "weights.pt", map_location="cpu", weights_only=True)
    if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in weights.values()):
        raise ValueError("Invalid model weights")
    net.load_state_dict(weights, strict=True)
    net.eval()
    return net, scaler, meta


def predict(sites, manifest, checkpoint):
    from culvert_ai.aerial_classifier import extract_features, read_patch, TERRAIN

    checkpoint = Path(checkpoint)
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    net, scaler, meta = load_bundle(directory)
    torch.set_num_threads(2)
    sites = sites.sort_values(
        ["existing_rf_score", "candidate_id"], ascending=[False, True]
    ).reset_index(drop=True)
    features, audit = extract_features(sites, manifest)
    out = sites.copy()
    ready = audit.imagery_usable.to_numpy(bool)
    for c in audit:
        if c not in ("candidate_id", "physical_site_id"):
            out[c] = audit[c].to_numpy()
    scores = np.full(len(out), np.nan)
    for i in np.flatnonzero(ready):
        contexts = []
        for side in (30, 100):
            image, _ = read_patch(audit.iloc[i][f"patch_{side}m"], sites.iloc[i].geometry, side)
            contexts.append(np.rint(image[:3] * 255).clip(0, 255).astype(np.uint8))
        tensor = image_input(torch.from_numpy(np.stack(contexts)[None]))
        terrain = torch.from_numpy(
            scale_features(features.loc[[i], list(TERRAIN)].to_numpy(), scaler)
        )
        with torch.inference_mode():
            scores[i] = torch.sigmoid(net(tensor, terrain)).item()
    out["original_v7_rank"] = np.arange(1, len(out) + 1)
    out["combined_score"] = scores
    # A joint model has no separately trained image or terrain head.
    out["image_score"] = np.nan
    out["terrain_score"] = np.nan
    out["ranking_fallback"] = not ready.all()
    ordered = (
        out
        if not ready.all()
        else out.sort_values(["combined_score", "candidate_id"], ascending=[False, True])
    )
    out["experimental_rank"] = out.index.map({idx: i + 1 for i, idx in enumerate(ordered.index)})
    out["global_rank"] = out.experimental_rank
    out["ranking_model"] = VERSION
    out["score_interpretation"] = (
        "Joint image + terrain score; no separate image/terrain probabilities; uncalibrated"
    )
    out["score_scope"] = (
        "SYNTHETIC SMOKE MODEL — not trained culvert evidence"
        if meta.get("synthetic")
        else "V11 all-label fit; not independent validation; no automatic promotion"
    )
    return out.sort_values("experimental_rank").reset_index(drop=True)
