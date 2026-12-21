"""Replay HPC best fold weights; never fit or tune against inventory."""

# ruff: noqa: E402, E741

from pathlib import Path
import sys
import json
import tarfile
import hashlib

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from culvert_ai.v11.common import signature, sha, atomic_json
from culvert_ai.v11.model import Ranker, fit_scaler, scale_features, image_input
from culvert_ai.aerial_classifier import extract_features, read_patch, TERRAIN
from scripts import train_aerial_classifier_v10 as old
from scripts.predict_aerial_classifier_v10 import export_predictions

O = R / "reports/experiments/v11_held_route_and_expansion"
O.mkdir(exist_ok=True)


def main():
    torch.set_num_threads(2)
    protected = json.loads(
        (R / "reports/experiments/v11_ood_preparation/PROTECTED_BEFORE.json").read_text()
    )
    for folder in ["artifacts/v11_hpc_folds", "models/experiments/v11_imports"]:
        for p in (R / folder).rglob("*"):
            if p.is_file():
                protected[str(p)] = sha(p)
    D = Path(json.loads((R / "staging/v11_active.json").read_text())["directory"])
    report = json.loads((D / "training_report.json").read_text())
    meta = json.loads((R / "data/v11/prepared/dataset.json").read_text())
    assert signature(meta) == report["dataset_signature"]
    for name, h in meta["files"].items():
        assert sha(R / "data/v11/prepared" / name) == h
    with tarfile.open("/Users/Carli/Downloads/culvert_v11_folds.tar.gz") as archive:
        for route in meta["folds"]:
            name = f"adamw_{route}/latest.pt"
            entry = archive.getmember(name)
            assert entry.isfile()
            assert hashlib.sha256(archive.extractfile(entry).read()).hexdigest() == sha(
                R / "artifacts/v11_hpc_folds" / name
            )
    sites = old.build_dataset()
    features, audit = extract_features(sites, pd.read_csv(old.CACHE / "patch_manifest.csv"))
    assert audit.imagery_usable.all()
    images = []
    for i, row in audit.iterrows():
        contexts = []
        for side in (30, 100):
            im, _ = read_patch(row[f"patch_{side}m"], sites.iloc[i].geometry, side)
            contexts.append(np.rint(im[:3] * 255).clip(0, 255).astype(np.uint8))
        images.append(np.stack(contexts))
    images = np.stack(images)
    scores = np.full(len(sites), np.nan)
    verification = []
    signals = []
    training_terrain = np.load(R / "data/v11/prepared/terrain.npy")
    training_manifest = pd.read_csv(R / "data/v11/prepared/manifest.csv")
    for route, fold in meta["folds"].items():
        path = R / f"artifacts/v11_hpc_folds/adamw_{route}/latest.pt"
        state = torch.load(path, map_location="cpu", weights_only=True)
        token = signature(
            dict(
                version=state["version"],
                dataset=meta,
                config=report["config"],
                code=report["code_hashes"],
                job="adamw_" + route,
                train=fold["train"],
                validation=fold["validation"],
            )
        )
        assert token == state["compatibility"]
        assert training_manifest.iloc[fold["validation"]].route.eq(route).all()
        assert training_manifest.iloc[fold["train"]].route.ne(route).all()
        expected = fit_scaler(training_terrain, fold["train"])
        for key in expected:
            np.testing.assert_allclose(expected[key], state["scaler"][key], rtol=1e-5, atol=1e-5)
        net = Ranker(12)
        net.load_state_dict(state["best_model"], strict=True)
        net.eval()
        ids = np.flatnonzero(sites.route.eq(route))
        terrain = scale_features(features[list(TERRAIN)].to_numpy(), state["scaler"])

        def score(img, ter):
            with torch.inference_mode():
                return torch.sigmoid(
                    net(image_input(torch.from_numpy(img)), torch.from_numpy(ter))
                ).numpy()

        values = score(images[ids], terrain[ids])
        scores[ids] = values
        recorded = report["fold_metrics"]["adamw_" + route]
        lookup = dict(zip(sites.iloc[ids].candidate_id, values))
        delta = max(
            abs(lookup[c] - v) for c, v in zip(recorded["candidate_ids"], recorded["scores"])
        )
        assert delta < 0.005, delta
        verification.append(
            dict(
                held_route=route,
                train_routes=training_manifest.iloc[fold["train"]].route.unique().tolist(),
                compatibility_verified=True,
                scaler_training_only_verified=True,
                best_epoch=state["best_epoch"],
                last_epoch=state["epoch"],
                sha256=sha(path),
                maximum_gpu_cpu_difference=float(delta),
            )
        )
        # Diagnostic counterfactuals, not tuned rankings or feature-importance proof.
        neutral_image = np.full_like(images[ids], 128)
        neutral_terrain = np.zeros_like(terrain[ids])
        a = score(neutral_image, terrain[ids])
        b = score(images[ids], neutral_terrain)
        for j, i in enumerate(ids):
            signals.append(
                dict(
                    candidate_id=sites.iloc[i].candidate_id,
                    route=route,
                    score=values[j],
                    neutral_image_score=a[j],
                    neutral_terrain_score=b[j],
                )
            )
    assert np.isfinite(scores).all()
    sites["v11_oof"] = scores
    scorecols = {"v7": "existing_rf_score", "v11": "v11_oof"}
    for name, path in [
        ("v10", old.OUTPUT / "ranked_v10_oof.parquet"),
        (
            "v10_1",
            R / "reports/experiments/aerial_culvert_retraining_v10_1/ranked_v10_1_oof.parquet",
        ),
    ]:
        frame = gpd.read_parquet(path).set_index("candidate_id")
        sites[name] = sites.candidate_id.map(frame.combined_score)
        scorecols[name] = name
    old.BUDGETS = (25, 40, 50, 60, 75, 86, 100, 110, 119, 125, 142)
    truth = gpd.read_parquet(old.TRUTH).to_crs(32618)
    segments = gpd.read_parquet(old.CORRIDORS)
    metrics, matches = old.retrieval(sites, scorecols, truth, segments)
    metrics.to_csv(O / "equal_budget_comparison.csv", index=False)
    matches.to_csv(O / "culvert_matches.csv", index=False)
    classification = []
    targets = []
    local = []
    for name, column in scorecols.items():
        q = sites.sort_values([column, "candidate_id"], ascending=[False, True])
        needed = None
        for n in range(1, 143):
            if (
                len(old.match_one_to_one(q.head(n), np.c_[truth.geometry.x, truth.geometry.y], 20))
                >= 22
            ):
                needed = n
                break
        targets.append(dict(model=name, sites_for_22=needed))
        for route in ["NY214", "NY28"]:
            sub = sites.loc[sites.route.eq(route) & sites.label_eligible]
            classification.append(
                dict(
                    model=name,
                    route=route,
                    roc_auc=roc_auc_score(sub.label, sub[column]),
                    average_precision=average_precision_score(sub.label, sub[column]),
                )
            )
            actual = truth.loc[truth.route.eq(route)]
            queue = q.loc[q.route.eq(route)]
            for budget in old.BUDGETS:
                selected = queue.head(budget)
                pairs = old.match_one_to_one(
                    selected, np.c_[actual.geometry.x, actual.geometry.y], 20
                )
                local.append(
                    dict(
                        model=name,
                        route=route,
                        budget=budget,
                        sites=len(selected),
                        matched=len(pairs),
                        recall=len(pairs) / len(actual),
                        verified_false_positives=int(selected.label.eq(0).sum()),
                        uncertain=int(selected.label.isna().sum()),
                    )
                )
    pd.DataFrame(classification).to_csv(O / "classification_metrics.csv", index=False)
    pd.DataFrame(targets).to_csv(O / "recall_target.csv", index=False)
    pd.DataFrame(local).to_csv(O / "within_route_budgets.csv", index=False)
    order = sites.sort_values(["v11_oof", "candidate_id"], ascending=[False, True]).index
    sites["experimental_rank"] = sites.index.map({idx: i + 1 for i, idx in enumerate(order)})
    sites["original_v7_rank"] = sites.global_rank
    sites["combined_score"] = scores
    sites["score_scope"] = (
        "V11 best-epoch held-route; exposed development and validation-selected epoch; not independent"
    )
    sites.to_parquet(O / "complete_held_route_rankings.parquet", index=False)
    export_predictions(sites, O / "exports")
    atomic_json(O / "fold_verification.json", verification)
    pd.DataFrame(signals).to_csv(O / "input_sensitivity.csv", index=False)
    assert all(sha(Path(p)) == h for p, h in protected.items())
    atomic_json(O / "integrity.json", dict(all_unchanged=True, protected_files=len(protected)))
    print(
        metrics.loc[
            metrics.route.eq("ALL") & metrics.budget.eq(125) & metrics.tolerance_m.eq(20),
            ["model", "matched", "verified_false_positives"],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
