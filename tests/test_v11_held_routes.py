# ruff: noqa: E741

import json
from pathlib import Path
import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from culvert_ai.v11.common import sha, validate

R = Path(__file__).resolve().parents[1]
O = R / "reports/experiments/v11_held_route_and_expansion"


def test_fold_verified_and_cpu_replay_agrees():
    for row in json.loads((O / "fold_verification.json").read_text()):
        assert row["compatibility_verified"] and row["scaler_training_only_verified"]
        assert row["held_route"] not in row["train_routes"]
        assert row["maximum_gpu_cpu_difference"] < 0.005
        assert (
            sha(R / f"artifacts/v11_hpc_folds/adamw_{row['held_route']}/latest.pt") == row["sha256"]
        )


def test_all_candidates_scored_and_coordinates_preserved():
    a = gpd.read_parquet(O / "complete_held_route_rankings.parquet").set_index("candidate_id")
    b = gpd.read_parquet(
        R / "reports/experiments/v7_physical_crossings_final_20261020/ranked_v7_frozen_rf.parquet"
    ).set_index("candidate_id")
    assert len(a) == 142 and a.index.is_unique and np.isfinite(a.v11_oof).all()
    assert a.geometry.equals(b.loc[a.index].geometry)


def test_matches_are_one_to_one_at_every_budget():
    pairs = pd.read_csv(O / "culvert_matches.csv")
    for _, rows in pairs.groupby(["model", "route", "budget"]):
        assert rows.actual_id.is_unique and rows.candidate_id.is_unique
        assert rows.distance_m.le(20).all()


def test_expanded_dataset_is_explicitly_blocked_from_gpu_training(monkeypatch):
    monkeypatch.setenv("V11_DATA_APPROVED", "1")
    with pytest.raises(ValueError, match="GPU training is blocked"):
        validate(
            R / "data/v11/expanded_prepared",
            R / "configs/v11/ood.json",
            require_approval=True,
        )
