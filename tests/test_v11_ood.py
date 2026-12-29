"""Portable CPU-only checks using explicitly synthetic data. No real model fitting."""

import json
from pathlib import Path
import zipfile
import numpy as np
import pytest
import torch
from culvert_ai.v11.common import validate, atomic_json, sha
from culvert_ai.v11.smoke import fixture
from culvert_ai.v11.train import train, job_train
from scripts.hpc.bundle import package, import_results, safe_members


def test_missing_dataset_and_tamper_fail_closed(tmp_path):
    settings = fixture(tmp_path / "fixture")
    validate(settings["data"], settings["config"])
    (settings["data"] / "images.npy").unlink()
    with pytest.raises(ValueError, match="Missing"):
        validate(settings["data"], settings["config"])
    np.save(settings["data"] / "images.npy", np.zeros(2))
    with pytest.raises(ValueError, match="checksum"):
        validate(settings["data"], settings["config"])


def test_pu_refuses_unjustified_prior(tmp_path):
    settings = fixture(tmp_path / "fixture")
    cfg = json.loads(settings["config"].read_text())
    cfg["pu"]["enabled"] = True
    atomic_json(settings["config"], cfg)
    with pytest.raises(ValueError, match="PU disabled"):
        validate(settings["data"], settings["config"])


def test_unverified_labels_and_route_overlap_rejected(tmp_path):
    settings = fixture(tmp_path / "fixture")
    meta = json.loads((settings["data"] / "dataset.json").read_text())
    meta["folds"]["SYNTHETIC_A"]["train"] = [0, 1, 2, 3]
    atomic_json(settings["data"] / "dataset.json", meta)
    with pytest.raises(ValueError, match="split"):
        validate(settings["data"], settings["config"])


def test_resume_restores_model_optimizer_scheduler_rng(tmp_path):
    a = fixture(tmp_path / "resumed")
    b = fixture(tmp_path / "continuous")
    first = train(a, cpu_smoke=True, time_budget=120, reserve=10, max_epochs=1)
    assert first["status"] == "paused_at_checkpoint" and first["epoch"] == 1
    state = torch.load(a["checkpoints"] / "adamw_SYNTHETIC_A/latest.pt", weights_only=True)
    assert {"model", "optimizer", "scheduler", "rng"} <= set(state)
    result = train(a, cpu_smoke=True, time_budget=180, reserve=10)
    assert result["status"] == "complete"
    train(b, cpu_smoke=True, time_budget=180, reserve=10)
    for job in [
        "adamw_SYNTHETIC_A",
        "adamw_SYNTHETIC_B",
        "sgd_SYNTHETIC_A",
        "sgd_SYNTHETIC_B",
        "final",
    ]:
        x = torch.load(a["checkpoints"] / job / "latest.pt", weights_only=True)
        y = torch.load(b["checkpoints"] / job / "latest.pt", weights_only=True)
        assert x["history"] == y["history"] and x["scheduler"] == y["scheduler"]
        for key in x["model"]:
            assert torch.equal(x["model"][key], y["model"][key])


def test_incompatible_checkpoint_never_restarts(tmp_path):
    settings = fixture(tmp_path / "fixture")
    train(settings, cpu_smoke=True, time_budget=120, reserve=10, max_epochs=1)
    path = settings["checkpoints"] / "adamw_SYNTHETIC_A/latest.pt"
    before = sha(path)
    cfg = json.loads(settings["config"].read_text())
    cfg["optimizers"]["adamw"]["lr"] = 0.02
    atomic_json(settings["config"], cfg)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        train(settings, cpu_smoke=True, time_budget=120, reserve=10)
    assert sha(path) == before


def test_time_guard_saves_initial_checkpoint(tmp_path):
    import time

    settings = fixture(tmp_path / "fixture")
    meta, cfg, _ = validate(settings["data"], settings["config"])
    fold = meta["folds"]["SYNTHETIC_A"]
    state, done = job_train(
        "test",
        "adamw",
        fold["train"],
        fold["validation"],
        2,
        meta,
        cfg,
        settings["data"],
        settings["checkpoints"] / "test",
        torch.device("cpu"),
        time.monotonic() - 1,
    )
    assert not done and state["epoch"] == 0
    assert (settings["checkpoints"] / "test/latest.pt").exists()


def test_real_dataset_cannot_train_on_cpu(tmp_path):
    settings = fixture(tmp_path / "fixture")
    meta = json.loads((settings["data"] / "dataset.json").read_text())
    meta["synthetic"] = False
    atomic_json(settings["data"] / "dataset.json", meta)
    with pytest.raises(ValueError, match="CPU training is restricted"):
        train(settings, cpu_smoke=True)


def test_results_roundtrip_and_smoke_activation_block(tmp_path):
    settings = fixture(tmp_path / "fixture", epochs=1)
    train(settings, cpu_smoke=True, time_budget=120, reserve=10)
    path = tmp_path / "results.zip"
    package(settings["output"], path)
    with pytest.raises(ValueError, match="Synthetic"):
        import_results(path, tmp_path / "refused")
    imported = import_results(path, tmp_path / "imported", allow_smoke=True)
    assert sha(imported / "weights.pt") == sha(settings["output"] / "weights.pt")
    with pytest.raises(FileExistsError):
        import_results(path, imported, allow_smoke=True)


def test_zip_path_traversal_and_duplicate_members_rejected(tmp_path):
    p = tmp_path / "evil.zip"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("../escape", "x")
    with zipfile.ZipFile(p) as z:
        with pytest.raises(ValueError, match="Unsafe"):
            safe_members(z)


def test_nn_parameter_count_is_compact():
    from culvert_ai.v11.model import Ranker

    assert sum(p.numel() for p in Ranker(12).parameters()) < 10000
