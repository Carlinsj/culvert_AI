"""Explicitly synthetic CPU exercise; never creates real culvert training evidence."""

import csv
import json
from pathlib import Path
import numpy as np
from .common import atomic_json, sha, TERRAIN_SCHEMA, root


def fixture(directory, epochs=2):
    directory = Path(directory)
    data = directory / "data"
    data.mkdir(parents=True, exist_ok=False)
    random = np.random.default_rng(37)
    n = 16
    np.save(data / "images.npy", random.integers(0, 256, (n, 2, 3, 96, 96), dtype=np.uint8))
    np.save(data / "terrain.npy", random.normal(size=(n, 12)).astype(np.float32))
    labels = np.array([0, 1] * 8, dtype=np.int8)
    np.save(data / "labels.npy", labels)
    np.save(data / "frozen_rf.npy", random.uniform(0.1, 0.9, n).astype(np.float32))
    rows = [
        dict(
            candidate_id=f"synthetic_{i}",
            physical_site_id=f"synthetic_site_{i}",
            route="SYNTHETIC_A" if i < 8 else "SYNTHETIC_B",
            label_status="verified_positive" if labels[i] else "verified_negative",
            coverage_status="confirmed_complete",
            source="synthetic_test_only",
            exposure="synthetic",
        )
        for i in range(n)
    ]
    with (data / "manifest.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    folds = {
        "SYNTHETIC_A": {"train": list(range(8, 16)), "validation": list(range(8))},
        "SYNTHETIC_B": {"train": list(range(8)), "validation": list(range(8, 16))},
    }
    metadata = dict(
        schema="v11-prepared-1",
        synthetic=True,
        files={p.name: sha(p) for p in data.iterdir()},
        terrain_features=TERRAIN_SCHEMA,
        folds=folds,
        sites=n,
        verified_positives=8,
        verified_negatives=8,
        unlabeled=0,
        pu={"viable": False, "reason": "synthetic"},
        image_preprocessing={
            "contexts_m": [30, 100],
            "shape": [2, 3, 96, 96],
            "model_normalization": "(x/255 - .5)/.25",
            "synthetic": True,
        },
    )
    atomic_json(data / "dataset.json", metadata)
    cfg = json.loads((root() / "configs/v11/ood.json").read_text())
    cfg.update(epochs=epochs, patience=epochs + 1, batch_size=4, allow_synthetic=True)
    atomic_json(directory / "config.json", cfg)
    return dict(
        root=root(),
        data=data,
        config=directory / "config.json",
        checkpoints=directory / "checkpoints",
        output=directory / "output",
    )


def main():
    import argparse
    from .train import train

    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    settings = fixture(args.directory)
    first = train(settings, cpu_smoke=True, time_budget=120, reserve=10, max_epochs=1)
    assert first["status"] == "paused_at_checkpoint"
    second = train(settings, cpu_smoke=True, time_budget=300, reserve=10)
    assert second["status"] == "complete"
    atomic_json(
        args.directory / "SMOKE_RESULT.json",
        dict(first=first, resumed=second, real_training_performed=False),
    )
    print(json.dumps(second))


if __name__ == "__main__":
    main()
