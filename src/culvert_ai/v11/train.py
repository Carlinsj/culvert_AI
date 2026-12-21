"""Offline, time-bounded training. CUDA required except explicit synthetic CPU smoke tests."""

import argparse
import fcntl
import json
import platform
import importlib.metadata
import os
from pathlib import Path
import random
import signal
import tempfile
import time
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, log_loss, brier_score_loss
from .common import paths, validate, signature, sha, atomic_json
from .model import Ranker, fit_scaler, scale_features, image_input
from . import VERSION

STOP = False


def atomic_torch(path, state):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(state, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def rng_state():
    n = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=[n[0], n[1].tolist(), n[2], n[3], n[4]],
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def code_signature():
    return {
        name: sha(Path(__file__).parent / name)
        for name in ["train.py", "model.py", "common.py", "__init__.py"]
    }


def compatibility(meta, cfg, job, indices, validation):
    return signature(
        dict(
            version=VERSION,
            dataset=meta,
            config=cfg,
            code=code_signature(),
            job=job,
            train=list(map(int, indices)),
            validation=list(map(int, validation)),
        )
    )


def seed(value):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def evaluate(net, images, terrain, labels, ids, device, batch_size):
    net.eval()
    pred = []
    with torch.inference_mode():
        for start in range(0, len(ids), batch_size):
            idx = ids[start : start + batch_size]
            x = image_input(torch.from_numpy(np.array(images[idx])).to(device))
            t = torch.from_numpy(terrain[idx]).to(device)
            pred.extend(torch.sigmoid(net(x, t)).cpu().tolist())
    p = np.clip(np.array(pred), 1e-7, 1 - 1e-7)
    y = labels[ids]
    return dict(
        average_precision=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        brier=float(brier_score_loss(y, p)),
    ), p


def job_train(
    job,
    optimizer_name,
    trainids,
    validids,
    epochs,
    meta,
    cfg,
    data,
    directory,
    device,
    deadline,
    max_epochs=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "latest.pt"
    token = compatibility(meta, cfg, job, trainids, validids)
    images = np.load(data / "images.npy", mmap_mode="r")
    terrain = np.load(data / "terrain.npy", mmap_mode="r")
    labels = np.load(data / "labels.npy")
    seed(cfg["seed"])
    net = Ranker(terrain.shape[1]).to(device)
    opts = cfg["optimizers"][optimizer_name]
    optimizer = (
        torch.optim.AdamW(net.parameters(), **opts)
        if optimizer_name == "adamw"
        else torch.optim.SGD(net.parameters(), **opts)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("compatibility") != token or state.get("epochs_requested") != epochs:
            raise ValueError(
                f"Incompatible checkpoint at {path}; refusing to restart. Use a different persistent checkpoint directory for a new experiment."
            )
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        for values in optimizer.state.values():
            for key, value in values.items():
                if isinstance(value, torch.Tensor):
                    values[key] = value.to(device)
        restore_rng(state["rng"])
        scaler = state["scaler"]
        print(f"Resuming {job} after epoch {state['epoch']}", flush=True)
    else:
        if any(directory.glob("*.pt")):
            raise ValueError(
                "Checkpoint files exist but latest.pt is missing; refusing silent restart"
            )
        scaler = fit_scaler(terrain, trainids)
        state = dict(
            version=VERSION,
            compatibility=token,
            epochs_requested=epochs,
            epoch=0,
            model=net.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=rng_state(),
            scaler=scaler,
            best_ap=-1.0,
            best_epoch=0,
            best_model=None,
            stale=0,
            history=[],
            complete=False,
        )
        atomic_torch(path, state)
    if state["complete"]:
        return state, True
    t = scale_features(terrain, scaler)
    positive = float((labels[trainids] == 1).sum())
    negative = float((labels[trainids] == 0).sum())
    loss_fn = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(negative / positive, device=device)
    )
    bf16 = (
        device.type == "cuda"
        and cfg["precision"] == "bf16_if_supported"
        and torch.cuda.is_bf16_supported()
    )
    count = 0
    epoch_duration = 0.0
    for epoch in range(state["epoch"] + 1, epochs + 1):
        if STOP or time.monotonic() + max(epoch_duration * 1.25, 1) > deadline:
            return state, False
        start = time.monotonic()
        net.train()
        total = 0.0
        seen = 0
        order = np.array(trainids)[torch.randperm(len(trainids)).numpy()]
        for offset in range(0, len(order), cfg["batch_size"]):
            if STOP or time.monotonic() > deadline:
                print(
                    "Time guard: incomplete epoch discarded; last completed checkpoint remains intact.",
                    flush=True,
                )
                return state, False
            idx = order[offset : offset + cfg["batch_size"]]
            image = image_input(torch.from_numpy(np.array(images[idx])).to(device))
            aug = cfg["augmentation"]
            if aug["horizontal_flip"] and torch.rand(()) < 0.5:
                image = image.flip(-1)
            if aug["vertical_flip"] and torch.rand(()) < 0.5:
                image = image.flip(-2)
            image = image + (
                (torch.rand((len(idx), 1, 1, 1, 1), device=device) - 0.5)
                * 2
                * aug["brightness_jitter"]
            )
            features = torch.from_numpy(t[idx]).to(device)
            y = torch.from_numpy(labels[idx].astype(np.float32)).to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=bf16):
                loss = loss_fn(net(image, features), y)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss; retaining last valid checkpoint")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            total += loss.item() * len(idx)
            seen += len(idx)
        metrics = {}
        if len(validids):
            metrics, _ = evaluate(
                net, images, t, labels, np.array(validids), device, cfg["batch_size"]
            )
        ap = metrics.get("average_precision", 0.0)
        if ap > state["best_ap"] + cfg["minimum_delta"] or not len(validids):
            state["best_ap"] = ap
            state["best_epoch"] = epoch
            state["best_model"] = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            state["stale"] = 0
        else:
            state["stale"] += 1
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        state["history"].append(
            dict(
                epoch=epoch,
                weighted_train_loss=total / seen,
                validation=metrics,
                learning_rate=lr,
                precision="bf16" if bf16 else "fp32",
            )
        )
        state.update(
            epoch=epoch,
            model={k: v.detach().cpu().clone() for k, v in net.state_dict().items()},
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=rng_state(),
            complete=(epoch == epochs or bool(len(validids) and state["stale"] >= cfg["patience"])),
        )
        atomic_torch(path, state)
        atomic_json(
            directory / "progress.json",
            dict(job=job, epoch=epoch, complete=state["complete"], history=state["history"]),
        )
        print(json.dumps(dict(job=job, **state["history"][-1])), flush=True)
        epoch_duration = time.monotonic() - start
        count += 1
        if state["complete"]:
            return state, True
        if max_epochs and count >= max_epochs:
            return state, False
    return state, True


def train(settings, cpu_smoke=False, time_budget=1200, reserve=90, max_epochs=None):
    global STOP
    STOP = False
    meta, cfg, rows = validate(settings["data"], settings["config"], require_approval=not cpu_smoke)
    if cpu_smoke and (not meta.get("synthetic") or not cfg.get("allow_synthetic")):
        raise ValueError("CPU training is restricted to explicit tiny synthetic smoke data")
    if meta.get("synthetic") and not cpu_smoke:
        raise ValueError("Synthetic data may only run in CPU smoke mode")
    if not cpu_smoke and not torch.cuda.is_available():
        raise ValueError(
            "CUDA unavailable. Run inside your allocated GPU session; no automatic CPU full training."
        )
    if time_budget <= reserve:
        raise ValueError("Time budget must exceed safety reserve")
    device = torch.device("cpu" if cpu_smoke else "cuda")
    torch.set_num_threads(cfg["cpu_threads"])
    ck = settings["checkpoints"]
    ck.mkdir(parents=True, exist_ok=True)
    settings["output"].mkdir(parents=True, exist_ok=True)
    # Advisory lock is released by the OS even after session termination.
    with (ck / ".training.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another training session owns this checkpoint directory")
        deadline = time.monotonic() + time_budget - reserve

        def stop_handler(*_):
            global STOP
            STOP = True

        previous = {s: signal.signal(s, stop_handler) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            environment = dict(
                python=platform.python_version(),
                platform=platform.platform(),
                packages={
                    name: importlib.metadata.version(name)
                    for name in ("torch", "numpy", "scikit-learn")
                },
                torch=torch.__version__,
                numpy=np.__version__,
                device=str(device),
                device_name=torch.cuda.get_device_name(0)
                if device.type == "cuda"
                else "CPU synthetic smoke",
                cuda_runtime=torch.version.cuda,
                bf16=torch.cuda.is_bf16_supported() if device.type == "cuda" else False,
                synthetic=bool(meta.get("synthetic")),
            )
            atomic_json(settings["output"] / "environment.json", environment)
            results = {}
            states = {}
            for optimizer_name in ("adamw", "sgd"):
                results[optimizer_name] = {}
                for route, fold in meta["folds"].items():
                    job = f"{optimizer_name}_{route}"
                    state, done = job_train(
                        job,
                        optimizer_name,
                        fold["train"],
                        fold["validation"],
                        cfg["epochs"],
                        meta,
                        cfg,
                        settings["data"],
                        ck / job,
                        device,
                        deadline,
                        max_epochs,
                    )
                    if not done:
                        return {
                            "status": "paused_at_checkpoint",
                            "job": job,
                            "epoch": state["epoch"],
                        }
                    results[optimizer_name][route] = state["best_ap"]
                    states[job] = state
            selected = max(("adamw", "sgd"), key=lambda o: (min(results[o].values()), o == "adamw"))
            epochs = max(
                1,
                int(
                    np.median(
                        [states[f"{selected}_{route}"]["best_epoch"] for route in meta["folds"]]
                    )
                ),
            )
            labels = np.load(settings["data"] / "labels.npy")
            ids = np.flatnonzero(labels >= 0).tolist()
            state, done = job_train(
                "final_" + selected,
                selected,
                ids,
                [],
                epochs,
                meta,
                cfg,
                settings["data"],
                ck / "final",
                device,
                deadline,
                max_epochs,
            )
            if not done:
                return {"status": "paused_at_checkpoint", "job": "final", "epoch": state["epoch"]}
            output = settings["output"]
            atomic_torch(output / "weights.pt", state["best_model"])
            atomic_json(
                output / "architecture.json",
                dict(
                    version=VERSION,
                    name=cfg["architecture"],
                    terrain_dim=len(meta["terrain_features"]),
                    parameters=sum(
                        p.numel() for p in Ranker(len(meta["terrain_features"])).parameters()
                    ),
                ),
            )
            atomic_json(output / "scaler.json", state["scaler"])
            atomic_json(
                output / "feature_schema.json",
                dict(terrain=meta["terrain_features"], rf_included=False),
            )
            atomic_json(output / "image_preprocessing.json", meta["image_preprocessing"])
            atomic_json(
                output / "inference.json",
                dict(
                    version=VERSION,
                    device="cpu",
                    whole_queue_v7_fallback=True,
                    confidence="uncalibrated; no independent validation",
                ),
            )
            report = dict(
                version=VERSION,
                complete=True,
                synthetic=bool(meta.get("synthetic")),
                selected_optimizer=selected,
                selection_criterion=cfg["selection"],
                route_best_AP=results,
                final_epochs=epochs,
                independent_validation=False,
                promote=False,
                verified_positives=meta["verified_positives"],
                verified_negatives=meta["verified_negatives"],
                unlabeled=meta["unlabeled"],
                pu=meta["pu"],
                final_fit_scope="all verified labels; not held-out predictions",
                fold_history={job: st["history"] for job, st in states.items()},
                environment=environment,
                dataset_signature=signature(meta),
                config=cfg,
                code_hashes=code_signature(),
            )
            # Evaluate stored best fold weights; no selection on a new road inventory.
            rf = np.load(settings["data"] / "frozen_rf.npy")
            images = np.load(settings["data"] / "images.npy", mmap_mode="r")
            terrain = np.load(settings["data"] / "terrain.npy")
            report["fold_metrics"] = {}
            for job, st in states.items():
                route = job.split("_", 1)[1]
                fold = meta["folds"][route]
                ids = np.array(fold["validation"])
                net = Ranker(len(meta["terrain_features"])).to(device)
                net.load_state_dict(st["best_model"])
                metrics, p = evaluate(
                    net,
                    images,
                    scale_features(terrain, st["scaler"]),
                    labels,
                    ids,
                    device,
                    cfg["batch_size"],
                )
                report["fold_metrics"][job] = {
                    **metrics,
                    "verified_validation_sites": len(ids),
                    "rf_AP_historically_exposed": float(
                        average_precision_score(labels[ids], rf[ids])
                    ),
                    "candidate_ids": [rows[i]["candidate_id"] for i in ids],
                    "scores": p.tolist(),
                }
            atomic_json(output / "training_report.json", report)
            atomic_json(
                output / "metadata.json",
                dict(
                    version=VERSION,
                    complete=True,
                    synthetic=bool(meta.get("synthetic")),
                    independent_validation=False,
                    promote=False,
                    dataset_signature=signature(meta),
                    config_signature=signature(cfg),
                    selected_optimizer=selected,
                ),
            )
            names = [
                "weights.pt",
                "architecture.json",
                "scaler.json",
                "feature_schema.json",
                "image_preprocessing.json",
                "inference.json",
                "training_report.json",
                "metadata.json",
                "environment.json",
            ]
            atomic_json(
                output / "ARTIFACT_HASHES.json", {name: sha(output / name) for name in names}
            )
            return {
                "status": "complete",
                "selected_optimizer": selected,
                "synthetic": bool(meta.get("synthetic")),
            }
        finally:
            for s, handler in previous.items():
                signal.signal(s, handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-smoke", action="store_true")
    p.add_argument(
        "--time-budget", type=int, default=int(os.environ.get("V11_TIME_BUDGET_SECONDS", 1200))
    )
    p.add_argument("--reserve", type=int, default=90)
    p.add_argument("--max-epochs-this-invocation", type=int)
    args = p.parse_args()
    print(
        json.dumps(
            train(
                paths(),
                args.cpu_smoke,
                args.time_budget,
                args.reserve,
                args.max_epochs_this_invocation,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
