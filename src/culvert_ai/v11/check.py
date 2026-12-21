import argparse
import json
import os
import shutil
import tempfile
from .common import paths, validate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--training", action="store_true")
    args = parser.parse_args()
    p = paths()
    meta, cfg, _ = validate(p["data"], p["config"], require_approval=args.training)
    for name in ("checkpoints", "output"):
        directory = p[name]
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory) as test:
            test.write(b"write-test")
        if args.training and (
            str(directory.resolve()).startswith("/tmp/")
            or str(directory.resolve()).startswith("/var/tmp/")
        ):
            raise ValueError(
                "Checkpoints/output must be persistent across OOD sessions, not node-local temporary storage"
            )
    size = sum(x.stat().st_size for x in p["data"].iterdir() if x.is_file())
    if shutil.disk_usage(p["checkpoints"]).free < 100 * 1024**2:
        raise ValueError("Need at least 100 MiB free for compact checkpoints and outputs")
    if args.training:
        import torch

        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable: allocate your GPU session first")
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
            "torch:",
            torch.__version__,
            "CUDA runtime:",
            torch.version.cuda,
        )
    print(
        json.dumps(
            dict(
                status="inputs_valid",
                sites=meta["sites"],
                positives=meta["verified_positives"],
                negatives=meta["verified_negatives"],
                unlabeled=meta["unlabeled"],
                data_bytes=size,
                checkpoint_storage_reserve_bytes=100 * 1024**2,
                transfer_permission_confirmed=os.environ.get("V11_DATA_APPROVED") == "1",
                gpu_training_completed=False,
            ),
            indent=2,
        )
    )
    if os.environ.get("V11_DATA_APPROVED") != "1":
        print(
            "Transfer permission remains unverified; confirm NYSDOT/PI authorization before uploading derived labels. Training requires V11_DATA_APPROVED=1."
        )


if __name__ == "__main__":
    main()
