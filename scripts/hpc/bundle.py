#!/usr/bin/env python3
"""Allowlisted ZIP creation, verification and safe import; no network transfers."""

import argparse
import csv
import hashlib
import json
import os
import stat
import sys
import tempfile
import zipfile
import shutil
from pathlib import Path, PurePosixPath

ROOT = Path(os.environ.get("V11_PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
REQUIRED = [
    "scripts/hpc/" + s + ".sh"
    for s in [
        "build_ood_bundle",
        "verify_ood_bundle",
        "prepare_ood_env",
        "check_v11_inputs",
        "train_v11_ood",
        "package_v11_results",
        "import_v11_results",
    ]
] + [
    "src/culvert_ai/v11/train.py",
    "configs/v11/ood.json",
    "configs/v11/requirements-linux.txt",
    "pyproject.toml",
]
RESULTS = {
    "weights.pt",
    "architecture.json",
    "scaler.json",
    "feature_schema.json",
    "image_preprocessing.json",
    "inference.json",
    "training_report.json",
    "metadata.json",
    "environment.json",
    "ARTIFACT_HASHES.json",
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def safe_members(z, max_bytes=268435456):
    infos = z.infolist()
    names = [i.filename for i in infos]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate ZIP members")
    if sum(i.file_size for i in infos) > max_bytes:
        raise ValueError("Archive exceeds allowed expanded size")
    for i in infos:
        p = PurePosixPath(i.filename)
        if (
            p.is_absolute()
            or ".." in p.parts
            or "\\" in i.filename
            or stat.S_ISLNK(i.external_attr >> 16)
        ):
            raise ValueError("Unsafe ZIP member")
    return set(names)


def write_zip(path, files):
    path = Path(path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name, suffix=".tmp")
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for source, name in sorted(files, key=lambda item: item[1]):
                z.write(source, name)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return path


def verify_code(path):
    path = Path(path).expanduser()
    with zipfile.ZipFile(path) as z:
        names = safe_members(z)
        if z.testzip():
            raise ValueError("ZIP CRC failure")
        if not set(REQUIRED) <= names:
            raise ValueError("Missing expected source files: " + str(set(REQUIRED) - names))
        hashes = json.loads(z.read("CODE_HASHES.json"))
        if set(hashes) != names - {"CODE_HASHES.json"}:
            raise ValueError("Unsealed source files")
        for name, h in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != h:
                raise ValueError("Source checksum mismatch")
    print(
        json.dumps(
            dict(zip=str(path), bytes=path.stat().st_size, sha256=sha(path), verified=True),
            indent=2,
        )
    )


def build(path):
    data = Path(os.environ.get("V11_DATA_DIR", ROOT / "data/v11/prepared"))
    if not (data / "dataset.json").exists():
        raise ValueError("Run CPU preparation first: scripts/hpc/prepare_v11_data.py")
    dest = ROOT / "dist/v11"
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(data.iterdir()):
        if p.is_file():
            rows.append(
                dict(
                    relative_path="data/v11/prepared/" + p.name,
                    bytes=p.stat().st_size,
                    source=str(p.resolve()),
                    must_transfer=True,
                    reconstruct_on_hpc=False,
                    sha256=sha(p),
                    permission_status="confirm NYSDOT/PI authorization before upload",
                )
            )
    with (dest / "DATA_TRANSFER.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (dest / "GLOBUS_TRANSFER.tsv").open("w") as f:
        for row in rows:
            f.write(row["source"] + "\t" + row["relative_path"] + "\n")
    datazip = write_zip(
        dest / "culvert_v11_data.zip", [(Path(r["source"]), r["relative_path"]) for r in rows]
    )
    spec = dict(
        files=rows,
        uncompressed_bytes=sum(r["bytes"] for r in rows),
        data_zip_bytes=datazip.stat().st_size,
        data_zip_sha256=sha(datazip),
        data_zip=str(datazip),
        original_imagery_transfer_required=False,
        original_inventory_transfer_required=False,
        vexcel_transfer_required=False,
        permission_verified=False,
        transfer_performed=False,
    )
    (dest / "REQUIRED_DATA.json").write_text(json.dumps(spec, indent=2))
    files = []
    for folder, extensions in [
        ("src", {".py"}),
        ("scripts", {".py", ".sh", ".mjs"}),
        ("staging", {".py", ".js", ".css", ".html"}),
        ("configs/v11", {".json", ".txt", ".md"}),
    ]:
        for p in (ROOT / folder).rglob("*"):
            if (
                p.is_file()
                and p.suffix in extensions
                and not p.is_symlink()
                and "__pycache__" not in p.parts
                and p.name != "v11_active.json"
            ):
                files.append((p, p.relative_to(ROOT).as_posix()))
    for name in [
        "pyproject.toml",
        "README.md",
        "docs/v11_ood.md",
        "tests/test_v11_ood.py",
        "tests/test_v11_inference.py",
    ]:
        p = ROOT / name
        if not p.is_file():
            raise ValueError("Required bundle file missing: " + name)
        files.append((p, name))
    for name in ["DATA_TRANSFER.csv", "GLOBUS_TRANSFER.tsv", "REQUIRED_DATA.json"]:
        files.append((dest / name, "transfer/" + name))
    hashes = {name: sha(p) for p, name in files}
    (dest / "CODE_HASHES.json").write_text(json.dumps(hashes, indent=2))
    files.append((dest / "CODE_HASHES.json", "CODE_HASHES.json"))
    path = write_zip(path, files)
    verify_code(path)
    shutil.copyfile(dest / "REQUIRED_DATA.json", path.with_suffix(".data_manifest.json"))
    print(
        "Separate data ZIP:",
        datazip,
        "bytes:",
        datazip.stat().st_size,
        "; NOT uploaded. Permission remains unverified.",
    )


def package(output, path):
    output = Path(output)
    metadata = json.loads((output / "metadata.json").read_text())
    if not metadata.get("complete"):
        raise ValueError("Training is incomplete; resume before packaging")
    hashes = json.loads((output / "ARTIFACT_HASHES.json").read_text())
    if set(hashes) != RESULTS - {"ARTIFACT_HASHES.json"}:
        raise ValueError("Incomplete result package")
    for name, h in hashes.items():
        if sha(output / name) != h:
            raise ValueError("Result checksum mismatch " + name)
    p = write_zip(path, [(output / name, name) for name in RESULTS])
    print("Results ZIP:", p, "bytes:", p.stat().st_size, "sha256:", sha(p))


def import_results(path, destination=None, allow_smoke=False):
    path = Path(path).expanduser()
    with zipfile.ZipFile(path) as z:
        names = safe_members(z)
        if names != RESULTS:
            raise ValueError("Unexpected or missing result files")
        hashes = json.loads(z.read("ARTIFACT_HASHES.json"))
        if set(hashes) != RESULTS - {"ARTIFACT_HASHES.json"}:
            raise ValueError("Invalid artifact hash manifest")
        for name, h in hashes.items():
            if hashlib.sha256(z.read(name)).hexdigest() != h:
                raise ValueError("Result checksum mismatch: " + name)
        meta = json.loads(z.read("metadata.json"))
        if meta.get("version") != "culvert-v11-ood-1" or not meta.get("complete"):
            raise ValueError("Incompatible model package")
        if meta.get("synthetic") and not allow_smoke:
            raise ValueError("Synthetic smoke model cannot be activated in staging")
        target = (
            Path(destination)
            if destination
            else ROOT / "models/experiments/v11_imports" / sha(path)[:16]
        )
        if target.exists():
            raise FileExistsError("Import destination already exists; nothing overwritten")
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".v11-import-") as tmp:
            for name in names:
                (Path(tmp) / name).write_bytes(z.read(name))
            sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
            from culvert_ai.v11.inference import load_bundle

            load_bundle(Path(tmp))  # weights-only loading, strict architecture/schema validation
            os.replace(tmp, target)
    if not allow_smoke:
        from culvert_ai.v11.common import atomic_json

        atomic_json(
            ROOT / "staging/v11_active.json",
            dict(directory=str(target.resolve()), package_sha256=sha(path), promote=False),
        )
    print("Imported separate experimental model:", target, "; V7 remains default")
    return target


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="cmd", required=True)
    for name in ["build", "verify"]:
        a = s.add_parser(name)
        a.add_argument("zip", nargs="?", default=str(Path.home() / "culvert_v11_code.zip"))
    a = s.add_parser("package")
    a.add_argument(
        "--output", default=os.environ.get("V11_MODEL_OUTPUT", str(ROOT / "runs/v11/output"))
    )
    a.add_argument("--zip", default=str(Path.home() / "culvert_v11_results.zip"))
    a = s.add_parser("import")
    a.add_argument("zip")
    a.add_argument("--destination")
    a.add_argument("--allow-smoke", action="store_true")
    args = p.parse_args()
    if args.cmd == "build":
        build(args.zip)
    elif args.cmd == "verify":
        verify_code(args.zip)
    elif args.cmd == "package":
        package(args.output, args.zip)
    else:
        import_results(args.zip, args.destination, args.allow_smoke)


if __name__ == "__main__":
    main()
