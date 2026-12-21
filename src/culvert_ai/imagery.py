"""Bounded public orthoimagery acquisition; no labels enter source selection.

Original NYS four-band tiles are preferred. Rendered map exports are explicitly
RGB, including when an alpha channel is present. All caches live outside Git.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import rasterio
import requests
from pyproj import CRS, Transformer
from rasterio.enums import ColorInterp, Resampling
from rasterio.transform import from_bounds, from_origin
from rasterio.vrt import WarpedVRT
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

NYS_INDEX = "https://orthos.its.ny.gov/arcgis/rest/services/vector/ortho_indexes/MapServer"
NYS_MAP = "https://orthos.its.ny.gov/arcgis/rest/services/wms/Latest/MapServer"
NAIP = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
METRIC_CRS = "EPSG:32618"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def key(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:24]


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def storage_bytes(root: Path) -> int:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file())


@dataclass(frozen=True)
class ImageryConfig:
    workers: int = 2
    retries: int = 3
    timeout_s: int = 45
    max_file_bytes: int = 128 * 1024**2
    max_cache_bytes: int = 2 * 1024**3
    max_extracted_bytes: int = 256 * 1024**2
    contexts_m: tuple[float, ...] = (30.0, 100.0)
    min_year: int = 2020
    min_valid_fraction: float = 0.99

    def __post_init__(self):
        if not 1 <= self.workers <= 4 or not 1 <= self.retries <= 5:
            raise ValueError("Use 1–4 workers and 1–5 attempts")
        if not self.contexts_m or any(not 0 < v <= 200 for v in self.contexts_m):
            raise ValueError("Context side lengths must be in (0, 200] metres")


class PublicImageryClient:
    """Cached metadata, streamed range resume, and bounded HTTP retries."""

    def __init__(self, root: Path, config: ImageryConfig):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.config = config
        self.lock = threading.Lock()
        self.used_bytes = storage_bytes(self.root)
        self.local = threading.local()

    def session(self):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
            self.local.session.headers.update({"User-Agent": "CulvertAI-imagery-research/1.0"})
        return self.local.session

    def reserve(self, count: int):
        with self.lock:
            if self.used_bytes + count > self.config.max_cache_bytes:
                raise ValueError("Configured imagery storage budget exceeded")
            self.used_bytes += count

    def json(self, url, params=None):
        params = {"f": "json", **(params or {})}
        target = self.root / "api" / (key([url, params]) + ".json")
        if target.exists():
            return json.loads(target.read_text())["response"]
        last = None
        for attempt in range(self.config.retries):
            try:
                with self.session().get(url, params=params, timeout=self.config.timeout_s) as r:
                    r.raise_for_status()
                    result = r.json()
                    if "error" in result:
                        raise ValueError(f"ArcGIS error: {result['error']}")
                save_json(
                    target,
                    {
                        "url": url,
                        "params": params,
                        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                        "response": result,
                    },
                )
                return result
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt + 1 < self.config.retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Metadata request failed: {url}: {last}")

    def query(self, url, geometry, *, where="1=1"):
        """Paginated bounding-envelope query; caller performs exact intersection."""
        features = []
        offset = 0
        for _ in range(2000):
            result = self.json(
                url + "/query",
                {
                    "where": where,
                    "geometry": ",".join(map(str, geometry.bounds)),
                    "geometryType": "esriGeometryEnvelope",
                    "inSR": 32618,
                    "outSR": 32618,
                    "spatialRel": "esriSpatialRelIntersects",
                    "outFields": "*",
                    "returnGeometry": "true",
                    "resultOffset": offset,
                    "resultRecordCount": 500,
                    "orderByFields": "OBJECTID",
                },
            )
            page = result.get("features", [])
            features.extend(page)
            if not result.get("exceededTransferLimit"):
                return features
            if not page:
                raise ValueError("Truncated empty ArcGIS page")
            # Some services cap a requested 500-row page at 50; never skip rows.
            offset += len(page)
        raise ValueError("Query exceeded bounded pagination limit")

    def download(self, url: str, target: Path):
        target.parent.mkdir(parents=True, exist_ok=True)
        receipt = target.with_name(target.name + ".http.json")
        partial = target.with_name(target.name + ".part")
        if target.exists() and receipt.exists():
            saved = json.loads(receipt.read_text())
            if saved.get("complete") and saved["url"] == url and digest(target) == saved["sha256"]:
                return saved
            raise ValueError(f"Cache integrity mismatch: {target}")
        last = None
        for attempt in range(self.config.retries):
            start = partial.stat().st_size if partial.exists() else 0
            saved = json.loads(receipt.read_text()) if receipt.exists() else {}
            # A partial file without a matching source validator must restart.
            validator = saved.get("etag") or saved.get("last_modified")
            if start and (saved.get("url") != url or not validator):
                partial.unlink()
                self.reserve(-start)
                start = 0
            headers = {"Accept-Encoding": "identity"}
            if start:
                headers.update({"Range": f"bytes={start}-", "If-Range": validator})
            try:
                with self.session().get(
                    url, headers=headers, stream=True, timeout=self.config.timeout_s
                ) as r:
                    if r.status_code == 416 and start:
                        partial.unlink()
                        self.reserve(-start)
                        raise requests.RequestException("Restart after unsatisfiable range")
                    r.raise_for_status()
                    if r.status_code == 206:
                        match = re.fullmatch(
                            r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", "")
                        )
                        if not match or int(match[1]) != start:
                            raise ValueError("Incorrect resume Content-Range")
                        total = int(match[3])
                        if (
                            start
                            and (r.headers.get("ETag") or r.headers.get("Last-Modified"))
                            != validator
                        ):
                            raise ValueError("Source validator changed during resumed transfer")
                    else:
                        if r.status_code != 200:
                            raise ValueError(f"Unexpected download status {r.status_code}")
                        if start:
                            self.reserve(-start)
                        start = 0  # Server ignored Range: replace, never append.
                        total = int(r.headers.get("Content-Length", 0))
                    if total > self.config.max_file_bytes:
                        raise ValueError("Source tile exceeds per-file download limit")
                    info = {
                        "url": url,
                        "complete": False,
                        "etag": r.headers.get("ETag"),
                        "last_modified": r.headers.get("Last-Modified"),
                        "expected_bytes": total,
                        "retrieved_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    save_json(receipt, info)
                    count = start
                    with partial.open("ab" if start else "wb") as stream:
                        for chunk in r.iter_content(256 * 1024):
                            if count + len(chunk) > self.config.max_file_bytes:
                                raise ValueError("Streaming source exceeded per-file limit")
                            self.reserve(len(chunk))
                            stream.write(chunk)
                            count += len(chunk)
                    if total and count != total:
                        raise requests.RequestException(f"Truncated download: {count}/{total}")
                    info.update(complete=True, bytes=count, sha256=digest(partial))
                    partial.replace(target)
                    save_json(receipt, info)
                    return info
            except (requests.RequestException, ValueError) as exc:
                last = exc
                if attempt + 1 < self.config.retries:
                    time.sleep(min(2**attempt, 8))
        raise RuntimeError(f"Download failed: {url}: {last}")


def index_polygon(feature):
    # ArcGIS rings can include holes. Symmetric difference preserves even/odd nesting.
    shape = Polygon()
    for ring in feature.get("geometry", {}).get("rings", []):
        shape = shape.symmetric_difference(Polygon(ring).buffer(0))
    return shape


def layer_priority(layer):
    name = layer["name"]
    year = 2000 + int(re.search(r"ind(\d{2})", name)[1])
    resolution = 0.1524 if "half_ft" in name else 0.3048 if "one_ft" in name else 0.6096
    # Same-year standard collection before explicitly summer/leaf-on collection.
    return (-year, "summer" in name, resolution, layer["id"])


def discover_nys(client, sites, corridors):
    """Discover source tiles from candidate footprints, never from label coordinates."""
    margin = max(client.config.contexts_m) / 2 + 2
    footprints = {
        str(row.physical_site_id): box(
            row.geometry.x - margin,
            row.geometry.y - margin,
            row.geometry.x + margin,
            row.geometry.y + margin,
        )
        for row in sites.itertuples()
    }
    needed = set(footprints)
    assignments, sources, errors = {}, {}, []
    catalog = client.json(NYS_INDEX)
    layers = [
        layer
        for layer in catalog["layers"]
        if re.search(r"ind\d{2}", layer["name"])
        and "4bd" in layer["name"]
        and -layer_priority(layer)[0] >= client.config.min_year
    ]
    for layer in sorted(layers, key=layer_priority):
        if not needed:
            break
        features = {}
        for road in corridors.geometry:
            scope = road.buffer(margin)
            if not any(scope.intersects(footprints[s]) for s in needed):
                continue
            try:
                for feature in client.query(f"{NYS_INDEX}/{layer['id']}", scope):
                    features[feature["attributes"]["OBJECTID"]] = feature
            except (RuntimeError, ValueError) as exc:
                errors.append({"layer": layer["name"], "error": str(exc)})
        shapes = {oid: index_polygon(f) for oid, f in features.items()}
        for site_id in sorted(needed):
            hits = [oid for oid, shape in shapes.items() if shape.intersects(footprints[site_id])]
            if not hits or not unary_union([shapes[oid] for oid in hits]).covers(
                footprints[site_id]
            ):
                continue
            selected = []
            for oid in hits:
                f = features[oid]
                url = f["attributes"].get("DIRECT_DL")
                if not url or not url.startswith("https://"):
                    break
                source_id = key(url)
                selected.append(source_id)
                sources[source_id] = {
                    "source_id": source_id,
                    "url": url,
                    "kind": "nys_original_four_band",
                    "year": -layer_priority(layer)[0],
                    "year_basis": "official_index_layer",
                    "layer_name": layer["name"],
                    "index_layer_url": f"{NYS_INDEX}/{layer['id']}",
                    "index_feature": f,
                    "summer_collection": "summer" in layer["name"],
                }
            else:
                assignments[site_id] = selected
        needed -= assignments.keys()
    used = {source for selection in assignments.values() for source in selection}
    return assignments, {k: v for k, v in sources.items() if k in used}, errors


def acquisition_metadata(folder):
    dates = []
    for path in folder.glob("*.xml"):
        try:
            tree = ElementTree.parse(path)
            for node in (
                tree.findall(".//idinfo/timeperd/timeinfo//caldate")
                + tree.findall(".//idinfo/timeperd/timeinfo//begdate")
                + tree.findall(".//idinfo/timeperd/timeinfo//enddate")
            ):
                if node.text:
                    dates.append(node.text.strip())
        except ElementTree.ParseError:
            continue
    return {
        "acquisition_dates_or_range": sorted(set(dates)),
        "date_basis": "source XML time-period metadata; may describe project rather than tile flight",
    }


def inspect_raster(path):
    with rasterio.open(path) as src:
        if not src.crs:
            raise ValueError("Original imagery has no CRS")
        crs = CRS(src.crs)
        unit_factor = crs.axis_info[0].unit_conversion_factor if crs.is_projected else None
        if not unit_factor:
            raise ValueError("Expected projected original orthoimagery")
        spectral = [i + 1 for i, c in enumerate(src.colorinterp) if c.name != "alpha"]
        return {
            "path": str(path.resolve()),
            "sha256": digest(path),
            "crs": src.crs.to_string(),
            "crs_wkt": src.crs.to_wkt(),
            "transform": list(src.transform)[:6],
            "bounds": list(src.bounds),
            "width": src.width,
            "height": src.height,
            "bands": src.count,
            "spectral_bands": spectral,
            "color_interpretation": [v.name for v in src.colorinterp],
            "band_descriptions": list(src.descriptions),
            "dtype": src.dtypes[0],
            "pixel_scale_native": list(src.res),
            "native_resolution_m": [abs(v * unit_factor) for v in src.res],
            "nodata": src.nodata,
            "compression": str(src.compression),
            "source_tags": src.tags(),
        }


def fetch_original(client, source):
    folder = client.root / "sources" / source["source_id"]
    folder.mkdir(parents=True, exist_ok=True)
    metadata_path = folder / "source.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if digest(Path(metadata["raster"]["path"])) != metadata["raster"]["sha256"]:
            raise ValueError("Cached original raster hash mismatch")
        return metadata
    archive = folder / "original.zip"
    receipt = client.download(source["url"], archive)
    with zipfile.ZipFile(archive) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        if sum(m.file_size for m in members) > client.config.max_extracted_bytes:
            raise ValueError("Archive exceeds extraction-size limit")
        for member in members:
            # Preserve support files, but never execute or extract archive paths.
            name = Path(member.filename).name
            if name != member.filename or name in {"source.json", "original.zip"}:
                raise ValueError("Unexpected archive path")
            destination = folder / name
            if destination.exists() and destination.stat().st_size == member.file_size:
                continue
            temporary = destination.with_name(name + ".extracting")
            client.reserve(member.file_size)
            with z.open(member) as incoming, temporary.open("wb") as output:
                for chunk in iter(lambda: incoming.read(256 * 1024), b""):
                    output.write(chunk)
            temporary.replace(destination)
    rasters = [p for p in folder.iterdir() if p.suffix.lower() in {".jp2", ".tif", ".tiff"}]
    if len(rasters) != 1:
        raise ValueError("Expected exactly one original raster per tile archive")
    raster = inspect_raster(rasters[0])
    if len(raster["spectral_bands"]) != 4:
        raise ValueError("Indexed four-band source did not supply four spectral bands")
    metadata = {
        **source,
        "http": receipt,
        "raster": raster,
        **acquisition_metadata(folder),
        "is_original": True,
        "is_rendered": False,
        "multispectral": True,
        "quality_note": "Original source; clouds, shadows and obscured inlets require visual review",
    }
    save_json(metadata_path, metadata)
    return metadata


def fetch_sources(client, sources, progress=print):
    ready, failures = {}, {}
    with ThreadPoolExecutor(max_workers=client.config.workers) as pool:
        futures = {
            pool.submit(fetch_original, client, source): sid for sid, source in sources.items()
        }
        for future in as_completed(futures):
            sid = futures[future]
            try:
                ready[sid] = future.result()
                progress(f"Source ready {len(ready)}/{len(sources)}: {sources[sid]['layer_name']}")
            except Exception as exc:
                failures[sid] = str(exc)
                progress(f"Source failure {sid}: {exc}")
    return ready, failures


def fetch_export(client, point, provider, year=None):
    """Shared 256 m cells plus patch margins; georeference from returned extent."""
    padding = max(client.config.contexts_m) / 2 + 2
    x, y = math.floor(point.x / 256) * 256, math.floor(point.y / 256) * 256
    bounds = [x - padding, y - padding, x + 256 + padding, y + 256 + padding]
    base = NYS_MAP if provider == "nys_render" else NAIP
    service = client.json(base)
    resolution = 0.3048 if provider == "nys_render" else 0.6
    attribution = []
    if provider == "naip":
        attribution = client.query(NAIP, box(*bounds), where="Category=1")
        if not attribution:
            raise ValueError("NAIP catalog reports no coverage")
        year = max(f["attributes"].get("Year") or 0 for f in attribution) or None
        attribution = [f for f in attribution if f["attributes"].get("Year") == year]
        values = [
            f["attributes"].get("resolution_value")
            for f in attribution
            if str(f["attributes"].get("resolution_units") or "").lower()
            in {"m", "meter", "meters"}
        ]
        resolution = max([float(v) for v in values if v] or [0.6])
    size = math.ceil((bounds[2] - bounds[0]) / resolution)
    if size > min(service.get("maxImageWidth", 4000), service.get("maxImageHeight", 4000)):
        raise ValueError("Export exceeds advertised service image limit")
    params = {
        "bbox": ",".join(map(str, bounds)),
        "bboxSR": 32618,
        "imageSR": 32618,
        "size": f"{size},{size}",
        "format": "tiff",
    }
    if provider == "nys_render":
        matching_layers = [v for v in service.get("layers", []) if v["name"] == str(year)]
        if matching_layers:
            params["layers"] = f"show:{matching_layers[0]['id']}"
        else:
            year = None  # Do not infer a rendered pixel's year from an unrelated index.
        operation = "/export"
    else:
        params.update(
            {
                "bandIds": "0,1,2,3",
                "pixelType": "U8",
                "renderingRule": json.dumps({"rasterFunction": "None"}),
                "mosaicRule": json.dumps(
                    {
                        "mosaicMethod": "esriMosaicLockRaster",
                        "lockRasterIds": [f["attributes"]["OBJECTID"] for f in attribution],
                    }
                ),
            }
        )
        operation = "/exportImage"
    sid = key([base, params])
    folder = client.root / "sources" / sid
    folder.mkdir(parents=True, exist_ok=True)
    saved = folder / "source.json"
    if saved.exists():
        metadata = json.loads(saved.read_text())
        if digest(Path(metadata["raster"]["path"])) != metadata["raster"]["sha256"]:
            raise ValueError("Cached export hash mismatch")
        return metadata
    result = client.json(base + operation, params)
    if not result.get("href") or not result.get("extent"):
        raise ValueError("Export omitted image or georeferencing metadata")
    extent = result["extent"]
    wkid = extent["spatialReference"].get("latestWkid", extent["spatialReference"].get("wkid"))
    if wkid != 32618:
        raise ValueError("Service returned an unexpected export CRS")
    raw = folder / "export.tif"
    client.download(result["href"], raw)
    georeferenced = folder / "georeferenced.tif"
    with rasterio.open(raw) as src:
        if (src.width, src.height) != (result["width"], result["height"]):
            raise ValueError("Export dimensions disagree with metadata")
        bands = min(3, src.count) if provider == "nys_render" else src.count
        if bands != (3 if provider == "nys_render" else 4):
            raise ValueError("Unexpected exported spectral band count")
        if provider == "naip" and ColorInterp.alpha in src.colorinterp:
            raise ValueError("NAIP returned transparency instead of four spectral bands")
        profile = {
            "driver": "GTiff",
            "width": src.width,
            "height": src.height,
            "count": bands,
            "dtype": src.dtypes[0],
            "crs": METRIC_CRS,
            "transform": from_bounds(
                *(extent[k] for k in ("xmin", "ymin", "xmax", "ymax")), src.width, src.height
            ),
            "compress": "deflate",
            "tiled": True,
        }
        with rasterio.open(georeferenced, "w", **profile) as dst:
            dst.colorinterp = tuple(
                [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
                + ([ColorInterp.undefined] if bands == 4 else [])
            )
            for _, window in dst.block_windows(1):
                data = src.read(list(range(1, bands + 1)), window=window)
                dst.write(data, window=window)
                valid = np.any(data != 0, axis=0)
                if provider == "nys_render":
                    valid &= src.dataset_mask(window=window) != 0
                dst.write_mask(valid.astype("uint8") * 255, window=window)
    with rasterio.open(georeferenced) as check:
        preview = check.read(out_shape=(check.count, 64, 64), masked=True)
        if np.ma.getmaskarray(preview).mean() > 0.01 or float(preview.std()) <= 1:
            raise ValueError("Export has missing coverage or constant pixels; try fallback")
    metadata = {
        "source_id": sid,
        "url": base + operation,
        "kind": provider,
        "year": year,
        "year_basis": "locked_catalog_or_explicit_year_layer" if year else "unknown",
        "export_request": params,
        "export_response": result,
        "catalog_features": attribution,
        "is_original": False,
        "is_rendered": provider == "nys_render",
        "multispectral": provider == "naip",
        "raster": inspect_raster(georeferenced),
        "acquisition_dates_or_range": [
            f["attributes"].get("acquisition_date") for f in attribution
        ],
        "quality_note": "Bounded service export; RGB render"
        if provider == "nys_render"
        else "Four-band processed image-service export with None rendering rule",
    }
    save_json(saved, metadata)
    return metadata


def extract_patch(sources, point, side_m, destination, min_valid_fraction=0.99):
    """Reproject only a small VRT window. Preserve all source spectral bands."""
    band_counts = {len(s["raster"]["spectral_bands"]) for s in sources}
    if len(band_counts) != 1:
        raise ValueError("Cannot mix RGB and multispectral tiles in one patch")
    bands = band_counts.pop()
    resolution = max(max(s["raster"]["native_resolution_m"]) for s in sources)
    width = math.ceil(side_m / resolution)
    if width > 2048:
        raise ValueError("Patch exceeds memory-bounded pixel dimensions")
    actual_side = width * resolution
    affine = from_origin(
        point.x - actual_side / 2, point.y + actual_side / 2, resolution, resolution
    )
    signature = key(
        {
            "sources": [s["raster"]["sha256"] for s in sources],
            "point": [point.x, point.y],
            "side": side_m,
            "resolution": resolution,
            "version": 2,
        }
    )
    sidecar = destination.with_suffix(".json")
    if sidecar.exists() and destination.exists():
        info = json.loads(sidecar.read_text())
        if info["signature"] == signature and digest(destination) == info["sha256"]:
            return info
        raise ValueError("Patch cache key or hash mismatch; use a new output version")
    output = np.zeros((bands, width, width), dtype=sources[0]["raster"]["dtype"])
    covered = np.zeros((width, width), dtype=bool)
    with rasterio.Env(GDAL_CACHEMAX=64 * 1024**2, GDAL_NUM_THREADS="1", OPJ_NUM_THREADS="1"):
        for source in sources:
            with rasterio.open(source["raster"]["path"]) as src:
                with WarpedVRT(
                    src,
                    crs=METRIC_CRS,
                    transform=affine,
                    width=width,
                    height=width,
                    resampling=Resampling.bilinear,
                    nodata=0,
                ) as vrt:
                    # Warp fills uncovered pixels with zero. Avoid asking GDAL for
                    # separate per-band masks, which repeatedly decodes JP2 data.
                    data = vrt.read(source["raster"]["spectral_bands"])
                    valid = np.any(data != 0, axis=0)
                    use = valid & ~covered
                    output[:, use] = data[:, use]
                    covered |= valid
    fraction = float(covered.mean())
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp.tif")
    with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
        with rasterio.open(
            temporary,
            "w",
            driver="GTiff",
            width=width,
            height=width,
            count=bands,
            dtype=output.dtype,
            crs=METRIC_CRS,
            transform=affine,
            compress="deflate",
            tiled=True,
        ) as dst:
            dst.colorinterp = tuple(
                [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
                + ([ColorInterp.undefined] if bands == 4 else [])
            )
            dst.write(output)
            dst.write_mask(covered.astype("uint8") * 255)
            dst.update_tags(
                source_ids=json.dumps([s["source_id"] for s in sources]),
                requested_side_m=side_m,
                resampling="bilinear",
                original_multispectral=str(bands == 4),
            )
    temporary.replace(destination)
    valid_values = output[:, covered]
    standard_deviation = (
        [float(v) for v in valid_values.std(axis=1)] if valid_values.size else [0.0] * bands
    )
    usable = fraction >= min_valid_fraction and max(standard_deviation) > 1
    info = {
        "signature": signature,
        "path": str(destination.resolve()),
        "sha256": digest(destination),
        "requested_side_m": side_m,
        "actual_side_m": actual_side,
        "crs": METRIC_CRS,
        "transform": list(affine)[:6],
        "bounds": list(rasterio.transform.array_bounds(width, width, affine)),
        "resolution_m": resolution,
        "width": width,
        "height": width,
        "bands": bands,
        "source_ids": [s["source_id"] for s in sources],
        "source_urls": [s["url"] for s in sources],
        "acquisition_years": sorted({s["year"] for s in sources if s["year"]}),
        "is_rendered": any(s["is_rendered"] for s in sources),
        "multispectral": bands == 4,
        "valid_fraction": fraction,
        "band_standard_deviation": standard_deviation,
        "usable": usable,
        "status": "ready" if usable else "unusable_coverage_or_constant_pixels",
        "quality_limitations": "No automatic cloud, shadow, canopy or inlet-visibility certification",
        "resampling": "bilinear",
        "center_roundtrip_error_m": float(
            math.hypot(
                (affine * (width / 2, width / 2))[0] - point.x,
                (affine * (width / 2, width / 2))[1] - point.y,
            )
        ),
    }
    save_json(sidecar, info)
    return info


def alignment_checks(sites, corridors, dem_path):
    roads = corridors.to_crs(METRIC_CRS).geometry.union_all()
    rows = []
    with rasterio.open(dem_path) as dem:
        to_dem = Transformer.from_crs(METRIC_CRS, dem.crs, always_xy=True)
        for site in sites.itertuples():
            x, y = to_dem.transform(site.geometry.x, site.geometry.y)
            value = next(dem.sample([(x, y)], masked=True))
            valid = not np.ma.getmaskarray(value).any() and bool(np.isfinite(value.data).all())
            distance = site.geometry.distance(roads)
            rows.append(
                {
                    "physical_site_id": site.physical_site_id,
                    "road_distance_m": distance,
                    "dem_valid_at_center": valid,
                    "dem_elevation_m": float(value[0]) if valid else None,
                    "dem_crs": dem.crs.to_string(),
                    "dem_resolution": list(dem.res),
                    "coordinate_alignment_pass": bool(valid and distance <= 2),
                    "limitation": "Georeferencing consistency, not independent survey accuracy",
                }
            )
    return rows
