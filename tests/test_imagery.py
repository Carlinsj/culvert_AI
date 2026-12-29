from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from rasterio.enums import ColorInterp
from shapely.geometry import LineString, Point, box, mapping

from culvert_ai.imagery import (
    ImageryConfig,
    PublicImageryClient,
    digest,
    discover_nys,
    extract_patch,
    fetch_export,
    inspect_raster,
    save_json,
)
from scripts.download_aerial_imagery import load_sites, pilot_sites, V7, LABELS, QUARANTINE


class Response:
    def __init__(self, data, status=200, headers=None):
        self.data, self.status_code = data, status
        self.headers = headers or {"Content-Length": str(len(data)), "ETag": '"v1"'}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def raise_for_status(self):
        assert self.status_code in (200, 206)

    def iter_content(self, _):
        yield self.data


class Session:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.headers_seen = []

    def get(self, _, **kwargs):
        self.headers_seen.append(kwargs.get("headers"))
        return next(self.responses)


def test_truncated_transfer_resumes_and_cache_reuses_without_network(tmp_path, monkeypatch):
    client = PublicImageryClient(tmp_path, ImageryConfig(retries=2))
    session = Session(
        [
            Response(b"1234", headers={"Content-Length": "10", "ETag": '"v1"'}),
            Response(b"567890", 206, {"Content-Range": "bytes 4-9/10", "ETag": '"v1"'}),
        ]
    )
    client.local.session = session
    monkeypatch.setattr("culvert_ai.imagery.time.sleep", lambda _: None)
    target = tmp_path / "tile.zip"
    receipt = client.download("https://example.test/tile.zip", target)
    assert target.read_bytes() == b"1234567890"
    assert session.headers_seen[1]["Range"] == "bytes=4-"
    assert session.headers_seen[1]["If-Range"] == '"v1"'
    assert receipt["sha256"] == digest(target)
    assert client.download("https://example.test/tile.zip", target) == receipt
    assert len(session.headers_seen) == 2


def test_server_ignoring_range_replaces_instead_of_appending(tmp_path):
    client = PublicImageryClient(tmp_path, ImageryConfig(retries=1))
    target = tmp_path / "tile.zip"
    target.with_name("tile.zip.part").write_bytes(b"old")
    save_json(
        target.with_name("tile.zip.http.json"), {"url": "https://example.test/tile", "etag": '"v1"'}
    )
    client.local.session = Session([Response(b"replacement")])
    client.download("https://example.test/tile", target)
    assert target.read_bytes() == b"replacement"


def test_malformed_range_and_size_limit_never_mark_complete(tmp_path):
    client = PublicImageryClient(tmp_path, ImageryConfig(retries=1, max_file_bytes=10))
    client.local.session = Session([Response(b"oops", 206, {"Content-Range": "bytes 5-8/9"})])
    with pytest.raises(RuntimeError, match="Content-Range"):
        client.download("https://example.test/tile", tmp_path / "a")
    client.local.session = Session([Response(b"too large body")])
    with pytest.raises(RuntimeError, match="limit"):
        client.download("https://example.test/tile", tmp_path / "b")
    assert not (tmp_path / "a").exists() and not (tmp_path / "b").exists()


def source_raster(path, x=500000, bands=4):
    y, xindex = np.indices((200, 200))
    a = np.stack([(20 + xindex + y + b * 10) % 230 + 1 for b in range(bands)]).astype("uint8")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=200,
        width=200,
        count=bands,
        dtype="uint8",
        crs="EPSG:32618",
        transform=from_origin(x, 4660100, 0.5, 0.5),
    ) as dst:
        dst.colorinterp = tuple(
            [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
            + ([ColorInterp.undefined] if bands == 4 else [])
        )
        dst.write(a)
    return {
        "source_id": path.stem,
        "url": "https://example.test/" + path.name,
        "year": 2025,
        "raster": inspect_raster(path),
        "is_rendered": False,
    }


def test_four_band_patch_preserves_center_scale_and_detects_missing_coverage(tmp_path):
    source = source_raster(tmp_path / "source.tif")
    center = Point(500050, 4660050)
    result = extract_patch([source], center, 30, tmp_path / "patch.tif")
    assert result["usable"] and result["bands"] == 4
    assert result["resolution_m"] == 0.5 and result["actual_side_m"] == 30
    assert result["center_roundtrip_error_m"] == 0
    with rasterio.open(result["path"]) as patch:
        assert patch.bounds == (500035, 4660035, 500065, 4660065)
        assert patch.colorinterp[3] == ColorInterp.undefined
    assert len(inspect_raster(Path(result["path"]))["spectral_bands"]) == 4
    assert extract_patch([source], center, 30, tmp_path / "patch.tif") == result
    partial = extract_patch([source], Point(500005, 4660050), 30, tmp_path / "partial.tif")
    assert not partial["usable"] and 0 < partial["valid_fraction"] < 0.99


def test_patch_crossing_tile_boundary_uses_both_originals(tmp_path):
    left = source_raster(tmp_path / "left.tif")
    right = source_raster(tmp_path / "right.tif", x=500100)
    center = Point(500100, 4660050)
    info = extract_patch([left, right], center, 30, tmp_path / "joined.tif")
    assert info["usable"] and info["valid_fraction"] == 1
    assert len(info["source_ids"]) == 2


def test_discovery_shares_tile_and_ignores_nonintersecting_tile():
    sites = gpd.GeoDataFrame(
        {"physical_site_id": ["a", "b"]}, geometry=[Point(100, 100), Point(110, 100)], crs=32618
    )
    roads = gpd.GeoDataFrame(geometry=[LineString([(0, 100), (200, 100)])], crs=32618)

    def feature(oid, shape):
        return {
            "attributes": {"OBJECTID": oid, "DIRECT_DL": f"https://example.test/{oid}.zip"},
            "geometry": {"rings": mapping(shape)["coordinates"]},
        }

    class Client:
        config = ImageryConfig()

        def json(self, _):
            return {"layers": [{"id": 2, "name": "ind25e_half_ft_4bd"}]}

        def query(self, *_):
            return [feature(1, box(0, 0, 200, 200)), feature(2, box(1000, 1000, 2000, 2000))]

    assignments, sources, errors = discover_nys(Client(), sites, roads)
    assert not errors and len(sources) == 1
    assert assignments["a"] == assignments["b"]


def test_catalog_pagination_advances_by_returned_count(tmp_path, monkeypatch):
    client = PublicImageryClient(tmp_path, ImageryConfig())
    offsets = []

    def response(_, params):
        offsets.append(params["resultOffset"])
        return {
            "features": [{"attributes": {"OBJECTID": len(offsets)}}],
            "exceededTransferLimit": len(offsets) == 1,
        }

    monkeypatch.setattr(client, "json", response)
    result = client.query("https://example.test/ImageServer", box(0, 0, 1, 1))
    assert offsets == [0, 1] and len(result) == 2


def test_rendered_rgba_export_is_only_three_spectral_bands(tmp_path):
    raw = tmp_path / "input.tif"
    source_raster(raw, bands=4)
    with rasterio.open(raw, "r+") as rgba:
        rgba.colorinterp = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha)

    class Client:
        root = tmp_path
        config = ImageryConfig()

        def json(self, url, params=None):
            if url.endswith("/export"):
                return {
                    "href": "https://example.test/render",
                    "width": 200,
                    "height": 200,
                    "extent": {
                        "xmin": 500000,
                        "ymin": 4660000,
                        "xmax": 500100,
                        "ymax": 4660100,
                        "spatialReference": {"wkid": 32618},
                    },
                }
            return {"layers": [{"id": 0, "name": "2025"}]}

        def download(self, _, path):
            path.write_bytes(raw.read_bytes())

    metadata = fetch_export(Client(), Point(500050, 4660050), "nys_render", 2025)
    assert metadata["is_rendered"] and not metadata["is_original"]
    assert not metadata["multispectral"] and metadata["raster"]["bands"] == 3
    assert metadata["raster"]["bounds"] == [500000, 4660000, 500100, 4660100]
    assert metadata["export_request"]["layers"] == "show:0"


def test_existing_candidate_coordinates_and_quarantine_are_preserved():
    sites = load_sites(V7, LABELS, QUARANTINE)
    original = gpd.read_parquet(V7).set_index("candidate_id")
    assert len(sites) == 142
    assert sites.label.eq(1).sum() == 25 and sites.label.eq(0).sum() == 92
    assert sites.quarantined.sum() == 3
    assert not sites.loc[sites.quarantined, "label_eligible"].any()
    assert all(
        row.geometry.equals(original.loc[row.candidate_id].geometry) for row in sites.itertuples()
    )
    pilot = pilot_sites(sites)
    changed_labels = sites.copy()
    changed_labels["label"] = 1 - changed_labels.label
    assert pilot.physical_site_id.tolist() == pilot_sites(changed_labels).physical_site_id.tolist()
    assert len(pilot) == 4 and set(pilot.route) == {"NY214", "NY28"}
