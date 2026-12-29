"""Exercise the research server's real static response path without a socket."""

import io
import json
from unittest.mock import Mock

import pytest

from scripts.serve_feature_staging import Handler, ROOT


@pytest.mark.parametrize("name", ["baseline.geojson", "roads.geojson"])
def test_route209_geojson_is_served_as_original_bytes(name):
    handler = Handler.__new__(Handler)
    handler.path = f"/data/route209/{name}"
    handler.wfile = io.BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()

    handler.do_GET()

    expected = (ROOT / "web/data/route209" / name).read_bytes()
    assert handler.wfile.getvalue() == expected
    assert json.loads(handler.wfile.getvalue())["type"] == "FeatureCollection"
    handler.send_response.assert_called_once_with(200)
    handler.send_header.assert_any_call("Content-Length", str(len(expected)))


def test_api_dictionary_still_serializes_as_json():
    handler = Handler.__new__(Handler)
    handler.wfile = io.BytesIO()
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    handler.respond(200, {"ok": True})
    assert json.loads(handler.wfile.getvalue()) == {"ok": True}
