from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def test_test_image_keeps_large_protected_directories_out_of_build_context():
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    for directory in ["artifacts", "data", "models", "reports", "output"]:
        assert directory in ignored

    dockerfile = (ROOT / "Dockerfile.test").read_text()
    assert '"--host", "0.0.0.0"' in dockerfile
    assert "pip install --no-cache-dir ." in dockerfile
    assert "libexpat1" in dockerfile


def test_kubernetes_test_is_local_and_uses_read_only_protected_mounts():
    documents = list(
        yaml.safe_load_all((ROOT / "kubernetes/culvert-test.yaml").read_text())
    )
    deployment, service = documents
    assert deployment["spec"]["replicas"] == 3
    assert service["spec"]["type"] == "ClusterIP"
    container = deployment["spec"]["template"]["spec"]["containers"][0]
    mounts = {mount["name"]: mount for mount in container["volumeMounts"]}
    for protected in ["artifacts", "data", "models", "reports"]:
        assert mounts[protected]["readOnly"] is True
    assert container["imagePullPolicy"] == "Never"


def test_container_helper_scripts_are_bounded_to_named_test_resources():
    common = (ROOT / "scripts/container_test/common.sh").read_text()
    assert 'CLUSTER_NAME="culvert-test"' in common
    assert 'CONTAINER_NAME="culvert-ai-test"' in common
    assert 'IMAGE_NAME="culvert-ai:test"' in common
    load_test = (ROOT / "scripts/container_test/load_test.sh").read_text()
    assert "REQUESTS <= 10000" in load_test
    assert "CONCURRENCY <= 200" in load_test
    scaling = (ROOT / "scripts/container_test/scale.sh").read_text()
    assert "REPLICAS <= 10" in scaling
    verify = (ROOT / "scripts/container_test/verify.sh").read_text()
    assert "start_docker.sh first" in verify


def test_staging_server_has_explicit_container_host_option():
    server = (ROOT / "scripts/serve_feature_staging.py").read_text()
    assert 'parser.add_argument("--host", default="127.0.0.1")' in server
    assert "ThreadingHTTPServer((args.host, args.port), Handler)" in server
