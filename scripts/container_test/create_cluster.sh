#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_docker_engine
require_command kubectl "Install it with: brew install kubectl"
require_command kind "Install it with: brew install kind"
ensure_runtime_directories
docker image inspect "$IMAGE_NAME" >/dev/null 2>&1 || fail "Image $IMAGE_NAME is missing. Run ./scripts/container_test/build_docker.sh first."

GENERATED_CONFIG="$REPOSITORY_ROOT/kubernetes/kind-config.generated.yaml"
sed "s|__REPOSITORY_ROOT__|$REPOSITORY_ROOT|g" \
  "$REPOSITORY_ROOT/kubernetes/kind-config.template.yaml" > "$GENERATED_CONFIG"

if kind get clusters | grep -qx "$CLUSTER_NAME"; then
  fail "Cluster $CLUSTER_NAME already exists. Run ./scripts/container_test/cleanup.sh before recreating it."
fi

info "Creating local Kubernetes cluster $CLUSTER_NAME..."
kind create cluster --name "$CLUSTER_NAME" --config "$GENERATED_CONFIG"
kind load docker-image "$IMAGE_NAME" --name "$CLUSTER_NAME"
kubectl apply --context "kind-$CLUSTER_NAME" --filename "$REPOSITORY_ROOT/kubernetes/culvert-test.yaml"
kubectl rollout status --context "kind-$CLUSTER_NAME" deployment/culvert-ai --timeout=180s
kubectl get pods --context "kind-$CLUSTER_NAME" --selector app=culvert-ai
info "Cluster is ready. Next run: ./scripts/container_test/port_forward.sh"
