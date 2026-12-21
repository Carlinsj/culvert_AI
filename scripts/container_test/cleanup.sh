#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command docker "Install Docker Desktop."
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  docker rm --force "$CONTAINER_NAME" >/dev/null
  info "Removed Docker test container."
fi

if command -v kind >/dev/null 2>&1 && kind get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
  kind delete cluster --name "$CLUSTER_NAME"
  info "Deleted Kubernetes test cluster $CLUSTER_NAME."
fi

rm -f "$REPOSITORY_ROOT/kubernetes/kind-config.generated.yaml"
info "Cleanup complete. Source data, reports, models, and outputs were not deleted."
