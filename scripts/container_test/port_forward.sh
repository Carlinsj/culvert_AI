#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command kubectl "Install it with: brew install kubectl"
info "Forwarding http://127.0.0.1:${LOCAL_PORT} to the Kubernetes service."
info "Keep this terminal open. Press Control-C to stop forwarding."
kubectl port-forward --context "kind-$CLUSTER_NAME" service/culvert-ai "${LOCAL_PORT}:80"
