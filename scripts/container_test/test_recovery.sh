#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command kubectl "Install it with: brew install kubectl"
POD="$(kubectl get pods --context "kind-$CLUSTER_NAME" --selector app=culvert-ai --output jsonpath='{.items[0].metadata.name}')"
[[ -n "$POD" ]] || fail "No Culvert AI pod was found."

info "Deleting test pod $POD so Kubernetes can replace it..."
kubectl delete pod --context "kind-$CLUSTER_NAME" "$POD"
kubectl rollout status --context "kind-$CLUSTER_NAME" deployment/culvert-ai --timeout=180s
kubectl get pods --context "kind-$CLUSTER_NAME" --selector app=culvert-ai
info "Recovery test passed: the deployment returned to its requested replica count."
