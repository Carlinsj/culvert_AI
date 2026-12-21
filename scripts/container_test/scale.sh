#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command kubectl "Install it with: brew install kubectl"
REPLICAS="${1:-}"
[[ "$REPLICAS" =~ ^[1-9][0-9]*$ ]] || fail "Usage: $0 NUMBER_OF_REPLICAS"
(( REPLICAS <= 10 )) || fail "The local safety limit is 10 replicas."

kubectl scale --context "kind-$CLUSTER_NAME" deployment/culvert-ai --replicas="$REPLICAS"
kubectl rollout status --context "kind-$CLUSTER_NAME" deployment/culvert-ai --timeout=180s
kubectl get pods --context "kind-$CLUSTER_NAME" --selector app=culvert-ai
info "Culvert AI is running with $REPLICAS local test replicas."
