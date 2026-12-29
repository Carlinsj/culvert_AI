#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command curl "curl is included with macOS."
BASE_URL="http://127.0.0.1:${LOCAL_PORT}"

check_endpoint() {
  local path="$1"
  local status
  status="$(curl --silent --output /dev/null --write-out '%{http_code}' "$BASE_URL$path" || true)"
  if [[ "$status" == "000" || -z "$status" ]]; then
    fail "Nothing is reachable at $BASE_URL. Run ./scripts/container_test/start_docker.sh first, or start Kubernetes port forwarding."
  fi
  [[ "$status" == "200" ]] || fail "$path returned HTTP $status instead of 200."
  info "$path returned HTTP 200."
}

check_endpoint "/"
check_endpoint "/api/research/region8-field-campaign"
info "Basic web and data checks passed."
