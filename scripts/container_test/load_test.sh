#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command curl "curl is included with macOS."
REQUESTS="${1:-200}"
CONCURRENCY="${2:-20}"

[[ "$REQUESTS" =~ ^[1-9][0-9]*$ ]] || fail "Requests must be a positive integer."
[[ "$CONCURRENCY" =~ ^[1-9][0-9]*$ ]] || fail "Concurrency must be a positive integer."
(( REQUESTS <= 10000 )) || fail "The local safety limit is 10,000 requests."
(( CONCURRENCY <= 200 )) || fail "The local safety limit is 200 concurrent requests."

BASE_URL="http://127.0.0.1:${LOCAL_PORT}"
curl --silent --fail "$BASE_URL/" >/dev/null || fail "The application is not reachable at $BASE_URL."

RESULTS_FILE="$(mktemp)"
trap 'rm -f "$RESULTS_FILE"' EXIT
export BASE_URL RESULTS_FILE

info "Sending $REQUESTS requests with concurrency $CONCURRENCY..."
seq 1 "$REQUESTS" | xargs -P "$CONCURRENCY" -I '{}' sh -c \
  'curl --silent --output /dev/null --write-out "%{http_code}\n" "$BASE_URL/api/research/region8-field-campaign" >> "$RESULTS_FILE"'

SUCCESS_COUNT="$(grep -c '^200$' "$RESULTS_FILE" || true)"
FAILURE_COUNT="$((REQUESTS - SUCCESS_COUNT))"
info "Successful requests: $SUCCESS_COUNT"
info "Failed requests: $FAILURE_COUNT"
(( FAILURE_COUNT == 0 )) || fail "One or more load-test requests failed."
