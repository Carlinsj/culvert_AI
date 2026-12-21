#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPOSITORY_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
CLUSTER_NAME="culvert-test"
IMAGE_NAME="culvert-ai:test"
CONTAINER_NAME="culvert-ai-test"
LOCAL_PORT="${CULVERT_TEST_PORT:-8096}"

info() {
  printf '[culvert-test] %s\n' "$*"
}

fail() {
  printf '[culvert-test] ERROR: %s\n' "$*" >&2
  exit 1
}

require_command() {
  command -v "$1" >/dev/null 2>&1 || fail "$1 is not installed. $2"
}

require_docker_engine() {
  require_command docker "Install and open Docker Desktop."
  docker info >/dev/null 2>&1 || fail "Docker Desktop is installed but not running. Open it and wait for the engine to start."
}

ensure_runtime_directories() {
  local directory
  for directory in artifacts data models reports output; do
    [[ -d "$REPOSITORY_ROOT/$directory" ]] || fail "Missing required directory: $REPOSITORY_ROOT/$directory"
  done
}
