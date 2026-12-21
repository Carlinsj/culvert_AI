#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_command docker "Install Docker Desktop."
if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  docker rm --force "$CONTAINER_NAME" >/dev/null
  info "Removed local test container $CONTAINER_NAME."
else
  info "No $CONTAINER_NAME container exists. Nothing to remove."
fi
