#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_docker_engine
ensure_runtime_directories
info "Building $IMAGE_NAME without copying protected data into the image..."
docker build --file "$REPOSITORY_ROOT/Dockerfile.test" --tag "$IMAGE_NAME" "$REPOSITORY_ROOT"
info "Docker image is ready: $IMAGE_NAME"
