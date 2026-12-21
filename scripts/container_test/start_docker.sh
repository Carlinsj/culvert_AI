#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_docker_engine
ensure_runtime_directories
docker image inspect "$IMAGE_NAME" >/dev/null 2>&1 || fail "Image $IMAGE_NAME is missing. Run ./scripts/container_test/build_docker.sh first."

if docker container inspect "$CONTAINER_NAME" >/dev/null 2>&1; then
  fail "Container $CONTAINER_NAME already exists. Run ./scripts/container_test/stop_docker.sh first."
fi

docker run --detach \
  --name "$CONTAINER_NAME" \
  --publish "127.0.0.1:${LOCAL_PORT}:8096" \
  --mount "type=bind,src=$REPOSITORY_ROOT/artifacts,dst=/app/artifacts,readonly" \
  --mount "type=bind,src=$REPOSITORY_ROOT/data,dst=/app/data,readonly" \
  --mount "type=bind,src=$REPOSITORY_ROOT/models,dst=/app/models,readonly" \
  --mount "type=bind,src=$REPOSITORY_ROOT/reports,dst=/app/reports,readonly" \
  --mount "type=bind,src=$REPOSITORY_ROOT/output,dst=/app/output" \
  "$IMAGE_NAME" >/dev/null

info "Waiting for http://127.0.0.1:${LOCAL_PORT} ..."
for _ in $(seq 1 30); do
  if curl --silent --fail "http://127.0.0.1:${LOCAL_PORT}/" >/dev/null; then
    info "Culvert AI Docker test is ready at http://127.0.0.1:${LOCAL_PORT}"
    exit 0
  fi
  sleep 1
done

docker logs "$CONTAINER_NAME" >&2 || true
docker rm --force "$CONTAINER_NAME" >/dev/null 2>&1 || true
fail "The container did not become ready within 30 seconds."
