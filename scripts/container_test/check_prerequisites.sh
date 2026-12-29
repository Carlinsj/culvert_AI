#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"

require_docker_engine
require_command kubectl "Install it with: brew install kubectl"
require_command kind "Install it with: brew install kind"
require_command curl "curl is included with macOS."
ensure_runtime_directories

info "Docker: $(docker version --format '{{.Server.Version}}')"
info "kubectl: $(kubectl version --client --output=json | python3 -c 'import json,sys; print(json.load(sys.stdin)["clientVersion"]["gitVersion"])')"
info "kind: $(kind version)"
info "All prerequisites are ready."
