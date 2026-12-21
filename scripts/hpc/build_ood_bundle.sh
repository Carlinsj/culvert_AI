#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$V11_PYTHON" "$V11_PROJECT_ROOT/scripts/hpc/bundle.py" build "${1:-$HOME/culvert_v11_code.zip}"
