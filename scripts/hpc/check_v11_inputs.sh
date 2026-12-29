#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
"$V11_PYTHON" -m culvert_ai.v11.check "$@"
