#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
if [[ $# -lt 1 ]]; then echo 'Usage: bash scripts/hpc/import_v11_results.sh downloaded_results.zip'; exit 2; fi
"$V11_PYTHON" "$V11_PROJECT_ROOT/scripts/hpc/bundle.py" import "$@"
