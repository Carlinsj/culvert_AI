#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
# No installs, source downloads, GIS processing, SSH or scheduler submission.
"$V11_PYTHON" -m culvert_ai.v11.check --training
exec "$V11_PYTHON" -m culvert_ai.v11.train --time-budget "${V11_TIME_BUDGET_SECONDS:-1200}" "$@"
