#!/usr/bin/env bash
set -euo pipefail
V11_PROJECT_ROOT="${V11_PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export V11_PROJECT_ROOT
export PYTHONPATH="$V11_PROJECT_ROOT/src:$V11_PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"
if [[ -z "${V11_PYTHON:-}" ]]; then
  if [[ -x "$V11_PROJECT_ROOT/.venv-v11/bin/python" ]]; then V11_PYTHON="$V11_PROJECT_ROOT/.venv-v11/bin/python"
  elif [[ -x "$V11_PROJECT_ROOT/.venv/bin/python" ]]; then V11_PYTHON="$V11_PROJECT_ROOT/.venv/bin/python"
  else V11_PYTHON="python3"; fi
fi
export V11_PYTHON
