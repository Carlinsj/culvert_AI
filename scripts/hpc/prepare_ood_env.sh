#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
uname -srm
command -v python3
python3 --version
if type module >/dev/null 2>&1; then echo 'Module facility is available; no guessed modules are loaded.'; fi
if [[ "$(uname -s)" != Linux ]]; then echo 'This setup is for Linux HPC. On Mac install configs/v11/requirements-macos.txt for inference.'; exit 2; fi
build="${V11_CUDA_BUILD:-}"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,driver_version --format=csv,noheader || true
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
  major="${driver%%.*}"
  if [[ -z "$build" && "$major" =~ ^[0-9]+$ ]]; then
    if ((major >= 560)); then build=cu126
    elif ((major >= 520)); then build=cu118; fi
  fi
fi
if [[ "$build" != cu118 && "$build" != cu126 ]]; then
 echo 'Cannot establish a compatible NVIDIA build here. Inspect your allocated GPU driver or NYU environment guidance, then rerun with V11_CUDA_BUILD=cu118 (driver >=520) or cu126 (driver >=560).'
 exit 2
fi
base="${V11_BASE_PYTHON:-python3}"
"$base" -c 'import sys; assert (3,10)<=sys.version_info[:2]<=(3,13), "Use Python 3.10–3.13 (3.11 recommended)"'
env_dir="${V11_ENV_DIR:-$V11_PROJECT_ROOT/.venv-v11}"
"$base" -m venv "$env_dir"
"$env_dir/bin/python" -m pip install --upgrade 'pip==25.2'
"$env_dir/bin/python" -m pip install 'torch==2.7.1' --index-url "https://download.pytorch.org/whl/$build"
"$env_dir/bin/python" -m pip install -r "$V11_PROJECT_ROOT/configs/v11/requirements-linux.txt"
"$env_dir/bin/python" -m pip check
"$env_dir/bin/python" -m pip freeze > "$env_dir/environment.lock.txt"
"$env_dir/bin/python" -c 'import torch,numpy,sklearn; print("Prepared:",torch.__version__, "CUDA build:",torch.version.cuda,"NumPy:",numpy.__version__,"sklearn:",sklearn.__version__)'
echo "Environment ready: $env_dir. If using a custom directory, set V11_PYTHON=$env_dir/bin/python in each session."
