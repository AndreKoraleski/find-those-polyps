# shellcheck shell=bash
# Prepares the locked environment of the repository on any host, x86_64 or aarch64.
# Source it from the repository root after setting:
#   FTP_SCRATCH  fast disk for uv, its Python and the virtual environment
#   FTP_DATA     data root of the benchmark (datasets, weights)
: "${FTP_SCRATCH:?set FTP_SCRATCH}" "${FTP_DATA:?set FTP_DATA}"
mkdir -p "$FTP_SCRATCH" "$FTP_DATA"
export PATH="$HOME/.local/bin:$FTP_SCRATCH/uvboot/bin:$PATH"
if ! command -v uv >/dev/null 2>&1; then
  python3 -m venv "$FTP_SCRATCH/uvboot" && "$FTP_SCRATCH/uvboot/bin/pip" install -q uv || return 1
fi
export UV_CACHE_DIR="$FTP_SCRATCH/uv-cache"
export UV_PYTHON_INSTALL_DIR="$FTP_SCRATCH/python"
export UV_PROJECT_ENVIRONMENT="$FTP_SCRATCH/venv-$(uname -m)"
export FIND_THOSE_POLYPS_DATA="$FTP_DATA"
export PYTHONUNBUFFERED=1
# Several jobs on one host may prepare the same environment at once.
( flock 9; uv sync --frozen --no-dev --quiet ) 9>"$FTP_SCRATCH/.sync.lock" || return 1
export UV_NO_SYNC=1
echo "[env] $(hostname) $(uname -m) $(uv run python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())')"
