#!/usr/bin/env bash
set -euo pipefail

# Run an example script via Hatch (using uv) with cache/data dirs placed off $HOME
# to avoid HPC home-directory disk/inode quota limits.
#
# Usage:
#   ./run_example.sh                          # runs examples/example.py in default (CPU) env
#   HATCH_ENV=gpu ./run_example.sh            # runs in the CUDA GPU Hatch env
#   ./run_example.sh examples/other.py [args] # runs a specific example script

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="${HPCWORK:-${TMPDIR:-/tmp/${USER:-user}}}"
HATCH_ENV="${HATCH_ENV:-default}"

export UV_CACHE_DIR="${UV_CACHE_DIR:-${BASE_DIR}/.cache/uv}"
export HATCH_CACHE_DIR="${HATCH_CACHE_DIR:-${BASE_DIR}/.cache/hatch}"
export HATCH_DATA_DIR="${HATCH_DATA_DIR:-${BASE_DIR}/.local/share/hatch}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${BASE_DIR}/.cache/matplotlib}"

mkdir -p "$UV_CACHE_DIR" "$HATCH_CACHE_DIR" "$HATCH_DATA_DIR" "$MPLCONFIGDIR"

EXAMPLE="${1:-examples/example.py}"
if [[ $# -gt 0 ]]; then
    shift
fi

cd "$REPO_ROOT"
exec hatch -e "$HATCH_ENV" run python "$EXAMPLE" "$@"
