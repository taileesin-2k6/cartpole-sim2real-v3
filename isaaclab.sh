#!/usr/bin/env bash
set -euo pipefail

WORKSPACE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAACLAB_ROOT="${ISAACLAB_ROOT:-${HOME}/IsaacLab}"
CONDA_ROOT="${CONDA_ROOT:-${HOME}/miniconda3}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-env_isaaclab}"

if [[ ! -x "${ISAACLAB_ROOT}/isaaclab.sh" ]]; then
    echo "[ERROR] Could not find upstream IsaacLab launcher at '${ISAACLAB_ROOT}/isaaclab.sh'" >&2
    exit 1
fi

if [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]]; then
    # shellcheck source=/dev/null
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV_NAME}"
fi

if [[ -f "${ISAACLAB_ROOT}/_isaac_sim/setup_conda_env.sh" ]]; then
    # shellcheck source=/dev/null
    set +u
    source "${ISAACLAB_ROOT}/_isaac_sim/setup_conda_env.sh"
    set -u
fi

export ISAACLAB_ROOT
if [[ -z "${TERM:-}" || "${TERM}" == "dumb" ]]; then
    export TERM=xterm
fi

cd "${WORKSPACE_ROOT}"
exec "${ISAACLAB_ROOT}/isaaclab.sh" "$@"
