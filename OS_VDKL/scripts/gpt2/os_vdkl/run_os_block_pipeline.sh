#!/usr/bin/env bash
# Compatibility wrapper -> delegates to unified OS-VDKL v2 pipeline (gpt2_0.1b preset).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
exec bash "${ROOT}/scripts/run_os_vdkl.sh" --preset gpt2_0.1b "$@"
